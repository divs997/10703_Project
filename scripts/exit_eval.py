"""ExIt evaluation worker: Gumbel-max CRN rollouts (diagnostics protocol, noise base `diag-v1`) for one endpoint.

Endpoint = Frozen Bailando++ or an ExIt checkpoint (gpt_head, optionally music_trans + gpt_base LoRA).
Conditions (each one json + *_steps.npz, same row format as scripts/diag_eval.py so prior analysis code applies):
  * panel reserved_test (150 actions) | finedance_test (88) | validation (150)
  * shift: conditioning music delayed by `shift` frames (all 55 channels); scoring uses the true beats
  * swap : conditioning music from the deranged song; scoring uses the scored song's beats
Every rollout additionally records the held-out alternative end-effector beat F1 and its own phase null.
Per-step KL(pi_theta||pi_0) / KL(pi_0||pi_theta) is exact for every arm: head-only arms share the frozen base
state, unfrozen arms run the full frozen reference model on the same (tokens, music window).

Usage: python -m scripts.exit_eval <plan.json> <out_root> <job> [--cpu] [--limit-songs N] [--steps N]
Python 3.8 / PyTorch 1.6 compatible.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from scripts.beat_metrics import score_motion
from scripts.exit_common import (
    FD_MANIFEST, FIRST, ROOT, STARTS, Model, collect_crn, gumbel_noise, inject_lora, param_fingerprint,
    phase_null, save_json, sha256_file, slot_seed, step_windows, teacher_forced_logp,
)
from scripts.tts_search import alt_beat_metrics

DROP_KEYS = ('bin_rewards', 'matches_50ms', 'matches_100ms', 'matches_150ms', 'speed_signature')
RUNNER_CONFIG = ROOT / 'configs/track_b_final.json'
FROZEN_ACTOR_FP = '4d0289125069667dbaceecfd3fa7a9f68e82a2ffb69bdced7cc6eec0b5d36998'


def make_runner(out_dir: Path, work: Path, cpu: bool):
    from scripts.track_b_train import TrackBRunner
    return TrackBRunner(RUNNER_CONFIG, out_dir, '_runner_scratch', work, cpu=cpu)


def reference_model(runner, temperature=1.0):
    """Frozen pi_0 copy (independent modules) -- must be called before any endpoint is loaded."""
    p = runner.policy
    return Model(deepcopy(p.music_trans).eval().requires_grad_(False),
                 deepcopy(p.gpt_base).eval().requires_grad_(False),
                 deepcopy(p.gpt_head).eval().requires_grad_(False), temperature)


def attach_student(runner, ref, adapt: str, lora_cfg=None, temperature=1.0):
    """Student view over runner.policy. adapt='head' shares frozen music_trans/gpt_base with the reference."""
    p = runner.policy
    if adapt == 'head':
        # share the *reference* frozen modules so KL anatomy reuses the base state exactly
        return Model(ref.music_trans, ref.gpt_base, p.gpt_head, temperature)
    if adapt != 'repr':
        raise ValueError(adapt)
    inject_lora(p.gpt_base, int(lora_cfg['rank']), float(lora_cfg['alpha']),
                blocks=lora_cfg.get('blocks'), seed=int(lora_cfg.get('init_seed', 0)))
    return Model(p.music_trans, p.gpt_base, p.gpt_head, temperature)


def load_endpoint(runner, ckpt_path, device, temperature=1.0):
    """Load an ExIt endpoint blob into runner.policy; returns (student, reference, meta)."""
    blob = torch.load(str(ckpt_path), map_location='cpu')
    ref = reference_model(runner, temperature)
    student = attach_student(runner, ref, blob['adapt'], blob.get('lora_cfg'), temperature)
    student.gpt_head.load_state_dict(blob['head'])
    if blob['adapt'] == 'repr':
        student.music_trans.load_state_dict(blob['music_trans'])
        missing = student.gpt_base.load_state_dict(blob['lora'], strict=False)
        bad = [k for k in missing.missing_keys if 'lora_' in k] + list(missing.unexpected_keys)
        if bad:
            raise ValueError(f'LoRA state mismatch: {bad[:5]}')
        if param_fingerprint(student.gpt_base) != blob['fingerprints']['gpt_base_frozen']:
            raise ValueError('gpt_base frozen weights differ from training-time fingerprint')
    for m in (student.music_trans, student.gpt_base, student.gpt_head):
        m.eval().requires_grad_(False)
    meta = dict(arm=blob.get('arm'), seed=blob.get('seed'), epoch=blob.get('epoch'), adapt=blob['adapt'])
    return student, ref, meta


class Evaluator:
    def __init__(self, runner, student, reference, *, noise_base='diag-v1', derangement=None, batch=32,
                 temperature=1.0):
        self.runner, self.student, self.reference = runner, student, reference
        self.decoder = runner.decoder
        self.device = runner.device
        self.pad = runner.policy.padding_size * FIRST
        self.noise_base = noise_base
        self.derangement = derangement or {}
        self.batch = batch
        self.temperature = temperature
        self.windows = step_windows(runner.policy, 150)
        self.native = {}
        for panel in ('reserved_test', 'validation'):
            rows = json.loads((ROOT / f'reports/bc_exploration/{panel}_tokens.json').read_text())['records']
            for r in rows:
                path = ROOT / r['artifact']
                if sha256_file(path) != r['sha256']:
                    raise ValueError(f'Input changed: {path}')
                with np.load(path, allow_pickle=False) as d:
                    self.native[('native', r['song'])] = d['music'].astype(np.float32)
                    self.native[('codes', r['song'])] = d['codes'].astype(np.int64)
                    self.native[('panel', r['song'])] = panel
        # training songs (in-distribution diagnostic): same clip rule as TrackBRunner.load_expanded_adaptation
        man = json.loads((ROOT / 'reports/track_b/aist_expanded_tokens.json').read_text())
        for r in sorted(man['records'], key=lambda x: x['record']):
            if ('native', r['song']) in self.native or not r.get('rl_eligible', False):
                continue
            path = ROOT / r['artifact']
            with np.load(path, allow_pickle=False) as d:
                if len(d['music']) >= 1208:
                    if sha256_file(path) != r['sha256']:
                        raise ValueError(f'Input changed: {path}')
                    self.native[('native', r['song'])] = d['music'].astype(np.float32)
                    self.native[('panel', r['song'])] = 'train_songs'
        for r in json.loads(FD_MANIFEST.read_text())['records']:
            path = ROOT / r['artifact']
            if sha256_file(path) != r['sha256']:
                raise ValueError(f'FineDance input changed: {path}')
            with np.load(path, allow_pickle=False) as d:
                self.native[('native', r['song'])] = d['music'].astype(np.float32)

    def music_tensor(self, song, shift, stop):
        native = self.native[('native', song)]
        if shift:
            native = np.concatenate((np.repeat(native[:1], shift, axis=0), native[:-shift]), axis=0)
        music = np.pad(np.concatenate((native, native[-1:])), ((self.pad, self.pad), (0, 0)))
        return torch.from_numpy(music[:stop + 2 * self.pad]).to(self.device)

    @torch.no_grad()
    def run_condition(self, cond, songs, out_dir=None, steps_override=None):
        panel = cond['panel']
        stop = 712 if panel == 'finedance_test' else 1208
        steps = (stop - FIRST) // FIRST
        if steps_override:
            steps, stop = int(steps_override), FIRST + 8 * int(steps_override)
        swap = self.derangement if cond.get('swap') else {}
        slots = list(product(songs, range(len(STARTS)), range(int(cond['draws']))))
        rows = []
        arrays = {k: [] for k in ('kl_fwd', 'kl_rev', 'ent_theta', 'ent_ref', 'logp_theta', 'logp_ref', 'argmax_agree')}
        t0 = perf_counter()
        ref = self.reference if cond.get('kl', True) else None
        for i in range(0, len(slots), self.batch):
            members = slots[i:i + self.batch]
            cond_songs = [swap.get(s, s) for s, _, _ in members]
            music = torch.stack([self.music_tensor(cs, int(cond.get('shift', 0)), stop) for cs in cond_songs])
            initial = torch.tensor([STARTS[st] for _, st, _ in members], device=self.device)
            noise = torch.from_numpy(np.stack([
                gumbel_noise(slot_seed(self.noise_base, panel, s, st, d), steps) for s, st, d in members
            ])).to(self.device)
            codes, logs = collect_crn(self.student, ref, music, initial, steps, noise, self.windows)
            raw = self.decoder.decode(([codes[:, :, 0].contiguous()], [codes[:, :, 1].contiguous()])).cpu().numpy()
            codes_np = codes.cpu().numpy()
            for j, (song, st, d) in enumerate(members):
                beats = self.native[('native', song)][:, 53]
                m = score_motion(raw[j], beats, FIRST, stop, full=True)
                for k in DROP_KEYS:
                    m.pop(k, None)
                m.update(alt_beat_metrics(raw[j], beats, FIRST, stop))
                rows.append(dict(
                    song=song, cond_song=cond_songs[j], start=int(st), draw=int(d),
                    shift=int(cond.get('shift', 0)), source='native', kl_logged=ref is not None,
                    code_sha256=hashlib.sha256(codes_np[j, 1:].tobytes()).hexdigest(),
                    codes=codes_np[j, 1:].astype(int).tolist(),
                    policy_entropy_mean=float(logs['ent_theta'][j].sum(-1).mean()),
                    mean_kl_fwd=float(logs['kl_fwd'][j].sum(-1).mean()),
                    mean_kl_rev=float(logs['kl_rev'][j].sum(-1).mean()),
                    phase_null_f1_100=phase_null(m['motion_events'], beats, FIRST, stop, 'f1_100ms'),
                    phase_null_bas=phase_null(m['motion_events'], beats, FIRST, stop, 'bas'),
                    **m))
            for k in arrays:
                arrays[k].append(logs[k])
        seconds = perf_counter() - t0
        name = cond['name']
        if out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / f'{name}.json').write_text(json.dumps(rows) + '\n')
            if ref is not None:
                np.savez_compressed(Path(out_dir) / f'{name}_steps.npz',
                                    **{k: np.concatenate(v) for k, v in arrays.items()})
        f1 = np.mean([r['f1_100ms'] for r in rows])
        null = np.mean([r['phase_null_f1_100'] for r in rows])
        kl = np.mean([r['mean_kl_rev'] for r in rows])
        print(f'  {name:16s} n={len(rows):4d} F1@100={f1:.4f} null={null:.4f} gain={f1 - null:+.4f} '
              f'KL(p0||pt)={kl:.4f} ({seconds:.1f}s)', flush=True)
        return rows, dict(name=name, rollouts=len(rows), seconds=seconds)

    @torch.no_grad()
    def teacher_forced(self, songs):
        music = torch.stack([self.music_tensor(s, 0, 1208) for s in songs])
        codes = torch.from_numpy(np.stack([self.native[('codes', s)][:151] for s in songs])).to(self.device)
        lp = teacher_forced_logp(self.student, music, codes, self.windows)
        lq = lp if self.reference is None else teacher_forced_logp(self.reference, music, codes, self.windows)
        return dict(songs=np.array(songs), nll_theta=(-lp).cpu().numpy(), nll_ref=(-lq).cpu().numpy())


def summarize_rows(rows):
    keys = ('f1_100ms', 'f1_50ms', 'bas', 'alt_f1_100ms', 'phase_null_f1_100', 'rms_jerk', 'stationary_fraction',
            'root_travel', 'motion_events_per_s', 'mean_kl_rev', 'policy_entropy_mean')
    by_song = {}
    for r in rows:
        by_song.setdefault(r['song'], []).append(r)
    out = {k: float(np.mean([np.mean([x[k] for x in v]) for v in by_song.values()])) for k in keys}
    out['phase_gain'] = out['f1_100ms'] - out['phase_null_f1_100']
    groups = {}
    for r in rows:
        groups.setdefault((r['song'], r['start']), []).append(r['code_sha256'])
    out['duplicate_pairs'] = int(sum(len(v) - len(set(v)) for v in groups.values()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('plan', type=Path)
    ap.add_argument('out_root', type=Path)
    ap.add_argument('job')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--limit-songs', type=int, default=0)
    ap.add_argument('--steps', type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(8 if args.cpu else 2)
    plan = json.loads(args.plan.read_text())
    spec = plan['jobs'][args.job]
    out = args.out_root / args.job
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists():
        raise ValueError(f'Job already complete: {out}')
    t_all = perf_counter()
    with TemporaryDirectory() as work:
        runner = make_runner(out, Path(work), args.cpu)
        from scripts import benchmark_cycle_gpu as runtime
        if runtime.fingerprint(runner.actor) != FROZEN_ACTOR_FP:
            raise ValueError('Frozen actor fingerprint mismatch')
        dec_fp = runtime.fingerprint(runner.decoder)
        if spec.get('ckpt'):
            path = Path(spec['ckpt'])
            if not path.is_absolute():
                path = (Path('/vol') / path) if Path('/vol/runs').exists() else (ROOT / path)
            ckpt_sha = sha256_file(path)
            if spec.get('sha256') and ckpt_sha != spec['sha256']:
                raise ValueError(f'Checkpoint hash mismatch: {path}')
            student, ref, meta = load_endpoint(runner, path, runner.device)
            meta['ckpt_sha256'] = ckpt_sha
            exp = spec.get('expect') or {}
            if any(meta.get(k) != v for k, v in exp.items()):
                raise ValueError(f'Endpoint metadata {meta} does not match expectation {exp}')
            print(f'[{args.job}] loaded {path} sha256={ckpt_sha[:12]} meta={meta}', flush=True)
        else:
            ref = None
            p = runner.policy
            student = Model(p.music_trans, p.gpt_base, p.gpt_head)
            meta = dict(arm='frozen')
        ev = Evaluator(runner, student, ref, noise_base=plan['noise_base'], derangement=plan['derangement'],
                       batch=int(plan.get('batch', 32)))
        done = []
        if spec.get('teacher_forced', True):
            songs = plan['panels']['reserved_test'] + plan['panels']['validation']
            t0 = perf_counter()
            tf = ev.teacher_forced(songs[:args.limit_songs] if args.limit_songs else songs)
            np.savez_compressed(out / 'teacher_forced.npz', **tf)
            print(f'[{args.job}] teacher_forced NLL theta={tf["nll_theta"].sum(-1).mean():.4f} '
                  f'ref={tf["nll_ref"].sum(-1).mean():.4f} ({perf_counter() - t0:.1f}s)', flush=True)
        summary = {}
        for cond in spec['conditions']:
            songs = plan['panels'][cond['panel']]
            if args.limit_songs:
                songs = songs[:args.limit_songs]
            rows, info = ev.run_condition(cond, songs, out, steps_override=args.steps or None)
            done.append(info)
            summary[cond['name']] = summarize_rows(rows)
        if runtime.fingerprint(runner.decoder) != dec_fp:
            raise ValueError('Decoder changed during evaluation')
        save_json(out / 'summary.json', summary)
        save_json(out / 'complete.json', dict(job=args.job, meta=meta, ckpt=spec.get('ckpt'), sha256=spec.get('sha256'),
                                              conditions=done, seconds=perf_counter() - t_all,
                                              device=str(runner.device), torch=str(torch.__version__)))


if __name__ == '__main__':
    main()
