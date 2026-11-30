"""Zero-training diagnostics GPU worker (Modal T4, legacy PyTorch 1.6 / Python 3.8 compatible; CPU for smoke).

One job = one locked endpoint (read-only actor.pt) x a list of evaluation conditions:
  * panel: reserved_test (20 s, 150 actions) or finedance_test (12 s, 88 actions)
  * music source: native AIST++ features | modern Librosa re-extraction (runs/diagnostics/features/aist_librosa)
  * shift: conditioning music (all 55 channels) delayed by `shift` frames; scoring still uses the true beats
  * swap : conditioning music replaced by a deranged other song; scoring uses the *scored* song's true beats

Sampling uses common random numbers: a per-rollout Gumbel-max noise tensor keyed only by
(panel, scored song, start, draw), so every policy and every condition sees identical noise for the same slot.
Gumbel-max is an exact sample from softmax(logits / T), identical in distribution to torch.multinomial.

At every step the *same* gpt_base state is fed to both the endpoint head pi_theta and the frozen head pi_0 to log
exact per-step, per-branch KL(pi_theta || pi_0), KL(pi_0 || pi_theta), entropies and action log-ratios.
A teacher-forced pass over the 12 held-out human dances logs per-step NLL under pi_theta and pi_0.

Usage: python -m scripts.diag_eval <plan.json> <out_root> <job> [--cpu] [--limit-songs N]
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
from torch.nn import functional as F

from scripts.beat_metrics import score_motion
from scripts.midpoint_actor_critic import conditions, last_logits
from scripts.rescore_midpoint_pilot import ROOT, digest
from scripts.track_b_train import TrackBRunner, collect_track_b

FINAL_CONFIG = ROOT / 'configs/track_b_final.json'
DROP_KEYS = ('bin_rewards', 'matches_50ms', 'matches_100ms', 'matches_150ms', 'speed_signature')


def slot_seed(base, panel, song, start, draw):
    key = '|'.join([str(base), panel, song, str(start), str(draw)]).encode()
    return int(hashlib.sha256(key).hexdigest()[:15], 16)


def gumbel_noise(seed, steps, vocab=512):
    u = np.random.default_rng(seed).random((steps, 2, vocab))
    u = np.clip(u, 1e-300, 1.0 - 1e-16)
    return (-np.log(-np.log(u))).astype(np.float32)


def kl_terms(logp, logq):
    """Per-branch KL(p||q), KL(q||p), H(p), H(q) for [B,2,V] log-probabilities."""
    p, q = logp.exp(), logq.exp()
    return ((p * (logp - logq)).sum(-1), (q * (logq - logp)).sum(-1), -(p * logp).sum(-1), -(q * logq).sum(-1))


@torch.no_grad()
def collect_crn(policy, ref_head, music, initial, steps, temperature, noise):
    """Autoregressive rollout with external Gumbel noise [B,steps,2,V]; logs dual-head KL anatomy."""
    stride = policy.music_sample_size
    cond = music[:, stride:]
    history = [initial]
    out = {k: [] for k in ('kl_fwd', 'kl_rev', 'ent_theta', 'ent_ref', 'logp_theta', 'logp_ref', 'argmax_agree')}
    windows = conditions(policy.get_block_size() - 1, (steps + 1) * stride, stride, policy.padding_size)
    for k, (left, span) in enumerate(windows):
        tokens = torch.stack(history[left:], dim=1)
        music_window = cond[:, span]
        if music_window.shape[1] != (tokens.shape[1] + 2 * policy.padding_size) * stride:
            raise ValueError('Music and autoregressive history differ in support')
        state = policy.gpt_base(tokens[:, :, 0], tokens[:, :, 1], policy.music_trans(music_window))
        logp = F.log_softmax(last_logits(policy.gpt_head, state) / temperature, dim=-1)
        logq = logp if ref_head is None else F.log_softmax(last_logits(ref_head, state) / temperature, dim=-1)
        action = (logp + noise[:, k]).argmax(dim=-1)                       # [B,2] exact Gumbel-max sample
        kf, kr, hp, hq = kl_terms(logp, logq)
        out['kl_fwd'].append(kf)
        out['kl_rev'].append(kr)
        out['ent_theta'].append(hp)
        out['ent_ref'].append(hq)
        out['logp_theta'].append(logp.gather(-1, action[..., None]).squeeze(-1))
        out['logp_ref'].append(logq.gather(-1, action[..., None]).squeeze(-1))
        out['argmax_agree'].append((logp.argmax(-1) == logq.argmax(-1)).float())
        history.append(action)
    codes = torch.stack(history, dim=1)
    return codes, {k: torch.stack(v, dim=1).cpu().numpy().astype(np.float32) for k, v in out.items()}


@torch.no_grad()
def teacher_forced(policy, ref_head, music, codes, temperature):
    """Per-step NLL of human tokens codes[:,1:] under pi_theta and pi_0 plus KL along human states."""
    stride = policy.music_sample_size
    cond = music[:, stride:]
    steps = codes.shape[1] - 1
    out = {k: [] for k in ('nll_theta', 'nll_ref', 'kl_fwd', 'kl_rev', 'ent_theta', 'ent_ref')}
    windows = conditions(policy.get_block_size() - 1, (steps + 1) * stride, stride, policy.padding_size)
    for k, (left, span) in enumerate(windows):
        tokens = codes[:, left:k + 1]
        state = policy.gpt_base(tokens[:, :, 0], tokens[:, :, 1], policy.music_trans(cond[:, span]))
        logp = F.log_softmax(last_logits(policy.gpt_head, state) / temperature, dim=-1)
        logq = logp if ref_head is None else F.log_softmax(last_logits(ref_head, state) / temperature, dim=-1)
        target = codes[:, k + 1]
        out['nll_theta'].append(-logp.gather(-1, target[..., None]).squeeze(-1))
        out['nll_ref'].append(-logq.gather(-1, target[..., None]).squeeze(-1))
        kf, kr, hp, hq = kl_terms(logp, logq)
        out['kl_fwd'].append(kf)
        out['kl_rev'].append(kr)
        out['ent_theta'].append(hp)
        out['ent_ref'].append(hq)
    return {k: torch.stack(v, dim=1).cpu().numpy().astype(np.float32) for k, v in out.items()}


class DiagWorker:
    def __init__(self, plan_path: Path, out_root: Path, job: str, cpu: bool):
        self.plan = json.loads(plan_path.read_text())
        self.spec = self.plan['jobs'][job]
        self.job = job
        self.out = out_root / job
        self.out.mkdir(parents=True, exist_ok=True)
        self.work = TemporaryDirectory()
        # TrackBRunner only loads models + verified panels here; its own output stage dir is a scratch subdir.
        self.runner = TrackBRunner(FINAL_CONFIG, self.out, '_runner_scratch', Path(self.work.name), cpu=cpu)
        self.policy, self.decoder = self.runner.policy, self.runner.decoder
        self.device = self.runner.device
        self.first = self.runner.first
        self.pad = self.policy.padding_size * self.first
        self.temperature = float(self.plan.get('temperature', 1.0))
        self.starts = self.plan['starts']
        self.batch = int(self.plan.get('batch', 32))
        frozen_fp = self.plan['frozen_actor_fingerprint']
        from scripts import benchmark_cycle_gpu as runtime
        self.runtime = runtime
        if runtime.fingerprint(self.runner.actor) != frozen_fp:
            raise ValueError('Frozen actor fingerprint mismatch')
        if self.spec['ckpt'] is None:
            self.ref_head = None
        else:
            self.ref_head = deepcopy(self.runner.actor).eval().requires_grad_(False)
            path = Path(self.spec['ckpt_local'] if cpu else self.spec['ckpt'])
            if not path.is_absolute():
                path = ROOT / path
            if digest(path) != self.spec['sha256']:
                raise ValueError(f'Checkpoint hash mismatch: {path}')
            self.runner.actor.load_state_dict(torch.load(str(path), map_location='cpu'))
            self.runner.actor.eval().requires_grad_(False)
        self.actor_fp = runtime.fingerprint(self.runner.actor)
        self.native = {}
        self._load_sources()

    # ------------------------------------------------------------------ data
    def _load_sources(self):
        for panel in ('reserved_test', 'validation'):
            rows = json.loads((ROOT / f'reports/bc_exploration/{panel}_tokens.json').read_text())['records']
            for r in rows:
                path = ROOT / r['artifact']
                if digest(path) != r['sha256']:
                    raise ValueError(f'Input changed: {path}')
                with np.load(path, allow_pickle=False) as d:
                    self.native[('native', r['song'])] = d['music'].astype(np.float32)
                    self.native[('codes', r['song'])] = d['codes'].astype(np.int64)
        man = json.loads((ROOT / 'reports/track_b/finedance_test_manifest.json').read_text())
        for r in man['records']:
            path = ROOT / r['artifact']
            if digest(path) != r['sha256']:
                raise ValueError(f'FineDance input changed: {path}')
            with np.load(path, allow_pickle=False) as d:
                self.native[('native', r['song'])] = d['music'].astype(np.float32)
        lib = json.loads((ROOT / 'runs/diagnostics/features/aist_librosa_manifest.json').read_text())
        for r in lib['rows']:
            with np.load(ROOT / r['artifact'], allow_pickle=False) as d:
                self.native[('librosa', r['song'])] = d['music'].astype(np.float32)

    def music_tensor(self, source, song, shift, stop):
        native = self.native[(source, song)]
        if shift:
            native = np.concatenate((np.repeat(native[:1], shift, axis=0), native[:-shift]), axis=0)
        music = np.pad(np.concatenate((native, native[-1:])), ((self.pad, self.pad), (0, 0)))
        return torch.from_numpy(music[:stop + 2 * self.pad]).to(self.device)

    # ------------------------------------------------------------------ conditions
    @torch.no_grad()
    def run_condition(self, cond):
        panel = cond['panel']
        stop = 1208 if panel == 'reserved_test' else 712
        steps = (stop - self.first) // self.first
        songs = self.plan['panels'][panel]
        if cond.get('limit_songs'):
            songs = songs[:cond['limit_songs']]
        swap = self.plan['derangement'] if cond.get('swap') else {}
        slots = list(product(songs, range(len(self.starts)), range(int(cond['draws']))))
        rows, arrays = [], {k: [] for k in ('kl_fwd', 'kl_rev', 'ent_theta', 'ent_ref', 'logp_theta', 'logp_ref',
                                            'argmax_agree')}
        t0 = perf_counter()
        for i in range(0, len(slots), self.batch):
            members = slots[i:i + self.batch]
            cond_songs = [swap.get(s, s) for s, _, _ in members]
            music = torch.stack([self.music_tensor(cond.get('source', 'native'), cs, int(cond.get('shift', 0)), stop)
                                 for cs in cond_songs])
            initial = torch.tensor([self.starts[st] for _, st, _ in members], device=self.device)
            noise = torch.from_numpy(np.stack([
                gumbel_noise(slot_seed(self.plan['noise_base'], panel, s, st, d), steps) for s, st, d in members
            ])).to(self.device)
            ref = self.ref_head if cond.get('kl', True) else None
            codes, logs = collect_crn(self.policy, ref, music, initial, steps, self.temperature, noise)
            raw = self.decoder.decode(([codes[:, :, 0].contiguous()], [codes[:, :, 1].contiguous()])).cpu().numpy()
            codes_np = codes.cpu().numpy()
            for j, (song, st, d) in enumerate(members):
                beats = self.native[('native', song)][:, 53]
                m = score_motion(raw[j], beats, self.first, stop, full=True)
                for k in DROP_KEYS:
                    m.pop(k, None)
                rows.append(dict(song=song, cond_song=cond_songs[j], start=int(st), draw=int(d),
                                 shift=int(cond.get('shift', 0)), source=cond.get('source', 'native'),
                                 kl_logged=bool(cond.get('kl', True) and self.ref_head is not None),
                                 code_sha256=hashlib.sha256(codes_np[j, 1:].tobytes()).hexdigest(),
                                 codes=codes_np[j, 1:].astype(int).tolist(),
                                 policy_entropy_mean=float(logs['ent_theta'][j].sum(-1).mean()),
                                 mean_kl_fwd=float(logs['kl_fwd'][j].sum(-1).mean()),
                                 mean_kl_rev=float(logs['kl_rev'][j].sum(-1).mean()),
                                 **m))
            for k in arrays:
                arrays[k].append(logs[k])
        seconds = perf_counter() - t0
        name = cond['name']
        (self.out / f'{name}.json').write_text(json.dumps(rows) + '\n')
        np.savez_compressed(self.out / f'{name}_steps.npz', **{k: np.concatenate(v) for k, v in arrays.items()})
        f1 = np.mean([r['f1_100ms'] for r in rows])
        kl = np.mean([r['mean_kl_rev'] for r in rows])
        print(f'[{self.job}] {name:16s} n={len(rows):4d} F1@100={f1:.4f} KL(p0||pt)={kl:.4f} '
              f'({seconds:.1f}s, {seconds / len(rows):.2f}s/rollout)', flush=True)
        return dict(name=name, rollouts=len(rows), seconds=seconds)

    def run_repro(self, cond):
        """Bit-exact replay of the locked bc_pilot/Track B protocol (legacy multinomial sampler)."""
        self.runner.load_pilot_panel('reserved_test')
        songs = sorted(self.runner.songs)
        panel = list(product(songs, range(len(self.starts)), range(3)))
        hashes = []
        t0 = perf_counter()
        for i in range(0, len(panel), 16):
            members = panel[i:i + 16]
            music = torch.stack([self.runner.songs[s][0] for s, _, _ in members])
            initial = torch.tensor([self.starts[st] for _, st, _ in members], device=self.device)
            col, _ = collect_track_b(self.policy, music, initial, 150, self.temperature, 10703 + i)
            c = col.codes.cpu().numpy()
            for j, (s, st, d) in enumerate(members):
                hashes.append(dict(song=s, start=st, draw=d, code_sha256=hashlib.sha256(c[j, 1:].tobytes()).hexdigest()))
        (self.out / 'repro_locked.json').write_text(json.dumps(hashes) + '\n')
        print(f'[{self.job}] repro_locked n={len(hashes)} ({perf_counter() - t0:.1f}s)', flush=True)
        return dict(name='repro_locked', rollouts=len(hashes), seconds=perf_counter() - t0)

    def run_teacher_forced(self):
        songs = self.plan['panels']['reserved_test'] + self.plan['panels']['validation']
        music = torch.stack([self.music_tensor('native', s, 0, 1208) for s in songs])
        codes = torch.from_numpy(np.stack([self.native[('codes', s)][:151] for s in songs])).to(self.device)
        t0 = perf_counter()
        logs = teacher_forced(self.policy, self.ref_head, music, codes, self.temperature)
        np.savez_compressed(self.out / 'teacher_forced.npz', songs=np.array(songs), **logs)
        print(f'[{self.job}] teacher_forced NLL theta={logs["nll_theta"].mean():.4f} '
              f'ref={logs["nll_ref"].mean():.4f} ({perf_counter() - t0:.1f}s)', flush=True)
        return dict(name='teacher_forced', rollouts=len(songs), seconds=perf_counter() - t0)

    def run(self):
        done = []
        t0 = perf_counter()
        if self.spec.get('teacher_forced', True):
            done.append(self.run_teacher_forced())
        for cond in self.spec['conditions']:
            if cond['name'] == 'repro_locked':
                done.append(self.run_repro(cond))
            else:
                done.append(self.run_condition(cond))
        meta = dict(job=self.job, ckpt=self.spec['ckpt'], sha256=self.spec['sha256'], actor_fingerprint=self.actor_fp,
                    conditions=done, seconds=perf_counter() - t0, device=str(self.device),
                    torch=str(torch.__version__), provenance=self.runner.provenance)
        (self.out / 'complete.json').write_text(json.dumps(meta, indent=2) + '\n')
        self.work.cleanup()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('plan', type=Path)
    ap.add_argument('out_root', type=Path)
    ap.add_argument('job')
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(8)
    DiagWorker(args.plan, args.out_root, args.job, args.cpu).run()
