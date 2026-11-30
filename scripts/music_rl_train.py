"""Musicality RL (Phase 2): quality-gated online DPO + Forward-KL anchor with optional representation adaptation.

Arms (config `arms.<name>`):
  adapt = 'head'         gpt_head only (Track B setting)
          'music_trans'  gpt_head + full music_trans (small LR)
          'lora_base'    gpt_head + zero-init LoRA on the top `lora_blocks` gpt_base Blocks
  score = 'beat'         Track B pair selection (scripts.track_b_rewards.select_quality_gated_pairs, unchanged)
          'musicality'   multi-objective preference: beat composite + accent coupling + groove locking,
                         same multi-axis motion quality gate.
The VQ-VAE decoder, critic_net and (unless adapted) music_trans / gpt_base are frozen and fingerprint-checked.

DPO gradient: exact 2-pass chain rule (as Track B) but the per-step state is *recomputed with grad* through the
adapted representation, so memory stays O(chunk) in sequence length. The KL anchor is the full pi_0
(original music_trans + gpt_base + gpt_head): reference log-probs are cached during collection.

Data: the 38-song expanded AIST++ pool is split by song into train30 / val_ext8 (configs/music_rl_split.json);
validation = 4 original validation songs + val_ext8 (12 songs). Test panels need `allow_test`.

Usage (CPU smoke or Modal T4 / PyTorch 1.6):
  python -m scripts.music_rl_train <config> <run_root> train:<arm>:<seed>   [--cpu] [--rounds N]
  python -m scripts.music_rl_train <config> <run_root> eval:<endpoint>:<panel,panel>  [--cpu]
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

from scripts import benchmark_cycle_gpu as runtime
from scripts.beat_metrics import score_motion
from scripts.diag_eval import gumbel_noise, slot_seed
from scripts.midpoint_actor_critic import conditions, last_logits
from scripts.rescore_midpoint_pilot import ROOT, digest
from scripts.track_b_algorithms import categorical_entropy, categorical_kl
from scripts.track_b_rewards import composite_beat_score, passes_quality_gate, select_quality_gated_pairs
from scripts.track_b_train import TrackBRunner
from scripts import music_rl_metrics as MM
from scripts import music_rl_lora as LR

SPLIT_CFG = ROOT / 'configs/music_rl_split.json'
EXPANDED = ROOT / 'reports/track_b/aist_expanded_tokens.json'
FD_MANIFEST = ROOT / 'reports/track_b/finedance_test_manifest.json'
DROP = ('bin_rewards', 'matches_50ms', 'matches_100ms', 'matches_150ms', 'music_events', 'motion_events')


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(obj, indent=1, default=float) + '\n')
    tmp.replace(path)


# ====================================================================== musicality scoring
def musicality_case(raw, native, first, stop, spec):
    """Musicality metrics of one rollout against native features of the scored song (pure numpy)."""
    ae = MM.audio_envelopes(native[:stop])
    ke = MM.kinetic_envelopes(raw[:stop])
    beats = np.asarray(native[:stop, 53])
    acc = MM.energy_corr(ae[spec['accent_audio']], ke[spec['accent_kin']], spec['accent_sigma'], first, stop,
                         lag=int(spec.get('accent_lag', 0)))
    out = dict(
        accent=float(spec.get('accent_sign', -1.0) * acc),
        groove_plv=MM.groove_plv(ke[spec.get('plv_kin', 'speed_abs')], beats, 1, first, stop),
        energy_corr=MM.energy_corr(ae['onset_flux'], ke['speed_abs'], 0.5, first, stop),
    )
    g = MM.guardrails(raw, first, stop)
    out.update(foot_skate=g['foot_skate'], speed_cov=g['speed_cov'])
    return out


def musicality_score(case, spec):
    beat = composite_beat_score(case)
    return (spec.get('w_beat', 1.0) * beat / spec.get('beat_scale', 0.04)
            + spec.get('w_accent', 1.0) * case['accent'] / spec.get('accent_scale', 0.08)
            + spec.get('w_plv', 0.0) * case['groove_plv'] / spec.get('plv_scale', 0.08))


def select_musicality_pairs(cases, spec, *, min_score_margin=0.75, max_beat_drop=0.01, max_pair_jerk_ratio=1.12,
                            max_pair_stat_delta=0.025, max_pairs_per_group=2, min_accent_gain=0.0,
                            min_speed_ratio=0.9):
    """Quality-gated pairs ranked by the multi-objective musicality score (Track B gate, new ranking)."""
    from collections import defaultdict
    groups = defaultdict(list)
    for i, c in enumerate(cases):
        groups[(c['song'], c['start'])].append((i, c))
    pairs, winners = [], []
    stats = dict(groups=len(groups), quality_pass=0, total_cases=len(cases), pairs=0, winners=0)
    for key in sorted(groups):
        members = groups[key]
        gc = [c for _, c in members]
        passed = {i for i, c in members if passes_quality_gate(c, gc)}
        stats['quality_pass'] += len(passed)
        scored = sorted(((musicality_score(c, spec), i, c) for i, c in members), key=lambda x: -x[0])
        cand = []
        for a in range(len(scored)):
            sw, iw, cw = scored[a]
            if iw not in passed:
                continue
            for b in range(len(scored) - 1, a, -1):
                sl, il, cl = scored[b]
                if cw['code_sha256'] == cl['code_sha256'] or sw - sl < min_score_margin:
                    continue
                if composite_beat_score(cw) < composite_beat_score(cl) - max_beat_drop:
                    continue
                if cw['accent'] - cl['accent'] < min_accent_gain:
                    continue
                if cw['rms_jerk'] > cl['rms_jerk'] * max_pair_jerk_ratio:
                    continue
                if cw['stationary_fraction'] > cl['stationary_fraction'] + max_pair_stat_delta:
                    continue
                if cw['mean_joint_speed'] < min_speed_ratio * cl['mean_joint_speed']:   # no 'slow down to win'
                    continue
                cand.append((sw - sl, iw, il))
        cand.sort(key=lambda x: -x[0])
        chosen, used = [], set()
        for m, w, l in cand:
            if l in used:
                continue
            chosen.append((w, l, float(m)))
            used.add(l)
            if len(chosen) >= max_pairs_per_group:
                break
        pairs.extend(chosen)
        if chosen:
            winners.append(chosen[0][0])
    stats['pairs'], stats['winners'] = len(pairs), len(winners)
    return pairs, winners, stats


# ====================================================================== runner
class MusicRLRunner(TrackBRunner):
    def __init__(self, config_path: Path, root: Path, stage: str, work: Path, cpu: bool = False):
        super().__init__(config_path, root, stage.replace(':', '_'), work, cpu=cpu)
        self.split_cfg = json.loads(SPLIT_CFG.read_text())
        if digest(EXPANDED) != self.split_cfg['expanded_manifest_sha256']:
            raise ValueError('Expanded manifest changed')
        self.pad = self.policy.padding_size * self.first
        self.native = {}
        self.lora_modules = []
        self.adapt = 'head'
        # pristine reference copies of pi_0 (never trained)
        self.ref_head = deepcopy(self.policy.gpt_head).eval().requires_grad_(False)
        self.ref_mt = None
        self.fp0 = dict(music_trans=runtime.fingerprint(self.policy.music_trans),
                        gpt_base=runtime.fingerprint(self.policy.gpt_base),
                        gpt_head=runtime.fingerprint(self.policy.gpt_head),
                        decoder=runtime.fingerprint(self.decoder),
                        critic=runtime.fingerprint(self.policy.critic_net))

    # ------------------------------------------------------------------ data
    def _put(self, song, native, stop):
        music = np.pad(np.concatenate((native, native[-1:])), ((self.pad, self.pad), (0, 0)))
        self.songs[song] = (torch.from_numpy(music[:stop + 2 * self.pad]).to(self.device), native[:, 53])
        self.native[song] = native.astype(np.float64)

    def load_panel(self, panel: str):
        """Returns (songs, first, stop). Panels: train30, val_ext, validation, reserved_test, finedance_test."""
        self.songs, self.native = {}, {}
        if panel in ('train30', 'val_ext', 'expanded38'):
            wanted = set(self.split_cfg['train30'] + self.split_cfg['val_ext']) if panel == 'expanded38' \
                else set(self.split_cfg[panel])
            manifest = json.loads(EXPANDED.read_text())
            held = set(self.split['validation']) | set(self.split['reserved_test'])
            for row in sorted(manifest['records'], key=lambda r: r['record']):
                if row['song'] not in wanted or row['song'] in self.songs:
                    continue
                if row['song'] in held:
                    raise ValueError('held-out song in expanded pool')
                path = ROOT / row['artifact']
                if digest(path) != row['sha256']:
                    raise ValueError(f'Input changed: {path}')
                with np.load(path, allow_pickle=False) as d:
                    native = d['music'].astype(np.float32)
                if len(native) >= self.stop:
                    self._put(row['song'], native, self.stop)
            if set(self.songs) != wanted:
                raise ValueError(f'{panel}: missing songs {wanted - set(self.songs)}')
            return sorted(self.songs), self.first, self.stop
        if panel in ('validation', 'reserved_test'):
            if panel == 'reserved_test' and not self.protocol.get('allow_test', False):
                raise ValueError('reserved_test forbidden unless allow_test')
            rows = json.loads((ROOT / f'reports/bc_exploration/{panel}_tokens.json').read_text())['records']
            for r in sorted(rows, key=lambda r: r['record']):
                path = ROOT / r['artifact']
                if digest(path) != r['sha256']:
                    raise ValueError(f'Input changed: {path}')
                with np.load(path, allow_pickle=False) as d:
                    if r['song'] not in self.songs:
                        self._put(r['song'], d['music'].astype(np.float32), self.stop)
            return sorted(self.songs), self.first, self.stop
        if panel == 'finedance_test':
            if not self.protocol.get('allow_test', False):
                raise ValueError('finedance_test forbidden unless allow_test')
            man = json.loads(FD_MANIFEST.read_text())
            stop = man['scored_frames'][1]
            for r in man['records']:
                path = ROOT / r['artifact']
                if digest(path) != r['sha256']:
                    raise ValueError(f'FineDance input changed: {path}')
                with np.load(path, allow_pickle=False) as d:
                    self._put(r['song'], d['music'].astype(np.float32), stop)
            return sorted(self.songs), self.first, stop
        raise ValueError(panel)

    # ------------------------------------------------------------------ adaptation setup
    def setup_adaptation(self, arm_cfg):
        self.adapt = arm_cfg.get('adapt', 'head')
        params = [dict(params=list(self.policy.gpt_head.parameters()), lr=float(arm_cfg.get('actor_lr', 2.5e-5)))]
        self.policy.gpt_head.requires_grad_(True)
        if self.adapt == 'music_trans':
            self.ref_mt = deepcopy(self.policy.music_trans).eval().requires_grad_(False)
            self.policy.music_trans.requires_grad_(True)
            params.append(dict(params=list(self.policy.music_trans.parameters()),
                               lr=float(arm_cfg.get('rep_lr', 5e-6))))
        elif self.adapt == 'lora_base':
            self.lora_modules = LR.inject_lora(self.policy.gpt_base, int(arm_cfg.get('lora_blocks', 2)),
                                               int(arm_cfg.get('lora_rank', 8)), float(arm_cfg.get('lora_alpha', 16)))
            for p in LR.lora_parameters(self.lora_modules):
                p.requires_grad_(True)
            params.append(dict(params=LR.lora_parameters(self.lora_modules), lr=float(arm_cfg.get('rep_lr', 1e-4))))
        elif self.adapt != 'head':
            raise ValueError(self.adapt)
        return torch.optim.Adam(params, betas=tuple(arm_cfg.get('actor_betas', [0.5, 0.999])))

    def trainable_state(self):
        return dict(adapt=self.adapt,
                    gpt_head={k: v.detach().cpu() for k, v in self.policy.gpt_head.state_dict().items()},
                    music_trans=({k: v.detach().cpu() for k, v in self.policy.music_trans.state_dict().items()}
                                 if self.adapt == 'music_trans' else None),
                    lora=LR.lora_state(self.lora_modules) if self.lora_modules else None,
                    lora_cfg=dict(blocks=len(self.lora_modules) // len(LR.LORA_TARGETS),
                                  rank=self.lora_modules[0].rank, alpha=self.lora_modules[0].scale *
                                  self.lora_modules[0].rank) if self.lora_modules else None)

    def load_endpoint(self, path: Path):
        blob = torch.load(str(path), map_location='cpu')
        if 'adapt' not in blob:            # Track B / bc_pilot head-only actor.pt
            self.policy.gpt_head.load_state_dict(blob)
            return 'head'
        self.policy.gpt_head.load_state_dict(blob['gpt_head'])
        if blob['music_trans'] is not None:
            self.policy.music_trans.load_state_dict(blob['music_trans'])
        if blob['lora'] is not None:
            c = blob['lora_cfg']
            self.lora_modules = LR.inject_lora(self.policy.gpt_base, int(c['blocks']), int(c['rank']),
                                               float(c['alpha']))
            LR.load_lora_state(self.lora_modules, blob['lora'])
        self.adapt = blob['adapt']
        return blob['adapt']

    # ------------------------------------------------------------------ forward helpers
    def cur_state(self, tokens, mw, grad=False):
        if not grad or self.adapt == 'head':
            return self.policy.gpt_base(tokens[..., 0], tokens[..., 1], self.policy.music_trans(mw))
        if self.adapt == 'music_trans':
            return self.policy.gpt_base(tokens[..., 0], tokens[..., 1], self.policy.music_trans(mw))
        with torch.no_grad():
            mt = self.policy.music_trans(mw)
        return LR.base_forward(self.policy.gpt_base, tokens[..., 0], tokens[..., 1], mt,
                               grad_from_block=len(self.policy.gpt_base.blocks) - len(self.lora_modules)
                               // len(LR.LORA_TARGETS))

    @torch.no_grad()
    def ref_state(self, tokens, mw, state):
        if self.adapt == 'head':
            return state
        if self.adapt == 'music_trans':
            return self.policy.gpt_base(tokens[..., 0], tokens[..., 1], self.ref_mt(mw))
        LR.set_lora_enabled(self.lora_modules, False)
        try:
            return self.policy.gpt_base(tokens[..., 0], tokens[..., 1], self.policy.music_trans(mw))
        finally:
            LR.set_lora_enabled(self.lora_modules, True)

    @torch.no_grad()
    def collect(self, music, initial, steps, seed):
        """On-policy multinomial rollout (same RNG usage as Track B) caching ref log-probs (and states for head)."""
        rng = torch.Generator(device=music.device)
        rng.manual_seed(seed)
        T = self.temperature
        cond = music[:, self.first:]
        history = [initial]
        logp_taken, ref_lp, states = [], [], []
        windows = conditions(self.policy.get_block_size() - 1, (steps + 1) * self.first, self.first,
                             self.policy.padding_size)
        for k, (left, span) in enumerate(windows):
            tokens = torch.stack(history[left:], dim=1)
            mw = cond[:, span]
            state = self.cur_state(tokens, mw)
            logp = F.log_softmax(last_logits(self.policy.gpt_head, state) / T, dim=-1)
            rlp = F.log_softmax(last_logits(self.ref_head, self.ref_state(tokens, mw, state)) / T, dim=-1)
            action = torch.multinomial(logp.exp().reshape(-1, logp.shape[-1]), 1, generator=rng).reshape(initial.shape)
            logp_taken.append(logp.gather(-1, action[..., None]).squeeze(-1))
            ref_lp.append(rlp)
            history.append(action)
            if self.adapt == 'head':
                states.append(state)
        return dict(codes=torch.stack(history, 1), logp=torch.stack(logp_taken, 1), ref_lp=torch.stack(ref_lp, 1),
                    states=states, music=music, steps=steps)

    def decode_score(self, codes, panel, first, stop, spec, cond_songs=None):
        with torch.no_grad():
            raw = self.decoder.decode(([codes[:, :, 0].contiguous()], [codes[:, :, 1].contiguous()])).cpu().numpy()
        codes_np = codes.cpu().numpy()
        rows = []
        for i, (song, start, draw) in enumerate(panel):
            native = self.native[song]
            m = score_motion(raw[i], native[:, 53], first, stop, full=True)
            for k in DROP:
                m.pop(k, None)
            m.update(musicality_case(raw[i].astype(np.float64), native, first, stop, spec))
            if cond_songs is not None and cond_songs[i] != song:
                mc = musicality_case(raw[i].astype(np.float64), self.native[cond_songs[i]], first, stop, spec)
                mb = score_motion(raw[i], self.native[cond_songs[i]][:, 53], first, stop, full=False)
                m.update(cond_accent=mc['accent'], cond_groove_plv=mc['groove_plv'], cond_bas=mb['bas'])
            rows.append(dict(song=song, start=int(start), draw=int(draw),
                             code_sha256=hashlib.sha256(codes_np[i, 1:].tobytes()).hexdigest(), **m))
        return rows, raw

    # ------------------------------------------------------------------ DPO update
    def dpo_update(self, col, cases, opt, arm_cfg, spec, audit=False, pairs=None, step=True):
        if pairs is not None:
            pstats = dict(pairs=len(pairs), override=True)
        elif arm_cfg.get('score', 'beat') == 'beat':
            pairs, winners, pstats = select_quality_gated_pairs(cases, **(arm_cfg.get('pair_kwargs') or {}))
        else:
            pairs, winners, pstats = select_musicality_pairs(cases, spec, **(arm_cfg.get('pair_kwargs') or {}))
        demo_w = float(arm_cfg.get('demo_weight', 0.0))
        if not pairs and demo_w <= 0.0:
            return dict(skipped=True, pair_stats=pstats)
        opt.zero_grad()
        losses, margins = [], []
        fkl_sum = ent_sum = 0.0
        if pairs:
            fkl_sum, ent_sum = self._dpo_backward(col, pairs, arm_cfg, losses, margins)
        demo_stats = self._demo_backward(arm_cfg, col['round_seed']) if demo_w > 0.0 else {}
        trainable = [p for grp in opt.param_groups for p in grp['params']]
        gn = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in trainable if p.grad is not None)).item())
        rep_gn = 0.0
        if len(opt.param_groups) > 1:
            rep = [p for p in opt.param_groups[1]['params'] if p.grad is not None]
            rep_gn = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in rep)).item()) if rep else 0.0
        if not step:
            return dict(grad_norm=gn, rep_grad_norm=rep_gn, dpo_loss=float(np.mean(losses)) if losses else 0.0,
                        forward_kl=fkl_sum, **demo_stats)
        torch.nn.utils.clip_grad_norm_(trainable, float(arm_cfg.get('max_grad_norm', 1.0)))
        opt.step()
        return dict(skipped=False, pair_stats=pstats, dpo_loss=float(np.mean(losses)) if losses else 0.0,
                    dpo_margin=float(np.mean(margins)) if margins else 0.0,
                    dpo_acc=float(np.mean([m > 0 for m in margins])) if margins else 0.0,
                    forward_kl=fkl_sum, entropy=ent_sum, grad_norm=gn, rep_grad_norm=rep_gn, **demo_stats)

    def _dpo_backward(self, col, pairs, arm_cfg, losses, margins):
        beta = float(arm_cfg.get('dpo_beta', 5.0))
        wnll = float(arm_cfg.get('winner_nll_weight', 0.15))
        kl_beta = float(arm_cfg.get('kl_beta', 0.3))
        T = col['steps']
        dev = self.device
        ids = sorted({i for w, l, _ in pairs for i in (w, l)})
        pos = {i: p for p, i in enumerate(ids)}
        idx = torch.tensor(ids, device=dev, dtype=torch.long)
        codes = col['codes'][idx]
        acts = codes[:, 1:]                                                     # [U,T,2]
        ref_taken = col['ref_lp'][idx].gather(-1, acts[..., None]).squeeze(-1)  # [U,T,2]
        seq_lr = (col['logp'][idx] - ref_taken).sum(-1).mean(1)               # pass 1 (exact on-policy)
        coeff = torch.zeros(len(ids), device=dev)
        for w, l, _ in pairs:
            d = seq_lr[pos[w]] - seq_lr[pos[l]]
            g = (-beta * torch.sigmoid(-beta * d)).item() / len(pairs)
            coeff[pos[w]] += g
            coeff[pos[l]] -= g
            if wnll > 0:
                coeff[pos[w]] -= wnll / len(pairs)
            losses.append(float(-F.logsigmoid(beta * d).item()))
            margins.append(float(d.item()))
        coeff = coeff / T
        music = col['music'][idx]
        cond = music[:, self.first:]
        windows = list(conditions(self.policy.get_block_size() - 1, (T + 1) * self.first, self.first,
                                  self.policy.padding_size))
        chunk = int(arm_cfg.get('update_chunk', 8 if self.device.type == 'cuda' else 2))
        groups, k = [], 0
        while k < T:                      # group consecutive steps with identical window length
            n = k + 1 - windows[k][0]
            j = k + 1
            while j < T and j - k < chunk and (j + 1 - windows[j][0]) == n:
                j += 1
            groups.append(list(range(k, j)))
            k = j
        fkl_sum = ent_sum = 0.0
        U = len(ids)
        for g in groups:
            tok = torch.cat([codes[:, windows[k][0]:k + 1] for k in g], 0)        # [len(g)*U, n, 2]
            if self.adapt == 'head':
                state = torch.cat([col['states'][k][idx] for k in g], 0).detach()
            else:
                mw = torch.cat([cond[:, windows[k][1]] for k in g], 0)
                state = self.cur_state(tok, mw, grad=True)
            logp = F.log_softmax(last_logits(self.policy.gpt_head, state) / self.temperature, dim=-1)
            a = torch.cat([acts[:, k] for k in g], 0)
            cur = logp.gather(-1, a[..., None]).squeeze(-1).sum(-1)                # [len(g)*U]
            rlp = torch.cat([col['ref_lp'][idx, k] for k in g], 0)
            fkl = categorical_kl(rlp, logp)
            obj = (coeff.repeat(len(g)) * cur).sum() + kl_beta * fkl.sum() / (U * T)
            obj.backward()
            fkl_sum += float(fkl.sum().item()) / (U * T)
            ent_sum += float(categorical_entropy(logp).sum().item()) / (U * T)
        return fkl_sum, ent_sum

    # ------------------------------------------------------------------ human demonstration anchor
    def load_demos(self, arm_cfg):
        """Train30 human clips (VQ codes) filtered by Phase-1 human accent coupling (configs/music_rl_demo_accent.json)."""
        acc = json.loads((ROOT / 'configs/music_rl_demo_accent.json').read_text())['accent']
        thr = arm_cfg.get('min_demo_accent')
        manifest = json.loads(EXPANDED.read_text())
        train = set(self.split_cfg['train30'])
        self.demos = []
        stride, pad = self.first, self.pad
        for row in sorted(manifest['records'], key=lambda r: r['record']):
            if row['song'] not in train or (thr is not None and acc[row['record']] < float(thr)):
                continue
            path = ROOT / row['artifact']
            if digest(path) != row['sha256']:
                raise ValueError(f'Input changed: {path}')
            with np.load(path, allow_pickle=False) as d:
                native, codes = d['music'].astype(np.float32), d['codes'].astype(np.int64)
            music = np.pad(np.concatenate((native, native[-1:])), ((pad, pad), (0, 0)))
            cond = torch.from_numpy(music[stride:]).to(self.device)
            windows = list(conditions(self.policy.get_block_size() - 1, len(codes) * stride, stride,
                                      self.policy.padding_size))
            usable = [i for i in range(1, len(codes)) if windows[i - 1][1].stop <= len(cond)]
            self.demos.append(dict(record=row['record'], cond=cond, codes=torch.from_numpy(codes).to(self.device),
                                   windows=windows, idx=usable, accent=acc[row['record']]))
        if not self.demos:
            raise ValueError('no demo clips pass the accent filter')
        return dict(demo_clips=len(self.demos), demo_targets=int(sum(len(d['idx']) for d in self.demos)),
                    demo_mean_accent=float(np.mean([d['accent'] for d in self.demos])))

    def _demo_backward(self, arm_cfg, round_seed):
        n = int(arm_cfg.get('demo_pairs', 256))
        w = float(arm_cfg.get('demo_weight', 0.15))
        kl_beta = float(arm_cfg.get('kl_beta', 0.3))
        mb = int(arm_cfg.get('demo_microbatch', 32 if self.device.type == 'cuda' else 8))
        rng = np.random.default_rng(round_seed + 77)
        pool = [(c, i) for c, d in enumerate(self.demos) for i in d['idx']]
        pick = [pool[j] for j in rng.choice(len(pool), size=min(n, len(pool)), replace=False)]
        groups = {}
        for c, i in pick:
            left, span = self.demos[c]['windows'][i - 1]
            groups.setdefault(i - left, []).append((c, i, left, span))
        nll_sum = 0.0
        for members in groups.values():
            for b in range(0, len(members), mb):
                rows = members[b:b + mb]
                tok = torch.stack([self.demos[c]['codes'][left:i] for c, i, left, _ in rows])
                mw = torch.stack([self.demos[c]['cond'][span] for c, _, _, span in rows])
                tgt = torch.stack([self.demos[c]['codes'][i] for c, i, _, _ in rows])
                state = self.cur_state(tok, mw, grad=True)
                logp = F.log_softmax(last_logits(self.policy.gpt_head, state) / self.temperature, dim=-1)
                nll = -logp.gather(-1, tgt[..., None]).squeeze(-1).sum(-1)
                with torch.no_grad():
                    rlp = F.log_softmax(last_logits(self.ref_head, self.ref_state(tok, mw, state)) / self.temperature,
                                        dim=-1)
                fkl = categorical_kl(rlp, logp)
                (w * (nll.sum() + kl_beta * fkl.sum()) / len(pick)).backward()
                nll_sum += float(nll.sum().item())
        return dict(demo_nll=nll_sum / len(pick), demo_n=len(pick))

    # ------------------------------------------------------------------ training
    def train(self, arm: str, seed: int, rounds_override: int | None = None):
        cfg = self.protocol['arms'][arm]
        spec = self.protocol['musicality']
        rounds = rounds_override or int(cfg.get('rounds', self.protocol['rounds']))
        batch = int(cfg.get('batch', self.protocol['batch']))
        gdraws = int(cfg.get('grouped_draws', 4))
        songs, first, stop = self.load_panel(cfg.get('pool', 'train30'))
        torch.manual_seed(seed)
        opt = self.setup_adaptation(cfg)
        self.policy.eval()
        log = []
        if float(cfg.get('demo_weight', 0.0)) > 0.0:
            info = self.load_demos(cfg)
            save_json(self.output / 'demos.json', info)
            print(f'{arm}-{seed} demos: {info}', flush=True)
        dpo_off = bool(cfg.get('dpo_off', False))          # ablation: demo NLL + FKL only, no preference pairs
        monitor_every = int(cfg.get('monitor_every', 1))   # dpo_off arms only need occasional on-policy monitoring
        for r in range(rounds):
            t0 = perf_counter()
            rng_seed = seed * 100000 + r
            if dpo_off and (r + 1) % monitor_every != 0 and r != 0:
                upd = self.dpo_update(dict(round_seed=rng_seed), [], opt, cfg, spec, pairs=[])
                rec = dict(round=r + 1, seconds=perf_counter() - t0, gen_seconds=0.0, monitored=False, **upd)
                log.append(rec)
                save_json(self.output / 'training.json', log)
                print(f"{arm}-{seed} r{r + 1}/{rounds} {rec['seconds']:.1f}s demo-only "
                      f"nll={upd.get('demo_nll', 0):.3f} gn={upd.get('grad_norm', 0):.3f} "
                      f"rep_gn={upd.get('rep_grad_norm', 0):.4f}", flush=True)
                continue
            panel = self._sample_panel(songs, r, batch, seed, grouped_draws=gdraws)
            music = torch.stack([self.songs[s][0] for s, _, _ in panel])
            initial = torch.tensor([self.starts[st] for _, st, _ in panel], device=self.device)
            col = self.collect(music, initial, self.steps, rng_seed)
            col['round_seed'] = rng_seed
            t_gen = perf_counter() - t0
            cases, _ = self.decode_score(col['codes'], panel, first, stop, spec)
            upd = self.dpo_update(col, cases, opt, cfg, spec, audit=(r == 0), pairs=[] if dpo_off else None)
            rec = dict(round=r + 1, seconds=perf_counter() - t0, gen_seconds=t_gen,
                       train_f1_100ms=float(np.mean([c['f1_100ms'] for c in cases])),
                       train_bas=float(np.mean([c['bas'] for c in cases])),
                       train_accent=float(np.mean([c['accent'] for c in cases])),
                       train_plv=float(np.mean([c['groove_plv'] for c in cases])),
                       train_jerk=float(np.mean([c['rms_jerk'] for c in cases])),
                       train_stationary=float(np.mean([c['stationary_fraction'] for c in cases])), **upd)
            log.append(rec)
            save_json(self.output / 'training.json', log)
            print(f"{arm}-{seed} r{r + 1}/{rounds} {rec['seconds']:.1f}s f1={rec['train_f1_100ms']:.4f} "
                  f"acc={rec['train_accent']:+.4f} plv={rec['train_plv']:.4f} pairs={upd['pair_stats']['pairs']} "
                  f"fkl={upd.get('forward_kl', 0):.4f} gn={upd.get('grad_norm', 0):.3f} "
                  f"rep_gn={upd.get('rep_grad_norm', 0):.4f}", flush=True)
            del col
        # frozen-module audit
        checks = dict(decoder=runtime.fingerprint(self.decoder) == self.fp0['decoder'],
                      critic=runtime.fingerprint(self.policy.critic_net) == self.fp0['critic'])
        if self.adapt != 'music_trans':
            checks['music_trans'] = runtime.fingerprint(self.policy.music_trans) == self.fp0['music_trans']
        if self.adapt == 'head':
            checks['gpt_base'] = runtime.fingerprint(self.policy.gpt_base) == self.fp0['gpt_base']
        else:
            checks['gpt_head_changed'] = runtime.fingerprint(self.policy.gpt_head) != self.fp0['gpt_head']
        if self.adapt == 'lora_base':
            # base weights inside LoRA wrappers must be untouched
            LR.set_lora_enabled(self.lora_modules, False)
            base_sd = {k.replace('.base.', '.'): v for k, v in self.policy.gpt_base.state_dict().items()
                       if 'lora_' not in k}
            h = hashlib.sha256()
            for name, tensor in base_sd.items():
                h.update(name.encode())
                h.update(tensor.detach().cpu().numpy().tobytes())
            checks['gpt_base_pretrained_weights'] = h.hexdigest() == self.fp0['gpt_base']
            LR.set_lora_enabled(self.lora_modules, True)
        if not all(checks.values()):
            raise ValueError(f'Frozen-module audit failed: {checks}')
        path = self.output / 'adapt.pt'
        torch.save(self.trainable_state(), str(path))
        save_json(self.output / 'complete.json', dict(arm=arm, seed=seed, rounds=rounds, adapt=self.adapt,
                                                      sha256=digest(path), frozen_checks=checks,
                                                      **self.provenance))

    # ------------------------------------------------------------------ CRN evaluation
    @torch.no_grad()
    def evaluate(self, endpoint: str, ckpt: str | None, panels: list[str]):
        spec = self.protocol['musicality']
        ev = self.protocol['eval']
        if ckpt:
            p = Path(ckpt) if Path(ckpt).is_absolute() else ROOT / ckpt
            self.load_endpoint(p)
        self.policy.eval()
        from scripts.diag_eval import collect_crn
        summary = {}
        for panel in panels:
            songs, first, stop = self.load_panel(panel)
            steps = (stop - first) // first
            der = ev['derangements'][panel]
            if ev.get('limit_songs'):
                songs = songs[:int(ev['limit_songs'])]
            slots = list(product(songs, range(len(self.starts)), range(int(ev['draws_per_start']))))
            for cond in ev['conditions']:
                rows = []
                poses = {}
                t0 = perf_counter()
                for i in range(0, len(slots), int(ev.get('batch', 32))):
                    members = slots[i:i + int(ev.get('batch', 32))]
                    cs = [der[s] if cond == 'swap' else s for s, _, _ in members]
                    music = torch.stack([self.songs[c][0] for c in cs])
                    initial = torch.tensor([self.starts[st] for _, st, _ in members], device=self.device)
                    noise = torch.from_numpy(np.stack([
                        gumbel_noise(slot_seed(ev['noise_base'], panel, s, st, d), steps) for s, st, d in members
                    ])).to(self.device)
                    codes, logs = collect_crn(self.policy, self.ref_head, music, initial, steps, self.temperature,
                                              noise)
                    rr, raw = self.decode_score(codes, members, first, stop, spec, cond_songs=cs)
                    for j, (s_, st_, d_) in enumerate(members):
                        rel = raw[j, first:stop:2].reshape(-1, 24, 3).copy()
                        rel[:, 0] = 0.0
                        poses.setdefault((s_, st_), []).append(rel.astype(np.float32))
                    for j, r in enumerate(rr):
                        r.update(cond=cond, cond_song=cs[j], kl_ref=float(logs['kl_rev'][j].sum(-1).mean()),
                                 codes=codes[j, 1:].cpu().numpy().astype(int).tolist())
                    rows.extend(rr)
                div = {}
                for (s_, st_), P in poses.items():
                    P = np.stack(P)                                   # [D, T, 24, 3]
                    dists = [float(np.linalg.norm(P[a] - P[b], axis=-1).mean())
                             for a in range(len(P)) for b in range(a + 1, len(P))]
                    sigs = [np.asarray(r['speed_signature']) for r in rows if r['song'] == s_ and r['start'] == st_]
                    sd = [float(np.linalg.norm(sigs[a] - sigs[b])) for a in range(len(sigs))
                          for b in range(a + 1, len(sigs))]
                    div[f'{s_}|{st_}'] = dict(pose_l2=float(np.mean(dists)) if dists else 0.0,
                                              speed_distance=float(np.mean(sd)) if sd else 0.0)
                save_json(self.output / f'{panel}_{cond}_diversity.json', div)
                save_json(self.output / f'{panel}_{cond}.json', rows)
                agg = {k: float(np.mean([r[k] for r in rows])) for k in
                       ('f1_100ms', 'f1_50ms', 'bas', 'accent', 'groove_plv', 'energy_corr', 'rms_jerk',
                        'stationary_fraction', 'foot_skate', 'kl_ref')}
                agg['pose_l2'] = float(np.mean([v['pose_l2'] for v in div.values()]))
                agg['speed_distance'] = float(np.mean([v['speed_distance'] for v in div.values()]))
                summary[f'{panel}_{cond}'] = agg
                print(f'[{endpoint}] {panel:14s} {cond:7s} n={len(rows)} ' +
                      ' '.join(f'{k}={v:.4f}' for k, v in agg.items()) + f' ({perf_counter() - t0:.0f}s)',
                      flush=True)
        save_json(self.output / 'complete.json', dict(endpoint=endpoint, ckpt=ckpt, panels=panels, summary=summary,
                                                      adapt=self.adapt, **self.provenance))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('config', type=Path)
    ap.add_argument('root', type=Path)
    ap.add_argument('stage')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--rounds', type=int, default=None)
    ap.add_argument('--ckpt', default=None)
    args = ap.parse_args()
    if args.cpu:
        torch.set_num_threads(8)
    kind, name, extra = args.stage.split(':')
    with TemporaryDirectory() as d:
        run = MusicRLRunner(args.config, args.root, args.stage, Path(d), cpu=args.cpu)
        if kind == 'train':
            run.train(name, int(extra), args.rounds)
        elif kind == 'eval':
            run.evaluate(name, args.ckpt, extra.split(','))
        else:
            raise ValueError(args.stage)


if __name__ == '__main__':
    main()
