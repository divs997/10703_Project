"""Test-time verifier-guided search for Bailando++: quality-gated Best-of-N and causal SMC particle steering.

Zero weight updates. The policy (Frozen or a trained gpt_head), the VQ-VAE decoder, and the beat/quality
verifier are all fixed; only inference-time compute is spent.

Exactness conventions (shared with scripts/track_b_rewards.py):
  * A history of n tokens (index 0 = initial token, n - 1 actions taken) decodes to 8n frames.
  * Frames < 8n - 198 are invariant to every future token (SepVQVAER backward receptive field).
  * Motion events m < 8n - 220 are invariant (+ np.diff, gaussian sigma=5 radius 20, argrelextrema).
  * prefix_causal_score(n) therefore equals sum(causal_local_beat_rewards(full)[:n - 1]) exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
import math
import zlib

import numpy as np
import torch
from torch.nn import functional as F

from scripts.beat_metrics import exported_positions, match_events, motion_events, nearest, score_motion
from scripts.midpoint_actor_critic import conditions, last_logits
from scripts.track_b_rewards import CAUSAL_EVENT_DELAY_FRAMES, passes_quality_gate

STRIDE = 8
HIT_TOL = 6
PROX_TOL = 9
FP_PENALTY = 0.25
# End-effector joints (SMPL: L/R ankle, head, L/R wrist) for the held-out alternative beat detector.
ALT_JOINTS = (7, 8, 15, 20, 21)


def stable_seed(*parts) -> int:
    """Deterministic 31-bit seed from arbitrary labels (independent of PYTHONHASHSEED)."""
    return zlib.crc32('|'.join(str(p) for p in parts).encode()) & 0x7FFFFFFF


# ----------------------------------------------------------------------------------------------
# Verifier pieces
# ----------------------------------------------------------------------------------------------

def prefix_causal_score(raw_prefix, beats, start, stop, n_tokens, *, total_tokens=None,
                        margin=CAUSAL_EVENT_DELAY_FRAMES, events=None):
    """Cumulative causal beat potential S(n) over terms finalized before frontier = 8n - margin.

    margin = 220 (default) gives the exact zero-leakage causal potential. Smaller margins give a
    provisional *lookahead* twist that scores frames whose decoded motion may still change. When
    n_tokens == total_tokens every term is final (frontier = +inf), so S equals the full-episode
    causal reward total regardless of margin, which makes every potential telescope to the same target.
    """
    if total_tokens is not None and n_tokens >= total_tokens:
        frontier = math.inf
    else:
        frontier = STRIDE * n_tokens - margin
    if events is None:
        events = motion_events(exported_positions(raw_prefix))
    lim = min(stop, frontier)
    motion = np.sort(events[(events >= start) & (events < lim)].astype(np.int64))
    all_music = np.flatnonzero(beats)
    music = np.sort(all_music[(all_music >= start) & (all_music < stop)].astype(np.int64))
    n_beats = len(music)
    if n_beats == 0:
        return 0.0
    inv = 1.0 / n_beats
    score = 0.0
    for b in music:
        b = int(b)
        if not b + PROX_TOL < frontier:
            break
        if len(motion):
            lo = np.searchsorted(motion, b - PROX_TOL, side='left')
            hi = np.searchsorted(motion, b + PROX_TOL, side='right')
            if hi > lo:
                d = int(np.abs(motion[lo:hi] - b).min())
                score += (0.5 * (d <= HIT_TOL) + 0.5 * math.exp(-(d * d) / 18.0)) * inv
            lo6 = np.searchsorted(motion, b - HIT_TOL, side='left')
            hi6 = np.searchsorted(motion, b + HIT_TOL, side='right')
            if hi6 - lo6 > 1:
                score -= FP_PENALTY * (hi6 - lo6 - 1) * inv
    for m in motion:
        m = int(m)
        idx = np.searchsorted(music, m)
        near = (idx < n_beats and abs(int(music[idx]) - m) <= HIT_TOL) or (
            idx > 0 and abs(int(music[idx - 1]) - m) <= HIT_TOL)
        if not near:
            score -= FP_PENALTY * inv
    return float(score)


def alt_beat_metrics(raw, beats, start, stop):
    """Held-out beat detector: end-effector speed only, sigma=3 smoothing (verifier never sees it)."""
    from scipy.ndimage import gaussian_filter
    from scipy.signal import argrelextrema

    pos = exported_positions(raw)[:, ALT_JOINTS]
    speed = np.sqrt(np.sum(np.diff(pos, axis=0) ** 2, axis=2)).mean(axis=1)
    ev = argrelextrema(gaussian_filter(speed, 3, mode='reflect'), np.less)[0]
    music = np.flatnonzero(beats)
    music = music[(music >= start) & (music < stop)].astype(np.int64)
    motion = ev[(ev >= start) & (ev < stop)].astype(np.int64)
    if not len(music):
        return dict(alt_f1_100ms=0.0, alt_bas=0.0)
    k = len(match_events(music, motion, HIT_TOL))
    dist = nearest(music, motion)
    return dict(alt_f1_100ms=2 * k / (len(music) + len(motion)),
                alt_bas=float(np.exp(-dist ** 2 / 18).mean()) if dist is not None else 0.0)


def verifier_value(case: dict) -> float:
    """Pre-specified selection objective: only F1@100ms and BAS (F1@50ms etc. stay held out)."""
    return 0.7 * float(case['f1_100ms']) + 0.3 * float(case['bas'])


def gated_select(cases: list[dict]) -> tuple[int, list[bool]]:
    """Argmax verifier_value among quality-gate passers (gate is relative to the candidate pool)."""
    gate = [passes_quality_gate(c, cases) for c in cases] if len(cases) > 1 else [True]
    pool = [i for i, g in enumerate(gate) if g] or list(range(len(cases)))
    best = max(pool, key=lambda i: (verifier_value(cases[i]), -i))
    return best, gate


def full_case(raw, beats, start, stop):
    m = score_motion(raw, beats, start, stop, full=True)
    keep = ('f1_100ms', 'f1_50ms', 'f1_150ms', 'bas', 'normalized_bin', 'rms_jerk', 'stationary_fraction',
            'root_travel', 'motion_events_per_s', 'mean_joint_speed', 'speed_signature')
    case = {k: m[k] for k in keep}
    case.update(alt_beat_metrics(raw, beats, start, stop))
    case['causal_total'] = prefix_causal_score(raw, beats, start, stop, 10 ** 9, total_tokens=0)
    return case


# ----------------------------------------------------------------------------------------------
# Resampling
# ----------------------------------------------------------------------------------------------

def normalized(logw):
    w = np.exp(logw - logw.max())
    return w / w.sum()


def ess(logw) -> float:
    w = normalized(logw)
    return float(1.0 / np.sum(w ** 2))


def systematic_counts(w, rng):
    K = len(w)
    positions = (rng.random() + np.arange(K)) / K
    cum = np.cumsum(w)
    cum[-1] = 1.0
    idx = np.searchsorted(cum, positions, side='left')
    return np.bincount(idx, minlength=K)


def capped_counts(counts, w, cap):
    """Clip offspring per parent at `cap`, handing the excess to the highest-weight unsaturated parents."""
    counts = counts.copy()
    excess = int(np.maximum(counts - cap, 0).sum())
    counts = np.minimum(counts, cap)
    order = np.argsort(-w, kind='stable')
    while excess > 0:
        moved = False
        for i in order:
            if counts[i] < cap and excess > 0:
                counts[i] += 1
                excess -= 1
                moved = True
        if not moved:
            raise ValueError('Offspring cap too small for K particles')
    return counts


def resample_indices(logw, rng, cap=None):
    w = normalized(logw)
    counts = systematic_counts(w, rng)
    if cap is not None:
        counts = capped_counts(counts, w, cap)
    idx = np.repeat(np.arange(len(w)), counts)
    assert len(idx) == len(w)
    return idx


# ----------------------------------------------------------------------------------------------
# Batched autoregressive stepping with resumable particle histories
# ----------------------------------------------------------------------------------------------

class Stepper:
    """Advance many particle histories in lockstep; bit-compatible with midpoint_actor_critic.collect.

    music_u: [S, L, D] unique songs (already padded/sliced as in TrackBRunner.songs), row_song: [B] long.
    music_trans is computed once per unique song per step (identical windows across particles).
    """

    def __init__(self, policy, music_u, total_steps, temperature):
        self.policy = policy
        self.music_u = music_u
        self.temperature = temperature
        stride = policy.music_sample_size
        self.cond = music_u[:, stride:]
        self.windows = list(conditions(policy.get_block_size() - 1, (total_steps + 1) * stride, stride,
                                       policy.padding_size))
        self.total_steps = total_steps

    @torch.no_grad()
    def advance(self, codes, row_song, k_from, k_to, rng):
        """codes: [B, k_from + 1, 2] -> [B, k_to + 1, 2]."""
        if codes.shape[1] != k_from + 1:
            raise ValueError(f'History length {codes.shape[1]} != k_from + 1 = {k_from + 1}')
        hist = list(codes.unbind(1))
        used = torch.unique(row_song)
        remap = torch.full((self.music_u.shape[0],), -1, dtype=torch.long, device=codes.device)
        remap[used] = torch.arange(len(used), device=codes.device)
        local = remap[row_song]
        for k in range(k_from, k_to):
            left, span = self.windows[k]
            tokens = torch.stack(hist[left:], dim=1)
            mfeat = self.policy.music_trans(self.cond[:, span][used])[local]
            state = self.policy.gpt_base(tokens[:, :, 0], tokens[:, :, 1], mfeat)
            logits = last_logits(self.policy.gpt_head, state)
            probs = F.softmax(logits / self.temperature, dim=-1)
            action = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1, generator=rng)
            hist.append(action.reshape(codes.shape[0], 2))
        return torch.stack(hist, dim=1)


@torch.no_grad()
def decode(decoder, codes, chunk=64):
    outs = []
    for i in range(0, codes.shape[0], chunk):
        c = codes[i:i + chunk]
        outs.append(decoder.decode(([c[:, :, 0].contiguous()], [c[:, :, 1].contiguous()])).cpu().numpy())
    return np.concatenate(outs, axis=0)


# ----------------------------------------------------------------------------------------------
# Methods
# ----------------------------------------------------------------------------------------------

@dataclass
class Run:
    song: str
    start: int
    run: int


@dataclass
class MethodSpec:
    name: str
    kind: str                     # 'bon' | 'smc'
    K: int                        # pool size (bon) or particle count (smc)
    H: int = 25                   # tokens per SMC chunk
    eta: float = 30.0             # potential temperature
    potential: str = 'causal'     # 'causal' (margin 220) | 'lookahead'
    margin: int = 220             # frontier margin for the lookahead twist
    resample: str = 'always'      # 'always' (systematic every checkpoint) | 'ess' | 'never'
    ess_frac: float = 0.5
    cap_frac: float | None = None  # lineage-preserving offspring cap = ceil(cap_frac * K)
    rep_lambda: float = 0.0       # repulsive kinematic kernel penalty in the resampling weights
    bon_ns: list = field(default_factory=lambda: [1, 2, 4, 8, 16])

    @staticmethod
    def from_dict(d):
        return MethodSpec(**d)


def _speed_sig(raw, lo, hi):
    if hi - lo < 3:
        return None
    rel = raw[lo:hi].reshape(hi - lo, 24, 3)[:, 1:]
    sp = np.linalg.norm(np.diff(rel, axis=0), axis=-1) * 60.0
    return np.r_[sp.mean(axis=0), sp.std(axis=0)]


def _repulsion(raws, lo, hi):
    """Mean RBF similarity of each particle's newly finalized window to the others (median bandwidth)."""
    sigs = [_speed_sig(r, lo, hi) for r in raws]
    if any(s is None for s in sigs):
        return np.zeros(len(raws))
    X = np.stack(sigs)
    d2 = ((X[:, None] - X[None]) ** 2).sum(-1)
    off = d2[~np.eye(len(X), dtype=bool)]
    h = np.median(off) if np.median(off) > 1e-9 else 1.0
    k = np.exp(-d2 / h)
    np.fill_diagonal(k, 0.0)
    return k.sum(1) / max(1, len(X) - 1)


def run_method(spec: MethodSpec, runs: list[Run], *, policy, decoder, songs, song_index, music_u, starts,
               first, stop, temperature, seed, device, max_rows=512, mark=None, keep_raw=None):
    """Execute one method for many independent runs. Returns (per-run results, timing dict).

    songs: {song: (music_tensor, beats)}; song_index: {song: row in music_u}.
    keep_raw: optional set of (song, start, run) whose selected raw motion should be returned.
    """
    import time

    mark = mark or time.perf_counter
    steps = (stop - first) // STRIDE
    total_tokens = steps + 1
    K = spec.K
    stepper = Stepper(policy, music_u, steps, temperature)
    per_batch = max(1, max_rows // K)
    results = []
    timing = dict(generation_s=0.0, decode_s=0.0, score_s=0.0, rows=0, runs=len(runs), particle_steps=0)
    margin = CAUSAL_EVENT_DELAY_FRAMES if spec.potential == 'causal' else int(spec.margin)
    cap = None if spec.cap_frac is None else max(2, int(math.ceil(spec.cap_frac * K)))

    for b0 in range(0, len(runs), per_batch):
        batch_runs = runs[b0:b0 + per_batch]
        R = len(batch_runs)
        row_song = torch.tensor([song_index[r.song] for r in batch_runs for _ in range(K)], device=device)
        init = torch.tensor([starts[r.start] for r in batch_runs for _ in range(K)], device=device)
        codes = init[:, None, :].long()
        gen = torch.Generator(device=device)
        gen.manual_seed(stable_seed(seed, spec.name, b0))
        rngs = [np.random.default_rng(stable_seed(seed, spec.name, r.song, r.start, r.run, 'resample'))
                for r in batch_runs]
        logw = np.zeros((R, K))
        s_prev = np.zeros((R, K))
        ancestors = np.tile(np.arange(K), (R, 1))  # original lineage id of each particle
        diag = [dict(ess=[], resampled=[], unique_lineages=[]) for _ in range(R)]
        k = 0
        checkpoints = list(range(spec.H, steps, spec.H)) if spec.kind == 'smc' else []
        for k_end in checkpoints + [steps]:
            t0 = mark()
            codes = stepper.advance(codes, row_song, k, k_end, gen)
            t1 = mark()
            timing['generation_s'] += t1 - t0
            k = k_end
            if k_end == steps:
                break
            n = k_end + 1
            frontier_prev = STRIDE * (n - spec.H) - margin
            frontier = STRIDE * n - margin
            if frontier <= first + PROX_TOL and spec.rep_lambda == 0.0:
                continue  # nothing finalized yet -> weights would be uniform
            raws = decode(decoder, codes)
            t2 = mark()
            timing['decode_s'] += t2 - t1
            new_idx = []
            for ri, r in enumerate(batch_runs):
                beats = songs[r.song][1]
                rows = slice(ri * K, (ri + 1) * K)
                s_now = np.array([prefix_causal_score(raws[j], beats, first, stop, n, total_tokens=total_tokens,
                                                      margin=margin) for j in range(rows.start, rows.stop)])
                logw[ri] += spec.eta * (s_now - s_prev[ri])
                s_prev[ri] = s_now
                rs_logw = logw[ri].copy()
                if spec.rep_lambda > 0.0:
                    lo, hi = max(first, frontier_prev), min(stop, max(frontier, first))
                    rs_logw -= spec.rep_lambda * _repulsion(raws[rows], lo, hi)
                e = ess(rs_logw)
                do = spec.resample == 'always' or (spec.resample == 'ess' and e < spec.ess_frac * K)
                diag[ri]['ess'].append(e)
                diag[ri]['resampled'].append(bool(do))
                if do:
                    idx = resample_indices(rs_logw, rngs[ri], cap=cap)
                    logw[ri] = 0.0
                    s_prev[ri] = s_prev[ri][idx]
                    ancestors[ri] = ancestors[ri][idx]
                else:
                    idx = np.arange(K)
                diag[ri]['unique_lineages'].append(int(len(np.unique(ancestors[ri]))))
                new_idx.append(idx + ri * K)
            perm = torch.from_numpy(np.concatenate(new_idx)).to(device)
            codes = codes.index_select(0, perm)
            timing['score_s'] += mark() - t2

        t3 = mark()
        raws = decode(decoder, codes)
        t4 = mark()
        timing['decode_s'] += t4 - t3
        codes_np = codes.cpu().numpy()
        for ri, r in enumerate(batch_runs):
            beats = songs[r.song][1]
            rows = range(ri * K, (ri + 1) * K)
            cases = [full_case(raws[j], beats, first, stop) for j in rows]
            out = dict(song=r.song, start=r.start, run=r.run, method=spec.name)
            if spec.kind == 'bon':
                sel = {}
                for N in spec.bon_ns:
                    if N > K:
                        continue
                    best, _ = gated_select(cases[:N])
                    sel[N] = best
                out['selected'] = {str(N): _tag(cases[i], i, codes_np[rows.start + i]) for N, i in sel.items()}
                sel_rows = {str(N): rows.start + i for N, i in sel.items()}
            else:
                best, gate = gated_select(cases)
                # Alternative SMC output: one draw from the final importance weights (posterior sample)
                s_full = np.array([c['causal_total'] for c in cases])
                post_logw = logw[ri] + spec.eta * (s_full - s_prev[ri])
                post = int(rngs[ri].choice(K, p=normalized(post_logw)))
                out['selected'] = {
                    'argmax': _tag(cases[best], best, codes_np[rows.start + best]),
                    'posterior': _tag(cases[post], post, codes_np[rows.start + post]),
                }
                sel_rows = {'argmax': rows.start + best, 'posterior': rows.start + post}
                out['diag'] = dict(
                    ess=diag[ri]['ess'], resampled=diag[ri]['resampled'],
                    unique_lineages=diag[ri]['unique_lineages'],
                    final_unique_lineages=int(len(np.unique(ancestors[ri]))),
                    final_unique_codes=int(len({_sha(codes_np[j]) for j in rows})),
                    gate_pass=int(sum(gate)),
                )
            out['population'] = dict(
                f1_100ms=float(np.mean([c['f1_100ms'] for c in cases])),
                bas=float(np.mean([c['bas'] for c in cases])),
                causal_total=float(np.mean([c['causal_total'] for c in cases])),
                rms_jerk=float(np.mean([c['rms_jerk'] for c in cases])),
            )
            if keep_raw is not None and (r.song, r.start, r.run) in keep_raw:
                out['raw'] = {key: raws[j].astype(np.float32) for key, j in sel_rows.items()}
            out['pose_seq'] = {key: raws[j][first:stop, 3:].astype(np.float16) for key, j in sel_rows.items()}
            results.append(out)
        timing['score_s'] += mark() - t4
        timing['rows'] += R * K
        timing['particle_steps'] += R * K * steps
    timing['total_s'] = timing['generation_s'] + timing['decode_s'] + timing['score_s']
    return results, timing


def _sha(codes_row):
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(codes_row[1:]).tobytes()).hexdigest()


def _tag(case, index, codes_row):
    out = dict(case)
    out.update(index=int(index), code_sha256=_sha(codes_row))
    return out


# ----------------------------------------------------------------------------------------------
# Aggregation (diversity across independent runs, matching summarize_song_cases)
# ----------------------------------------------------------------------------------------------

SCALARS = ('f1_100ms', 'f1_50ms', 'f1_150ms', 'bas', 'normalized_bin', 'rms_jerk', 'stationary_fraction',
           'root_travel', 'motion_events_per_s', 'mean_joint_speed', 'alt_f1_100ms', 'alt_bas', 'causal_total')


def aggregate(results, key):
    """Per-song means of selected outputs + across-run diversity, then mean over songs.

    results: list of per-run outputs of ONE method; key: selected-output key ('1', '8', 'argmax', ...).
    Pose diversity uses r['pose_seq'][key] (root-relative joints, float16) when present.
    """
    songs = sorted({r['song'] for r in results})
    per_song = {}
    for s in songs:
        rows = [r for r in results if r['song'] == s and key in r['selected']]
        if not rows:
            continue
        sel = [r['selected'][key] for r in rows]
        out = {k: float(np.mean([c[k] for c in sel])) for k in SCALARS}
        dists, pdists, dup, pairs = [], [], 0, 0
        for st in sorted({r['start'] for r in rows}):
            grp = [r for r in rows if r['start'] == st]
            for a, b in combinations(grp, 2):
                ca, cb = a['selected'][key], b['selected'][key]
                dists.append(float(np.linalg.norm(np.asarray(ca['speed_signature']) - np.asarray(cb['speed_signature']))))
                dup += int(ca['code_sha256'] == cb['code_sha256'])
                pairs += 1
                if 'pose_seq' in a and key in a['pose_seq']:
                    pa = a['pose_seq'][key].astype(np.float32)
                    pb = b['pose_seq'][key].astype(np.float32)
                    pdists.append(float(np.linalg.norm((pa - pb).reshape(len(pa), -1, 3), axis=-1).mean()))
        out.update(speed_distance=float(np.mean(dists)) if dists else 0.0, duplicate_pairs=dup, pairs=pairs)
        if pdists:
            out['pose_distance'] = float(np.mean(pdists))
        per_song[s] = out
    names = sorted({k for v in per_song.values() for k in v} - {'duplicate_pairs', 'pairs'})
    agg = {k: float(np.mean([v[k] for v in per_song.values() if k in v])) for k in names}
    agg['duplicate_pairs'] = int(sum(v['duplicate_pairs'] for v in per_song.values()))
    agg['pairs'] = int(sum(v['pairs'] for v in per_song.values()))
    return agg, per_song
