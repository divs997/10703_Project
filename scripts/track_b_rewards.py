"""Track B causal local beat-alignment rewards, GAE, multi-axis quality gating, and diversity metrics."""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
import math

import numpy as np
import torch

from scripts.beat_metrics import exported_positions, motion_events, score_motion

# Empirically verified exact finite causal receptive field of SepVQVAER decoder (198 frames)
# plus np.diff (1) + gaussian_filter(sigma=5, truncate=4.0) (20) + argrelextrema (1) = 220 frames.
CAUSAL_DECODER_RF_FRAMES = 198
CAUSAL_SMOOTHER_FRAMES = 22
CAUSAL_EVENT_DELAY_FRAMES = CAUSAL_DECODER_RF_FRAMES + CAUSAL_SMOOTHER_FRAMES


def causal_local_beat_rewards(
    raw: np.ndarray,
    beats: np.ndarray,
    start: int = 8,
    stop: int = 1208,
    stride: int = 8,
    *,
    hit_tol: int = 6,
    prox_tol: int = 9,
    fp_penalty: float = 0.25,
    delay_frames: int = CAUSAL_EVENT_DELAY_FRAMES,
    legacy: bool = False,
):
    """Assign strictly causal per-step beat-alignment rewards with zero future leakage.

    Action k in {0, ..., T-1} produces token index k+1 (frames [stride*(k+1), stride*(k+2))).
    Once actions 0..t have been chosen, the earliest ungenerated token is k0 = t + 2
    (starting at frame stride*(t+2)). Any motion event at frame m < stride*(t+2) - delay_frames
    is strictly invariant to all future actions a_{t+1..T-1}.

    Credit assignment:
      - Music beat b in [start, stop) uses only motion events in [b - prox_tol, b + prox_tol].
        It finalizes at step t_b = min(T - 1, (b + prox_tol + delay_frames) // stride - 1).
        Credit = (0.5 * 1[d <= hit_tol] + 0.5 * exp(-d^2 / 18.0)) / N_beats.
        If more than one motion event falls in [b - hit_tol, b + hit_tol], excess events are
        penalized by -fp_penalty * (count - 1) / N_beats at step t_b.
      - Off-beat motion event m in [start, stop) with min_b |m - b| > hit_tol finalizes at
        step t_m = min(T - 1, (m + delay_frames) // stride - 1) with credit -fp_penalty / N_beats.
    """
    if (stop - start) % stride != 0 or stop <= start:
        raise ValueError(f'Invalid causal reward interval [{start}, {stop}) for stride {stride}')
    steps = (stop - start) // stride
    if stop > len(raw) or stop > len(beats) or not np.isin(beats, [0, 1]).all():
        raise ValueError('Invalid motion/music support or nonbinary beat stream')

    positions = raw if legacy else exported_positions(raw)
    all_motion = motion_events(positions)
    motion = np.sort(all_motion[(all_motion >= start) & (all_motion < stop)].astype(np.int64))
    all_music = np.flatnonzero(beats)
    music = np.sort(all_music[(all_music >= start) & (all_music < stop)].astype(np.int64))

    rewards = np.zeros(steps, dtype=np.float32)
    n_beats = int(len(music))
    if n_beats == 0:
        return rewards, dict(
            total_reward=0.0,
            n_music_beats=0,
            n_motion_events=int(len(motion)),
            hit_count=0,
            fp_count=0,
            finalized_before_terminal_fraction=0.0,
            causal_event_delay_frames=int(delay_frames),
        )

    inv_beats = 1.0 / n_beats
    hit_count = 0
    excess_fp = 0
    pre_terminal_beats = 0

    for b in music:
        b_int = int(b)
        step_b = min(steps - 1, max(0, (b_int + prox_tol + delay_frames) // stride - 1))
        if step_b < steps - 1:
            pre_terminal_beats += 1

        if len(motion):
            lo9 = int(np.searchsorted(motion, b_int - prox_tol, side='left'))
            hi9 = int(np.searchsorted(motion, b_int + prox_tol, side='right'))
            if hi9 > lo9:
                dists = np.abs(motion[lo9:hi9] - b_int)
                d = int(dists.min())
                hit = 1.0 if d <= hit_tol else 0.0
                if hit > 0.0:
                    hit_count += 1
                rewards[step_b] += float((0.5 * hit + 0.5 * math.exp(-(d * d) / 18.0)) * inv_beats)

            lo6 = int(np.searchsorted(motion, b_int - hit_tol, side='left'))
            hi6 = int(np.searchsorted(motion, b_int + hit_tol, side='right'))
            cnt6 = hi6 - lo6
            if cnt6 > 1:
                excess = cnt6 - 1
                excess_fp += excess
                rewards[step_b] -= float(fp_penalty * excess * inv_beats)

    offbeat_fp = 0
    for m in motion:
        m_int = int(m)
        # Check if any music beat in [start, stop) lies within hit_tol
        idx = int(np.searchsorted(music, m_int))
        near = False
        if idx < n_beats and abs(int(music[idx]) - m_int) <= hit_tol:
            near = True
        elif idx > 0 and abs(int(music[idx - 1]) - m_int) <= hit_tol:
            near = True
        if not near:
            offbeat_fp += 1
            step_m = min(steps - 1, max(0, (m_int + delay_frames) // stride - 1))
            rewards[step_m] -= float(fp_penalty * inv_beats)

    info = dict(
        total_reward=float(rewards.sum()),
        n_music_beats=n_beats,
        n_motion_events=int(len(motion)),
        hit_count=hit_count,
        fp_count=int(offbeat_fp + excess_fp),
        finalized_before_terminal_fraction=float(pre_terminal_beats / n_beats),
        causal_event_delay_frames=int(delay_frames),
    )
    return rewards, info


def compute_mc_returns(rewards: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """Discounted return-to-go G_t = sum_{l>=0} gamma^l r_{t+l} for shape [B, T]."""
    if rewards.ndim != 2:
        raise ValueError(f'Expected [B, T] rewards, got {tuple(rewards.shape)}')
    B, T = rewards.shape
    returns = torch.zeros_like(rewards)
    running = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
    for t in range(T - 1, -1, -1):
        running = rewards[:, t] + gamma * running
        returns[:, t] = running
    return returns


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    gamma: float = 0.995,
    lam: float = 0.97,
):
    """Episodic GAE(gamma, lam) with terminal V_T = 0 for [B, T] tensors.

    Returns (advantages, returns) where returns = advantages + values.
    """
    if rewards.shape != values.shape or rewards.ndim != 2:
        raise ValueError(f'Expected matching [B, T] tensors, got {tuple(rewards.shape)} and {tuple(values.shape)}')
    B, T = rewards.shape
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
    next_value = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
    for t in range(T - 1, -1, -1):
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        gae = delta + gamma * lam * gae
        advantages[:, t] = gae
        next_value = values[:, t]
    returns = advantages + values
    return advantages, returns


def explained_variance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    var = float(np.var(y_true))
    if var < 1e-12:
        return 0.0
    return float(1.0 - np.var(y_true - y_pred) / var)


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    sx, sy = float(np.std(x)), float(np.std(y))
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))


def composite_beat_score(case: dict) -> float:
    """Balanced timing objective combining matched F1@100ms, BAS, and F1@50ms."""
    f1 = float(case['f1_100ms'])
    bas = float(case['bas'])
    f50 = float(case.get('f1_50ms', 0.0))
    return 0.65 * f1 + 0.25 * bas + 0.10 * f50


def passes_quality_gate(
    case: dict,
    group_cases: list[dict],
    *,
    max_jerk_ratio: float = 1.15,
    max_jerk_abs: float = 460.0,
    max_stat_abs: float = 0.06,
    max_stat_delta: float = 0.025,
    min_root_ratio: float = 0.72,
    min_ev_rate: float = 0.9,
    max_ev_rate: float = 2.9,
) -> bool:
    """Multi-axis motion quality gate guarding against jitter, freezing, or root collapse."""
    med_jerk = float(np.median([c['rms_jerk'] for c in group_cases]))
    med_stat = float(np.median([c['stationary_fraction'] for c in group_cases]))
    med_root = float(np.median([c['root_travel'] for c in group_cases]))

    if case['rms_jerk'] > max(max_jerk_abs, med_jerk * max_jerk_ratio):
        return False
    if case['stationary_fraction'] > max(max_stat_abs, med_stat + max_stat_delta):
        return False
    if med_root > 1e-3 and case['root_travel'] < med_root * min_root_ratio:
        return False
    ev_rate = float(case['motion_events_per_s'])
    if not (min_ev_rate <= ev_rate <= max_ev_rate):
        return False
    return True


def select_quality_gated_pairs(
    cases: list[dict],
    *,
    min_f1_margin: float = 0.025,
    min_score_margin: float = 0.02,
    max_bas_drop: float = 0.015,
    max_pair_jerk_ratio: float = 1.12,
    max_pair_stat_delta: float = 0.025,
    max_pairs_per_group: int = 2,
):
    """Select quality-gated preference pairs (winner_idx, loser_idx) within each (song, start) group.

    Also returns the list of quality-gated winner indices for matched Filtered-BC ablations.
    """
    by_group = defaultdict(list)
    for idx, case in enumerate(cases):
        by_group[(case['song'], case['start'])].append((idx, case))

    pairs = []
    winners = []
    stats = dict(groups=len(by_group), quality_pass=0, total_cases=len(cases), pairs=0, winners=0)

    for key in sorted(by_group):
        members = by_group[key]
        group_cases = [c for _, c in members]
        passed = [(idx, c) for idx, c in members if passes_quality_gate(c, group_cases)]
        stats['quality_pass'] += len(passed)

        # Rank all members by composite beat score
        scored = [(composite_beat_score(c), idx, c) for idx, c in members]
        scored.sort(key=lambda x: x[0], reverse=True)

        # Candidate pairs where winner passes quality gate and clearly beats loser on beat timing
        # without degrading jerk or stationary fraction.
        group_pairs = []
        passed_ids = {idx for idx, _ in passed}
        for i in range(len(scored)):
            s_w, idx_w, c_w = scored[i]
            if idx_w not in passed_ids:
                continue
            for j in range(len(scored) - 1, i, -1):
                s_l, idx_l, c_l = scored[j]
                if c_w['code_sha256'] == c_l['code_sha256']:
                    continue
                f1_diff = c_w['f1_100ms'] - c_l['f1_100ms']
                bas_diff = c_w['bas'] - c_l['bas']
                score_diff = s_w - s_l
                if f1_diff < min_f1_margin or score_diff < min_score_margin or bas_diff < -max_bas_drop:
                    continue
                if c_w['rms_jerk'] > c_l['rms_jerk'] * max_pair_jerk_ratio:
                    continue
                if c_w['stationary_fraction'] > c_l['stationary_fraction'] + max_pair_stat_delta:
                    continue
                group_pairs.append((score_diff, idx_w, idx_l))

        group_pairs.sort(key=lambda x: x[0], reverse=True)
        chosen_pairs = []
        used_losers = set()
        for margin, w, l in group_pairs:
            if l in used_losers:
                continue
            chosen_pairs.append((w, l, float(margin)))
            used_losers.add(l)
            if len(chosen_pairs) >= max_pairs_per_group:
                break

        pairs.extend(chosen_pairs)
        if chosen_pairs:
            winners.append(chosen_pairs[0][0])
        elif passed:
            # Fallback for filtered-BC diagnostics only if group has valid quality-passing winner above median
            best_p = max(passed, key=lambda x: composite_beat_score(x[1]))
            med_score = float(np.median([composite_beat_score(c) for c in group_cases]))
            if composite_beat_score(best_p[1]) > med_score + 0.01:
                winners.append(best_p[0])

    stats['pairs'] = len(pairs)
    stats['winners'] = len(winners)
    return pairs, winners, stats


def token_diversity_metrics(codes_array: np.ndarray) -> dict:
    """Compute empirical token Shannon entropy (nats) and unique 4-gram ratio over [N, T, 2] generated codes."""
    arr = np.asarray(codes_array, dtype=np.int64)
    if arr.ndim != 3 or arr.shape[2] != 2:
        raise ValueError(f'Expected [N, T, 2] generated codes, got {arr.shape}')

    def shannon_entropy(tokens_1d: np.ndarray) -> float:
        _, counts = np.unique(tokens_1d, return_counts=True)
        probs = counts.astype(np.float64) / counts.sum()
        return float(-(probs * np.log(probs)).sum())

    ent_u = shannon_entropy(arr[:, :, 0].ravel())
    ent_l = shannon_entropy(arr[:, :, 1].ravel())

    # 4-grams of (upper, lower) token pairs within each sequence, pooled across sequences
    total_4grams = 0
    unique_4grams = set()
    intra_ratios = []
    for seq in arr:
        T = len(seq)
        if T < 4:
            continue
        seq_grams = [tuple(int(x) for x in seq[t:t + 4].ravel()) for t in range(T - 3)]
        total_4grams += len(seq_grams)
        unique_4grams.update(seq_grams)
        intra_ratios.append(len(set(seq_grams)) / len(seq_grams))

    pooled_ratio = float(len(unique_4grams) / total_4grams) if total_4grams else 0.0
    intra_ratio = float(np.mean(intra_ratios)) if intra_ratios else 0.0
    return dict(
        token_entropy_upper=ent_u,
        token_entropy_lower=ent_l,
        token_entropy_mean=0.5 * (ent_u + ent_l),
        unique_4gram_ratio=pooled_ratio,
        intra_unique_4gram_ratio=intra_ratio,
        unique_upper_codes=int(len(np.unique(arr[:, :, 0]))),
        unique_lower_codes=int(len(np.unique(arr[:, :, 1]))),
    )


FULL_SCALARS = (
    'f1_100ms',
    'f1_50ms',
    'bas',
    'normalized_bin',
    'rms_jerk',
    'stationary_fraction',
    'root_travel',
    'motion_events_per_s',
    'mean_joint_speed',
)


def summarize_song_cases(rows: list[dict]) -> dict:
    """Compute all required Track B metrics for one song's matched start/draw rollouts."""
    distances = []
    pairs = 0
    duplicates = 0
    for start in sorted({r['start'] for r in rows}):
        within = [r for r in rows if r['start'] == start]
        for a, b in combinations(within, 2):
            distances.append(float(np.linalg.norm(np.asarray(a['speed_signature']) - np.asarray(b['speed_signature']))))
            pairs += 1
            duplicates += int(a['code_sha256'] == b['code_sha256'])
    out = {k: float(np.mean([r[k] for r in rows])) for k in FULL_SCALARS}
    out.update(
        speed_distance=float(np.mean(distances)) if distances else 0.0,
        duplicate_pairs=duplicates,
        pairs=pairs,
    )
    if 'policy_entropy_mean' in rows[0]:
        out['policy_entropy_mean'] = float(np.mean([r['policy_entropy_mean'] for r in rows]))
    if 'codes' in rows[0]:
        codes_arr = np.asarray([r['codes'] for r in rows], dtype=np.int64)
        out.update(token_diversity_metrics(codes_arr))
    return out
