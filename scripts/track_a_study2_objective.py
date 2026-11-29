"""Study2 objective: exactly decomposed matched-event return, causal group baselines, PPO-clip.

The terminal return is identical to study1 (0.45 F1@100 + 0.30 F1@50 + 0.25 BAS minus the
jerk/stationarity guards). Here it is written as a sum of per-frame increments so that each
action can be credited only with the part of the return its token can still change.

* F1 terms telescope: r_t = F1(events <= t) - F1(events <= t-1), with the number of music
  beats B fixed by the audio. Greedy one-to-one matching on sorted events makes every prefix
  count depend only on events at or before t, so the increments sum exactly to F1.
* Each beat's BAS term is booked at frame b + bas_horizon (30 frames). An event farther than
  30 frames contributes below exp(-50) to exp(-d^2/18).
* The jerk and stationarity guards are global and are booked at the last scored frame.

A token j (covering frames [8j, 8j+8)) cannot change decoded frames before 8j - RF (decoder
receptive field, measured on CPU in track_a_study2_check). A motion event at frame f depends on
frames [f-21, f+22] (diff + Gaussian sigma 5, radius 20 + strict local minimum), so the reward-to-go
of the action that samples token j sums increments at frames >= 8j - RF - 22. Excluded
increments do not depend on the action given its history, so the leave-one-out baseline per
step keeps the estimator unbiased (up to the negligible BAS tail).
"""
import numpy as np
import torch

from scripts.beat_metrics import exported_positions, motion_events, quality


def greedy_pairs(music, motion, tolerance):
    """Maximum-cardinality one-to-one matching of sorted 1D events (same rule as study1 hits)."""
    i = j = 0
    out = []
    while i < len(music) and j < len(motion):
        if motion[j] < music[i] - tolerance:
            j += 1
        elif music[i] < motion[j] - tolerance:
            i += 1
        else:
            out.append((i, j))
            i += 1
            j += 1
    return out


def guard_penalty(row, cfg):
    return (cfg['jerk_weight'] * max(0, row['rms_jerk'] / cfg['jerk_limit'] - 1)
            + cfg['stationary_weight'] * max(0, row['stationary_fraction'] - cfg['stationary_limit']))


def terminal_return(row, cfg):
    return sum(row[k] * w for k, w in cfg['alignment_weights'].items()) - guard_penalty(row, cfg)


def frame_rewards(raw, beats, start, stop, cfg):
    """Return (row, increments) where increments[t - start] sums exactly to the terminal return."""
    if len(raw) != stop or len(beats) < stop:
        raise ValueError('Motion or music has insufficient support')
    music = np.flatnonzero(beats[start:stop]) + start
    motion = motion_events(exported_positions(raw))
    motion = motion[(motion >= start) & (motion < stop)]
    if not len(music):
        raise ValueError('No music beats in scored interval')
    n_beats = len(music)
    length = stop - start
    inc = np.zeros(length, dtype=np.float64)
    row = {}
    # Event counts as a function of frame: E_t = #motion events <= t.
    event_cum = np.zeros(length, dtype=np.int64)
    np.add.at(event_cum, motion - start, 1)
    event_cum = np.cumsum(event_cum)
    w = cfg['alignment_weights']
    for ms, tol in ((100, 6), (50, 3)):
        pairs = greedy_pairs(music, motion, tol)
        hit_cum = np.zeros(length, dtype=np.int64)
        for i, j in pairs:
            hit_cum[max(music[i], motion[j]) - start] += 1
        hit_cum = np.cumsum(hit_cum)
        f1_t = 2 * hit_cum / (n_beats + event_cum)
        row['f1_%dms' % ms] = float(2 * len(pairs) / (n_beats + len(motion)))
        assert np.isclose(f1_t[-1], row['f1_%dms' % ms])
        inc += w['f1_%dms' % ms] * np.diff(np.r_[0.0, f1_t])
    if len(motion):
        dist = np.abs(music[:, None] - motion[None, :]).min(axis=1)
        bas_terms = np.exp(-dist.astype(np.float64) ** 2 / 18) / n_beats
    else:
        bas_terms = np.zeros(n_beats)
    row['bas'] = float(bas_terms.sum())
    book = np.minimum(music + cfg['bas_horizon_frames'], stop - 1) - start
    np.add.at(inc, book, w['bas'] * bas_terms)
    row.update(quality(raw[start:stop]))
    row['motion_events_per_s'] = len(motion) * 60 / length
    penalty = guard_penalty(row, cfg)
    inc[-1] -= penalty
    row['reward'] = terminal_return(row, cfg)
    assert np.isclose(inc.sum(), row['reward'], atol=1e-9)
    return row, inc


def reward_to_go(increments, start, actions, receptive, context):
    """R[k] for action k (sampling token j = k + 1): sum of increments at frames >= 8j - RF - context."""
    tail = np.cumsum(increments[::-1])[::-1]
    tail = np.r_[tail, 0.0]
    stride = 8
    out = np.empty(actions)
    for k in range(actions):
        first = stride * (k + 1) - receptive - context
        idx = min(max(first - start, 0), len(increments))
        out[k] = tail[idx]
    return out


def group_advantages(togo, group_size, credit, floor):
    """togo: [N, T] reward-to-go. Leave-one-out baseline per step within each condition group.

    Both credit modes divide by the same per-group scale, the population std of total returns,
    so the two arms differ only in which future reward each action is credited with.
    """
    togo = torch.as_tensor(togo, dtype=torch.float64)
    n, t = togo.shape
    if group_size < 4 or n % group_size:
        raise ValueError('Expected complete condition groups of at least four')
    groups = togo.reshape(-1, group_size, t)
    total = groups[:, :, 0]
    scale = total.std(dim=1, unbiased=False, keepdim=True).clamp_min(floor)
    if credit == 'terminal':
        values = total[:, :, None].expand(-1, -1, t)
    elif credit == 'causal':
        values = groups
    else:
        raise ValueError('Unknown credit mode')
    loo = (values.sum(dim=1, keepdim=True) - values) / (group_size - 1)
    adv = (values - loo) / scale[:, :, None]
    return adv.reshape(n, t).float()


def ppo_terms(logits, reference_logp, action, old_logp, advantage, clip):
    """Per-action clipped surrogate (joint upper/lower), exact forward KL and entropy.

    logits [M, 2, V]; reference_logp [M, 2, V]; action [M, 2]; old_logp [M] joint; advantage [M].
    """
    logp = logits.log_softmax(-1)
    new = logp.gather(-1, action.unsqueeze(-1)).squeeze(-1).sum(-1)
    log_ratio = new - old_logp
    ratio = log_ratio.exp()
    surrogate = torch.min(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    forward_kl = (reference_logp.exp() * (reference_logp - logp)).sum(-1).sum(-1)
    entropy = -(logp.exp() * logp).sum(-1).sum(-1)
    approx_kl = (ratio - 1) - log_ratio
    clipped = ((ratio - 1).abs() > clip).float()
    return surrogate, forward_kl, entropy, approx_kl, clipped, new
