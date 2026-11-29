"""Matched-event return and single-pass leave-one-out policy gradient."""
import numpy as np
import torch

from scripts.beat_metrics import exported_positions, motion_events, quality, score_events


def hits(music, motion, tolerance):
    """Maximum cardinality for sorted 1D events, including duplicate occurrences."""
    i = j = count = 0
    while i < len(music) and j < len(motion):
        if motion[j] < music[i] - tolerance:
            j += 1
        elif music[i] < motion[j] - tolerance:
            i += 1
        else:
            count += 1
            i += 1
            j += 1
    return count


def metrics(raw, beats, start, stop):
    if len(raw) != stop or len(beats) < stop:
        raise ValueError('Motion or music has insufficient support')
    music = np.flatnonzero(beats[start:stop]) + start
    motion = motion_events(exported_positions(raw))
    motion = motion[(motion >= start) & (motion < stop)]
    row = score_events(music, motion, start, stop, full=False)
    if not len(music):
        raise ValueError('No music beats in scored interval')
    for ms, frames in [(50, 3), (100, 6)]:
        row['f1_%dms' % ms] = 2 * hits(music, motion, frames) / (len(music) + len(motion))
    row.update(quality(raw[start:stop]))
    return row


def reward(row, cfg):
    alignment = sum(row[k] * w for k, w in cfg['alignment_weights'].items())
    return (alignment - cfg['jerk_weight'] * max(0, row['rms_jerk'] / cfg['jerk_limit'] - 1)
            - cfg['stationary_weight'] * max(0, row['stationary_fraction'] - cfg['stationary_limit']))


def advantages(returns, group_size, normalize):
    if group_size < 4 or returns.ndim != 1 or len(returns) % group_size:
        raise ValueError('Expected complete condition groups of at least four')
    groups = returns.detach().reshape(-1, group_size)
    centered = groups - groups.mean(dim=1, keepdim=True)
    result = centered * (group_size / (group_size - 1))
    if normalize:
        result = result / groups.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-6)
    return result.flatten()


def objective(logits, reference_logits, action, advantage, arm):
    logp = logits.log_softmax(-1)
    ref = reference_logits.detach().log_softmax(-1)
    selected = logp.gather(-1, action.unsqueeze(-1)).squeeze(-1)
    forward_kl = (ref.exp() * (ref - logp)).sum(dim=-1).sum(dim=-1)
    entropy = -(logp.exp() * logp).sum(dim=-1).sum(dim=-1)
    loss = (-advantage.detach() * selected.sum(dim=-1)
            + arm['forward_kl'] * forward_kl - arm['entropy'] * entropy)
    return loss.mean(), selected, forward_kl, entropy
