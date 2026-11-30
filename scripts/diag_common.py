"""Shared helpers for the zero-training diagnostics study (read-only w.r.t. all prior phases).

Everything here only *reads* earlier artifacts. Outputs go to runs/diagnostics/ and reports/diagnostics/.
"""
from __future__ import annotations

from itertools import permutations
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIAG_RUNS = ROOT / 'runs/diagnostics'
DIAG_REPORTS = ROOT / 'reports/diagnostics'
SPLIT_FILE = ROOT / 'configs/bc_exploration_split.json'
LOCKED_B = ROOT / 'runs/track_b/track_b_final_locked-20261128T235729Z'
LOCKED_B_EVAL = LOCKED_B / 'locked_test_eval'
LOCKED_A_EVAL = ROOT / 'runs/track_a/study2/locked'

FPS = 60
FIRST, STOP = 8, 1208          # AIST++ scored interval (20 s)
FD_STOP = 712                  # FineDance scored interval (12 s)
TEST_SONGS = ['mHO2', 'mHO4', 'mJB0', 'mJB3', 'mLO0', 'mLO3', 'mPO0', 'mPO4']
VAL_SONGS = ['mHO1', 'mJB2', 'mLO5', 'mPO3']

# Locked endpoints evaluated in this study (all read-only).
ENDPOINTS = {
    'bc_only': ('runs/bc_pilot/bc-pilot-20261128T204458712468Z/bc-{s}/actor.pt',
                'runs/bc-pilot-20261128T204458712468Z/bc-{s}/actor.pt'),
    'ppo_causal_kl3': ('runs/track_a/study2/ppo_causal_kl3-{s}/actor.pt',
                       'runs/track_a/study2/ppo_causal_kl3-{s}/actor.pt'),
}
for _arm in ('dpo_gated', 'dpo_curated_demos', 'awr_expanded', 'dpo_gated_v2'):
    ENDPOINTS[_arm] = (f'runs/track_b/track_b_final_locked-20261128T235729Z/{_arm}-{{s}}/actor.pt',
                       f'runs/track_b/track_b_final_locked-20261128T235729Z/{_arm}-{{s}}/actor.pt')
SEEDS = (42, 43)
POLICY_ORDER = ['frozen', 'bc_only', 'ppo_causal_kl3', 'dpo_gated', 'dpo_curated_demos', 'awr_expanded', 'dpo_gated_v2']
LABEL = {
    'frozen': 'Frozen', 'bc_only': 'BC only', 'ppo_causal_kl3': 'PPO causal KL3 (A)',
    'dpo_gated': 'DPO gated', 'dpo_curated_demos': 'DPO + curated demos', 'awr_expanded': 'AWR expanded',
    'dpo_gated_v2': 'DPO gated v2', 'human_raw': 'Human (raw)', 'human_vq': 'Human (VQ recon)',
}
# Locked-eval json stems (Track B naming) for each policy family
LOCKED_STEM = {'bc_only': 'bc_pilot', 'dpo_gated': 'dpo_gated', 'dpo_curated_demos': 'dpo_curated_demos',
               'awr_expanded': 'awr_expanded', 'dpo_gated_v2': 'dpo_gated_v2'}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(obj, indent=2, default=_np_default) + '\n')
    tmp.replace(path)


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def split_records(panel: str) -> dict:
    return json.loads(SPLIT_FILE.read_text())['records_by_song'][panel]


def panel_npz(panel: str, song: str) -> Path:
    rec = split_records(panel)[song][0]
    return ROOT / 'data/bc_exploration' / panel / f'{rec}.npz'


def native_beats(panel: str, song: str) -> np.ndarray:
    with np.load(panel_npz(panel, song), allow_pickle=False) as d:
        return d['music'][:, 53].copy()


def xyz_to_raw(xyz: np.ndarray) -> np.ndarray:
    """Absolute joint positions [T,24,3] -> decoder-format raw [T,72] (root delta + root-relative)."""
    points = np.asarray(xyz, dtype=np.float32).reshape(-1, 24, 3)
    raw = points - points[:, :1]
    raw[:-1, 0] = np.diff(points[:, 0], axis=0)
    raw[-1, 0] = 0.0
    return raw.reshape(-1, 72)


def beat_frames(beats: np.ndarray, shift: int = 0) -> np.ndarray:
    """Integer frame indices of a binary beat stream, optionally shifted by `shift` frames."""
    idx = np.flatnonzero(np.asarray(beats) > 0.5).astype(np.int64) + int(shift)
    return idx


def score_vs(events_motion, beats_idx, start=FIRST, stop=STOP) -> dict:
    """Rescore stored motion events against an arbitrary beat-index vector (exact locked metric code)."""
    from scripts.beat_metrics import score_events
    m = score_events(np.asarray(beats_idx, dtype=np.int64), np.asarray(events_motion, dtype=np.int64),
                     start, stop, full=True)
    return dict(f1_100ms=m['f1_100ms'], f1_50ms=m['f1_50ms'], bas=m['bas'])


def derangement(items: list, seed: int = 0) -> dict:
    """Deterministic derangement chosen to also avoid same-genre pairs when possible."""
    n = len(items)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(20000):
        perm = list(rng.permutation(n))
        if any(perm[i] == i for i in range(n)):
            continue
        same_genre = sum(items[i][:3] == items[perm[i]][:3] for i in range(n))
        if best is None or same_genre < best[0]:
            best = (same_genre, perm)
        if same_genre == 0:
            break
    return {items[i]: items[best[1][i]] for i in range(n)}


# ---------------------------------------------------------------- statistics

def paired_bootstrap(diffs, n_boot=20000, seed=0):
    d = np.asarray(diffs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def signflip_p(diffs) -> float:
    """Exact two-sided sign-flip permutation p-value (enumerates all 2^n flips for n<=16)."""
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    obs = abs(d.mean())
    if n <= 16:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        stats = np.abs((signs * d).mean(axis=1))
    else:
        rng = np.random.default_rng(0)
        signs = rng.choice([-1, 1], size=(100000, n))
        stats = np.abs((signs * d).mean(axis=1))
    return float((stats >= obs - 1e-12).mean())


def hier_bootstrap(table: np.ndarray, n_boot=20000, seed=0):
    """Two-level bootstrap over songs (axis 0) and draws within song (axis 1). table: [songs, draws]."""
    t = np.asarray(table, dtype=np.float64)
    rng = np.random.default_rng(seed)
    S, D = t.shape
    si = rng.integers(0, S, size=(n_boot, S))
    di = rng.integers(0, D, size=(n_boot, S, D))
    means = t[si[..., None], di].mean(axis=(1, 2))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(t.mean()), float(lo), float(hi)


def contrast_row(name, metric, diffs):
    mean, lo, hi = paired_bootstrap(diffs)
    return dict(contrast=name, metric=metric, delta=mean, ci_lo=lo, ci_hi=hi, p_signflip=signflip_p(diffs),
                n_units=len(diffs), n_positive=int((np.asarray(diffs) > 0).sum()))
