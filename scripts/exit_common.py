"""Shared helpers for Expert Iteration (ExIt): SMC-8 search -> single-pass policy distillation.

Python 3.8 / PyTorch 1.6.0 compatible (runs inside the Modal legacy runtime): no 3.9+ syntax at runtime,
no torch >= 1.8 APIs. Everything here only *reads* earlier artifacts; outputs go to runs/expert_iteration/
and reports/expert_iteration/.

Exactness conventions (identical to scripts/midpoint_actor_critic.collect, scripts/tts_search.Stepper and
scripts/diag_eval.collect_crn):
  * codes[:, 0] is the start token pair, codes[:, k + 1] is the action at step k (k = 0..steps-1).
  * step k conditions on tokens codes[left:k+1] and music cond[span] where (left, span) = conditions(...)[k],
    cond = music[:, stride:], left = max(0, k + 1 - 28). The context length L = k + 1 - left <= 28.
  * every step is its own forward pass (sliding window resets positions), so teacher forcing is exact only
    when each step is computed separately -- which is what every function below does.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.midpoint_actor_critic import conditions, last_logits

ROOT = Path(__file__).resolve().parents[1]
EXIT_RUNS = ROOT / 'runs/expert_iteration'
EXIT_REPORTS = ROOT / 'reports/expert_iteration'
EXPANDED_SPLIT = ROOT / 'configs/track_b_expanded_split.json'
EXPANDED_MANIFEST = ROOT / 'reports/track_b/aist_expanded_tokens.json'
FD_MANIFEST = ROOT / 'reports/track_b/finedance_test_manifest.json'
BC_SPLIT = ROOT / 'configs/bc_exploration_split.json'

FPS = 60
STRIDE = 8
FIRST, STOP = 8, 1208          # AIST++ scored interval (20 s, 150 actions)
FD_STOP = 712                  # FineDance scored interval (12 s, 88 actions)
TEST_SONGS = ['mHO2', 'mHO4', 'mJB0', 'mJB3', 'mLO0', 'mLO3', 'mPO0', 'mPO4']
VAL_SONGS = ['mHO1', 'mJB2', 'mLO5', 'mPO3']
STARTS = [[436, 289], [179, 387]]
PHASE_SHIFTS = np.arange(-60, 61)[::4]   # identical to diag_analyze.phase_null (tau in [-1 s, +1 s], step 4 frames)


# ============================================================================ split
def training_songs():
    """The 38 Track B expanded songs, verified strictly disjoint from validation, reserved_test and FineDance-12."""
    split = json.loads(EXPANDED_SPLIT.read_text())
    songs = sorted(split['records_by_song'])
    bc = json.loads(BC_SPLIT.read_text())['records_by_song']
    held = set(bc['validation']) | set(bc['reserved_test'])
    fd = {r['song'] for r in json.loads(FD_MANIFEST.read_text())['records']}
    if len(songs) != 38 or set(songs) & held or set(songs) & fd or set(TEST_SONGS) != set(bc['reserved_test']) \
            or set(VAL_SONGS) != set(bc['validation']):
        raise ValueError('ExIt training split is not the verified 38-song disjoint pool')
    man = json.loads(EXPANDED_MANIFEST.read_text())
    if sorted({r['song'] for r in man['records']}) != songs:
        raise ValueError('Expanded manifest disagrees with split')
    return songs


# ============================================================================ LoRA (pure PyTorch 1.6)
class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) * B A x, with B = 0 at init (exact identity) and W, b frozen."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        w = base.weight
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features, device=w.device, dtype=w.dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank, device=w.device, dtype=w.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale


LORA_TARGETS = ('attn.key', 'attn.query', 'attn.value', 'attn.proj', 'mlp.0', 'mlp.2')


def inject_lora(gpt_base, rank: int, alpha: float, blocks=None, targets=LORA_TARGETS, seed: int = 0):
    """Wrap the chosen nn.Linear layers of gpt_base.blocks in-place. Returns wrapped module names."""
    torch.manual_seed(int(seed))
    names = []
    for bi, block in enumerate(gpt_base.blocks):
        if blocks is not None and bi not in blocks:
            continue
        for t in targets:
            parent_name, child = t.rsplit('.', 1)
            parent = block
            for part in parent_name.split('.'):
                parent = getattr(parent, part)
            lin = parent._modules[child]
            if not isinstance(lin, nn.Linear):
                raise TypeError(f'blocks.{bi}.{t} is {type(lin)}')
            parent._modules[child] = LoRALinear(lin, rank, alpha)
            names.append(f'blocks.{bi}.{t}')
    return names


def lora_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items() if 'lora_' in k}


def lora_parameters(module):
    return [p for n, p in module.named_parameters() if 'lora_' in n]


def param_fingerprint(module, exclude=('lora_',)):
    """sha256 over the module's state with LoRA adapters removed and '.base.' collapsed (pre-injection names)."""
    h = hashlib.sha256()
    items = []
    for k, v in module.state_dict().items():
        if any(e in k for e in exclude):
            continue
        items.append((k.replace('.base.', '.'), v))
    for k, v in sorted(items, key=lambda x: x[0]):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


# ============================================================================ exact per-step forward
class Model:
    """Thin view over (music_trans, gpt_base, gpt_head). Shared submodules imply shared computation."""

    def __init__(self, music_trans, gpt_base, gpt_head, temperature=1.0):
        self.music_trans, self.gpt_base, self.gpt_head = music_trans, gpt_base, gpt_head
        self.temperature = float(temperature)

    def state(self, tokens, music_windows, row_unit=None):
        """tokens [B,L,2]; music_windows [U,(L+10)*8,55]; row_unit [B] maps each row to its window (default 1:1)."""
        mfeat = self.music_trans(music_windows)
        if row_unit is not None:
            mfeat = mfeat.index_select(0, row_unit)
        return self.gpt_base(tokens[..., 0], tokens[..., 1], mfeat)

    def logp_from_state(self, state):
        return F.log_softmax(last_logits(self.gpt_head, state) / self.temperature, dim=-1)   # [B,2,V]

    def logp(self, tokens, music_windows, row_unit=None):
        return self.logp_from_state(self.state(tokens, music_windows, row_unit))


def step_windows(policy, steps):
    return list(conditions(policy.get_block_size() - 1, (steps + 1) * policy.music_sample_size,
                           policy.music_sample_size, policy.padding_size))


@torch.no_grad()
def teacher_forced_logp(model, music, codes, windows, chunk_rows=256, full=False):
    """Exact per-step log-probs of codes[:,1:] under `model`.

    music [B, T_music, 55] (already padded exactly as TrackBRunner), codes [B, steps+1, 2].
    Returns chosen-action logp [B,steps,2] (and the full [B,steps,2,V] distribution if full=True).
    """
    cond = music[:, STRIDE:]
    B, steps = codes.shape[0], codes.shape[1] - 1
    dtype = next(model.gpt_head.parameters()).dtype
    chosen = torch.zeros(B, steps, 2, device=codes.device, dtype=dtype)
    dist = torch.zeros(B, steps, 2, 512, device=codes.device, dtype=dtype) if full else None
    for k in range(steps):
        left, span = windows[k]
        for i in range(0, B, chunk_rows):
            tok = codes[i:i + chunk_rows, left:k + 1]
            lp = model.logp(tok, cond[i:i + chunk_rows, span])
            chosen[i:i + chunk_rows, k] = lp.gather(-1, codes[i:i + chunk_rows, k + 1][..., None]).squeeze(-1)
            if full:
                dist[i:i + chunk_rows, k] = lp
    return (chosen, dist) if full else chosen


def kl_terms(logp, logq):
    """Per-branch KL(p||q), KL(q||p), H(p), H(q) for [...,V] log-probabilities (same as diag_eval.kl_terms)."""
    p, q = logp.exp(), logq.exp()
    return ((p * (logp - logq)).sum(-1), (q * (logq - logp)).sum(-1), -(p * logp).sum(-1), -(q * logq).sum(-1))


# ============================================================================ CRN sampling (diag protocol)
def slot_seed(base, panel, song, start, draw):
    key = '|'.join([str(base), panel, song, str(start), str(draw)]).encode()
    return int(hashlib.sha256(key).hexdigest()[:15], 16)


def gumbel_noise(seed, steps, vocab=512):
    u = np.random.default_rng(seed).random((steps, 2, vocab))
    u = np.clip(u, 1e-300, 1.0 - 1e-16)
    return (-np.log(-np.log(u))).astype(np.float32)


@torch.no_grad()
def collect_crn(student, reference, music, initial, steps, noise, windows):
    """Gumbel-max CRN rollout of `student`; logs exact per-step KL anatomy against `reference` (may be None).

    When student and reference share music_trans and gpt_base (head-only arms) the base state is computed once.
    """
    cond = music[:, STRIDE:]
    history = [initial]
    keys = ('kl_fwd', 'kl_rev', 'ent_theta', 'ent_ref', 'logp_theta', 'logp_ref', 'argmax_agree')
    out = {k: [] for k in keys}
    shared = reference is not None and reference.music_trans is student.music_trans \
        and reference.gpt_base is student.gpt_base
    for k in range(steps):
        left, span = windows[k]
        tokens = torch.stack(history[left:], dim=1)
        mw = cond[:, span]
        if mw.shape[1] != (tokens.shape[1] + 10) * STRIDE:
            raise ValueError('Music and autoregressive history differ in support')
        st = student.state(tokens, mw)
        logp = student.logp_from_state(st)
        if reference is None:
            logq = logp
        elif shared:
            logq = reference.logp_from_state(st)
        else:
            logq = reference.logp(tokens, mw)
        action = (logp + noise[:, k]).argmax(dim=-1)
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


# ============================================================================ beat helpers
def _greedy_hits(music, motion, tol):
    j, k = 0, 0
    for m in music:
        while j < len(motion) and motion[j] < m - tol:
            j += 1
        if j < len(motion) and motion[j] <= m + tol:
            k += 1
            j += 1
    return k


def fast_score(motion, music, start=FIRST, stop=STOP):
    """Exact fast equivalent of beat_metrics.score_events for F1@100/F1@50/BAS (copy of diag_analyze.fast_score)."""
    music = np.sort(np.asarray(music, dtype=np.int64))
    motion = np.sort(np.asarray(motion, dtype=np.int64))
    music = music[(music >= start) & (music < stop)]
    motion = motion[(motion >= start) & (motion < stop)]
    n, m = len(music), len(motion)
    if not n:
        return dict(f1_100ms=None, f1_50ms=None, bas=None)
    if not m:
        return dict(f1_100ms=0.0, f1_50ms=0.0, bas=0.0)
    dist = np.abs(music[:, None] - motion[None, :]).min(axis=1)
    return dict(f1_100ms=2 * _greedy_hits(music, motion, 6) / (n + m),
                f1_50ms=2 * _greedy_hits(music, motion, 3) / (n + m),
                bas=float(np.exp(-dist ** 2 / 18).mean()))


def phase_null(motion_events, beats, start=FIRST, stop=STOP, metric='f1_100ms'):
    """Mean score against the true beat track shifted by tau in [-1 s, +1 s] (diag_analyze.phase_null definition)."""
    idx = np.flatnonzero(np.asarray(beats) > 0.5).astype(np.int64)
    vals = [fast_score(motion_events, idx + int(s), start, stop)[metric] for s in PHASE_SHIFTS]
    vals = [v for v in vals if v is not None]          # only empty for toy windows shorter than ~2 beats
    return float(np.mean(vals)) if vals else float('nan')


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(obj, indent=1, default=_np_default) + '\n')
    tmp.replace(path)


def _np_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
