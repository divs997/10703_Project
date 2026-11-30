"""Pure-PyTorch (1.6-compatible) LoRA + representation-adaptation helpers for Bailando++ CrossCondGPT2MWAC.

Architecture (verified from tpami_bailandopp/models/cross_cond_gpt2_music_window_ac.py + actor_critic_music_trans_400.yaml):
  music_trans : MusicTrans, 3 MusicBlocks (768-d, 12 heads, +-5-token sliding-window attention over 8x-rate frames)
                + Linear(768*8 -> 768) downsample             -> per-token music embedding
  gpt_base    : CrossCondGPTBase, tok_emb_up/down + cond_emb(768->768) + pos_emb, 6 Blocks (causal, 3 x 29 streams)
  gpt_head    : CrossCondGPTHead, 6 Blocks + ln_f + head_up/head_down (768 -> 512)
  VQ-VAE decoder (SepVQVAER) is a separate module and is never touched here.

LoRA: W x + (alpha / r) * B A x with A ~ Kaiming-uniform, B = 0, so the wrapped model is *exactly* the
pretrained model at initialization (verified by `check_identity`).
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.zeros(self.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if self.enabled:
            y = y + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return y


LORA_TARGETS = ('attn.key', 'attn.query', 'attn.value', 'attn.proj', 'mlp.0', 'mlp.2')


def _get(module, dotted):
    for part in dotted.split('.'):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def _set(module, dotted, value):
    parts = dotted.split('.')
    parent = _get(module, '.'.join(parts[:-1])) if len(parts) > 1 else module
    if parts[-1].isdigit():
        parent[int(parts[-1])] = value
    else:
        setattr(parent, parts[-1], value)


def inject_lora(gpt_base, top_blocks: int = 2, rank: int = 8, alpha: float = 16.0, targets=LORA_TARGETS):
    """Wrap the Linear layers of the top `top_blocks` gpt_base Blocks. Returns the list of LoRALinear modules."""
    n = len(gpt_base.blocks)
    wrapped = []
    for b in range(n - top_blocks, n):
        block = gpt_base.blocks[b]
        for t in targets:
            lin = _get(block, t)
            if not isinstance(lin, nn.Linear):
                raise TypeError(f'blocks.{b}.{t} is {type(lin)}')
            w = LoRALinear(lin, rank, alpha).to(lin.weight.device)
            _set(block, t, w)
            wrapped.append(w)
    return wrapped


def lora_parameters(modules):
    return [p for m in modules for p in (m.lora_A, m.lora_B)]


def lora_state(modules):
    return [dict(A=m.lora_A.detach().cpu(), B=m.lora_B.detach().cpu()) for m in modules]


def load_lora_state(modules, state):
    if len(state) != len(modules):
        raise ValueError('LoRA state length mismatch')
    with torch.no_grad():
        for m, s in zip(modules, state):
            m.lora_A.copy_(s['A'])
            m.lora_B.copy_(s['B'])


def set_lora_enabled(modules, flag: bool):
    for m in modules:
        m.enabled = bool(flag)


def base_forward(gpt_base, idx_up, idx_down, cond, grad_from_block: int | None = None):
    """CrossCondGPTBase.forward, optionally running blocks below `grad_from_block` under no_grad.

    Numerically identical to gpt_base(idx_up, idx_down, cond) (same ops, same order); used so LoRA on the top
    blocks only back-propagates through the blocks it modifies.
    """
    b, t = idx_up.size()
    bs = gpt_base.block_size
    ctx = torch.no_grad() if grad_from_block else _null()
    with ctx:
        tok = torch.cat([gpt_base.cond_emb(cond), gpt_base.tok_emb_up(idx_up), gpt_base.tok_emb_down(idx_down)], dim=1)
        pos = torch.cat([gpt_base.pos_emb[:, :t, :], gpt_base.pos_emb[:, bs:bs + t, :],
                         gpt_base.pos_emb[:, bs * 2:bs * 2 + t, :]], dim=1)
        x = gpt_base.drop(tok + pos)
        lo = grad_from_block if grad_from_block else 0
        for blk in gpt_base.blocks[:lo]:
            x = blk(x)
    if grad_from_block:
        x = x.detach()
    for blk in gpt_base.blocks[lo:]:
        x = blk(x)
    return x


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@torch.no_grad()
def check_identity(policy, lora_modules, tokens, music_window, atol=1e-6):
    """Zero-init LoRA must reproduce the pretrained state exactly (B == 0)."""
    set_lora_enabled(lora_modules, False)
    ref = policy.gpt_base(tokens[..., 0], tokens[..., 1], policy.music_trans(music_window))
    set_lora_enabled(lora_modules, True)
    cur = policy.gpt_base(tokens[..., 0], tokens[..., 1], policy.music_trans(music_window))
    split = base_forward(policy.gpt_base, tokens[..., 0], tokens[..., 1], policy.music_trans(music_window),
                         grad_from_block=len(policy.gpt_base.blocks) - 2)
    return dict(max_abs_lora_vs_base=float((cur - ref).abs().max()),
                max_abs_split_vs_full=float((split - cur).abs().max()),
                ok=bool((cur - ref).abs().max() <= atol and (split - cur).abs().max() <= atol))
