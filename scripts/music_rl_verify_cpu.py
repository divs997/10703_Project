"""CPU verification for musicality RL Phase 2 (run before any Modal spend).

Checks, for each adaptation mode (head / music_trans / lora_base):
  1. LoRA zero-init identity: wrapped gpt_base == pretrained gpt_base, and the split (no-grad lower blocks)
     forward == full forward.
  2. Pass-1 exactness: log-probs cached at collection == recomputed log-probs at the same parameters.
  3. Gradient identity: chunked 2-pass DPO + Forward-KL gradient == single-graph autograd gradient of
        L = mean_pairs -log sigma(beta (r_w - r_l)) - (w_nll / P) sum_pairs mean_k log pi(a_w,k)
            + kl_beta mean_{u,k} KL(pi_0 || pi_theta),   r_u = mean_k [log pi(a_u,k) - log pi_0(a_u,k)]
     over 32 steps (covers growing and full 29-token windows and multi-step chunks).
  4. Frozen audit: decoder / critic / (non-adapted) modules receive no gradient; reference copies unchanged
     after an optimizer step.

Run:
  conda run -n 10703 /bin/zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.music_rl_verify_cpu"
"""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from scripts import benchmark_cycle_gpu as runtime
from scripts import music_rl_lora as LR
from scripts.midpoint_actor_critic import conditions, last_logits
from scripts.music_rl_train import MusicRLRunner, ROOT
from scripts.track_b_algorithms import categorical_kl

CFG = ROOT / 'configs/music_rl_smoke.json'
OUT = ROOT / 'reports/musicality_rl/cpu_verification.json'
STEPS = 32


def direct_grads(run, col, pairs, cfg):
    beta, wnll, kl_beta = float(cfg['dpo_beta']), float(cfg['winner_nll_weight']), float(cfg['kl_beta'])
    ids = sorted({i for w, l, _ in pairs for i in (w, l)})
    pos = {i: p for p, i in enumerate(ids)}
    idx = torch.tensor(ids)
    codes = col['codes'][idx]
    cond = col['music'][idx][:, run.first:]
    T = col['steps']
    cur_steps, kls = [], []
    for k, (left, span) in enumerate(conditions(run.policy.get_block_size() - 1, (T + 1) * run.first, run.first,
                                                 run.policy.padding_size)):
        tok = codes[:, left:k + 1]
        if run.adapt == 'head':
            with torch.no_grad():
                st = run.policy.gpt_base(tok[..., 0], tok[..., 1], run.policy.music_trans(cond[:, span]))
        else:
            st = run.policy.gpt_base(tok[..., 0], tok[..., 1], run.policy.music_trans(cond[:, span]))
        logp = F.log_softmax(last_logits(run.policy.gpt_head, st) / run.temperature, dim=-1)
        a = codes[:, k + 1]
        cur_steps.append(logp.gather(-1, a[..., None]).squeeze(-1).sum(-1))
        kls.append(categorical_kl(col['ref_lp'][idx, k], logp))
    cur = torch.stack(cur_steps, 1)                                            # [U,T]
    ref = col['ref_lp'][idx].gather(-1, codes[:, 1:][..., None]).squeeze(-1).sum(-1)
    r = (cur - ref).mean(1)
    loss = 0.0
    for w, l, _ in pairs:
        loss = loss - F.logsigmoid(beta * (r[pos[w]] - r[pos[l]])) / len(pairs)
        loss = loss - wnll / len(pairs) * cur[pos[w]].mean()
    loss = loss + kl_beta * torch.stack(kls, 1).mean()
    loss.backward()


def grads_of(params):
    return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]


def check_mode(mode, work):
    smoke = json.loads(CFG.read_text())
    arm = dict(smoke['arms']['head_musicality_dpo'])
    arm.update(adapt=mode, rep_lr=1e-4, lora_blocks=2, lora_rank=8, lora_alpha=16, update_chunk=4)
    with TemporaryDirectory() as tmp:
        run = MusicRLRunner(CFG, Path(tmp), f'verify_{mode}', work / mode, cpu=True)
        fp_decoder = runtime.fingerprint(run.decoder)
        fp_critic = runtime.fingerprint(run.policy.critic_net)
        fp_ref_head = runtime.fingerprint(run.ref_head)
        opt = run.setup_adaptation(arm)
        run.policy.eval()
        result = dict(mode=mode)
        songs, first, stop = run.load_panel('train30')
        panel = [(songs[0], 0, 0), (songs[0], 0, 1), (songs[3], 1, 2), (songs[3], 1, 3)]
        music = torch.stack([run.songs[s][0] for s, _, _ in panel])
        initial = torch.tensor([run.starts[st] for _, st, _ in panel])
        if mode == 'lora_base':
            # perturb B so LoRA is active (zero-init identity is checked first)
            tok = torch.tensor([[[436, 289]] * 29] * 2)
            mw = music[:2, first:][:, :(29 + 2 * run.policy.padding_size) * first]
            result['lora_identity'] = LR.check_identity(run.policy, run.lora_modules, tok, mw)
            with torch.no_grad():
                for m in run.lora_modules:
                    m.lora_B.normal_(0, 1e-3)
        if mode == 'music_trans':
            with torch.no_grad():
                for p in run.policy.music_trans.parameters():
                    p.add_(torch.randn_like(p) * 1e-4)       # so pi_theta != pi_0 and the KL gradient is non-zero
        with torch.no_grad():
            for p in run.policy.gpt_head.parameters():
                p.add_(torch.randn_like(p) * 1e-4)
        col = run.collect(music, initial, STEPS, seed=7)
        # pass-1 exactness
        with torch.no_grad():
            diffs = []
            for k, (left, span) in enumerate(conditions(run.policy.get_block_size() - 1, (STEPS + 1) * first, first,
                                                         run.policy.padding_size)):
                tok = col['codes'][:, left:k + 1]
                st = run.cur_state(tok, music[:, first:][:, span])
                lp = F.log_softmax(last_logits(run.policy.gpt_head, st), -1)
                diffs.append(float((lp.gather(-1, col['codes'][:, k + 1][..., None]).squeeze(-1)
                                    - col['logp'][:, k]).abs().max()))
        result['pass1_max_abs'] = max(diffs)
        pairs = [(0, 1, 0.1), (2, 3, 0.1)]
        params = [p for g in opt.param_groups for p in g['params']]
        opt.zero_grad()
        upd = run.dpo_update(col, None, opt, arm, None, pairs=pairs, step=False)
        g_two = grads_of(params)
        opt.zero_grad()
        direct_grads(run, col, pairs, arm)
        g_one = grads_of(params)
        num = max(float((a - b).abs().max()) for a, b in zip(g_two, g_one))
        den = max(float(b.abs().max()) for b in g_one)
        result.update(grad_max_abs_diff=num, grad_max_abs=den, grad_rel=num / max(den, 1e-12),
                      rep_grad_norm=upd['rep_grad_norm'], grad_norm=upd['grad_norm'])
        # frozen modules got no gradient
        frozen = [run.decoder, run.policy.critic_net, run.ref_head]
        if mode != 'music_trans':
            frozen.append(run.policy.music_trans)
        if mode == 'head':
            frozen.append(run.policy.gpt_base)
        result['frozen_no_grad'] = all(p.grad is None for m in frozen for p in m.parameters())
        if mode == 'lora_base':
            result['base_linear_no_grad'] = all(m.base.weight.grad is None for m in run.lora_modules)
            lower = len(run.policy.gpt_base.blocks) - 2
            result['lower_blocks_no_grad'] = all(p.grad is None for b in run.policy.gpt_base.blocks[:lower]
                                                 for p in b.parameters())
        # one optimizer step must not move reference copies / decoder / critic
        run.dpo_update(col, None, opt, arm, None, pairs=pairs, step=True)
        result['ref_head_unchanged'] = runtime.fingerprint(run.ref_head) == fp_ref_head
        result['decoder_unchanged'] = runtime.fingerprint(run.decoder) == fp_decoder
        result['critic_unchanged'] = runtime.fingerprint(run.policy.critic_net) == fp_critic
        if mode == 'music_trans':
            result['ref_mt_differs_from_trained'] = (runtime.fingerprint(run.ref_mt)
                                                     != runtime.fingerprint(run.policy.music_trans))
        result['ok'] = bool(result['grad_rel'] < 1e-4 and result['pass1_max_abs'] < 1e-4 and result['frozen_no_grad']
                            and result['ref_head_unchanged'] and result['decoder_unchanged']
                            and result['critic_unchanged']
                            and (mode != 'lora_base' or (result['lora_identity']['ok']
                                                         and result['base_linear_no_grad']
                                                         and result['lower_blocks_no_grad'])))
        print(json.dumps(result), flush=True)
        return result


def main():
    torch.set_num_threads(8)
    torch.manual_seed(0)
    out = []
    with TemporaryDirectory() as d:
        for mode in ('head', 'music_trans', 'lora_base'):
            out.append(check_mode(mode, Path(d)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(steps=STEPS, torch=torch.__version__, results=out,
                                   all_ok=all(r['ok'] for r in out)), indent=2) + '\n')
    print('ALL OK' if all(r['ok'] for r in out) else 'FAILED', flush=True)


if __name__ == '__main__':
    main()
