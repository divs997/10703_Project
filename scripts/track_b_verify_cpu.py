"""Local CPU verification suite for Track B: exact reward causality, GAE, DPO gradient identity, critic warm-up, and module isolation."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from scripts import benchmark_cycle_gpu as runtime
from scripts.bc_update_probe import demonstration_batches, load_local_models
from scripts.beat_metrics import score_motion
from scripts.midpoint_actor_critic import collect
from scripts.track_b_algorithms import (
    forward_actor_logp,
    update_actor_critic_ppo,
    update_awr_expanded,
    update_dpo_or_filtered_bc,
    warmup_critic,
)
from scripts.track_b_rewards import (
    CAUSAL_EVENT_DELAY_FRAMES,
    causal_local_beat_rewards,
    compute_gae,
    compute_mc_returns,
    select_quality_gated_pairs,
    token_diversity_metrics,
)

ROOT = Path(__file__).resolve().parents[1]


def test_gae_exactness():
    rng = np.random.default_rng(7)
    r = torch.from_numpy(rng.normal(size=(4, 25)).astype(np.float32))
    v = torch.from_numpy(rng.normal(size=(4, 25)).astype(np.float32))
    gamma, lam = 0.995, 0.97
    adv, ret = compute_gae(r, v, gamma=gamma, lam=lam)
    # Explicit quadratic reference
    B, T = r.shape
    v_ext = torch.cat([v, torch.zeros(B, 1)], dim=1)
    deltas = r + gamma * v_ext[:, 1:] - v_ext[:, :-1]
    adv_ref = torch.zeros_like(r)
    for t in range(T):
        acc = torch.zeros(B)
        for l in range(T - t):
            acc = acc + ((gamma * lam) ** l) * deltas[:, t + l]
        adv_ref[:, t] = acc
    err = float((adv - adv_ref).abs().max().item())
    assert err < 1e-5, f'GAE mismatch: {err}'
    # Check lam=1.0 equals exact MC return minus value
    adv_mc, ret_mc = compute_gae(r, v, gamma=gamma, lam=1.0)
    mc_ref = compute_mc_returns(r, gamma=gamma)
    err_mc = float((ret_mc - mc_ref).abs().max().item())
    assert err_mc < 1e-5, f'GAE(lam=1) != MC: {err_mc}'
    print(f'[PASS] test_gae_exactness (max_err={err:.2e}, mc_err={err_mc:.2e})', flush=True)
    return dict(gae_max_err=err, gae_mc_err=err_mc)


@torch.no_grad()
def test_exact_reward_causality(decoder):
    rng = np.random.default_rng(2026)
    codes = torch.from_numpy(rng.integers(0, 512, size=(1, 151, 2), dtype=np.int64))
    # Dense synthetic music beat stream (every ~28 frames, ~128 BPM)
    beats = np.zeros(1208, dtype=np.float32)
    beats[20:1200:28] = 1.0
    raw0 = decoder.decode(([codes[:, :, 0].contiguous()], [codes[:, :, 1].contiguous()]))[0].numpy()
    rew0, info0 = causal_local_beat_rewards(raw0, beats, start=8, stop=1208, stride=8)

    max_leak = 0.0
    checked = []
    for k0 in (35, 55, 80, 110, 135):
        codes_mut = codes.clone()
        codes_mut[:, k0:, :] = torch.from_numpy(rng.integers(0, 512, size=(1, 151 - k0, 2), dtype=np.int64))
        raw1 = decoder.decode(([codes_mut[:, :, 0].contiguous()], [codes_mut[:, :, 1].contiguous()]))[0].numpy()
        rew1, _ = causal_local_beat_rewards(raw1, beats, start=8, stop=1208, stride=8)
        # Actions 0 .. (k0 - 2) occur strictly before token k0 is generated (k0 = t + 2 -> t = k0 - 2).
        # Therefore rewards[0 : k0 - 1] MUST be 100% invariant to mutating tokens >= k0!
        leak = float(np.abs(rew0[:k0 - 1] - rew1[:k0 - 1]).max())
        post_diff = float(np.abs(rew0[k0 - 1:] - rew1[k0 - 1:]).max())
        assert leak == 0.0, f'Future leakage at k0={k0}: {leak}'
        max_leak = max(max_leak, leak)
        checked.append(dict(k0=k0, prefix_steps=k0 - 1, max_prefix_leak=leak, max_future_diff=post_diff))
    print(f'[PASS] test_exact_reward_causality (delay={CAUSAL_EVENT_DELAY_FRAMES}f, '
          f'pre_terminal_frac={info0["finalized_before_terminal_fraction"]:.2f}, max_leak={max_leak:.1e})', flush=True)
    return dict(max_leak=max_leak, pre_terminal_fraction=info0['finalized_before_terminal_fraction'], checks=checked)


def test_dpo_gradient_identity(policy):
    """Verify 2-pass O(1)-VRAM DPO gradient matches exact single-pass autograd."""
    actor = policy.gpt_head
    reference = deepcopy(actor)
    actor.requires_grad_(True)
    reference.requires_grad_(False)
    torch.manual_seed(99)
    B, T = 4, 5
    # Create synthetic states [B, 3*4, 768] and actions [B, T+1, 2]
    states = [torch.randn(B, 12, 768) for _ in range(T)]
    codes = torch.randint(0, 512, (B, T + 1, 2))
    # Perturb actor slightly so cur != ref and sigmoid(-beta*delta) != 0.5
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(0.001 * torch.randn_like(p))
    # Direct full-sequence autograd on pair (w=0, l=1) and (w=2, l=3)
    dpo_beta = 4.0
    kl_beta = 0.2
    actor.zero_grad()
    pairs = [(0, 1), (2, 3)]
    seq_lr = []
    kls = []
    for k in range(T):
        lp = forward_actor_logp(actor, states[k], 1.0)
        with torch.no_grad():
            rlp = forward_actor_logp(reference, states[k], 1.0)
        act = codes[:, k + 1]
        cur_lp = lp.gather(-1, act[..., None]).squeeze(-1).sum(dim=1)
        ref_lp = rlp.gather(-1, act[..., None]).squeeze(-1).sum(dim=1)
        seq_lr.append(cur_lp - ref_lp)
        fkl = (rlp.exp() * (rlp - lp)).sum(dim=(1, 2)).mean()
        kls.append(fkl)
    seq_lr = torch.stack(seq_lr, dim=1).mean(dim=1)  # [B]
    dpo_loss = sum(-F.logsigmoid(dpo_beta * (seq_lr[w] - seq_lr[l])) for w, l in pairs) / len(pairs)
    total_loss = dpo_loss + kl_beta * sum(kls) / T
    total_loss.backward()
    ref_grads = [p.grad.detach().clone() for p in actor.parameters()]

    # Now compute with our 2-pass update_dpo_or_filtered_bc using dummy cases that force pairs (0,1) and (2,3)
    class DummyCol:
        pass
    col = DummyCol()
    col.states = states
    col.codes = codes
    cases = [
        dict(song='s0', start=0, code_sha256='a', f1_100ms=0.60, f1_50ms=0.35, bas=0.35, rms_jerk=350.0, stationary_fraction=0.01, root_travel=8.0, motion_events_per_s=1.8),
        dict(song='s0', start=0, code_sha256='b', f1_100ms=0.30, f1_50ms=0.15, bas=0.15, rms_jerk=350.0, stationary_fraction=0.01, root_travel=8.0, motion_events_per_s=1.8),
        dict(song='s1', start=0, code_sha256='c', f1_100ms=0.58, f1_50ms=0.33, bas=0.34, rms_jerk=350.0, stationary_fraction=0.01, root_travel=8.0, motion_events_per_s=1.8),
        dict(song='s1', start=0, code_sha256='d', f1_100ms=0.31, f1_50ms=0.16, bas=0.16, rms_jerk=350.0, stationary_fraction=0.01, root_travel=8.0, motion_events_per_s=1.8),
    ]
    # Zero-step optimizer so we can inspect exact accumulated gradients before step
    class CaptureOpt:
        def __init__(self, params):
            self.params = list(params)
            self.captured = None
        def zero_grad(self):
            for p in self.params:
                p.grad = None
        def step(self):
            self.captured = [p.grad.detach().clone() for p in self.params]

    opt = CaptureOpt(actor.parameters())
    out = update_dpo_or_filtered_bc(
        policy, reference, col, cases, opt,
        mode='dpo', dpo_beta=dpo_beta, kl_beta=kl_beta, kl_direction='forward',
        max_grad_norm=1e9,
    )
    max_diff = max(float((a - b).abs().max().item()) for a, b in zip(ref_grads, opt.captured))
    loss_diff = abs(out['dpo_loss'] - float(dpo_loss.item()))
    assert max_diff < 1e-5 and loss_diff < 1e-6, f'DPO gradient mismatch: grad={max_diff}, loss={loss_diff}'
    print(f'[PASS] test_dpo_gradient_identity (max_grad_diff={max_diff:.2e}, loss_diff={loss_diff:.2e})', flush=True)
    return dict(dpo_grad_max_diff=max_diff, dpo_loss_diff=loss_diff)


def test_warmup_and_updates_on_real_clip(policy, decoder):
    """Run a compact 24-step real-clip end-to-end check on CPU for critic warm-up + all Track B updates."""
    inv = json.loads((ROOT / 'reports/bc_exploration/adaptation_tokens.json').read_text())['records'][0]
    with np.load(ROOT / inv['artifact'], allow_pickle=False) as d:
        native = d['music']
        demo_codes = torch.from_numpy(d['codes']).long()
    stride, pad_tok = policy.music_sample_size, policy.padding_size
    pad = pad_tok * stride
    music = torch.from_numpy(np.pad(np.concatenate((native, native[-1:])), ((pad, pad), (0, 0))))
    beats = native[:, 53]

    B, steps = 4, 24
    stop = (steps + 1) * stride
    init_codes = torch.tensor([[436, 289]] * B, dtype=torch.long)
    music_b = music[:stop + 2 * pad].unsqueeze(0).expand(B, -1, -1)

    reference = deepcopy(policy.gpt_head)
    init_actor_sd = deepcopy(policy.gpt_head.state_dict())
    init_critic_sd = deepcopy(policy.critic_net.state_dict())
    frozen = (policy.music_trans, policy.gpt_base, decoder, reference)
    frozen_fp = [runtime.fingerprint(m) for m in frozen]

    col = collect(policy, music_b, init_codes, steps, 1.0, 42, keep_states=True, audit=False)
    with torch.no_grad():
        raw = decoder.decode(([col.codes[:, :, 0].contiguous()], [col.codes[:, :, 1].contiguous()])).numpy()

    rew_list = []
    cases = []
    for i in range(B):
        r_vec, _ = causal_local_beat_rewards(raw[i], beats, start=stride, stop=stop, stride=stride, delay_frames=16)
        rew_list.append(r_vec)
        m = score_motion(raw[i], beats, stride, stop, full=True)
        m.update(song=inv['song'], start=0, draw=i, code_sha256=f'c{i}')
        cases.append(m)
    rewards = torch.from_numpy(np.stack(rew_list, axis=0))

    # 1. Test critic warm-up (actor MUST stay 100% frozen!)
    actor_fp_before = runtime.fingerprint(policy.gpt_head)
    c_opt = torch.optim.Adam(policy.critic_net.parameters(), lr=3e-4, betas=(0.9, 0.999))
    warm = warmup_critic(
        policy, [col.states], [rewards], c_opt,
        gamma=0.995, warmup_epochs=8, val_trajs_per_batch=1, chunk_steps=24, min_epochs=8,
    )
    assert runtime.fingerprint(policy.gpt_head) == actor_fp_before, 'Actor changed during critic warmup!'
    assert abs(warm['final_val']['adv_mean']) < abs(warm['initial_val']['adv_mean']), 'Critic adv_mean did not improve!'
    assert warm['final_val']['mse'] < warm['initial_val']['mse'], 'Critic MSE did not decrease!'
    print(f'[PASS] test_critic_warmup (val_adv_mean: {warm["initial_val"]["adv_mean"]:.3f} -> {warm["final_val"]["adv_mean"]:.3f}, '
          f'val_mse: {warm["initial_val"]["mse"]:.3f} -> {warm["final_val"]["mse"]:.4f})', flush=True)

    # 2. Test PPO-GAE update
    policy.gpt_head.requires_grad_(True)
    policy.critic_net.requires_grad_(True)
    a_opt = torch.optim.Adam(policy.gpt_head.parameters(), lr=2e-5, betas=(0.5, 0.999))
    c_opt = torch.optim.Adam(policy.critic_net.parameters(), lr=1e-4, betas=(0.9, 0.999))
    ppo_out = update_actor_critic_ppo(
        policy, reference, col, rewards, a_opt, c_opt,
        gamma=0.995, gae_lambda=0.97, ppo_epochs=2, kl_beta=0.1, audit=True,
    )
    assert np.isfinite(ppo_out['actor_loss']) and np.isfinite(ppo_out['critic_loss'])
    print(f'[PASS] test_ppo_gae_update (adv_mean={ppo_out["advantage_mean"]:.3f}, fkl={ppo_out["forward_kl"]:.5f})', flush=True)

    # 3. Test AWR + Expanded Demos update
    policy.gpt_head.load_state_dict(init_actor_sd)
    a_opt = torch.optim.Adam(policy.gpt_head.parameters(), lr=2e-5, betas=(0.5, 0.999))
    demos = list(demonstration_batches(policy, music, demo_codes, np.arange(1, 9), microbatch=4))
    awr_out = update_awr_expanded(
        policy, reference, a_opt, collection=col, rewards=rewards, critic_opt=c_opt,
        demo_batches=demos, awr_beta=1.0, online_weight=1.0, demo_weight=0.5, kl_beta=0.25, audit=True,
    )
    assert np.isfinite(awr_out['online_awr_loss']) and np.isfinite(awr_out['demo_mean_pair_nll'])
    print(f'[PASS] test_awr_expanded_update (ess={awr_out["awr_weight_ess"]:.3f}, demo_nll={awr_out["demo_mean_pair_nll"]:.3f})', flush=True)

    # 4. Test Token Diversity metrics
    tok_div = token_diversity_metrics(col.codes[:, 1:].numpy())
    assert tok_div['token_entropy_mean'] > 0 and 0 < tok_div['unique_4gram_ratio'] <= 1.0
    print(f'[PASS] test_token_diversity (ent={tok_div["token_entropy_mean"]:.3f}, u4g={tok_div["unique_4gram_ratio"]:.3f})', flush=True)

    # 5. Final frozen module audit
    assert [runtime.fingerprint(m) for m in frozen] == frozen_fp, 'A frozen module mutated!'
    assert all(p.grad is None for m in frozen for p in m.parameters()), 'A frozen module received a gradient!'
    print('[PASS] test_frozen_module_isolation (all 4 frozen modules bit-exact, zero grads)', flush=True)
    return dict(warmup=dict(init=warm['initial_val'], final=warm['final_val']), ppo=ppo_out, awr=awr_out, token_div=tok_div)


def main():
    t0 = perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    results = {}
    results['gae'] = test_gae_exactness()
    with TemporaryDirectory() as tmp:
        policy, decoder, _ = load_local_models(Path(tmp))
        policy.eval().requires_grad_(False)
        decoder.eval().requires_grad_(False)
        results['causality'] = test_exact_reward_causality(decoder)
        results['dpo_grad'] = test_dpo_gradient_identity(policy)
        results['end_to_end'] = test_warmup_and_updates_on_real_clip(policy, decoder)
    results['elapsed_seconds'] = perf_counter() - t0
    out_path = ROOT / 'reports/track_b/cpu_verification.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + '\n')
    print(f'ALL CPU VERIFICATION CHECKS PASSED in {results["elapsed_seconds"]:.1f}s -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
