"""Track B calibrated temporal actor-critic, AWR/AWAC, quality-gated DPO, and KL-anchored BC algorithms."""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
import torch
from torch.nn import functional as F

from scripts.midpoint_actor_critic import grad_norm, last_logits
from scripts.track_b_rewards import (
    compute_gae,
    compute_mc_returns,
    explained_variance,
    pearson_corr,
    select_quality_gated_pairs,
)


def forward_actor_logp(actor, state: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Return [B, 2, 512] log-probabilities for upper and lower code branches."""
    logits = last_logits(actor, state) / temperature
    return F.log_softmax(logits, dim=-1)


def forward_critic_value(critic, state: torch.Tensor) -> torch.Tensor:
    """Return [B] scalar state value (sum of upper and lower critic heads, matching Bailando++)."""
    return last_logits(critic, state).sum(dim=1).squeeze(-1)


def categorical_kl(logp_p: torch.Tensor, logp_q: torch.Tensor) -> torch.Tensor:
    """Exact summed upper+lower KL(p || q) of shape [B] from [B, 2, V] log-probabilities."""
    return (logp_p.exp() * (logp_p - logp_q)).sum(dim=(1, 2))


def categorical_entropy(logp: torch.Tensor) -> torch.Tensor:
    """Exact summed upper+lower entropy H(p) of shape [B] from [B, 2, V] log-probabilities."""
    return -(logp.exp() * logp).sum(dim=(1, 2))


def huber_sum(pred: torch.Tensor, target: torch.Tensor, delta: float = 0.5) -> torch.Tensor:
    """PyTorch 1.6-compatible Huber loss summed over batch."""
    diff = (pred - target).abs()
    return torch.where(diff < delta, 0.5 * diff * diff, delta * (diff - 0.5 * delta)).sum()


def _raw_grad_norm(module) -> float:
    sq = sum(p.grad.detach().square().sum() for p in module.parameters() if p.grad is not None)
    if isinstance(sq, (int, float)):
        return 0.0
    val = sq.sqrt().item()
    if not np.isfinite(val):
        raise ValueError(f'Nonfinite gradient norm: {val}')
    return float(val)


@torch.no_grad()
def evaluate_critic_batches(critic, state_batches, return_batches, device) -> dict:
    """Evaluate critic calibration metrics (MSE, adv mean/std, corr, explained variance) across batches."""
    all_pred = []
    all_ret = []
    for states, returns in zip(state_batches, return_batches):
        B, T = returns.shape
        preds = np.empty((B, T), dtype=np.float32)
        for k, st in enumerate(states):
            st_dev = st.to(device) if st.device != device else st
            preds[:, k] = forward_critic_value(critic, st_dev).detach().cpu().numpy()
        all_pred.append(preds)
        all_ret.append(returns.detach().cpu().numpy())
    pred_arr = np.concatenate(all_pred, axis=0)
    ret_arr = np.concatenate(all_ret, axis=0)
    adv = ret_arr - pred_arr
    return dict(
        mse=float(np.mean((ret_arr - pred_arr) ** 2)),
        adv_mean=float(np.mean(adv)),
        adv_std=float(np.std(adv)),
        value_mean=float(np.mean(pred_arr)),
        value_std=float(np.std(pred_arr)),
        return_mean=float(np.mean(ret_arr)),
        return_std=float(np.std(ret_arr)),
        corr=pearson_corr(ret_arr, pred_arr),
        ev=explained_variance(ret_arr, pred_arr),
    )


def warmup_critic(
    policy,
    state_batches,
    reward_batches,
    critic_opt,
    *,
    gamma: float = 0.995,
    warmup_epochs: int = 20,
    val_trajs_per_batch: int = 4,
    chunk_steps: int = 50,
    max_grad_norm: float = 1.0,
    target_abs_adv: float = 0.015,
    min_epochs: int = 5,
    patience: int = 4,
):
    """Fit critic_net with actor completely frozen until out-of-sample calibration converges.

    Splits each collected batch deterministically into train trajectories and held-out validation
    trajectories so calibration (adv_mean, corr, explained_variance) is audited out-of-sample.
    """
    actor, critic = policy.gpt_head, policy.critic_net
    device = next(critic.parameters()).device

    prev_actor_req = [p.requires_grad for p in actor.parameters()]
    actor.requires_grad_(False)
    critic.requires_grad_(True)
    for p in actor.parameters():
        p.grad = None

    train_states, train_returns = [], []
    val_states, val_returns = [], []
    for states, rewards in zip(state_batches, reward_batches):
        ret = compute_mc_returns(rewards.float(), gamma=gamma)
        B = ret.shape[0]
        n_val = min(max(1, val_trajs_per_batch), B // 2)
        n_tr = B - n_val
        train_states.append([s[:n_tr] for s in states])
        train_returns.append(ret[:n_tr])
        val_states.append([s[n_tr:] for s in states])
        val_returns.append(ret[n_tr:])

    history = []
    init_tr = evaluate_critic_batches(critic, train_states, train_returns, device)
    init_va = evaluate_critic_batches(critic, val_states, val_returns, device)
    history.append(dict(epoch=0, train=init_tr, val=init_va, critic_grad_norm=0.0))

    best_val_mse = init_va['mse']
    best_state = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}
    stale = 0
    base_lrs = [g['lr'] for g in critic_opt.param_groups]

    for epoch in range(1, warmup_epochs + 1):
        # Smooth cosine decay from base_lr -> 0.1 * base_lr prevents Adam overshoot
        frac = (epoch - 1) / max(1, warmup_epochs - 1)
        scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for g, base_lr in zip(critic_opt.param_groups, base_lrs):
            g['lr'] = base_lr * scale
        grad_norms = []
        for states, returns in zip(train_states, train_returns):
            B, T = returns.shape
            ret_dev = returns.to(device)
            for start_k in range(0, T, chunk_steps):
                end_k = min(T, start_k + chunk_steps)
                denom = B * (end_k - start_k)
                critic_opt.zero_grad()
                for k in range(start_k, end_k):
                    st = states[k].to(device) if states[k].device != device else states[k]
                    val = forward_critic_value(critic, st)
                    loss = (val - ret_dev[:, k]).square().sum() / denom
                    loss.backward()
                gn = _raw_grad_norm(critic)
                grad_norms.append(gn)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
                critic_opt.step()

        tr_m = evaluate_critic_batches(critic, train_states, train_returns, device)
        va_m = evaluate_critic_batches(critic, val_states, val_returns, device)
        history.append(dict(epoch=epoch, train=tr_m, val=va_m, critic_grad_norm=float(np.mean(grad_norms))))

        if va_m['mse'] < best_val_mse - 1e-5:
            best_val_mse = va_m['mse']
            best_state = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}
            stale = 0
        else:
            stale += 1

        if epoch >= min_epochs and abs(va_m['adv_mean']) < target_abs_adv and va_m['ev'] > 0.20 and stale >= patience:
            break

    # Restore best out-of-sample calibrated critic weights
    critic.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    final_va = evaluate_critic_batches(critic, val_states, val_returns, device)

    if any(p.grad is not None for p in actor.parameters()):
        raise ValueError('Actor received a gradient during critic warm-up')
    for p, req in zip(actor.parameters(), prev_actor_req):
        p.requires_grad_(req)

    return dict(
        epochs_run=len(history) - 1,
        initial_val=init_va,
        final_val=final_va,
        history=history,
    )


def update_actor_critic_ppo(
    policy,
    reference,
    collection,
    rewards: torch.Tensor,
    actor_opt,
    critic_opt,
    temperature: float = 1.0,
    *,
    gamma: float = 0.995,
    gae_lambda: float | None = 0.97,
    ppo_epochs: int = 2,
    clip_eps: float = 0.2,
    kl_beta: float = 0.05,
    kl_direction: str = 'forward',
    entropy_coef: float = 0.0,
    advantage_norm: str = 'scale_only',
    group_size: int = 1,
    max_grad_norm: float = 1.0,
    audit: bool = False,
):
    """Calibrated temporal Actor-Critic with PPO clipping and explicit KL anchor to pi_0.

    If `gae_lambda is None`, uses Monte Carlo returns-to-go (with gamma) instead of GAE.
    If `rewards` has non-zero entries only at T-1, recovers terminal-only calibrated AC.
    """
    actor, critic = policy.gpt_head, policy.critic_net
    device = next(actor.parameters()).device
    B, T = rewards.shape
    if len(collection.states) != T or not torch.isfinite(rewards).all():
        raise ValueError('Invalid collection states or nonfinite rewards')

    # 1. Evaluate old critic values & reference log-probs once under no_grad
    with torch.no_grad():
        old_values = torch.empty((B, T), device=device, dtype=torch.float32)
        ref_logps = []
        for k, st in enumerate(collection.states):
            old_values[:, k] = forward_critic_value(critic, st)
            ref_logps.append(forward_actor_logp(reference, st, temperature))

        if gae_lambda is None:
            returns = compute_mc_returns(rewards.to(device).float(), gamma=gamma)
            raw_adv = returns - old_values
        else:
            raw_adv, returns = compute_gae(rewards.to(device).float(), old_values, gamma=gamma, lam=gae_lambda)

        raw_adv_mean = float(raw_adv.mean().item())
        raw_adv_std = float(raw_adv.std(unbiased=False).item())
        ret_np = returns.cpu().numpy()
        val_np = old_values.cpu().numpy()
        c_corr = pearson_corr(ret_np, val_np)
        c_ev = explained_variance(ret_np, val_np)
        c_mse = float(np.mean((ret_np - val_np) ** 2))

        if advantage_norm == 'standardize':
            adv = (raw_adv - raw_adv.mean()) / (raw_adv.std(unbiased=False) + 1e-8)
        elif advantage_norm == 'group_centered' and group_size > 1 and B % group_size == 0:
            grouped = raw_adv.view(B // group_size, group_size, T)
            centered = (grouped - grouped.mean(dim=1, keepdim=True)).reshape(B, T)
            adv = centered / (centered.std(unbiased=False) + 1e-8)
        elif advantage_norm == 'scale_only':
            # Preserves critic baseline centering while normalizing step magnitude
            adv = raw_adv / (raw_adv.std(unbiased=False) + 1e-8)
        elif advantage_norm == 'none':
            adv = raw_adv
        else:
            raise ValueError(f'Unknown advantage_norm: {advantage_norm}')

    old_lp_sum = collection.log_prob.sum(dim=-1)  # [B, T]
    normalizer = float(B * T)

    if audit:
        from scripts.benchmark_cycle_gpu import fingerprint
        actor_before = fingerprint(actor)
        critic_before = fingerprint(critic)

    actor_losses, critic_losses, clip_fracs = [], [], []
    entropies, fwd_kls, rev_kls = [], [], []
    actor_gnorms, critic_gnorms = [], []
    max_lp_err = 0.0

    for ep in range(ppo_epochs):
        actor_opt.zero_grad()
        if ep == 0:
            critic_opt.zero_grad()

        ep_aloss = 0.0
        ep_closs = 0.0
        ep_clip = 0.0
        ep_ent = 0.0
        ep_fkl = 0.0
        ep_rkl = 0.0

        for k, st in enumerate(collection.states):
            action = collection.codes[:, k + 1]
            logp = forward_actor_logp(actor, st, temperature)
            actual_pair = logp.gather(-1, action[..., None]).squeeze(-1)
            cur_lp = actual_pair.sum(dim=1)
            if ep == 0:
                err = (actual_pair.detach() - collection.log_prob[:, k]).abs().max().item()
                max_lp_err = max(max_lp_err, err)
                if err > 5e-5:
                    raise ValueError(f'Behavior/update log-prob mismatch at step {k}: {err}')

            log_ratio = torch.clamp(cur_lp - old_lp_sum[:, k], -10.0, 10.0)
            ratio = torch.exp(log_ratio)
            a_k = adv[:, k]
            surr1 = ratio * a_k
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * a_k
            pg_loss = -torch.min(surr1, surr2)

            ref_lp = ref_logps[k]
            fkl = categorical_kl(ref_lp, logp)
            rkl = categorical_kl(logp, ref_lp)
            ent = categorical_entropy(logp)

            if kl_direction == 'forward':
                kl_pen = fkl
            elif kl_direction == 'reverse':
                kl_pen = rkl
            elif kl_direction == 'sym':
                kl_pen = 0.5 * (fkl + rkl)
            else:
                raise ValueError(f'Unknown kl_direction: {kl_direction}')

            loss_a = (pg_loss + kl_beta * kl_pen - entropy_coef * ent).sum() / normalizer
            loss_a.backward()

            ep_aloss += float(loss_a.item())
            ep_clip += float(((ratio - 1.0).abs() > clip_eps).float().mean().item()) / T
            ep_ent += float(ent.mean().item()) / T
            ep_fkl += float(fkl.mean().item()) / T
            ep_rkl += float(rkl.mean().item()) / T

            if ep == 0:
                val = forward_critic_value(critic, st)
                loss_c = huber_sum(val, returns[:, k], delta=0.5) / normalizer
                loss_c.backward()
                ep_closs += float(loss_c.item())

        agn = _raw_grad_norm(actor)
        actor_gnorms.append(agn)
        torch.nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
        actor_opt.step()

        if ep == 0:
            cgn = _raw_grad_norm(critic)
            critic_gnorms.append(cgn)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
            critic_opt.step()
            critic_losses.append(ep_closs)

        actor_losses.append(ep_aloss)
        clip_fracs.append(ep_clip)
        entropies.append(ep_ent)
        fwd_kls.append(ep_fkl)
        rev_kls.append(ep_rkl)

    if audit:
        if fingerprint(actor) == actor_before or fingerprint(critic) == critic_before:
            raise ValueError('Actor or critic failed to update')

    return dict(
        actor_loss=float(actor_losses[-1]),
        critic_loss=float(critic_losses[0]),
        critic_mse=c_mse,
        critic_corr=c_corr,
        critic_ev=c_ev,
        advantage_mean=raw_adv_mean,
        advantage_std=raw_adv_std,
        clip_fraction=float(np.mean(clip_fracs)),
        entropy=float(entropies[-1]),
        forward_kl=float(fwd_kls[-1]),
        reverse_kl=float(rev_kls[-1]),
        likelihood_max_error=float(max_lp_err),
        actor_grad_norm=float(actor_gnorms[0]),
        critic_grad_norm=float(critic_gnorms[0]),
    )


def update_awr_expanded(
    policy,
    reference,
    actor_opt,
    *,
    collection=None,
    rewards: torch.Tensor | None = None,
    critic_opt=None,
    demo_batches=None,
    temperature: float = 1.0,
    gamma: float = 0.995,
    gae_lambda: float = 0.97,
    awr_beta: float = 1.0,
    awr_max_weight: float = 10.0,
    group_size: int = 1,
    online_weight: float = 1.0,
    demo_weight: float = 0.35,
    kl_beta: float = 0.25,
    kl_direction: str = 'forward',
    max_grad_norm: float = 1.0,
    audit: bool = False,
):
    """Advantage-Weighted RL (AWR/AWAC) combining calibrated GAE online rollouts, diverse demos, and Forward-KL.

    Supports both:
      - Full AWAC/AWR (`collection` + `demo_batches` + `kl_beta`)
      - Pure KL-regularized Expanded BC (`collection=None`, `demo_batches` + `kl_beta`)
      - Pure Online AWR (`collection`, `demo_batches=None`, `kl_beta`)
    """
    actor, critic = policy.gpt_head, policy.critic_net
    device = next(actor.parameters()).device

    if audit:
        from scripts.benchmark_cycle_gpu import fingerprint
        actor_before = fingerprint(actor)
        critic_before = fingerprint(critic)

    actor_opt.zero_grad()
    if critic_opt is not None and collection is not None:
        critic_opt.zero_grad()

    metrics = {}

    # Part 1: Online AWR with calibrated GAE advantages + critic update
    if collection is not None and rewards is not None and online_weight > 0.0:
        B, T = rewards.shape
        with torch.no_grad():
            old_values = torch.empty((B, T), device=device, dtype=torch.float32)
            for k, st in enumerate(collection.states):
                old_values[:, k] = forward_critic_value(critic, st)
            raw_adv, returns = compute_gae(rewards.to(device).float(), old_values, gamma=gamma, lam=gae_lambda)
            # Optional per-condition group centering eliminates cross-song difficulty bias
            if group_size > 1 and B % group_size == 0:
                grouped = raw_adv.view(B // group_size, group_size, T)
                centered = (grouped - grouped.mean(dim=1, keepdim=True)).reshape(B, T)
                norm_adv = centered / (centered.std(unbiased=False) + 1e-8)
            else:
                adv_std = raw_adv.std(unbiased=False) + 1e-8
                norm_adv = (raw_adv - raw_adv.mean()) / adv_std
            weights = torch.clamp(torch.exp(norm_adv / awr_beta), max=awr_max_weight)
            w_sum = weights.sum().clamp_min(1e-6)

            ret_np, val_np = returns.cpu().numpy(), old_values.cpu().numpy()
            metrics.update(
                advantage_mean=float(raw_adv.mean().item()),
                advantage_std=float(raw_adv.std(unbiased=False).item()),
                critic_mse=float(np.mean((ret_np - val_np) ** 2)),
                critic_corr=pearson_corr(ret_np, val_np),
                critic_ev=explained_variance(ret_np, val_np),
                awr_weight_mean=float(weights.mean().item()),
                awr_weight_max=float(weights.max().item()),
                awr_weight_ess=float((weights.sum() ** 2 / (weights.square().sum() + 1e-8)).item() / (B * T)),
            )

        normalizer = float(B * T)
        awr_loss_sum = 0.0
        critic_loss_sum = 0.0
        fkl_sum = 0.0
        rkl_sum = 0.0
        ent_sum = 0.0
        max_lp_err = 0.0

        for k, st in enumerate(collection.states):
            action = collection.codes[:, k + 1]
            logp = forward_actor_logp(actor, st, temperature)
            actual_pair = logp.gather(-1, action[..., None]).squeeze(-1)
            err = (actual_pair.detach() - collection.log_prob[:, k]).abs().max().item()
            max_lp_err = max(max_lp_err, err)
            if err > 5e-5:
                raise ValueError(f'Behavior/update log-prob mismatch in AWR at step {k}: {err}')

            with torch.no_grad():
                ref_lp = forward_actor_logp(reference, st, temperature)

            nll = -actual_pair.sum(dim=1)  # [B]
            fkl = categorical_kl(ref_lp, logp)
            rkl = categorical_kl(logp, ref_lp)
            ent = categorical_entropy(logp)
            kl_pen = fkl if kl_direction == 'forward' else (rkl if kl_direction == 'reverse' else 0.5 * (fkl + rkl))

            step_loss = online_weight * ((weights[:, k] * nll).sum() / w_sum + kl_beta * kl_pen.sum() / normalizer)
            step_loss.backward()

            awr_loss_sum += float(((weights[:, k] * nll).sum() / w_sum).item())
            fkl_sum += float(fkl.mean().item()) / T
            rkl_sum += float(rkl.mean().item()) / T
            ent_sum += float(ent.mean().item()) / T

            if critic_opt is not None:
                val = forward_critic_value(critic, st)
                c_loss = huber_sum(val, returns[:, k], delta=0.5) / normalizer
                c_loss.backward()
                critic_loss_sum += float(c_loss.item())

        metrics.update(
            online_awr_loss=awr_loss_sum,
            critic_loss=critic_loss_sum,
            online_forward_kl=fkl_sum,
            online_reverse_kl=rkl_sum,
            online_entropy=ent_sum,
            likelihood_max_error=max_lp_err,
        )

    # Part 2: Expanded Diverse Demonstrations (optionally quality/advantage-weighted + Forward-KL)
    if demo_batches is not None and demo_weight > 0.0:
        demo_items = list(demo_batches)
        if not demo_items:
            raise ValueError('Empty demo_batches in update_awr_expanded')
        total_w = 0.0
        total_pairs = 0
        for item in demo_items:
            if len(item) == 3:
                _, tgt, w = item
                total_w += float(w.sum().item())
            else:
                _, tgt = item
                total_w += float(len(tgt))
            total_pairs += len(tgt)

        demo_nll_sum = 0.0
        demo_fkl_sum = 0.0
        demo_rkl_sum = 0.0
        demo_ent_sum = 0.0

        for item in demo_items:
            if len(item) == 3:
                st, tgt, w = item
                w = w.to(device).float()
            else:
                st, tgt = item
                w = torch.ones(len(tgt), device=device, dtype=torch.float32)
            st = st.detach().to(device)
            tgt = tgt.to(device)

            logp = forward_actor_logp(actor, st, temperature)
            actual = logp.gather(-1, tgt[..., None]).squeeze(-1)
            pair_nll = -actual.sum(dim=1)  # [mb]

            with torch.no_grad():
                ref_lp = forward_actor_logp(reference, st, temperature)
            fkl = categorical_kl(ref_lp, logp)
            rkl = categorical_kl(logp, ref_lp)
            ent = categorical_entropy(logp)
            kl_pen = fkl if kl_direction == 'forward' else (rkl if kl_direction == 'reverse' else 0.5 * (fkl + rkl))

            loss_d = demo_weight * ((w * pair_nll).sum() / total_w + kl_beta * kl_pen.sum() / total_pairs)
            loss_d.backward()

            demo_nll_sum += float(pair_nll.sum().item())
            demo_fkl_sum += float(fkl.sum().item())
            demo_rkl_sum += float(rkl.sum().item())
            demo_ent_sum += float(ent.sum().item())

        metrics.update(
            demo_target_pairs=total_pairs,
            demo_mean_pair_nll=demo_nll_sum / total_pairs,
            demo_forward_kl=demo_fkl_sum / total_pairs,
            demo_reverse_kl=demo_rkl_sum / total_pairs,
            demo_entropy=demo_ent_sum / total_pairs,
        )

    actor_gn = _raw_grad_norm(actor)
    torch.nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
    actor_opt.step()
    metrics['actor_grad_norm'] = actor_gn

    if critic_opt is not None and collection is not None and online_weight > 0.0:
        critic_gn = _raw_grad_norm(critic)
        torch.nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
        critic_opt.step()
        metrics['critic_grad_norm'] = critic_gn

    # Unified top-level KL/entropy fields for consistent plotting
    metrics.setdefault('forward_kl', metrics.get('online_forward_kl', metrics.get('demo_forward_kl', 0.0)))
    metrics.setdefault('reverse_kl', metrics.get('online_reverse_kl', metrics.get('demo_reverse_kl', 0.0)))
    metrics.setdefault('entropy', metrics.get('online_entropy', metrics.get('demo_entropy', 0.0)))

    if audit:
        if fingerprint(actor) == actor_before:
            raise ValueError('Actor failed to update in AWR')
        if critic_opt is not None and collection is not None and online_weight > 0.0:
            if fingerprint(critic) == critic_before:
                raise ValueError('Critic failed to update in AWR')

    return metrics


def update_dpo_or_filtered_bc(
    policy,
    reference,
    collection,
    cases: list[dict],
    actor_opt,
    *,
    mode: str = 'dpo',
    temperature: float = 1.0,
    dpo_beta: float = 5.0,
    winner_nll_weight: float = 0.0,
    kl_beta: float = 0.25,
    kl_direction: str = 'forward',
    demo_batches=None,
    demo_weight: float = 0.0,
    pair_kwargs: dict | None = None,
    max_grad_norm: float = 1.0,
    audit: bool = False,
):
    """Multi-axis quality-gated Online DPO (`mode='dpo'`) or matched Filtered Self-BC (`mode='filtered_bc'`).

    Uses exact 2-pass chain-rule gradient accumulation for DPO so VRAM stays O(1) in sequence length T
    while producing the exact mathematical gradient of -log sigmoid(beta * Delta_theta(w, l)).
    """
    if mode not in ('dpo', 'filtered_bc'):
        raise ValueError(f'Unknown mode: {mode}')

    actor = policy.gpt_head
    device = next(actor.parameters()).device
    T = len(collection.states)
    pairs, winners, pair_stats = select_quality_gated_pairs(cases, **(pair_kwargs or {}))

    if mode == 'dpo' and not pairs:
        return dict(skipped=True, pair_stats=pair_stats, dpo_loss=0.0, actor_grad_norm=0.0,
                    forward_kl=0.0, reverse_kl=0.0, entropy=0.0)
    if mode == 'filtered_bc' and not winners:
        return dict(skipped=True, pair_stats=pair_stats, filtered_bc_loss=0.0, actor_grad_norm=0.0,
                    forward_kl=0.0, reverse_kl=0.0, entropy=0.0)

    if audit:
        from scripts.benchmark_cycle_gpu import fingerprint
        actor_before = fingerprint(actor)

    actor_opt.zero_grad()
    metrics = dict(skipped=False, pair_stats=pair_stats)

    if mode == 'dpo':
        # Pass 1 (no_grad): compute exact per-trajectory sequence-mean log-ratios relative to pi_0
        unique_ids = sorted({idx for w, l, _ in pairs for idx in (w, l)})
        id_to_pos = {idx: p for p, idx in enumerate(unique_ids)}
        U = len(unique_ids)
        idx_tensor = torch.tensor(unique_ids, device=device, dtype=torch.long)

        seq_log_ratio = torch.zeros(U, device=device, dtype=torch.float32)
        with torch.no_grad():
            for k, st in enumerate(collection.states):
                sub_st = st[idx_tensor]
                act = collection.codes[idx_tensor, k + 1]
                cur_lp = forward_actor_logp(actor, sub_st, temperature).gather(-1, act[..., None]).squeeze(-1).sum(dim=1)
                ref_lp = forward_actor_logp(reference, sub_st, temperature).gather(-1, act[..., None]).squeeze(-1).sum(dim=1)
                seq_log_ratio += (cur_lp - ref_lp) / T

        # Exact DPO loss & per-trajectory scalar chain-rule coefficient on log pi_theta(a_{u,k} | s_{u,k})
        n_pairs = len(pairs)
        dpo_losses = []
        margins_lr = []
        # d(L_DPO) / d(cur_lp[u, k]) = coeff[u] / T
        traj_coeff = torch.zeros(U, device=device, dtype=torch.float32)
        win_coeff = torch.zeros(U, device=device, dtype=torch.float32)
        for w, l, _ in pairs:
            pw, pl = id_to_pos[w], id_to_pos[l]
            delta = seq_log_ratio[pw] - seq_log_ratio[pl]
            scaled = dpo_beta * delta
            loss_p = -F.logsigmoid(scaled)
            # d(-log sigmoid(beta * delta)) / d(delta) = -beta * sigmoid(-beta * delta)
            g = (-dpo_beta * torch.sigmoid(-scaled)).item() / n_pairs
            traj_coeff[pw] += g
            traj_coeff[pl] -= g
            if winner_nll_weight > 0.0:
                win_coeff[pw] -= winner_nll_weight / n_pairs
            dpo_losses.append(float(loss_p.item()))
            margins_lr.append(float(delta.item()))

        total_lp_coeff = (traj_coeff + win_coeff) / T  # [U]

        # Pass 2: accumulate exact gradient step-by-step with O(1) VRAM + Forward-KL anchor
        fkl_sum = 0.0
        rkl_sum = 0.0
        ent_sum = 0.0
        for k, st in enumerate(collection.states):
            sub_st = st[idx_tensor]
            act = collection.codes[idx_tensor, k + 1]
            logp = forward_actor_logp(actor, sub_st, temperature)
            cur_lp = logp.gather(-1, act[..., None]).squeeze(-1).sum(dim=1)
            with torch.no_grad():
                ref_lp = forward_actor_logp(reference, sub_st, temperature)
            fkl = categorical_kl(ref_lp, logp)
            rkl = categorical_kl(logp, ref_lp)
            ent = categorical_entropy(logp)
            kl_pen = fkl if kl_direction == 'forward' else (rkl if kl_direction == 'reverse' else 0.5 * (fkl + rkl))

            step_obj = (total_lp_coeff * cur_lp).sum() + kl_beta * kl_pen.mean() / T
            step_obj.backward()

            fkl_sum += float(fkl.mean().item()) / T
            rkl_sum += float(rkl.mean().item()) / T
            ent_sum += float(ent.mean().item()) / T

        metrics.update(
            dpo_loss=float(np.mean(dpo_losses)),
            dpo_log_ratio_margin=float(np.mean(margins_lr)),
            dpo_accuracy=float(np.mean([m > 0 for m in margins_lr])),
            forward_kl=fkl_sum,
            reverse_kl=rkl_sum,
            entropy=ent_sum,
        )

    else:
        # Matched Quality-Gated Filtered Self-BC (winners ONLY, no negative loser term)
        idx_tensor = torch.tensor(winners, device=device, dtype=torch.long)
        W = len(winners)
        nll_sum = 0.0
        fkl_sum = 0.0
        rkl_sum = 0.0
        ent_sum = 0.0
        for k, st in enumerate(collection.states):
            sub_st = st[idx_tensor]
            act = collection.codes[idx_tensor, k + 1]
            logp = forward_actor_logp(actor, sub_st, temperature)
            cur_lp = logp.gather(-1, act[..., None]).squeeze(-1).sum(dim=1)
            with torch.no_grad():
                ref_lp = forward_actor_logp(reference, sub_st, temperature)
            fkl = categorical_kl(ref_lp, logp)
            rkl = categorical_kl(logp, ref_lp)
            ent = categorical_entropy(logp)
            kl_pen = fkl if kl_direction == 'forward' else (rkl if kl_direction == 'reverse' else 0.5 * (fkl + rkl))

            step_loss = (-cur_lp.mean() + kl_beta * kl_pen.mean()) / T
            step_loss.backward()

            nll_sum += float((-cur_lp.mean()).item()) / T
            fkl_sum += float(fkl.mean().item()) / T
            rkl_sum += float(rkl.mean().item()) / T
            ent_sum += float(ent.mean().item()) / T

        metrics.update(
            filtered_bc_loss=nll_sum,
            forward_kl=fkl_sum,
            reverse_kl=rkl_sum,
            entropy=ent_sum,
        )

    # Optional expanded demo anchor (for DPO + Expanded Demos hybrid)
    if demo_batches is not None and demo_weight > 0.0:
        demo_items = list(demo_batches)
        total_pairs = sum(len(item[1]) for item in demo_items)
        demo_nll = 0.0
        for item in demo_items:
            st, tgt = item[0].detach().to(device), item[1].to(device)
            logp = forward_actor_logp(actor, st, temperature)
            pair_nll = -logp.gather(-1, tgt[..., None]).squeeze(-1).sum(dim=1)
            with torch.no_grad():
                ref_lp = forward_actor_logp(reference, st, temperature)
            kl_pen = categorical_kl(ref_lp, logp) if kl_direction == 'forward' else categorical_kl(logp, ref_lp)
            (demo_weight * (pair_nll.sum() + kl_beta * kl_pen.sum()) / total_pairs).backward()
            demo_nll += float(pair_nll.sum().item())
        metrics['demo_mean_pair_nll'] = demo_nll / total_pairs

    actor_gn = _raw_grad_norm(actor)
    torch.nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
    actor_opt.step()
    metrics['actor_grad_norm'] = actor_gn

    if audit and fingerprint(actor) == actor_before:
        raise ValueError(f'Actor failed to update in {mode}')

    return metrics


def sample_balanced_demo_indices(
    records: dict,
    seed: int,
    count: int,
    *,
    strategy: str = 'genre_balanced',
    oversample_genres: dict | None = None,
    quality_tau: float | None = None,
):
    """Sample demonstration target indices with genre/cluster balancing and optional beat-quality weighting.

    Returns dict[record_name -> (indices_1d, weights_1d)].
    """
    rng = np.random.default_rng(seed)
    by_genre = defaultdict(lambda: defaultdict(list))
    for name in sorted(records):
        rec = records[name]
        by_genre[rec['genre']][rec['song']].append(name)

    genres = sorted(by_genre)
    genre_weights = np.array(
        [float((oversample_genres or {}).get(g, 1.0)) for g in genres],
        dtype=np.float64,
    )
    genre_weights /= genre_weights.sum()

    counts = defaultdict(int)
    if strategy == 'genre_balanced':
        for _ in range(count):
            g = genres[int(rng.choice(len(genres), p=genre_weights))]
            songs = sorted(by_genre[g])
            song = songs[int(rng.integers(len(songs)))]
            choices = by_genre[g][song]
            counts[choices[int(rng.integers(len(choices)))]] += 1
    elif strategy == 'song_uniform':
        by_song = defaultdict(list)
        for name in sorted(records):
            by_song[records[name]['song']].append(name)
        songs = sorted(by_song)
        for _ in range(count):
            song = songs[int(rng.integers(len(songs)))]
            choices = by_song[song]
            counts[choices[int(rng.integers(len(choices)))]] += 1
    else:
        raise ValueError(f'Unknown demo sampling strategy: {strategy}')

    # Compute optional per-record beat-quality weight (normalized around mean demo F1)
    f1_vals = [float(r.get('demo_f1_100ms', 0.45)) for r in records.values()]
    mean_f1 = float(np.mean(f1_vals)) if f1_vals else 0.45

    result = {}
    for name, n in sorted(counts.items()):
        avail = int(records[name]['targets'])
        ids = rng.choice(avail, n, replace=n > avail) + 1
        if quality_tau is not None and quality_tau > 0:
            f1 = float(records[name].get('demo_f1_100ms', mean_f1))
            w = float(np.clip(math.exp((f1 - mean_f1) / quality_tau), 0.35, 2.5))
        else:
            w = 1.0
        result[name] = (ids, np.full(n, w, dtype=np.float32))
    return result
