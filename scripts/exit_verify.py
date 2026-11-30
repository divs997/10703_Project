"""ExIt Stage 2 exactness checks (CPU locally; the same script runs on the Modal T4 with --gpu semantics implied).

  1. LoRA zero-init identity: logits of the LoRA-wrapped policy equal Frozen logits (max |diff| < 1e-6).
  2. Teacher-forced log-probs == autoregressive rollout log-probs (< 1e-5), for Frozen (track_b collect, the
     released sampler) and for a randomly perturbed music_trans + LoRA + head student (CRN collector).
  3. Trainer batching == cached pi_0: at init, the batched SFT / DPO forward reproduces the frozen cache
     (per-step log-probs, < 1e-5) and Forward-KL ~ 0, for both adaptation modes.
  4. Forward-KL gradient: d KL(pi_0||pi_theta)/d logits == softmax(logits) - pi_0 (autograd vs analytic), and a
     float64 central finite-difference check of the full SFT+KL loss on LoRA / music_trans / head coordinates.
  5. Exact 2-pass DPO gradient == direct autograd of the DPO+KL loss (truncated sequence, float64).
  6. Module fingerprints after real optimizer steps: only intended parameters move; decoder/critic/reference fixed.
  7. Endpoint save -> load round trip reproduces logits exactly.

Usage: python -m scripts.exit_verify --buffer runs/expert_iteration/cpu_smoke/buffer [--out ...json] [--cpu]
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from scripts.exit_common import (
    FIRST, STARTS, Model, inject_lora, lora_parameters, param_fingerprint, save_json, step_windows,
    teacher_forced_logp, training_songs, collect_crn, gumbel_noise,
)
from scripts.exit_eval import attach_student, load_endpoint, make_runner, reference_model
from scripts.exit_train import Buffer, Trainer
from scripts.track_b_train import collect_track_b

RESULTS = {}


def record(name, value, tol, ok=None):
    ok = (value < tol) if ok is None else ok
    RESULTS[name] = dict(value=float(value), tol=tol, passed=bool(ok))
    print(f'[{"PASS" if ok else "FAIL"}] {name}: {value:.3e} (tol {tol:g})', flush=True)
    if not ok:
        raise AssertionError(name)


def new_runner(work, cpu, tag):
    d = Path(work) / tag
    d.mkdir()
    r = make_runner(d / 'out', d, cpu)
    r.load_expanded_adaptation('expanded38')
    return r


def music_of(runner, songs, stop=1208):
    pad = runner.policy.padding_size * FIRST
    return torch.stack([runner.songs[s][0][:stop + 2 * pad] for s in songs])


def perturb_(model, scale, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in list(model.music_trans.named_parameters()) + list(model.gpt_head.named_parameters()):
            p.add_(torch.randn(p.shape, generator=g).to(p.device) * scale * (p.std() + 1e-3))
        for p in lora_parameters(model.gpt_base):
            p.copy_(torch.randn(p.shape, generator=g).to(p.device) * 0.02)


def arm(adapt, objective='sft'):
    return dict(name=f'verify_{adapt}_{objective}', objective=objective, adapt=adapt, lr_head=1e-4,
                lr_music_trans=1e-4, lr_lora=1e-3, beta_kl=0.5, dpo_beta=5.0, winner_nll=0.15, units_per_batch=2,
                k_chunk=4, amp=False, lora=dict(rank=4, alpha=8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--buffer', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--steps', type=int, default=40)
    args = ap.parse_args()
    torch.set_num_threads(8)
    t0 = perf_counter()
    songs = training_songs()
    with TemporaryDirectory() as work:
        # ------------------------------------------------------------------ 1 + 2 (Frozen)
        R = new_runner(work, args.cpu, 'a')
        dev = R.device
        windows = step_windows(R.policy, 150)
        test_songs = sorted(json.loads((args.buffer / 'summary.json').read_text())['songs'])
        steps = args.steps
        music = music_of(R, [test_songs[0], test_songs[-1]])
        init = torch.tensor([STARTS[0], STARTS[1]], device=dev)
        col, _ = collect_track_b(R.policy, music, init, steps, 1.0, 123)
        p = R.policy
        frozen = Model(p.music_trans, p.gpt_base, p.gpt_head)
        tf = teacher_forced_logp(frozen, music, col.codes, windows)
        record('teacher_forced_vs_rollout_frozen', (tf - col.log_prob).abs().max().item(), 1e-5)

        ref = reference_model(R)
        tok = col.codes[:, :20]
        mw = music[:, FIRST:][:, windows[18][1]]
        before = frozen.logp(tok[:, :19], mw)
        student = attach_student(R, ref, 'repr', dict(rank=8, alpha=16, init_seed=1))
        after = student.logp(tok[:, :19], mw)
        record('lora_zero_init_identity', (after - before).abs().max().item(), 1e-6)
        record('lora_param_count', float(sum(x.numel() for x in lora_parameters(student.gpt_base))), 0, ok=True)

        # perturbed student: CRN rollout logp vs teacher forcing
        perturb_(student, 0.05, 7)
        noise = torch.from_numpy(np.stack([gumbel_noise(s, steps) for s in (11, 12)])).to(dev)
        codes, logs = collect_crn(student, ref, music, init, steps, noise, windows)
        tf2 = teacher_forced_logp(student, music, codes, windows)
        record('teacher_forced_vs_rollout_perturbed_repr', np.abs(tf2.cpu().numpy() - logs['logp_theta']).max(), 1e-5)
        tf_ref = teacher_forced_logp(ref, music, codes, windows)
        record('teacher_forced_vs_rollout_reference', np.abs(tf_ref.cpu().numpy() - logs['logp_ref']).max(), 1e-5)
        record('perturbed_student_differs', float(logs['kl_rev'].mean()), 0, ok=float(logs['kl_rev'].mean()) > 1e-4)

        # ------------------------------------------------------------------ 4a analytic KL gradient
        g = torch.Generator().manual_seed(0)
        logits = torch.randn(5, 2, 512, generator=g, dtype=torch.float64, requires_grad=True)
        lp0 = F.log_softmax(torch.randn(5, 2, 512, generator=g, dtype=torch.float64), -1)
        lpt = F.log_softmax(logits, -1)
        kl = (lp0.exp() * (lp0 - lpt)).sum()
        (grad,) = torch.autograd.grad(kl, logits)
        record('forward_kl_grad_analytic', (grad - (lpt.exp() - lp0.exp())).abs().max().item(), 1e-12)

        # ------------------------------------------------------------------ 3 + 4b + 5 + 6, per adaptation mode
        del R, ref, student, frozen, p, col, codes, logs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for adapt in ('head', 'repr'):
            Rm = new_runner(work, args.cpu, f'b_{adapt}')
            mu = music_of(Rm, songs)
            buf = Buffer(args.buffer, songs, Rm.device)
            # truncate to `steps` actions (float64 is ~1/32 speed on a T4; exactness does not depend on length)
            buf.codes, buf.dist0, buf.chosen0 = buf.codes[:, :steps + 1], buf.dist0[:, :steps], buf.chosen0[:, :steps]
            buf.steps = min(buf.steps, steps)
            tr = Trainer(Rm, arm(adapt, 'sft'), 42, buf, songs, mu, Rm.device, cpu=True)
            # 3a: float64 exact indexing: batched trainer forward == per-step teacher forcing (same precision)
            for m in (tr.ref.music_trans, tr.ref.gpt_base, tr.ref.gpt_head, tr.student.music_trans,
                      tr.student.gpt_base, tr.student.gpt_head):
                m.double()
            win = step_windows(Rm.policy, 150)
            mus = torch.stack([mu[int(buf.song[i])] for i in range(len(buf.rows))]).double()
            _, dist64 = teacher_forced_logp(tr.ref, mus, buf.codes, win, full=True)
            worst64 = 0.0
            for units in tr.sft_batches()[:12]:
                traj, ks, ru = [], [], []
                for u, (s, k) in enumerate(units):
                    for t in buf.by_song[('smc8', s)]:
                        traj += [t]
                        ks += [k]
                        ru += [u]
                tok, mw, ru_t, tgt, trj, kk = tr.gather(traj, ks, [u[0] for u in units], [u[1] for u in units], ru)
                with torch.no_grad():
                    logp, _ = tr.student_logp(tok, mw.double(), ru_t)
                worst64 = max(worst64, (logp - dist64[trj, kk]).abs().max().item())
            record(f'{adapt}: float64_batched_vs_teacher_forced_logp', worst64, 1e-9)
            for m in (tr.ref.music_trans, tr.ref.gpt_base, tr.ref.gpt_head, tr.student.music_trans,
                      tr.student.gpt_base, tr.student.gpt_head):
                m.float()
            # 3b: float32 batched forward at init == float32 pi_0 cache (tokens with p > 1e-6; KL over all)
            worst, kl_worst = 0.0, 0.0
            for units in tr.sft_batches()[:12]:
                traj, ks, ru = [], [], []
                for u, (s, k) in enumerate(units):
                    for t in buf.by_song[('smc8', s)]:
                        traj += [t]
                        ks += [k]
                        ru += [u]
                tok, mw, ru_t, tgt, trj, kk = tr.gather(traj, ks, [u[0] for u in units], [u[1] for u in units], ru)
                with torch.no_grad():
                    logp, _ = tr.student_logp(tok, mw, ru_t)
                lp0 = buf.dist0[trj, kk]
                mask = lp0 > float(np.log(1e-6))
                worst = max(worst, (logp - lp0)[mask].abs().max().item())
                kl_worst = max(kl_worst, (lp0.exp() * (lp0 - logp)).sum(-1).abs().max().item())
            record(f'{adapt}: float32_batched_logp_vs_pi0_cache_p>1e-6', worst, 1e-4)  # fp32 batch-shape rounding only (fp64 check is exact)
            record(f'{adapt}: init_forward_kl', kl_worst, 1e-6)
            # 4b: float64 finite differences of the SFT+KL loss
            st = tr.student
            mods = [st.gpt_head] + ([st.music_trans, st.gpt_base] if adapt == 'repr' else [])
            for m in mods:
                m.double()
            if adapt == 'head':
                st.music_trans.double()
                st.gpt_base.double()
            if adapt == 'repr':
                perturb_(st, 0.0, 3)           # give LoRA B non-zero values so A also gets gradient
            units = tr.sft_batches()[0][:2]
            traj, ks, ru = [], [], []
            for u, (s, k) in enumerate(units):
                for t in buf.by_song[('smc8', s)][:2]:
                    traj += [t]
                    ks += [k]
                    ru += [u]
            tok, mw, ru_t, tgt, trj, kk = tr.gather(traj, ks, [u[0] for u in units], [u[1] for u in units], ru)
            mw = mw.double()
            lp0 = buf.dist0[trj, kk].double()

            def loss_fn():
                logp, _ = tr.student_logp(tok, mw, ru_t)
                nll = -logp.gather(-1, tgt[..., None]).squeeze(-1).sum(-1)
                return (nll + 0.5 * (lp0.exp() * (lp0 - logp)).sum(-1).sum(-1)).mean()

            for p_ in tr.params:
                p_.grad = None
            loss_fn().backward()
            named = [('head', n, p_) for n, p_ in st.gpt_head.named_parameters()]
            if adapt == 'repr':
                named += [('music_trans', n, p_) for n, p_ in st.music_trans.named_parameters()]
                named += [('lora', n, p_) for n, p_ in st.gpt_base.named_parameters() if 'lora_' in n]
            rng = np.random.default_rng(0)
            fd_err = 0.0
            for group in sorted({x[0] for x in named}):
                cands = [x for x in named if x[0] == group and x[2].grad is not None and x[2].grad.abs().max() > 1e-6]  # skip analytically-zero grads (e.g. key bias)
                for _ in range(3):
                    _, n, p_ = cands[rng.integers(len(cands))]
                    flat = p_.grad.view(-1)
                    i = int(torch.argmax(flat.abs() * torch.rand(flat.shape, dtype=flat.dtype, device=flat.device)))
                    eps = 1e-6
                    with torch.no_grad():
                        p_.view(-1)[i] += eps
                        lp_ = float(loss_fn())
                        p_.view(-1)[i] -= 2 * eps
                        lm_ = float(loss_fn())
                        p_.view(-1)[i] += eps
                    fd = (lp_ - lm_) / (2 * eps)
                    an = float(flat[i])
                    err = abs(fd - an) / max(1e-8, abs(fd) + abs(an))
                    print(f'    fd {group}:{n}[{i}] fd={fd:.6e} autograd={an:.6e} rel={err:.2e}', flush=True)
                    fd_err = max(fd_err, err)
            record(f'{adapt}: sft_kl_finite_difference_rel_err', fd_err, 1e-4)
            # 5: exact 2-pass DPO gradient vs direct autograd (float64, truncated to 12 steps: the direct graph
            #    holds every step's activations, which does not fit a T4 in float64 at 40 steps)
            n5 = min(tr.buf.steps, 12)
            tr.buf.codes, tr.buf.dist0, tr.buf.chosen0 = tr.buf.codes[:, :n5 + 1], tr.buf.dist0[:, :n5], tr.buf.chosen0[:, :n5]
            tr.buf.steps = n5
            tr.arm.update(objective='dpo', k_chunk=4)
            group = tr.dpo_groups()[0][:1]
            for p_ in tr.params:
                p_.grad = None
            tr.buf.dist0 = tr.buf.dist0.double()
            tr.buf.chosen0 = tr.buf.chosen0.double()
            tr.cond = tr.cond.double()
            # replicate dpo_epoch's gradient on one group without stepping
            g2p = _dpo_two_pass_grad(tr, group)
            for p_ in tr.params:
                p_.grad = None
            g_direct = _dpo_direct_grad(tr, group)
            # global relative error (per-tensor ratios are ill-posed for analytically-zero grads such as key biases)
            rel = max((a - b).abs().max().item() for a, b in zip(g2p, g_direct)) / \
                max(b.abs().max().item() for b in g_direct)
            record(f'{adapt}: dpo_two_pass_vs_direct_grad_rel', rel, 1e-8)
            # 6: real optimizer steps (float32) -> fingerprints
            for m in (st.music_trans, st.gpt_base, st.gpt_head):
                m.float()
            tr.buf.dist0 = tr.buf.dist0.float()
            tr.buf.chosen0 = tr.buf.chosen0.float()
            tr.cond = tr.cond.float()
            tr.arm.update(objective='sft')
            from scripts import benchmark_cycle_gpu as runtime
            dec, cri = runtime.fingerprint(Rm.decoder), runtime.fingerprint(Rm.critic)
            tr.sft_epoch(max_batches=3)
            tr.dpo_epoch(max_batches=1)
            au = tr.audit()
            ok = au['reference_unchanged'] and au['gpt_base_frozen_unchanged'] and au['head_moved'] and \
                au['music_trans_moved'] == (adapt == 'repr') and runtime.fingerprint(Rm.decoder) == dec and \
                runtime.fingerprint(Rm.critic) == cri
            record(f'{adapt}: only_intended_params_move', 0.0, 0, ok=ok)
            RESULTS[f'{adapt}: audit'] = au
            # 7: endpoint round trip
            blob = tr.endpoint_blob(1)
            path = Path(work) / f'{adapt}.pt'
            torch.save(blob, str(path))
            Rl = new_runner(work, args.cpu, f'c_{adapt}')
            st2, ref2, _ = load_endpoint(Rl, path, Rl.device)
            units = tr.sft_batches()[0][:2]          # rebuilt from the (truncated) buffer used in checks 5-6
            traj, ks, ru = [], [], []
            for u, (s, k) in enumerate(units):
                for t in buf.by_song[('smc8', s)][:2]:
                    traj += [t]
                    ks += [k]
                    ru += [u]
            tok, mw, ru_t, tgt, trj, kk = tr.gather(traj, ks, [u[0] for u in units], [u[1] for u in units], ru)
            with torch.no_grad():
                a = st.logp(tok, mw.float(), ru_t)
                b = st2.logp(tok, mw.float(), ru_t)
                c = ref2.logp(tok, mw.float(), ru_t)
            record(f'{adapt}: endpoint_roundtrip', (a - b).abs().max().item(), 1e-6)
            m0 = buf.dist0[trj, kk] > float(np.log(1e-6))
            record(f'{adapt}: endpoint_reference_is_frozen_p>1e-6', (c - buf.dist0[trj, kk])[m0].abs().max().item(), 1e-4)
            del Rm, Rl, tr, buf, st, st2, ref2, blob
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    RESULTS['seconds'] = perf_counter() - t0
    RESULTS['torch'] = str(torch.__version__)
    if args.out:
        save_json(args.out, RESULTS)
    print('ALL CHECKS PASSED', flush=True)


def _dpo_two_pass_grad(tr, pairs):
    """Run exactly the gradient part of Trainer.dpo_epoch for one group and return the accumulated grads."""
    beta, w_nll, beta_kl = float(tr.arm['dpo_beta']), float(tr.arm['winner_nll']), float(tr.arm['beta_kl'])
    saved = tr.step
    grads = {}

    def capture():
        grads['g'] = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in tr.params]
        tr.opt.zero_grad()
        return 0.0
    tr.step = capture
    real = tr.dpo_groups

    tr.dpo_groups = lambda max_batches=0: [pairs]
    try:
        tr.dpo_epoch()
    finally:
        tr.step, tr.dpo_groups = saved, real
    del beta, w_nll, beta_kl
    return grads['g']


def _dpo_direct_grad(tr, pairs):
    beta, w_nll, beta_kl = float(tr.arm['dpo_beta']), float(tr.arm['winner_nll']), float(tr.arm['beta_kl'])
    trajs = [w for w, _ in pairs] + [l for _, l in pairs]
    n, P, T = len(trajs), len(pairs), float(tr.buf.steps)
    s = int(tr.buf.song[trajs[0]])
    seq = 0.0
    kl_sum = 0.0
    lps = []
    for k in range(tr.buf.steps):
        tok, mw, ru, tgt, trj, kk = tr.gather(trajs, [k] * n, [s], [k], [0] * n)
        logp, _ = tr.student_logp(tok, mw.double(), ru)
        lps.append(logp.gather(-1, tgt[..., None]).squeeze(-1).sum(-1))
        lp0 = tr.buf.dist0[trj, kk]
        kl_sum = kl_sum + (lp0.exp() * (lp0 - logp)).sum()
    seq = torch.stack(lps, 1).sum(1)
    ref = tr.buf.chosen0[torch.tensor(trajs, device=tr.device)].sum(dim=(1, 2))
    ratio = (seq - ref) / T
    delta = ratio[:P] - ratio[P:]
    loss = -F.logsigmoid(beta * delta).mean() - w_nll * (seq[:P] / T).mean() + beta_kl * kl_sum / (T * n)
    grads = torch.autograd.grad(loss, tr.params, allow_unused=True)
    return [g if g is not None else torch.zeros_like(p) for g, p in zip(grads, tr.params)]


if __name__ == '__main__':
    main()
