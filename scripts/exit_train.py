"""ExIt Stage 3: distill the cached SMC-8 expert buffer into a single-pass N=1 policy.

Objectives (cfg arm `objective`):
  sft : L = E_(s,a*)~SMC winners [ -log pi_theta(a*|s) + beta_kl * KL(pi_0(.|s) || pi_theta(.|s)) ]
  dpo : L = E_pairs [ -log sigmoid(beta * Delta) ] + w_nll * NLL(winner) + beta_kl * E_(winner+loser states) KL(pi_0||pi_theta)
        Delta = mean_k[log pi_theta(a_w) - log pi_0(a_w)] - mean_k[log pi_theta(a_l) - log pi_0(a_l)],
        pairs = (SMC-8 winner, Frozen N=1) on the same (song, start, run); exact 2-pass chain rule (as Track B).
Adaptation (cfg arm `adapt`):
  head : gpt_head only (music_trans, gpt_base frozen; their state is computed without grad)
  repr : gpt_head + full music_trans + zero-init LoRA on gpt_base Linear layers (base weights frozen)
Log-probs are always the exact per-step teacher-forced forward used by rollouts. pi_0 log-probs come from the
frozen cache written by exit_buffer (exact even when music_trans / gpt_base move). VQ-VAE decoder is never touched.
All modules stay in eval mode (dropout off) so training log-probs equal rollout log-probs.

Usage: python -m scripts.exit_train <config.json> <out_root> <arm> <seed> [--cpu] [--epochs N] [--max-batches N]
Python 3.8 / PyTorch 1.6 compatible.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from scripts.exit_common import (
    FIRST, ROOT, STARTS, VAL_SONGS, lora_parameters, lora_state, param_fingerprint, save_json, training_songs,
)
from scripts.exit_eval import Evaluator, attach_student, make_runner, reference_model, summarize_rows
from scripts.midpoint_actor_critic import last_logits

BLOCK = 28
VOCAB = 512


def autocast(enabled):
    return torch.cuda.amp.autocast(enabled=enabled)


class Buffer:
    def __init__(self, bdir: Path, songs, device, kinds=('smc8', 'frozen_n1')):
        rows = json.loads((bdir / 'buffer.json').read_text())
        cache = torch.load(str(bdir / 'pi0_cache.pt'), map_location='cpu')
        keys = [tuple(k) for k in cache['keys']]
        if keys != [(r['kind'], r['song'], r['start'], r['run']) for r in rows]:
            raise ValueError('pi0 cache order differs from buffer rows')
        keep = [i for i, r in enumerate(rows) if r['kind'] in kinds and r['song'] in songs]
        self.rows = [rows[i] for i in keep]
        sidx = {s: i for i, s in enumerate(songs)}
        self.codes = torch.tensor([[STARTS[r['start']]] + r['codes'] for r in self.rows], device=device).long()
        self.steps = self.codes.shape[1] - 1
        self.song = torch.tensor([sidx[r['song']] for r in self.rows], device=device)
        self.kind = [r['kind'] for r in self.rows]
        keep_t = torch.tensor(keep)
        self.dist0 = cache['dist'].index_select(0, keep_t).float().to(device)        # [N,steps,2,V] log pi_0
        self.chosen0 = cache['chosen'].index_select(0, keep_t).float().to(device)    # [N,steps,2]
        self.by_song = {}
        for i, r in enumerate(self.rows):
            self.by_song.setdefault((r['kind'], sidx[r['song']]), []).append(i)
        self.pairs = {}
        for i, r in enumerate(self.rows):
            self.pairs.setdefault((r['song'], r['start'], r['run']), {})[r['kind']] = i


class Trainer:
    def __init__(self, runner, arm, seed, buffer, songs, music_u, device, cpu):
        self.arm, self.seed, self.buf, self.device = arm, int(seed), buffer, device
        self.T = float(arm.get('temperature', 1.0))
        self.ref = reference_model(runner, self.T)
        self.ref_fp = {k: param_fingerprint(getattr(self.ref, k)) for k in ('music_trans', 'gpt_base', 'gpt_head')}
        self.adapt = arm['adapt']
        lora_cfg = dict(arm.get('lora', {}), init_seed=self.seed)
        self.lora_cfg = lora_cfg if self.adapt == 'repr' else None
        self.student = attach_student(runner, self.ref, self.adapt, lora_cfg, self.T)
        for m in (self.student.music_trans, self.student.gpt_base, self.student.gpt_head):
            m.eval()
        groups = [dict(params=list(self.student.gpt_head.parameters()), lr=float(arm['lr_head']))]
        if self.adapt == 'repr':
            groups.append(dict(params=list(self.student.music_trans.parameters()), lr=float(arm['lr_music_trans'])))
            groups.append(dict(params=lora_parameters(self.student.gpt_base), lr=float(arm['lr_lora'])))
        for g in groups:
            for p in g['params']:
                p.requires_grad_(True)
            g['base_lr'] = g['lr']
        self.params = [p for g in groups for p in g['params']]
        self.n_trainable = int(sum(p.numel() for p in self.params))
        self.opt = torch.optim.Adam(groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        self.amp = bool(arm.get('amp', True)) and not cpu
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
        self.cond = music_u[:, FIRST:]                                   # [S, T, 55]
        self.songs = songs
        self.warmup = int(arm.get('warmup_steps', 50))
        self.updates = 0
        self.rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)

    # ------------------------------------------------------------------ batching
    @staticmethod
    def left_of(k):
        return max(0, k + 1 - BLOCK)

    def gather(self, traj, ks, units_s, units_k, row_unit):
        """traj,ks: [B] rows; units_*: [U] music windows; all rows share one context length L."""
        L = ks[0] + 1 - self.left_of(ks[0])
        left = torch.tensor([self.left_of(k) for k in ks], device=self.device)
        kk = torch.tensor(ks, device=self.device)
        tr = torch.tensor(traj, device=self.device)
        pos = left[:, None] + torch.arange(L, device=self.device)[None]
        tok = self.buf.codes[tr[:, None], pos]                                       # [B,L,2]
        tgt = self.buf.codes[tr, kk + 1]                                             # [B,2]
        W = (L + 10) * 8
        ul = torch.tensor([self.left_of(k) * 8 for k in units_k], device=self.device)
        fpos = ul[:, None] + torch.arange(W, device=self.device)[None]
        us = torch.tensor(units_s, device=self.device)
        mw = self.cond[us[:, None], fpos]                                            # [U,W,55]
        ru = torch.tensor(row_unit, device=self.device)
        return tok, mw, ru, tgt, tr, kk

    def student_logp(self, tok, mw, ru, state=None):
        with autocast(self.amp):
            if state is None:
                if self.adapt == 'head':
                    with torch.no_grad():
                        state = self.student.state(tok, mw, ru)
                else:
                    state = self.student.state(tok, mw, ru)
            logits = last_logits(self.student.gpt_head, state)
        if logits.dtype == torch.float16:
            logits = logits.float()
        return F.log_softmax(logits / self.T, dim=-1), state

    def lr_scale(self):
        return min(1.0, (self.updates + 1) / max(1, self.warmup))

    def step(self):
        for g in self.opt.param_groups:
            g['lr'] = g['base_lr'] * self.lr_scale()
        self.scaler.unscale_(self.opt)
        gn = torch.nn.utils.clip_grad_norm_(self.params, float(self.arm.get('max_grad_norm', 1.0)))
        self.scaler.step(self.opt)
        self.scaler.update()
        self.opt.zero_grad()
        self.updates += 1
        return float(gn)

    # ------------------------------------------------------------------ SFT + KL
    def sft_batches(self, max_batches=0):
        U = int(self.arm.get('units_per_batch', 8))
        S, steps = len(self.songs), self.buf.steps
        by_L = {}
        for s in range(S):
            if not self.buf.by_song.get(('smc8', s)):
                continue
            for k in range(steps):
                by_L.setdefault(k + 1 - self.left_of(k), []).append((s, k))
        batches = []
        for L, units in by_L.items():
            order = self.rng.permutation(len(units))
            for i in range(0, len(units), U):
                batches.append([units[j] for j in order[i:i + U]])
        batches = [batches[i] for i in self.rng.permutation(len(batches))]
        return batches[:max_batches] if max_batches else batches

    def sft_epoch(self, max_batches=0):
        beta = float(self.arm['beta_kl'])
        stats = dict(nll=[], kl=[], gn=[], acc=[])
        t0 = perf_counter()
        for units in self.sft_batches(max_batches):
            traj, ks, row_unit = [], [], []
            for u, (s, k) in enumerate(units):
                for t in self.buf.by_song[('smc8', s)]:
                    traj.append(t)
                    ks.append(k)
                    row_unit.append(u)
            tok, mw, ru, tgt, tr, kk = self.gather(traj, ks, [u[0] for u in units], [u[1] for u in units], row_unit)
            logp, _ = self.student_logp(tok, mw, ru)
            lp0 = self.buf.dist0[tr, kk]                                             # [B,2,V]
            nll = -logp.gather(-1, tgt[..., None]).squeeze(-1).sum(-1)
            kl = (lp0.exp() * (lp0 - logp)).sum(-1).sum(-1)
            loss = (nll + beta * kl).mean()
            self.scaler.scale(loss).backward()
            stats['gn'].append(self.step())
            stats['nll'].append(float(nll.mean()))
            stats['kl'].append(float(kl.mean()))
            stats['acc'].append(float((logp.argmax(-1) == tgt).float().mean()))
        out = {k: float(np.mean(v)) for k, v in stats.items()}
        out.update(batches=len(stats['nll']), seconds=perf_counter() - t0, updates=self.updates)
        return out

    # ------------------------------------------------------------------ DPO + KL (exact 2-pass)
    def dpo_groups(self, max_batches=0):
        by = {}
        for (song, start, run), d in self.buf.pairs.items():
            if 'smc8' in d and 'frozen_n1' in d:
                key = (song, start) if self.arm.get('dpo_group', 'song_start') == 'song_start' else (song,)
                by.setdefault(key, []).append((d['smc8'], d['frozen_n1']))
        keys = sorted(by)
        groups = [by[keys[i]] for i in self.rng.permutation(len(keys))]
        return groups[:max_batches] if max_batches else groups

    def k_chunks(self, size):
        steps = self.buf.steps
        chunks = [[k] for k in range(min(BLOCK - 1, steps))]
        rest = list(range(BLOCK - 1, steps))
        chunks += [rest[i:i + size] for i in range(0, len(rest), size)]
        return chunks

    def dpo_epoch(self, max_batches=0):
        beta, w_nll, beta_kl = float(self.arm['dpo_beta']), float(self.arm.get('winner_nll', 0.0)), float(self.arm['beta_kl'])
        T = float(self.buf.steps)
        chunks = self.k_chunks(int(self.arm.get('k_chunk', 8)))
        stats = dict(loss=[], acc=[], margin=[], kl=[], gn=[], nll_w=[])
        t0 = perf_counter()
        for pairs in self.dpo_groups(max_batches):
            trajs = [w for w, _ in pairs] + [l for _, l in pairs]
            n = len(trajs)
            s = int(self.buf.song[trajs[0]])
            assert all(int(self.buf.song[t]) == s for t in trajs)
            # pass 1: current sequence log-likelihoods (no grad); head arms cache the frozen base state
            seq = None
            states = []
            for ch in chunks:
                traj = [t for k in ch for t in trajs]
                ks = [k for k in ch for _ in trajs]
                ru = [u for u, _ in enumerate(ch) for _ in trajs]
                tok, mw, ru_t, tgt, tr, kk = self.gather(traj, ks, [s] * len(ch), ch, ru)
                with torch.no_grad():
                    logp, st = self.student_logp(tok, mw, ru_t)
                states.append(st.detach() if self.adapt == 'head' else None)
                lp = logp.gather(-1, tgt[..., None]).squeeze(-1).sum(-1).view(len(ch), n)
                seq = lp.sum(0) if seq is None else seq + lp.sum(0)
            ref = self.buf.chosen0[torch.tensor(trajs, device=self.device)].sum(dim=(1, 2))
            ratio = (seq - ref) / T
            P = len(pairs)
            delta = ratio[:P] - ratio[P:]
            sig = torch.sigmoid(-beta * delta)
            coef = torch.zeros(n, device=self.device, dtype=seq.dtype)
            coef[:P] = (-beta * sig - w_nll) / (T * P)
            coef[P:] = (beta * sig) / (T * P)
            # pass 2: exact gradient accumulation
            kl_tot = 0.0
            for ci, ch in enumerate(chunks):
                traj = [t for k in ch for t in trajs]
                ks = [k for k in ch for _ in trajs]
                ru = [u for u, _ in enumerate(ch) for _ in trajs]
                tok, mw, ru_t, tgt, tr, kk = self.gather(traj, ks, [s] * len(ch), ch, ru)
                logp, _ = self.student_logp(tok, mw, ru_t, state=states[ci])
                lp = logp.gather(-1, tgt[..., None]).squeeze(-1).sum(-1)              # [len(ch)*n]
                lp0 = self.buf.dist0[tr, kk]
                kl = (lp0.exp() * (lp0 - logp)).sum(-1).sum(-1)
                obj = (coef.repeat(len(ch)) * lp).sum() + beta_kl * kl.sum() / (T * n)
                self.scaler.scale(obj).backward()
                kl_tot += float(kl.sum()) / (T * n)
            stats['gn'].append(self.step())
            stats['loss'].append(float(-F.logsigmoid(beta * delta).mean()))
            stats['acc'].append(float((delta > 0).float().mean()))
            stats['margin'].append(float(delta.mean()))
            stats['kl'].append(kl_tot)
            stats['nll_w'].append(float(-seq[:P].mean() / T))
        out = {k: float(np.mean(v)) for k, v in stats.items()}
        out.update(batches=len(stats['loss']), seconds=perf_counter() - t0, updates=self.updates)
        return out

    # ------------------------------------------------------------------ checkpoint
    def endpoint_blob(self, epoch):
        st = self.student
        return dict(
            adapt=self.adapt, arm=self.arm.get('name'), seed=self.seed, epoch=int(epoch), lora_cfg=self.lora_cfg,
            head={k: v.detach().cpu().clone() for k, v in st.gpt_head.state_dict().items()},
            music_trans=({k: v.detach().cpu().clone() for k, v in st.music_trans.state_dict().items()}
                         if self.adapt == 'repr' else None),
            lora=lora_state(st.gpt_base) if self.adapt == 'repr' else None,
            fingerprints=dict(gpt_base_frozen=param_fingerprint(st.gpt_base), ref=self.ref_fp),
        )

    def audit(self):
        """Only intended parameters moved: frozen reference untouched, gpt_base base weights untouched."""
        now = {k: param_fingerprint(getattr(self.ref, k)) for k in self.ref_fp}
        out = dict(reference_unchanged=now == self.ref_fp,
                   gpt_base_frozen_unchanged=param_fingerprint(self.student.gpt_base) == self.ref_fp['gpt_base'],
                   head_moved=param_fingerprint(self.student.gpt_head) != self.ref_fp['gpt_head'],
                   music_trans_moved=param_fingerprint(self.student.music_trans) != self.ref_fp['music_trans'])
        if self.adapt == 'head':
            out['music_trans_is_reference'] = self.student.music_trans is self.ref.music_trans
        if not (out['reference_unchanged'] and out['gpt_base_frozen_unchanged']):
            raise ValueError(f'Unintended parameter change: {out}')
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('config', type=Path)
    ap.add_argument('out_root', type=Path)
    ap.add_argument('arm')
    ap.add_argument('seed', type=int)
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--epochs', type=int, default=0)
    ap.add_argument('--max-batches', type=int, default=0)
    ap.add_argument('--eval-limit-songs', type=int, default=0)
    ap.add_argument('--eval-steps', type=int, default=0)
    ap.add_argument('--buffer', type=Path, default=None)
    ap.add_argument('--skip-eval', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(8 if args.cpu else 2)
    cfg = json.loads(args.config.read_text())
    arm = dict(cfg['arms'][args.arm], name=args.arm)
    out = args.out_root / f'{args.arm}-{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists():
        raise ValueError(f'Run already complete: {out}')
    bdir = args.buffer or Path(cfg['buffer_dir'])
    if not bdir.is_absolute():
        bdir = (Path('/vol') / bdir) if Path('/vol/runs').exists() else (ROOT / bdir)
    t_all = perf_counter()
    with TemporaryDirectory() as work:
        runner = make_runner(out, Path(work), args.cpu)
        from scripts import benchmark_cycle_gpu as runtime
        dec_fp, critic_fp = runtime.fingerprint(runner.decoder), runtime.fingerprint(runner.critic)
        runner.load_expanded_adaptation('expanded38')
        songs = training_songs()
        pad = runner.policy.padding_size * FIRST
        music_u = torch.stack([runner.songs[s][0][:1208 + 2 * pad] for s in songs])
        buf = Buffer(bdir, songs, runner.device)
        trainer = Trainer(runner, arm, args.seed, buf, songs, music_u, runner.device, args.cpu)
        print(f'[{args.arm}-{args.seed}] adapt={trainer.adapt} objective={arm["objective"]} trainable='
              f'{trainer.n_trainable:,} amp={trainer.amp} buffer={len(buf.rows)} traj x {buf.steps} steps', flush=True)
        ev = Evaluator(runner, trainer.student, trainer.ref, noise_base=cfg['noise_base'], batch=int(cfg.get('eval_batch', 32)))
        val_songs = VAL_SONGS[:args.eval_limit_songs] if args.eval_limit_songs else VAL_SONGS
        log = dict(arm=arm, seed=args.seed, trainable=trainer.n_trainable, epochs=[])
        epochs = args.epochs or int(arm['epochs'])
        eval_epochs = set(arm.get('eval_epochs', list(range(1, epochs + 1))))
        for epoch in range(1, epochs + 1):
            if arm['objective'] == 'sft':
                st = trainer.sft_epoch(args.max_batches)
            else:
                st = trainer.dpo_epoch(args.max_batches)
            st['epoch'] = epoch
            st['audit'] = trainer.audit()
            print(f'[{args.arm}-{args.seed}] epoch {epoch}: ' + ' '.join(
                f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in st.items() if k != 'audit'), flush=True)
            torch.save(trainer.endpoint_blob(epoch), str(out / f'endpoint_e{epoch}.pt'))
            if epoch in eval_epochs and not args.skip_eval:
                edir = out / f'val_e{epoch}'
                t0 = perf_counter()
                res = {}
                for cond in cfg['val_conditions']:
                    rows, _ = ev.run_condition(cond, val_songs, edir, steps_override=args.eval_steps or None)
                    res[cond['name']] = summarize_rows(rows)
                tf = ev.teacher_forced(val_songs)
                res['val_human_nll_delta'] = float((tf['nll_theta'] - tf['nll_ref']).sum(-1).mean())
                st['val'] = res
                st['val_seconds'] = perf_counter() - t0
            log['epochs'].append(st)
            save_json(out / 'train_log.json', log)
        if runtime.fingerprint(runner.decoder) != dec_fp or runtime.fingerprint(runner.critic) != critic_fp:
            raise ValueError('Decoder or critic changed during training')
        save_json(out / 'complete.json', dict(seconds=perf_counter() - t_all, device=str(runner.device),
                                              torch=str(torch.__version__), updates=trainer.updates))


if __name__ == '__main__':
    main()
