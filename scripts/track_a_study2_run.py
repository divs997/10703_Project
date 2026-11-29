"""Study2 worker: smoke, PPO/GRPO training on the 38-song pool, and locked evaluation.

Stages
  smoke             frozen validation panels (+ hash check vs study1) and 2 training rounds
  <arm>-<seed>      full training run, actor.pt, both validation panels
  locked            frozen + locked arm (both seeds) on validation, reserved_test, finedance4, finedance12
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from scripts import benchmark_cycle_gpu as runtime
from scripts.beat_metrics import score_motion
from scripts.midpoint_actor_critic import collect, last_logits
from scripts.run_bc_pilot import CONFIG, ROOT, digest
from scripts.run_midpoint_beats_gpu import save_json
from scripts.track_a_run import Study, tokens
from scripts.track_a_study2_objective import frame_rewards, group_advantages, ppo_terms, reward_to_go

STUDY2 = ROOT/os.environ.get('TRACK_A_STUDY2_CONFIG', 'configs/track_a_study2.json')
CODE = ('track_a_study2_objective.py', 'track_a_study2_run.py', 'midpoint_actor_critic.py',
        'beat_metrics.py', 'run_bc_pilot.py', 'track_a_run.py')


def read(path):
    return json.loads(Path(path).read_text())


def lock_file():
    return ROOT/'configs/track_a_locked_study2.json'


class Study2(Study):
    # ------------------------------------------------------------------ data
    def load_pool(self):
        cfg = self.cfg
        manifest = read(ROOT/cfg['training_pool']['manifest'])
        held = set(self.split['validation']) | set(self.split['reserved_test'])
        pad = self.policy.padding_size*self.first
        self.songs, self.genre = {}, {}
        for row in sorted(manifest['records'], key=lambda r: r['record']):
            song = row['song']
            if song in held:
                raise ValueError('Training pool overlaps a held-out song: '+song)
            if song in self.songs or not row['rl_eligible'] or row['frames'] < self.stop+2:
                continue
            path = ROOT/row['artifact']
            if digest(path) != row['sha256']:
                raise ValueError('Training input changed: '+str(path))
            with np.load(path, allow_pickle=False) as data:
                native = data['music']
            music = np.pad(np.concatenate((native, native[-1:])), ((pad, pad), (0, 0)))
            self.songs[song] = (torch.from_numpy(music[:self.stop+2*pad]).to(self.device), native[:, 53])
            self.genre[song] = row['genre']
        pool = cfg['training_pool']
        assert len(self.songs) == pool['songs'] and len(set(self.genre.values())) == pool['genres']

    def load_finedance4(self):
        self.songs = {}
        base = ROOT/'runs/track_a/external'
        pad = self.policy.padding_size*self.first
        manifest = read(base/'manifest.json')
        for s in self.cfg['finedance']['performance_ids']:
            path = base/(s+'.npy')
            assert digest(path) == manifest[s]['feature_sha256']
            native = np.load(path)
            assert native.shape[0] >= self.stop and native.shape[1] == 55
            padded = np.pad(np.concatenate((native, native[-1:])), ((pad, pad), (0, 0)))
            self.songs[s] = (torch.from_numpy(padded[:self.stop+2*pad]).to(self.device), native[:, 53])
        return self.first, self.stop

    def load_finedance12(self):
        self.songs = {}
        manifest = read(ROOT/self.cfg['finedance12_manifest'])
        pad = self.policy.padding_size*self.first
        first, stop = manifest['scored_frames']
        for row in sorted(manifest['records'], key=lambda r: r['song']):
            path = ROOT/row['artifact']
            if digest(path) != row['sha256']:
                raise ValueError('FineDance-12 input changed: '+str(path))
            with np.load(path, allow_pickle=False) as data:
                native = data['music']
            music = np.pad(np.concatenate((native, native[-1:])), ((pad, pad), (0, 0)))
            self.songs[row['song']] = (torch.from_numpy(music[:stop+2*pad]).to(self.device), native[:, 53])
        assert len(self.songs) == 12
        return first, stop

    def schedule(self, seed, rounds):
        """Genre-stratified condition schedule; every round has distinct genres."""
        rng = np.random.RandomState(1000+seed)
        by_genre = defaultdict(list)
        for song in sorted(self.songs):
            by_genre[self.genre[song]].append(song)
        genres = sorted(by_genre)
        queues = {g: [] for g in genres}
        toggle = {s: int(rng.randint(2)) for s in sorted(self.songs)}
        deck, out = [], []
        per_round = self.cfg['conditions_per_round']
        for _ in range(rounds):
            chosen, deferred = [], []
            while len(chosen) < per_round:
                if not deck:
                    deck = [genres[i] for i in rng.permutation(len(genres))]
                g = deck.pop(0)
                if g in chosen:
                    deferred.append(g)
                    continue
                chosen.append(g)
            deck = deferred+deck
            conds = []
            for g in chosen:
                if not queues[g]:
                    queues[g] = [by_genre[g][i] for i in rng.permutation(len(by_genre[g]))]
                song = queues[g].pop(0)
                conds.append((song, toggle[song] % 2))
                toggle[song] += 1
            out.append(conds)
        return out

    # ------------------------------------------------------------ generation
    def generate_any(self, batch, seed, first, stop):
        steps = (stop-first)//self.first
        music = torch.stack([self.songs[s][0] for s, _, _ in batch])
        initial = torch.tensor([self.starts[i] for _, i, _ in batch], device=self.device)
        sample = collect(self.policy, music, initial, steps, self.temperature, seed, False, False)
        with torch.no_grad():
            raw = self.decoder.decode(([sample.codes[:, :, 0].contiguous()],
                                       [sample.codes[:, :, 1].contiguous()])).cpu().numpy()
        if raw.shape != (len(batch), stop, 72) or not torch.equal(sample.codes[:, 0], initial):
            raise ValueError('Decoded support or prefix differs from protocol')
        codes = sample.codes.cpu().numpy()
        rows = []
        for i, (song, start, draw) in enumerate(batch):
            row = score_motion(raw[i], self.songs[song][1], first, stop, full=True)
            row.update(song=song, start=start, draw=draw, generated_actions=steps,
                       code_sha256=hashlib.sha256(codes[i, 1:].tobytes()).hexdigest(), **tokens(codes[i, 1:]))
            rows.append(row)
        return raw, rows

    def evaluate(self, panel, policy, keep=()):
        seed = self.protocol['evaluation_seed']
        if panel in ('validation', 'validation_alt', 'reserved_test'):
            self.load_panel('validation' if panel == 'validation_alt' else panel)
            first, stop = self.first, self.stop
            seed = self.cfg['validation_panels'].get(panel, seed)
        elif panel == 'finedance':
            first, stop = self.load_finedance4()
        elif panel == 'finedance12':
            first, stop = self.load_finedance12()
        else:
            raise ValueError(panel)
        cases = list(product(sorted(self.songs), range(len(self.starts)), range(self.protocol['draws'])))
        rows = []
        for i in range(0, len(cases), self.protocol['batch']):
            batch = cases[i:i+self.protocol['batch']]
            raw, batch_rows = self.generate_any(batch, seed+i, first, stop)
            for j, (s, st, d) in enumerate(batch):
                if s in keep and st == d == 0:
                    np.save(self.output/(panel+'_'+s+'_'+policy+'.npy'), raw[j])
            rows.extend(batch_rows)
        save_json(self.output/(panel+'_'+policy+'.json'), rows)
        f1 = np.mean([r['f1_100ms'] for r in rows])
        print('eval', panel, policy, 'f1_100 %.4f' % f1, flush=True)
        return rows

    # -------------------------------------------------------------- training
    def ppo_round(self, step, seed, conds, arm, ref, opt, actions, smoke):
        cfg, ppo = self.cfg, self.cfg['ppo']
        size = cfg['group_size']
        started = perf_counter()
        panel = [(song, start, d) for song, start in conds for d in range(size)]
        music = torch.stack([self.songs[s][0] for s, _, _ in panel])
        prefix = torch.tensor([self.starts[i] for _, i, _ in panel], device=self.device)
        stop = self.first*(actions+1)
        sample = collect(self.policy, music, prefix, actions, self.temperature, seed*10000+step, True)
        t_collect = perf_counter()-started
        codes = sample.codes
        with torch.no_grad():
            raw = self.decoder.decode(([codes[:, :, 0].contiguous()], [codes[:, :, 1].contiguous()])).cpu().numpy()
        rows, togo = [], []
        for v, (song, _, _) in zip(raw, panel):
            row, inc = frame_rewards(v, self.songs[song][1], self.first, stop, cfg)
            rows.append(row)
            togo.append(reward_to_go(inc, self.first, actions, cfg['decoder_receptive_frames'], cfg['event_context_frames']))
        togo = np.stack(togo)
        assert np.allclose(togo[:, 0], [r['reward'] for r in rows])
        bonus = np.zeros(len(rows))
        if arm.get('diversity_bonus', 0):
            # Group-relative diversity: mean speed-signature distance to the other draws of the
            # same condition (the training-set analogue of speed_distance), booked at the last
            # frame so every action of the trajectory is credited with it.
            sig = np.asarray([r['speed_signature'] for r in rows])
            for g0 in range(0, len(rows), size):
                block = sig[g0:g0+size]
                dist = np.linalg.norm(block[:, None]-block[None], axis=-1)
                bonus[g0:g0+size] = arm['diversity_bonus']*dist.sum(1)/(size-1)
            togo = togo+bonus[:, None]
        returns = togo[:, 0]
        adv = group_advantages(togo, size, arm['credit'], cfg['advantage_floor']).to(self.device)
        old = sample.log_prob.sum(-1)                        # [N, T] joint behaviour log-prob
        states = sample.states
        with torch.no_grad():
            ref_logp = [(last_logits(ref, s)/self.temperature).log_softmax(-1) for s in states]
        t_score = perf_counter()-started-t_collect
        # Contiguous step chunks that share a state shape can be batched through the head.
        n = len(panel)
        mb_size = n//ppo['minibatches']
        spans, k = [], 0
        while k < actions:
            j = k+1
            while (j < actions and states[j].shape == states[k].shape
                   and (j-k+1)*mb_size <= ppo['chunk_sequences']):
                j += 1
            spans.append((k, j))
            k = j
        perm_rng = np.random.RandomState(7919*seed+step)
        epoch_stats, replay_error, adam_steps, stopped = [], None, 0, False
        params = list(self.actor.parameters())
        for epoch in range(1 if smoke else ppo['epochs']):
            order = perm_rng.permutation(n)
            for m in range(ppo['minibatches']):
                idx = torch.as_tensor(order[m*mb_size:(m+1)*mb_size], device=self.device)
                opt.zero_grad()
                acc = defaultdict(float)
                for a, b in spans:
                    x = torch.cat([states[t][idx] for t in range(a, b)])
                    logits = last_logits(self.actor, x)/self.temperature
                    act = torch.cat([codes[idx, t+1] for t in range(a, b)])
                    refl = torch.cat([ref_logp[t][idx] for t in range(a, b)])
                    oldl = torch.cat([old[idx, t] for t in range(a, b)])
                    advl = torch.cat([adv[idx, t] for t in range(a, b)])
                    surr, fkl, ent, akl, clipped, new = ppo_terms(logits, refl, act, oldl, advl, ppo['clip'])
                    loss = (-surr + arm['forward_kl']*fkl - arm['entropy']*ent).sum()/(len(idx)*actions)
                    loss.backward()
                    if epoch == 0 and m == 0:
                        err = float((new.detach()-oldl).abs().max())
                        replay_error = err if replay_error is None else max(replay_error, err)
                    for key, val in (('loss', loss.detach()*len(idx)*actions), ('surrogate', surr.detach().sum()),
                                     ('forward_kl', fkl.detach().sum()), ('entropy', ent.detach().sum()),
                                     ('approx_kl', akl.detach().sum()), ('clip_fraction', clipped.sum())):
                        acc[key] += float(val)
                if epoch == 0 and m == 0 and replay_error > 2e-4:
                    raise ValueError('Behaviour log-probability replay mismatch: %g' % replay_error)
                norm = float(torch.nn.utils.clip_grad_norm_(params, cfg['max_grad_norm']))
                if not np.isfinite(norm) or norm == 0:
                    raise ValueError('Unexpected gradient norm %g' % norm)
                opt.step()
                adam_steps += 1
                count = len(idx)*actions
                stat = {k: v/count for k, v in acc.items()}
                stat.update(epoch=epoch, minibatch=m, grad_norm=norm)
                epoch_stats.append(stat)
                if stat['approx_kl'] > ppo['target_kl']:
                    stopped = True
                    break
            if stopped:
                break
        g = returns.reshape(-1, size)
        record = dict(round=step+1, conditions=[list(c) for c in conds], returns=returns.tolist(),
                      diversity_bonus=bonus.tolist(),
                      group_return_std=float(g.std(axis=1).mean()), best_minus_mean=float((g.max(1)-g.mean(1)).mean()),
                      adv_abs_mean=float(adv.abs().mean()), adv_step0_abs_mean=float(adv[:, 0].abs().mean()),
                      adv_last_abs_mean=float(adv[:, -1].abs().mean()),
                      f1_100ms=float(np.mean([r['f1_100ms'] for r in rows])), bas=float(np.mean([r['bas'] for r in rows])),
                      rms_jerk=float(np.mean([r['rms_jerk'] for r in rows])),
                      replay_max_error=replay_error, adam_steps=adam_steps, early_stop=stopped, updates=epoch_stats,
                      seconds=dict(collect=t_collect, score=t_score, total=perf_counter()-started),
                      codes_hash=hashlib.sha256(codes.cpu().numpy().tobytes()).hexdigest())
        del sample, states, ref_logp
        return record

    def train2(self, name, seed, smoke=False):
        cfg = self.cfg
        arm = cfg['arms'][name]
        rounds = cfg.get('smoke_rounds', 2) if smoke else cfg['rounds']
        self.load_pool()
        plan = self.schedule(seed, cfg['rounds'])
        ref = deepcopy(self.actor).requires_grad_(False)
        frozen = [ref, self.critic, self.decoder, self.policy.gpt_base, self.policy.music_trans]
        initial = [runtime.fingerprint(mod) for mod in frozen]
        self.actor.requires_grad_(True)
        opt = torch.optim.Adam(self.actor.parameters(), lr=cfg['learning_rate'], betas=tuple(cfg['adam_betas']))
        actions = cfg.get('cpu_actions', 150) if self.cpu else 150
        log = []
        for step in range(rounds):
            conds = plan[step]
            if self.cpu:
                conds = conds[:cfg.get('cpu_conditions', 1)]
            rec = self.ppo_round(step, seed, conds, arm, ref, opt, actions, smoke and self.cpu)
            log.append(rec)
            save_json(self.output/'training.json', log)
            last = rec['updates'][-1]
            print(name, seed, step+1, 'ret %.4f f1 %.4f steps %d akl %.4f clip %.3f fkl %.4f %.0fs' % (
                  np.mean(rec['returns']), rec['f1_100ms'], rec['adam_steps'], last['approx_kl'],
                  last['clip_fraction'], last['forward_kl'], rec['seconds']['total']), flush=True)
            if torch.cuda.is_available():
                print('max_memory_gb %.2f' % (torch.cuda.max_memory_allocated()/2**30), flush=True)
        assert initial == [runtime.fingerprint(mod) for mod in frozen]
        assert runtime.fingerprint(self.actor) != self.provenance['initial_actor']
        meta = dict(arm=name, seed=seed, rounds=len(log), actor=runtime.fingerprint(self.actor),
                    schedule=[[list(c) for c in r] for r in plan[:rounds]])
        if not smoke:
            torch.save(self.actor.state_dict(), str(self.output/'actor.pt'))
            meta['sha256'] = digest(self.output/'actor.pt')
            for panel in self.cfg['validation_panels']:
                self.evaluate(panel, name+'-'+str(seed))
        return meta

    # ---------------------------------------------------------------- locked
    def locked(self, lock):
        assert lock == read(lock_file())
        assert lock['config_sha256'] == digest(STUDY2)
        assert all(digest(ROOT/'scripts'/n) == c for n, c in lock['code_sha256'].items())
        arm = lock['arm']
        names, endpoints = ['frozen'], {}
        for seed in self.cfg['seeds']:
            stage = arm+'-'+str(seed)
            meta = read(self.root/stage/'complete.json')
            path = self.root/stage/'actor.pt'
            assert meta['sha256'] == digest(path) == lock['actors'][stage]
            assert meta['config_sha256'] == lock['config_sha256']
            names.append(stage)
            endpoints[stage] = (path, meta['actor'])
        original = deepcopy(self.actor.state_dict())
        keep = dict(reserved_test=set(self.cfg['review_songs']), finedance12=set(self.cfg['finedance_review_songs']))
        for panel in ['validation', 'reserved_test', 'finedance', 'finedance12']:
            for name in names:
                if name == 'frozen':
                    self.actor.load_state_dict(original)
                    assert runtime.fingerprint(self.actor) == self.provenance['initial_actor']
                else:
                    self.actor.load_state_dict(torch.load(str(endpoints[name][0]), map_location='cpu'))
                    assert runtime.fingerprint(self.actor) == endpoints[name][1]
                review = keep.get(panel, set()) if (name == 'frozen' or name.endswith('-42')) else set()
                self.evaluate(panel, name, review)
        self.actor.load_state_dict(original)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('stage')
    p.add_argument('--lock', default='{}')
    p.add_argument('--cpu', action='store_true')
    args = p.parse_args()
    cfg = read(STUDY2)
    assert cfg['pilot_protocol_sha256'] == digest(CONFIG)
    with TemporaryDirectory() as tmp:
        run = Study2(args.root, args.stage, Path(tmp), args.cpu)
        run.cfg, run.cpu = cfg, args.cpu
        meta = {}
        if args.stage == 'smoke':
            if not args.cpu:
                for panel in cfg['validation_panels']:
                    run.evaluate(panel, 'frozen')
            meta = run.train2('ppo_causal' if 'ppo_causal' in cfg['arms'] else next(iter(cfg['arms'])), cfg['seeds'][0], smoke=True)
        elif args.stage == 'locked':
            lock = json.loads(args.lock)
            run.locked(lock)
            meta['lock'] = lock
        else:
            name, seed = args.stage.rsplit('-', 1)
            assert name in cfg['arms'] and int(seed) in cfg['seeds']
            meta = run.train2(name, int(seed))
        code = {n: digest(ROOT/'scripts'/n) for n in CODE}
        save_json(run.output/'complete.json', dict(config_sha256=digest(STUDY2), code_sha256=code,
                                                   **run.provenance, **meta))


if __name__ == '__main__':
    main()
