"""Single-(song, start) PPO overfit control. Runs on CPU, the Apple GPU, or a Modal T4 (--gpu).

Study2 PPO spread 1,536 rollouts over 76 (song, start) conditions and recovered about 6% of its in-batch
best-of-8 gain. This control keeps the study2 update code (Study2.ppo_round, unchanged) and puts every
rollout on one condition, to separate "too few rollouts per context" from "the signal cannot be learned".

Stages
  train   PPO rounds on the single condition of configs/overfit_control.json: study2's batch (8 groups of 8
          rollouts, minibatches of 16) with every group on the same condition. Resumable. Every round logs,
          for each fresh rollout, F1@100, its shifted-beat phase null and the motion events.
  eval    Common-random-number evaluation (Gumbel-max noise keyed by song, start, draw) of saved actors
          against Frozen: the training condition, a 250 ms music delay, the other start, held-out songs.

python -m scripts.overfit_control runs/overfit_control train --arm study2
python -m scripts.overfit_control runs/overfit_control eval --arm study2 --actors frozen final --conditions train
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from scripts import benchmark_cycle_gpu as runtime
from scripts import track_a_study2_run as study2
from scripts.beat_metrics import exported_positions, motion_events, quality
from scripts.midpoint_actor_critic import conditions, last_logits
from scripts.run_bc_pilot import CONFIG, ROOT, digest
from scripts.run_midpoint_beats_gpu import save_json
from scripts.track_a_study2_objective import greedy_pairs

SPEC = ROOT/'configs/overfit_control.json'
CODE = ('overfit_control.py', 'track_a_study2_run.py', 'track_a_study2_objective.py',
        'midpoint_actor_critic.py', 'beat_metrics.py', 'run_bc_pilot.py', 'track_a_run.py')
VOCAB = 512


def read(path):
    return json.loads(Path(path).read_text())


def f1_at(beats, events, start, stop, shift=0, tolerance=6):
    """F1 of sorted motion events against the beat stream shifted by `shift` frames (study2 matching rule)."""
    music = np.flatnonzero(np.asarray(beats) > 0.5).astype(np.int64)+int(shift)
    music = music[(music >= start) & (music < stop)]
    if not len(music):
        return None
    return 2*len(greedy_pairs(music, events, tolerance))/(len(music)+len(events))


def phase_null(beats, events, start, stop, shifts):
    values = [f1_at(beats, events, start, stop, s) for s in shifts]
    return float(np.mean([v for v in values if v is not None]))


def events_of(raw, start, stop):
    ev = motion_events(exported_positions(raw)).astype(np.int64)
    return ev[(ev >= start) & (ev < stop)]


def gumbel_noise(seed, steps):
    u = np.random.default_rng(seed).random((steps, 2, VOCAB))
    u = np.clip(u, 1e-300, 1.0-1e-16)
    return (-np.log(-np.log(u))).astype(np.float32)


def slot_seed(base, song, start, draw):
    key = '|'.join([str(base), song, str(start), str(draw)]).encode()
    return int(hashlib.sha256(key).hexdigest()[:15], 16)


@torch.no_grad()
def collect_crn(policy, ref_head, music, initial, steps, temperature, noise):
    """Rollout with external Gumbel noise [B, steps, 2, V]; returns codes and KL(pi || frozen head) per sequence."""
    stride = policy.music_sample_size
    cond = music[:, stride:]
    history, kl = [initial], 0.0
    windows = conditions(policy.get_block_size()-1, (steps+1)*stride, stride, policy.padding_size)
    for k, (left, span) in enumerate(windows):
        tokens = torch.stack(history[left:], dim=1)
        state = policy.gpt_base(tokens[:, :, 0], tokens[:, :, 1], policy.music_trans(cond[:, span]))
        logp = F.log_softmax(last_logits(policy.gpt_head, state)/temperature, dim=-1)
        assert logp.shape[-1] == VOCAB
        logq = F.log_softmax(last_logits(ref_head, state)/temperature, dim=-1)
        kl = kl+(logp.exp()*(logp-logq)).sum(-1).sum(-1)
        history.append((logp+noise[:, k]).argmax(dim=-1))
    return torch.stack(history, dim=1), kl.cpu().numpy()


class Overfit(study2.Study2):
    def setup(self, spec, arm_name, device, threads, groups=0, job=None):
        self.groups = groups or spec['groups_per_round']
        job = job or {}
        self.conditions = [tuple(c) for c in job.get('conditions', [spec['condition']])]
        self.seed = job.get('seed', spec['seed'])
        assert self.groups % len(self.conditions) == 0
        base = read(ROOT/spec['base_config'])
        assert base['pilot_protocol_sha256'] == digest(CONFIG)
        self.spec, self.arm_name, self.arm = spec, arm_name, spec['arms'][arm_name]
        self.cfg = deepcopy(base)
        self.cfg['learning_rate'] = self.arm['learning_rate']
        self.cfg['group_size'] = spec['group_size']
        self.cpu = True
        self.shifts = np.arange(*spec['phase_null_shifts'])
        if threads:
            torch.set_num_threads(threads)
        if device != 'cpu':
            dev = torch.device(device)
            torch.Tensor.cuda = lambda t, *a, **k: t.to(dev)
            torch.nn.Module.cuda = lambda m, *a, **k: m.to(dev)
            self.policy.to(dev)
            self.decoder.to(dev)
            self.device = dev
            self.provenance['device'] = str(dev)
        self.captured = []
        original = study2.frame_rewards

        def recording(raw, beats, start, stop, cfg):
            row, inc = original(raw, beats, start, stop, cfg)
            self.captured.append((row, events_of(raw, start, stop), beats, start, stop))
            return row, inc
        study2.frame_rewards = recording

    def rollout_rows(self):
        rows = []
        size = self.cfg['group_size']
        for i, (row, ev, beats, start, stop) in enumerate(self.captured):
            f1 = f1_at(beats, ev, start, stop)
            assert np.isclose(f1, row['f1_100ms'])
            song, first_code = self.round_conditions[i//size]
            rows.append(dict(song=song, start=int(first_code), f1_100ms=f1, null_f1_100ms=phase_null(beats, ev, start, stop, self.shifts),
                             f1_50ms=row['f1_50ms'], bas=row['bas'], reward=row['reward'],
                             rms_jerk=row['rms_jerk'], stationary_fraction=row['stationary_fraction'],
                             motion_events=ev.tolist()))
        return rows

    # ------------------------------------------------------------------ train
    def train(self, rounds):
        spec, cfg = self.spec, self.cfg
        seed = self.seed
        self.load_pool()
        assert all(song in self.songs for song, _ in self.conditions)
        # Every round gives each condition the same number of leave-one-out groups of 8.
        self.round_conditions = [self.conditions[g % len(self.conditions)] for g in range(self.groups)]
        ref = deepcopy(self.actor).requires_grad_(False)
        frozen = [ref, self.critic, self.decoder, self.policy.gpt_base, self.policy.music_trans]
        initial = [runtime.fingerprint(mod) for mod in frozen]
        self.actor.requires_grad_(True)
        opt = torch.optim.Adam(self.actor.parameters(), lr=cfg['learning_rate'], betas=tuple(cfg['adam_betas']))
        log, state_path = [], self.output/'state.pt'
        if state_path.exists():
            state = torch.load(str(state_path), map_location='cpu')
            log = read(self.output/'training.json')[:state['rounds']]
            assert len(log) == state['rounds'] and state['arm'] == self.arm_name
            self.actor.load_state_dict(state['actor'])
            opt.load_state_dict(state['opt'])
            print('resumed at round', len(log), flush=True)
        for step in range(len(log), rounds):
            self.captured = []
            rec = self.ppo_round(step, seed, list(self.round_conditions), self.arm, ref, opt, 150, False)
            rows = self.rollout_rows()
            assert len(rows) == cfg['group_size']*self.groups
            rec['rollouts'] = rows
            rec['null_f1_100ms'] = float(np.mean([r['null_f1_100ms'] for r in rows]))
            rec['beat_lock'] = rec['f1_100ms']-rec['null_f1_100ms']
            log.append(rec)
            save_json(self.output/'training.json', log)
            tmp = state_path.with_suffix('.tmp')
            torch.save(dict(actor=self.actor.state_dict(), opt=opt.state_dict(), rounds=len(log), arm=self.arm_name), str(tmp))
            tmp.replace(state_path)
            if (step+1) % spec['checkpoint_every'] == 0:
                torch.save(self.actor.state_dict(), str(self.output/('actor_r%03d.pt' % (step+1))))
            last = rec['updates'][-1]
            print(self.arm_name, step+1, 'ret %.4f f1 %.4f null %.4f lock %+.4f best-mean %.4f steps %d akl %.5f fkl %.4f %.0fs' % (
                  np.mean(rec['returns']), rec['f1_100ms'], rec['null_f1_100ms'], rec['beat_lock'], rec['best_minus_mean'],
                  rec['adam_steps'], last['approx_kl'], last['forward_kl'], rec['seconds']['total']), flush=True)
        assert initial == [runtime.fingerprint(mod) for mod in frozen]
        torch.save(self.actor.state_dict(), str(self.output/'actor.pt'))
        return dict(arm=self.arm_name, seed=seed, conditions=[list(c) for c in self.conditions], rounds=len(log),
                    groups_per_round=self.groups,
                    actor=runtime.fingerprint(self.actor), sha256=digest(self.output/'actor.pt'))

    # ------------------------------------------------------------------- eval
    def native_music(self, song):
        """Native features of the pool record study2 trains on (same selection rule as load_pool)."""
        manifest = read(ROOT/self.cfg['training_pool']['manifest'])
        for row in sorted(manifest['records'], key=lambda r: r['record']):
            if row['song'] == song and row['rl_eligible'] and row['frames'] >= self.stop+2:
                with np.load(ROOT/row['artifact'], allow_pickle=False) as data:
                    return data['music'].astype(np.float32)
        raise ValueError(song)

    def music_tensor(self, native, shift):
        pad = self.policy.padding_size*self.first
        if shift:
            native = np.concatenate((np.repeat(native[:1], shift, axis=0), native[:-shift]), axis=0)
        music = np.pad(np.concatenate((native, native[-1:])), ((pad, pad), (0, 0)))
        return torch.from_numpy(music[:self.stop+2*pad]).to(self.device)

    def evaluate_crn(self, actors, names, draws, tag):
        spec = self.spec
        ev_cfg = spec['eval']
        draws = draws or ev_cfg['draws']
        delay = ev_cfg['delay_frames']
        self.load_pool()
        bank = {n: [] for n in ('train', 'delay', 'other_start') if n in names}
        # condition name -> list of (scored song, start, music tensor, beats, shift)
        for song, start in self.conditions:
            native = self.native_music(song)
            assert torch.equal(self.music_tensor(native, 0), self.songs[song][0])
            beats = native[:, 53]
            if 'train' in names:
                bank['train'].append((song, start, self.music_tensor(native, 0), beats, 0))
            if 'delay' in names:
                bank['delay'].append((song, start, self.music_tensor(native, delay), beats, delay))
            if 'other_start' in names:
                bank['other_start'].append((song, 1-start, self.music_tensor(native, 0), beats, 0))
        if 'heldout' in names:
            self.load_panel('reserved_test')
            bank['heldout'] = [(s, st, self.songs[s][0], self.songs[s][1], 0)
                               for s in sorted(self.songs) for st in range(len(self.starts))]
        ref = deepcopy(self.actor).requires_grad_(False)
        original = deepcopy(self.actor.state_dict())
        steps = (self.stop-self.first)//self.first
        rows = []
        for actor in actors:
            if actor == 'frozen':
                self.actor.load_state_dict(original)
            else:
                path = self.output/('actor.pt' if actor == 'final' else 'actor_%s.pt' % actor)
                self.actor.load_state_dict(torch.load(str(path), map_location='cpu'))
            for name, entries in bank.items():
                n = max(1, draws//len(entries))        # `draws` rollouts per evaluation condition in total
                slots = [(e, d) for e in entries for d in range(n)]
                started = perf_counter()
                for i in range(0, len(slots), ev_cfg['batch']):
                    members = slots[i:i+ev_cfg['batch']]
                    music = torch.stack([e[2] for e, _ in members])
                    initial = torch.tensor([self.starts[e[1]] for e, _ in members], device=self.device)
                    noise = torch.from_numpy(np.stack([
                        gumbel_noise(slot_seed(ev_cfg['noise_base'], e[0], e[1], d), steps) for e, d in members])).to(self.device)
                    codes, kl = collect_crn(self.policy, ref, music, initial, steps, self.temperature, noise)
                    with torch.no_grad():
                        raw = self.decoder.decode(([codes[:, :, 0].contiguous()], [codes[:, :, 1].contiguous()])).cpu().numpy()
                    for j, (e, d) in enumerate(members):
                        ev = events_of(raw[j], self.first, self.stop)
                        q = quality(raw[j][self.first:self.stop])
                        row = dict(actor=actor, condition=name, song=e[0], start=int(e[1]), draw=int(d), shift=int(e[4]),
                                   f1_100ms=f1_at(e[3], ev, self.first, self.stop),
                                   null_f1_100ms=phase_null(e[3], ev, self.first, self.stop, self.shifts),
                                   f1_50ms=f1_at(e[3], ev, self.first, self.stop, tolerance=3),
                                   kl_seq=float(kl[j]), events_per_s=len(ev)*60/(self.stop-self.first),
                                   rms_jerk=q['rms_jerk'], stationary_fraction=q['stationary_fraction'],
                                   motion_events=ev.tolist())
                        if e[4]:
                            row['f1_100ms_vs_delayed_beats'] = f1_at(e[3], ev, self.first, self.stop, shift=e[4])
                        rows.append(row)
                mine = [r for r in rows if r['actor'] == actor and r['condition'] == name]
                print('eval %-8s %-11s n=%3d F1 %.4f null %.4f lock %+.4f KL %.3f (%.0fs)' % (
                      actor, name, len(mine), np.mean([r['f1_100ms'] for r in mine]),
                      np.mean([r['null_f1_100ms'] for r in mine]),
                      np.mean([r['f1_100ms']-r['null_f1_100ms'] for r in mine]),
                      np.mean([r['kl_seq'] for r in mine]), perf_counter()-started), flush=True)
                save_json(self.output/('eval_%s.json' % tag), rows)
        self.actor.load_state_dict(original)
        return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('stage', choices=['train', 'eval'])
    p.add_argument('--arm')
    p.add_argument('--job', help='named entry of spec["jobs"]: arm, conditions, seed and rounds')
    p.add_argument('--rounds', type=int)
    p.add_argument('--device', default='cpu', help='cpu or mps (local runs)')
    p.add_argument('--gpu', action='store_true', help='Modal T4 path: load the models on CUDA from /vol/assets')
    p.add_argument('--threads', type=int, default=0)
    p.add_argument('--groups', type=int, default=0, help='groups of 8 rollouts per round (default: the spec)')
    p.add_argument('--name', help='output folder name (default: the arm)')
    p.add_argument('--actors', nargs='+', default=['frozen', 'final'])
    p.add_argument('--conditions', nargs='+', default=['train'])
    p.add_argument('--draws', type=int, default=0)
    p.add_argument('--tag', default='train_condition')
    args = p.parse_args()
    spec = read(SPEC)
    job = spec['jobs'][args.job] if args.job else None
    if job:
        args.arm = job['arm']
        args.rounds = args.rounds or job.get('rounds')
    with TemporaryDirectory() as tmp:
        name = args.name or args.job or args.arm
        if args.stage == 'eval':
            # Pilot refuses to reopen a completed stage; evaluation reads it through a sibling view.
            done = args.root/name/'complete.json'
            hidden = done.with_suffix('.json.held')
            if done.exists():
                done.rename(hidden)
            try:
                run = Overfit(args.root, name, Path(tmp), not args.gpu)
            finally:
                if hidden.exists():
                    hidden.rename(done)
            run.setup(spec, args.arm, args.device, args.threads, job=job)
            run.evaluate_crn(args.actors, args.conditions, args.draws, args.tag)
            return
        run = Overfit(args.root, name, Path(tmp), not args.gpu)
        run.setup(spec, args.arm, args.device, args.threads, args.groups, job)
        meta = run.train(args.rounds or spec['rounds'])
        code = {n: digest(ROOT/'scripts'/n) for n in CODE}
        save_json(run.output/'complete.json', dict(spec_sha256=digest(SPEC), base_config_sha256=digest(ROOT/spec['base_config']),
                                                   code_sha256=code, **run.provenance, **meta))


if __name__ == '__main__':
    main()
