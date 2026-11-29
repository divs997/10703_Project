"""Run one isolated smoke, adaptation/validation, or locked evaluation stage."""
import argparse
from copy import deepcopy
import hashlib
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts import benchmark_cycle_gpu as runtime
from scripts.midpoint_actor_critic import collect, grad_norm, last_logits
from scripts.run_bc_pilot import CONFIG, Pilot, ROOT, digest
from scripts.run_midpoint_beats_gpu import save_json
from scripts.track_a_protocol import SHORT, arm_settings, lock_path, scaled_arms, short_config
from scripts.track_a_objective import advantages, metrics, objective, reward

STUDY = ROOT/'configs/track_a_study.json'


def read(path):
    return json.loads(path.read_text())


def tokens(codes):
    # Each draw is an ordered stream of 150 upper/lower pairs.
    codes = np.asarray(codes)
    ent = []
    for stream in codes.T:
        counts = np.unique(stream, return_counts=True)[1]
        p = counts / len(stream)
        ent.append(float(-(p * np.log(p)).sum()))
    pairs = list(map(tuple, codes))
    grams = list(zip(pairs, pairs[1:], pairs[2:], pairs[3:]))
    return dict(token_entropy=float(np.mean(ent)), unique_4gram_ratio=len(set(grams))/len(grams))


class Study(Pilot):
    def screen(self):
        self.load_panel('validation')
        panel = [(s, 0, d) for s in sorted(self.songs) for d in range(4)]
        path = self.output/'screen.npz'
        _, rows, _ = self.generate(panel, self.protocol['evaluation_seed'], archive=path)
        rng = np.random.RandomState(10703)
        result = []
        with np.load(path) as data:
            for row, raw in zip(rows, data['raw']):
                frozen = np.repeat(raw[:1], len(raw), axis=0)
                frozen[:, :3] = 0
                jitter = raw.copy()
                jitter[:, 3:] += rng.normal(0, 0.012, jitter[:, 3:].shape)
                for label, variant in [('original', raw), ('stationary', frozen), ('jitter', jitter)]:
                    scored = metrics(variant, self.songs[row['song']][1], self.first, self.stop)
                    if label == 'original':
                        assert all(np.isclose(scored[k], row[k]) for k in self.cfg['alignment_weights'])
                    result.append(dict(song=row['song'], draw=row['draw'], variant=label,
                                       reward=reward(scored, self.cfg), **scored))
        path.unlink()
        save_json(self.output/'screen.json', result)
        for i in range(0, len(result), 3):
            if min(result[i]['reward'] - r['reward'] for r in result[i+1:i+3]) <= 0:
                raise ValueError('Reward failed validation motion controls')

    def training_inputs(self, panel, seed, step, mode, actions):
        stop = self.first * (actions+1)
        pad = self.policy.padding_size*self.first
        rng = np.random.RandomState(310703+seed*1000+step)
        groups = {}
        for song, start, draw in panel:
            if draw != 0:
                continue
            music, beats = self.songs[song]
            offset = 0
            if mode == 'uniform_grid':
                # Use the same prepared performance that supplied the panel beat stream.
                record = next(r for r in self.records.values() if r['song']==song)
                music = record['music']
                offsets = np.arange(0,len(beats)-stop+1,self.first)
                counts = np.r_[0,np.cumsum(beats,dtype=np.int64)]
                offsets = offsets[counts[offsets+stop]-counts[offsets+self.first] >= 2]
                offset = int(rng.choice(offsets))
            groups[song,start] = (music[offset:offset+stop+2*pad],beats[offset:offset+stop], offset)
        packed = [groups[s,st] for s,st,_ in panel]
        return torch.stack([r[0] for r in packed]), [r[1] for r in packed], [r[2] for r in packed]

    def train(self, name, seed, smoke=False):
        cfg = self.cfg
        arm, rounds, actions, mode = arm_settings(cfg,name)
        stop = self.first*(actions+1)
        self.load_panel('adaptation')
        ref = deepcopy(self.actor).requires_grad_(False)
        frozen = [ref, self.critic, self.decoder, self.policy.gpt_base, self.policy.music_trans]
        initial = [runtime.fingerprint(m) for m in frozen]
        self.actor.requires_grad_(True)
        opt = torch.optim.Adam(self.actor.parameters(), lr=cfg['learning_rate'], betas=cfg['adam_betas'])
        conditions = list(product(sorted(self.songs), range(len(self.starts))))
        rng = np.random.RandomState(seed)
        groups, size = cfg['groups_per_round'], cfg['group_size']
        assert len(conditions) % groups == 0
        log = []
        for step in range(1 if smoke else rounds):
            offset = step * groups % len(conditions)
            if offset == 0:
                rng.shuffle(conditions)
            panel = [(song, start, d) for song, start in conditions[offset:offset+groups] for d in range(size)]
            music, beats, offsets = self.training_inputs(panel, seed, step, mode, actions)
            prefix = torch.tensor([self.starts[i] for _, i, _ in panel], device=self.device)
            sample = collect(self.policy, music, prefix, actions, self.temperature, seed*10000+step, True)
            with torch.no_grad():
                codes = sample.codes
                raw = self.decoder.decode(([codes[:,:,0].contiguous()], [codes[:,:,1].contiguous()])).cpu().numpy()
            rows = [metrics(v, b, self.first, stop) for v,b in zip(raw,beats)]
            values = torch.tensor([reward(v, cfg) for v in rows], device=self.device, dtype=torch.float32)
            adv = advantages(values, size, arm['normalize'])
            log_steps = []
            opt.zero_grad()
            for k, state in enumerate(sample.states):
                with torch.no_grad():
                    ref_logits = last_logits(ref, state) / self.temperature
                logits = last_logits(self.actor, state) / self.temperature
                loss, chosen, kl, ent = objective(logits, ref_logits, codes[:, k+1], adv, arm)
                (loss/actions).backward()
                error = (chosen.detach()-sample.log_prob[:,k]).abs().max()
                log_steps.append(torch.stack([loss.detach(), kl.detach().mean(), ent.detach().mean(), error]))
            stats = torch.stack(log_steps).cpu().numpy()
            if not np.isfinite(stats).all() or stats[:,3].max() > 2e-5:
                raise ValueError('Nonfinite objective or behavior likelihood mismatch')
            norm = grad_norm(self.actor)
            opt.step()
            log.append(dict(round=step+1, conditions=panel, offsets=offsets, actions=actions, returns=values.tolist(), advantages=adv.tolist(),
                            mean_loss=float(stats[:,0].mean()), exact_forward_kl=float(stats[:,1].mean()),
                            entropy=float(stats[:,2].mean()), likelihood_max_error=float(stats[:,3].max()),
                            grad_norm=norm, codes_hash=hashlib.sha256(codes.cpu().numpy().tobytes()).hexdigest()))
            save_json(self.output/'training.json', log)
            print(name, seed, step+1, float(values.mean()), flush=True)
            del sample, state, codes
        assert initial == [runtime.fingerprint(m) for m in frozen]
        assert runtime.fingerprint(self.actor) != self.provenance['initial_actor']
        if not smoke:
            torch.save(self.actor.state_dict(), self.output/'actor.pt')
            self.evaluate_panel('validation', name+'-'+str(seed))
        return dict(arm=name, seed=seed, rounds=len(log), actor=runtime.fingerprint(self.actor),
                    short_config_sha256=digest(SHORT) if name in short_config()['arms'] else None,
                    sha256=None if smoke else digest(self.output/'actor.pt'))

    def evaluate_panel(self, panel_name, policy):
        if panel_name != 'finedance':
            self.load_panel(panel_name)
        else:
            self.songs = {}
            base = ROOT/'runs/track_a/external'
            pad = self.policy.padding_size*self.first
            for s in self.cfg['finedance']['performance_ids']:
                path = base/(s+'.npy')
                assert digest(path) == read(base/'manifest.json')[s]['feature_sha256']
                native = np.load(path)
                assert native.shape[0] >= self.stop and native.shape[1] == 55
                padded = np.pad(np.concatenate((native,native[-1:])), ((pad,pad),(0,0)))
                self.songs[s] = (torch.from_numpy(padded[:self.stop+2*pad]).to(self.device), native[:,53])
        cases = list(product(sorted(self.songs), range(len(self.starts)), range(self.protocol['draws'])))
        rows = []
        for i in range(0,len(cases),self.protocol['batch']):
            batch = cases[i:i+self.protocol['batch']]
            keep = [(j,s) for j,(s,st,d) in enumerate(batch) if panel_name=='reserved_test'
                    and s in self.cfg['review_songs'] and st==d==0 and policy.endswith('-42')]
            archive = self.output/'raw.npz' if keep else None
            sample, batch_rows, _ = self.generate(batch,self.protocol['evaluation_seed']+i,archive=archive)
            for row, codes in zip(batch_rows, sample.codes.cpu().numpy()):
                row.update(tokens(codes[1:]))
            if keep:
                with np.load(archive) as data:
                    for j,s in keep:
                        np.save(self.output/(s+'_'+policy+'.npy'),data['raw'][j])
                archive.unlink()
            rows.extend(batch_rows)
        save_json(self.output/(panel_name+'_'+policy+'.json'),rows)

    def locked(self, lock, family):
        assert lock == read(lock_path(self.root.name))
        assert lock['config_sha256'] == digest(STUDY)
        assert lock['external_manifest_sha256'] == digest(ROOT/'runs/track_a/external/manifest.json')
        assert all(digest(ROOT/'scripts'/name)==checksum for name,checksum in lock['code_sha256'].items())
        selected = lock['arm']
        assert set(lock['validation_stages']) == set(scaled_arms(self.cfg,lock['scaled']))
        assert lock['short_config_sha256'] == digest(SHORT)
        prior = self.root.parents[1]/self.cfg['pilot_run']
        endpoints = {}
        fingerprints = {'frozen':self.provenance['initial_actor']}
        for seed in self.cfg['seeds']:
            stage = selected+'-'+str(seed)
            meta = read(self.root/stage/'complete.json')
            path = self.root/stage/'actor.pt'
            assert (meta['arm'],meta['seed'],meta['rounds']) == (selected,seed,lock['training_rounds'])
            assert meta['sha256'] == digest(path) and meta['study_sha256'] == digest(STUDY)
            if seed == self.cfg['screen_seed']:
                assert lock['selected_actor_sha256'] == meta['sha256']
            assert all(meta[k] == self.provenance[k] for k in ('initial_actor','checkpoints','protocol_sha256'))
            if selected in short_config()['arms']:
                assert meta['short_config_sha256'] == digest(SHORT)
            fingerprints[stage] = meta['actor']
            endpoints[stage] = path
            for arm in ['bc','rl','rl_plus_bc']:
                name = arm+'-'+str(seed)
                path = prior/name/'actor.pt'
                historical = read(path.parent/'complete.json')
                assert digest(path) == historical['sha256']
                assert (historical['arm'],historical['seed']) == (arm,seed)
                assert all(historical[k] == self.provenance[k] for k in ('initial_actor','checkpoints','protocol_sha256'))
                fingerprints[name] = historical['actor']
                endpoints[name] = path
        family = selected if family == 'selected' else family
        names = [name for name in endpoints if name.rsplit('-', 1)[0] == family]
        assert len(names) == len(self.cfg['seeds'])
        if family == selected:
            names.insert(0, 'frozen')
        for panel in ['validation','reserved_test','finedance']:
            original = deepcopy(self.actor.state_dict())
            for name in names:
                self.actor.load_state_dict(original if name=='frozen' else torch.load(str(endpoints[name]),map_location='cpu'))
                assert runtime.fingerprint(self.actor) == fingerprints[name]
                self.evaluate_panel(panel, name)
            self.actor.load_state_dict(original)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('stage')
    p.add_argument('--lock',default='{}')
    p.add_argument('--cpu',action='store_true')
    args = p.parse_args()
    cfg = read(STUDY)
    assert cfg['pilot_protocol_sha256'] == digest(CONFIG)
    with TemporaryDirectory() as tmp:
        run = Study(args.root,args.stage,Path(tmp),args.cpu)
        run.cfg = cfg
        meta = {}
        if args.stage == 'short-smoke':
            meta = run.train('short_offset',cfg['screen_seed'],True)
        elif args.stage == 'smoke':
            run.screen()
            meta = run.train('spread',cfg['screen_seed'],True)
        elif args.stage.startswith('locked-'):
            lock = json.loads(args.lock)
            run.locked(lock, args.stage.split('-',1)[1])
            meta['lock'] = lock
        else:
            name, seed = args.stage.rsplit('-',1)
            assert name in scaled_arms(cfg,True) and int(seed) in cfg['seeds']
            meta = run.train(name,int(seed))
        save_json(run.output/'complete.json',dict(study_sha256=digest(STUDY),**run.provenance,**meta))


if __name__ == '__main__':
    main()
