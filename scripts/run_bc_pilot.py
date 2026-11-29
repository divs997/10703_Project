"""Train fixed BC pilot endpoints and evaluate them on paired music and sampling draws."""
import argparse
from collections import defaultdict
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import yaml
from torch.nn import functional as F

from scripts import benchmark_cycle_gpu as runtime
from scripts.bc_update_probe import demonstration_batches, load_local_models
from scripts.midpoint_actor_critic import grad_norm, last_logits, update
from scripts.run_midpoint_beats_gpu import Run, check_optimizers, save_json
from scripts.rescore_midpoint_pilot import ROOT, digest

CONFIG = ROOT / 'configs/bc_pilot.json'
SPLIT = ROOT / 'configs/bc_exploration_split.json'
INVENTORIES = ROOT / 'reports/bc_exploration'


def demonstration_indices(records, seed, count):
    rng = np.random.default_rng(seed)
    by_song = defaultdict(list)
    for name in sorted(records):
        by_song[records[name]['song']].append(name)
    songs = sorted(by_song)
    counts = defaultdict(int)
    for _ in range(count):
        song = songs[rng.integers(len(songs))]
        choices = by_song[song]
        counts[choices[rng.integers(len(choices))]] += 1
    result = {}
    for name, n in sorted(counts.items()):
        available = records[name]['targets']
        result[name] = rng.choice(available, n, replace=n > available) + 1
    return result


class Pilot(Run):
    def __init__(self, root, stage, work, cpu):
        self.root, self.output = root, root / stage
        self.output.mkdir(parents=True, exist_ok=True)
        if (self.output / 'complete.json').exists():
            raise ValueError('Completed stage already exists')
        self.protocol = json.loads(CONFIG.read_text())
        if digest(SPLIT) != self.protocol['split_sha256']:
            raise ValueError('Reserved split changed')
        self.split = json.loads(SPLIT.read_text())['records_by_song']
        torch.manual_seed(self.protocol['critic_seed'])
        if cpu:
            torch.set_num_threads(4)
            self.policy, self.decoder, self.hashes = load_local_models(work)
            runtime.mark = perf_counter
        else:
            cfg = yaml.safe_load((runtime.SOURCE / 'configs/actor_critic_music_trans_400.yaml').read_text())
            self.policy, self.decoder, _, self.hashes = runtime.load_models(work, Path('/vol/assets'), cfg)
        self.policy.eval().requires_grad_(False)
        self.decoder.eval().requires_grad_(False)
        self.device = next(self.policy.parameters()).device
        self.actor, self.critic = self.policy.gpt_head, self.policy.critic_net
        self.starts = self.protocol['starts']
        self.first, self.stop = self.protocol['scored_frames']
        self.steps = (self.stop - self.first) // self.policy.music_sample_size
        assert self.first == self.policy.music_sample_size and self.steps == 150
        self.temperature = self.protocol['temperature']
        self.songs, self.records = {}, {}
        self.provenance = dict(checkpoints=self.hashes, protocol_sha256=digest(CONFIG),
                               initial_actor=runtime.fingerprint(self.actor), initial_critic=runtime.fingerprint(self.critic),
                               device=str(self.device), torch=str(torch.__version__))

    def load_panel(self, panel):
        self.songs, self.records = {}, {}
        rows = json.loads((INVENTORIES / (panel + '_tokens.json')).read_text())['records']
        expected = sorted((song, name) for song, names in self.split[panel].items() for name in names)
        if sorted((r['song'], r['record']) for r in rows) != expected:
            raise ValueError('Inventory disagrees with reserved split')
        pad = self.policy.padding_size * self.first
        for row in sorted(rows, key=lambda r: r['record']):
            path = ROOT / row['artifact']
            if digest(path) != row['sha256']:
                raise ValueError('Input changed: ' + str(path))
            with np.load(path, allow_pickle=False) as data:
                native = data['music']
                music = np.pad(np.concatenate((native, native[-1:])), ((pad, pad), (0, 0)))
                music = torch.from_numpy(music).to(self.device)
                self.songs.setdefault(row['song'], (music[:self.stop + 2*pad], native[:, 53]))
                if panel == 'adaptation':
                    self.records[row['record']] = dict(song=row['song'], targets=row['targets'], music=music,
                                                       codes=torch.from_numpy(data['codes']).long().to(self.device))

    def train_arm(self, arm, seed):
        cfg = self.protocol
        self.load_panel('adaptation')
        reference = deepcopy(self.actor)
        frozen = [self.policy.music_trans, self.policy.gpt_base, self.decoder, reference]
        before = [runtime.fingerprint(m) for m in frozen]
        self.actor.requires_grad_(True)
        self.critic.requires_grad_(arm != 'bc')
        opts = dict(lr=cfg['learning_rate'], betas=tuple(cfg['adam_betas']))
        actor_opt = torch.optim.Adam(self.actor.parameters(), **opts)
        if arm != 'bc':
            critic_opt = torch.optim.Adam(self.critic.parameters(), **opts)
            check_optimizers(actor_opt, critic_opt, self.policy)
        songs = sorted(self.songs)
        log = []
        for idx in range(cfg['rounds']):
            started = perf_counter()
            rng_seed = seed * 100000 + idx
            record = dict(round=idx+1, sampling_seed=rng_seed)
            demos = None
            if arm != 'rl':
                indices = demonstration_indices(self.records, rng_seed, cfg['demo_pairs'])
                record['targets'] = {name: ids.tolist() for name, ids in indices.items()}
                demos = (batch for name, ids in indices.items() for batch in demonstration_batches(
                    self.policy, self.records[name]['music'], self.records[name]['codes'], ids, microbatch=8))
            if arm == 'bc':
                actor_opt.zero_grad()
                total, count = 0.0, 0
                for state, targets in demos:
                    logits = last_logits(self.actor, state)
                    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction='sum')
                    (loss / cfg['demo_pairs']).backward()
                    total += loss.item()
                    count += len(targets)
                if count != cfg['demo_pairs'] or not np.isfinite(total):
                    raise ValueError('Invalid teacher-forced target batch')
                record.update(bc_grad_norm=grad_norm(self.actor), bc_mean_pair_nll=total/count, bc_target_pairs=count)
                actor_opt.step()
            else:
                slots = range(idx * cfg['batch'], (idx + 1) * cfg['batch'])
                panel = [(songs[(i + seed) % len(songs)], (i // len(songs)) % len(self.starts), i) for i in slots]
                samples, cases, _ = self.generate(panel, rng_seed, training=True, audit=(idx == 0))
                returns = torch.tensor([c['normalized_bin'] for c in cases], device=self.device)
                record.update(cases=cases, **update(self.policy, reference, samples, returns, actor_opt, critic_opt,
                              self.temperature, audit=(idx == 0), demo_batches=demos,
                              bc_weight=cfg['bc_weight'] if demos is not None else 0.0))
                del samples
            record['seconds'] = perf_counter() - started
            log.append(record)
            save_json(self.output / 'training.json', log)
            print(f'{arm}-{seed} round {idx+1}/{cfg["rounds"]} in {record["seconds"]:.1f}s', flush=True)
        if [runtime.fingerprint(m) for m in frozen] != before or any(
                p.grad is not None for m in frozen for p in m.parameters()):
            raise ValueError('Frozen module changed')
        if arm == 'bc' and runtime.fingerprint(self.critic) != self.provenance['initial_critic']:
            raise ValueError('BC updated the critic')
        endpoint = self.output / 'actor.pt'
        tmp = endpoint.with_suffix('.tmp')
        torch.save(self.actor.state_dict(), str(tmp))
        tmp.replace(endpoint)
        save_json(self.output / 'complete.json', dict(arm=arm, seed=seed, rounds=len(log),
                  sha256=digest(endpoint), actor=runtime.fingerprint(self.actor), **self.provenance))

    def evaluate_all(self):
        cfg = self.protocol
        endpoints = {}
        for arm, seed in product(cfg['arms'], cfg['seeds']):
            name = f'{arm}-{seed}'
            path = self.root / name / 'actor.pt'
            meta = json.loads((path.parent / 'complete.json').read_text())
            if (meta['rounds'] != cfg['rounds'] or meta['arm'] != arm or meta['seed'] != seed
                    or meta['sha256'] != digest(path) or any(meta[k] != self.provenance[k] for k in
                    ('initial_actor', 'initial_critic', 'checkpoints', 'protocol_sha256'))):
                raise ValueError('Endpoint mismatch: ' + name)
            endpoints[name] = (path, meta['actor'])
        frozen = deepcopy(self.actor.state_dict())
        for group in ['validation', 'reserved_test']:
            self.load_panel(group)
            panel = list(product(sorted(self.songs), range(len(self.starts)), range(cfg['draws'])))
            for name in ['frozen'] + list(endpoints):
                if name == 'frozen':
                    self.actor.load_state_dict(frozen)
                else:
                    path, checksum = endpoints[name]
                    self.actor.load_state_dict(torch.load(str(path), map_location='cpu'))
                    if runtime.fingerprint(self.actor) != checksum:
                        raise ValueError('Actor reload mismatch')
                rows = []
                for i in range(0, len(panel), cfg['batch']):
                    members = panel[i:i + cfg['batch']]
                    keep = [(idx, song) for idx, (song, start, draw) in enumerate(members)
                            if group == 'reserved_test' and song in cfg['review_songs'] and start == draw == 0
                            and (name == 'frozen' or name.endswith('-42'))]
                    archive = self.output / 'batch.npz' if keep else None
                    _, cases, _ = self.generate(members, cfg['evaluation_seed'] + i, archive=archive)
                    if keep:
                        with np.load(archive) as data:
                            motions = data['raw']
                            for idx, song in keep:
                                np.save(self.output / f'{song}_{name}.npy', motions[idx])
                        archive.unlink()
                    rows.extend(cases)
                save_json(self.output / f'{group}_{name}.json', rows)
                print(f'Evaluated {group} {name} ({len(rows)} cases)', flush=True)
        save_json(self.output / 'complete.json', self.provenance)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('stage')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        run = Pilot(args.root, args.stage, Path(directory), args.cpu)
        if args.stage == 'evaluation':
            run.evaluate_all()
        else:
            arm, seed = args.stage.rsplit('-', 1)
            if arm not in run.protocol['arms'] or int(seed) not in run.protocol['seeds']:
                raise ValueError('Unknown training arm')
            run.train_arm(arm, int(seed))
