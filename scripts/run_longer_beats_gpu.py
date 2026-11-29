"""Continue frozen midpoint actor–critic checkpoints under the legacy GPU runtime."""
import argparse
from collections import defaultdict
from copy import deepcopy
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from scripts import benchmark_cycle_gpu as runtime
from scripts.longer_beats_metrics import code_statistics, condition_statistics
from scripts.longer_beats_protocol import configs, digest, evaluation_panel, read, stage_round, training_panel
from scripts.midpoint_actor_critic import collect
from scripts.run_midpoint_beats_gpu import Run, save_json, state_to_cpu


def announce(message):
    print(f'Durable {message}', flush=True)
    if os.environ.get('LONGER_BEATS_VOLUME_BARRIER') == '1' and sys.stdin.readline() != 'committed\n':
        raise RuntimeError('Modal volume commit was interrupted')


def verified_checkpoint(directory, record, arm, round_id, continuation_hash):
    filename = f'round_{round_id:03d}.pt'
    path = directory / filename
    if (record['arm'] != arm or record['round'] != round_id
            or record['continuation_sha256'] != continuation_hash
            or record['checkpoint_sha256'] != digest(path)):
        raise ValueError(f'Unverified checkpoint {path}')
    return path


class Continuation(Run):
    def __init__(self, root, stage, attempt):
        self.experiment, _, self.split, self.continuation_hash = configs(root, staged=True)
        self.stage = stage
        self.attempt = attempt
        self.evaluation_seconds = 0.0
        self._scratch = TemporaryDirectory(prefix='longer-beats-')
        workspace = Path(self._scratch.name)
        for name in ('protocol.json', 'split.json', 'features'):
            (workspace / name).symlink_to(root / name)
        super().__init__(workspace, 'test' if stage == 'follow-up' else stage)
        self.root = root
        self.output = root / stage / f'attempt-{attempt}'
        if self.manifest['torch'] != '1.6.0+cu101' or self.manifest['gpu'] != 'Tesla T4':
            raise ValueError('Continuation requires the original CUDA runtime and GPU')

    def parent(self, arm):
        directory = self.root.parent / self.experiment['parent_run'] / arm
        path = directory / 'last.pt'
        record = read(directory / 'summary.json')
        expected = self.experiment['parents'][arm]
        if (record['rounds'] != self.experiment['parent_round']
                or record['checkpoint_sha256'] != expected or digest(path) != expected):
            raise ValueError(f'Parent checkpoint hash or round mismatch for {arm}')
        return path, expected

    def completed(self, stage):
        for attempt in (1, 2, 3):
            directory = self.root / stage / f'attempt-{attempt}'
            path = directory / 'summary.json'
            if path.exists():
                record = read(path)
                if record['continuation_sha256'] != self.continuation_hash or record['stage'] != stage:
                    raise ValueError(f'Unexpected completed stage {path}')
                return directory, record
        raise ValueError(f'Missing completed stage {stage}')

    def verify_optimizer_steps(self, round_id):
        for optimizer in (self.actor_opt, self.critic_opt):
            parameters = [p for group in optimizer.param_groups for p in group['params']]
            if any(p not in optimizer.state or int(optimizer.state[p]['step']) != round_id
                   for p in parameters):
                raise ValueError(f'Adam steps disagree with round {round_id}')

    def training(self):
        arm, first, end = stage_round(self.stage, self.experiment)
        objective, seed = arm.split('-')
        seed = int(seed)
        if first == self.experiment['parent_round']:
            checkpoint, sha = self.parent(arm)
        else:
            previous_stage = f'{arm}-r{first:03d}'
            _, record = self.completed(previous_stage)
            directory = self.root / previous_stage / f"attempt-{record['checkpoint_attempt']}"
            checkpoint = verified_checkpoint(directory, record, arm, first, self.continuation_hash)
            sha = record['checkpoint_sha256']

        start = first
        records = []
        if self.attempt > 1:
            previous = self.output.parent / 'attempt-1'
            progress = previous / 'progress.json'
            if progress.exists():
                record = read(progress)
                start = record['round']
                if not first < start <= end or record['input_checkpoint_sha256'] != sha:
                    raise ValueError('Recovery checkpoint is outside the authorized stage lineage')
                checkpoint = verified_checkpoint(previous, record, arm, start, self.continuation_hash)
                for round_id in range(first + 1, start + 1):
                    path = previous / f'train_{round_id:03d}.json'
                    if digest(path) != record['log_sha256'][str(round_id)]:
                        raise ValueError(f'Unverified recovery log {path}')
                    records.append(read(path))

        self.restore(checkpoint, arm, start)
        self.verify_optimizer_steps(start)
        save_json(self.output / 'start.json', dict(arm=arm, first_round=first, restored_round=start,
                  checkpoint_sha256=digest(checkpoint), input_checkpoint_sha256=sha))
        announce(f'{arm} restored round {start}')

        superseded = None
        for round_id in range(start + 1, end + 1):
            started = runtime.mark()
            panel, seed_for_round = training_panel(self.groups['adaptation'], len(self.starts),
                                                  self.protocol['batch'], seed, round_id)
            samples, rows, times = self.generate(panel, seed_for_round, training=True)
            update = self.train_step(samples, rows, objective, audit=round_id == self.experiment['primary_round'])
            del samples
            record = dict(round=round_id, sampling_seed=seed_for_round, cases=rows, **times, **update,
                          train_seconds=runtime.mark() - started)
            records.append(record)
            path = self.output / f'train_{round_id:03d}.json'
            save_json(path, record)
            if round_id % self.experiment['checkpoint_interval'] == 0 or round_id == end:
                self.verify_optimizer_steps(round_id)
                saved = self.checkpoint(round_id, arm)
                saved = saved.rename(saved.with_name(f'round_{round_id:03d}.pt'))
                log_hashes = {}
                for r in records:
                    n = r['round']
                    owner = self.output if n > start else self.output.parent / 'attempt-1'
                    log_hashes[str(n)] = digest(owner / f'train_{n:03d}.json')
                save_json(self.output / 'progress.json',
                          dict(arm=arm, round=round_id, checkpoint_sha256=digest(saved),
                               continuation_sha256=self.continuation_hash, input_checkpoint_sha256=sha,
                               log_sha256=log_hashes))
            announce(f'{arm} completed train round {round_id}, {len(rows)} trajectories')
            if round_id % self.experiment['checkpoint_interval'] == 0 or round_id == end:
                if superseded is not None:
                    superseded.unlink()
                superseded = saved

        if start == end:
            # Retain the earlier completed checkpoint under its original attempt.
            endpoint = checkpoint
        else:
            endpoint = self.output / f'round_{end:03d}.pt'
        self.restore(endpoint, arm, end)
        self.verify_optimizer_steps(end)
        count = self.panel('validation', f'validation_{end:03d}', self.experiment['validation_draws'])
        return dict(arm=arm, round=end, first_round=first, restored_round=start,
                    checkpoint_sha256=digest(endpoint), checkpoint_attempt=1 if start == end else self.attempt,
                    input_checkpoint_sha256=sha, train_cases=len(records) * self.protocol['batch'],
                    new_train_cases=(end - start) * self.protocol['batch'], evaluation_cases=count)

    def panel(self, group, name, draws):
        panel = evaluation_panel(self.groups[group], len(self.starts), draws)
        rows = []
        batch_size = self.protocol['batch']
        for offset in range(0, len(panel), batch_size):
            started = runtime.mark()
            batch = panel[offset:offset+batch_size]
            entropies = []

            def entropy_hook(_head, _args, result):
                logits = torch.stack([branch[:, -1] for branch in result[:2]], dim=1)
                logp = F.log_softmax(logits / self.temperature, dim=-1)
                entropies.append(-(logp.exp() * logp).sum(-1))

            handle = self.actor.register_forward_hook(entropy_hook)
            archive = self.output / f'{name}_{offset:03d}.npz'
            try:
                samples, cases, _ = self.generate(batch, self.protocol['eval_seed'] + offset, archive=archive)
            finally:
                handle.remove()
            entropy = torch.stack(entropies).mean(0).cpu().numpy()
            codes = samples.codes[:, 1:].cpu().numpy()
            for i, row in enumerate(cases):
                row.update(code_statistics(codes[i], self.experiment['repetition_window_steps']))
                row['upper_action_entropy'], row['lower_action_entropy'] = map(float, entropy[i])
            if group == 'validation':
                with np.load(archive, allow_pickle=False) as arrays:
                    for i, condition in enumerate(batch):
                        if list(condition) in self.experiment['clip_conditions']:
                            song, start, draw = condition
                            np.save(self.output / f'clip_{name}_{song}_{start}_{draw}.npy', arrays['raw'][i])
            save_json(self.output / f'batch_{name}_{offset:03d}.json', cases)
            rows.extend(cases)
            self.evaluation_seconds += runtime.mark() - started
            announce(f'{name} evaluated {len(cases)} trajectories')
        groups = defaultdict(list)
        for row in rows:
            groups[row['song'], row['start']].append(row)
        conditions = [dict(song=song, start=start, **condition_statistics(cases))
                      for (song, start), cases in groups.items()]
        save_json(self.output / f'{name}.json', dict(mode='stochastic', group=group, cases=rows,
                                                    conditions=conditions))
        return len(rows)

    def resume_check(self, parent):
        config = self.experiment['resume_check']
        arm = config['arm']
        round_id = self.experiment['parent_round']
        seed = int(arm.split('-')[1])
        self.restore(parent, arm, round_id)
        self.verify_optimizer_steps(round_id)

        def step(n):
            panel, rng = training_panel(self.groups['adaptation'], len(self.starts),
                                        self.protocol['batch'], seed, n)
            panel = panel[:config['trajectories_per_branch']]
            music = torch.stack([self.songs[song][0] for song, _, _ in panel])
            initial = torch.tensor([self.starts[i] for _, i, _ in panel], device=music.device)
            samples = collect(self.policy, music, initial, config['steps'], self.temperature, rng, True)
            rewards = [dict(normalized_bin=0.75 + i / 16) for i in range(len(panel))]
            stats = self.train_step(samples, rewards, 'bin', audit=False)
            rng_probe = (torch.rand(4), torch.rand(4, device=music.device).cpu())
            return (samples.codes.cpu(), samples.log_prob.cpu(), rng_probe,
                    {k: v for k, v in stats.items() if k != 'update_seconds'})

        step(round_id + 1)
        disposable = self.checkpoint(round_id + 1, 'disposable-' + arm)
        uninterrupted = step(round_id + 2)
        names = ('actor', 'critic', 'actor_opt', 'critic_opt')
        expected = {name: deepcopy(state_to_cpu(getattr(self, name).state_dict())) for name in names}
        self.restore(disposable, 'disposable-' + arm, round_id + 1)
        resumed = step(round_id + 2)
        if not runtime.equal_state(uninterrupted, resumed):
            raise ValueError('Reload changed codes, likelihoods, RNG probes, or update diagnostics')
        for name in names:
            actual = state_to_cpu(getattr(self, name).state_dict())
            if not runtime.equal_state(expected[name], actual):
                raise ValueError(f'Reload changed next-step state: {name}')
        self.verify_optimizer_steps(round_id + 2)
        disposable.unlink()
        save_json(self.output / 'resume_check.json',
                  dict(verified=True, arm=arm, steps=config['steps'], trajectories=3 * config['trajectories_per_branch'],
                       actor_updates=3, critic_updates=3, scored_frames=0, synthetic_returns=True))
        announce('disposable continuation equivalence verified')

    def reference_panels(self):
        parents = {arm: self.parent(arm)[0] for arm in self.experiment['parents']}
        draws = self.experiment['validation_draws']
        count = self.panel('validation', 'validation_baseline', draws)
        self.resume_check(parents[self.experiment['resume_check']['arm']])
        for arm, path in parents.items():
            self.restore(path, arm, self.experiment['parent_round'])
            self.verify_optimizer_steps(self.experiment['parent_round'])
            count += self.panel('validation', f'validation_{arm}_025', draws)
        return dict(evaluation_cases=count)

    def follow_up(self):
        self.completed('reference')
        endpoints = []
        for number in self.experiment['validation_rounds']:
            for arm in self.experiment['parents']:
                stage = f'{arm}-r{number:03d}'
                _, record = self.completed(stage)
                if number == self.experiment['primary_round']:
                    directory = self.root / stage / f"attempt-{record['checkpoint_attempt']}"
                    endpoints.append((arm, verified_checkpoint(directory, record, arm, number,
                                                               self.continuation_hash)))
        count = 0
        for arm, path in endpoints:
            self.restore(path, arm, self.experiment['primary_round'])
            self.verify_optimizer_steps(self.experiment['primary_round'])
            count += self.panel('test', f'follow_up_{arm}', self.protocol['test_draws'])
        return dict(evaluation_cases=count)


def main(root, stage, attempt):
    started = runtime.mark()
    run = Continuation(root, stage, attempt)
    setup_seconds = runtime.mark() - started
    if stage == 'reference':
        summary = run.reference_panels()
    elif stage == 'follow-up':
        summary = run.follow_up()
    else:
        run.completed('reference')
        summary = run.training()
    if [runtime.fingerprint(module) for module in run.frozen] != run.initial_frozen:
        raise ValueError('A frozen component changed')
    save_json(run.output / 'summary.json',
              dict(**summary, stage=stage, attempt=attempt, manifest=run.manifest,
                   continuation_sha256=run.continuation_hash, setup_seconds=setup_seconds,
                   evaluation_seconds=run.evaluation_seconds,
                   worker_seconds=runtime.mark() - started,
                   peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3, frozen_verified=True))
    announce(f'{stage} durable summary')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('stage')
    parser.add_argument('attempt', type=int, choices=(1, 2, 3))
    args = parser.parse_args()
    main(args.root, args.stage, args.attempt)
