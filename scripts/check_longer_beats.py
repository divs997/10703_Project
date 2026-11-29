"""Check the historical schedule and exercise checkpoint/update equivalence on CPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from scripts.longer_beats_metrics import code_statistics, condition_statistics
from scripts.longer_beats_protocol import ROOT, configs, digest, read, training_panel
from scripts.midpoint_actor_critic import collect
from scripts.run_longer_beats_gpu import Continuation, verified_checkpoint


class Head(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.upper = nn.Linear(3, classes)
        self.lower = nn.Linear(3, classes)

    def forward(self, state):
        return self.upper(state), self.lower(state), None, None, None, None


class TinyPolicy(nn.Module):
    music_sample_size = 1
    padding_size = 0

    def __init__(self):
        super().__init__()
        self.gpt_head = Head(6)
        self.critic_net = Head(1)
        self.music_trans = nn.Identity()

    def get_block_size(self):
        return 5

    def gpt_base(self, upper, lower, music):
        return torch.stack((upper / 6, lower / 6, music[..., 0]), dim=-1)


def check_schedule(experiment, protocol, split):
    parent = ROOT / 'runs/midpoint_beats' / experiment['parent_run']
    songs = [p['song_id'] for p in split['pairs'] if p['split'] == 'adaptation']
    total = 0
    for arm, sha in experiment['parents'].items():
        summary = read(parent / arm / 'summary.json')
        assert summary['checkpoint_sha256'] == sha
        assert summary['manifest']['split_sha256'] == experiment['split_sha256']
        assert summary['manifest']['protocol_sha256'] == experiment['protocol_sha256']
        seed = int(arm.split('-')[1])
        records = read(parent / arm / 'training.json')
        assert [r['round'] for r in records] == list(range(1, 26))
        slots = []
        seeds = []
        for number in range(1, 101):
            panel, sampler_seed = training_panel(songs, len(split['starts']), protocol['batch'], seed, number)
            slots.extend(row[2] for row in panel)
            seeds.append(sampler_seed)
            if number <= 25:
                logged = records[number - 1]['cases']
                assert panel == [(r['song'], r['start'], r['draw']) for r in logged]
                total += len(logged)
        assert slots == list(range(1600)) and seeds == list(range(seed * 100000, seed * 100000 + 100))
        assert slots[399:402] == [399, 400, 401]
    return total


def check_code_metrics():
    codes = np.array([[1, 2], [1, 2], [3, 4], [1, 2], [1, 2]])
    row = code_statistics(codes, [2, 4])
    np.testing.assert_allclose(row['repeated_2gram_fraction'], 0.25)
    np.testing.assert_allclose(row['adjacent_repeat_fraction'], 0.5)
    assert row['upper_unique_codes'] == row['lower_unique_codes'] == 2
    assert row['upper_code_counts'] == {1: 4, 3: 1}
    a = dict(row, code_sha256='a', speed_signature=[0., 0.])
    b = dict(row, code_sha256='b', speed_signature=[3., 4.])
    result = condition_statistics([a, a, b])
    assert result['duplicate_pairs'] == 1 and result['total_pairs'] == 3
    np.testing.assert_allclose(result['speed_signature_distance'], 10 / 3)


def check_resume(experiment):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    run = Continuation.__new__(Continuation)
    run.policy = TinyPolicy().eval()
    run.actor, run.critic = run.policy.gpt_head, run.policy.critic_net
    run.reference = Head(6).eval().requires_grad_(False)
    run.reference.load_state_dict(run.actor.state_dict())
    run.actor_opt = torch.optim.Adam(run.actor.parameters(), lr=1e-5, betas=(0.5, 0.999))
    run.critic_opt = torch.optim.Adam(run.critic.parameters(), lr=1e-5, betas=(0.5, 0.999))
    run.temperature = 1
    run.experiment = experiment
    run.protocol = dict(batch=16)
    run.groups = dict(adaptation=['toy'])
    run.starts = [[0, 1], [2, 3]]
    music = torch.linspace(-1, 1, 20)[None, :, None]
    run.songs = {'toy': (music[0], None)}
    run.manifest = dict(baseline_sha256={}, split_sha256='toy', protocol_sha256='toy',
                        frozen=[], initial_actor='toy', initial_critic='toy', trainable=['toy'])
    auxiliary_rng = torch.Generator().manual_seed(7)

    with TemporaryDirectory() as work, patch('scripts.benchmark_cycle_gpu.mark', perf_counter), \
            patch.object(torch.cuda, 'get_rng_state', auxiliary_rng.get_state), \
            patch.object(torch.cuda, 'set_rng_state', auxiliary_rng.set_state):
        run.output = Path(work)
        initial = torch.tensor(run.starts[:1])
        for round_id in range(1, 26):
            samples = collect(run.policy, music, initial, 5, 1, round_id, True)
            run.train_step(samples, [{'normalized_bin': .75}], 'bin', audit=False)
        run.verify_optimizer_steps(25)
        parent = run.checkpoint(25, 'bin-42').rename(run.output / 'round_025.pt')
        record = dict(arm='bin-42', round=25, continuation_sha256='toy', checkpoint_sha256=digest(parent))
        assert verified_checkpoint(run.output, record, 'bin-42', 25, 'toy') == parent
        with parent.open('ab') as stream:
            stream.write(b'tampering')
        try:
            verified_checkpoint(run.output, record, 'bin-42', 25, 'toy')
        except ValueError:
            pass
        else:
            raise AssertionError('Digest mismatch was accepted')
        with parent.open('rb+') as stream:
            stream.truncate(parent.stat().st_size - len(b'tampering'))
        run.resume_check(parent)
        assert read(run.output / 'resume_check.json')['verified']


if __name__ == '__main__':
    experiment, protocol, split, _ = configs(ROOT / 'configs')
    total = check_schedule(experiment, protocol, split)
    check_code_metrics()
    check_resume(experiment)
    print(f'Passed schedule audit of {total} logged trajectories, code diagnostics, '
          'checkpoint tamper rejection, and uninterrupted vs. restored CPU Adam updates.')
