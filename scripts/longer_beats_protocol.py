"""Shared provenance, panel, and absolute training schedule for the follow-up."""
import hashlib
import json
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    'continuation': 'longer_beats_frozen.json',
    'protocol': 'midpoint_beat_frozen.json',
    'split': 'midpoint_beat_split.json',
}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        hasher = hashlib.sha256()
        for data in iter(lambda: stream.read(1024**2), b''):
            hasher.update(data)
    return hasher.hexdigest()


def configs(directory, staged=False):
    paths = {key: directory / (key + '.json' if staged else name)
             for key, name in CONFIGS.items()}
    experiment, protocol, split = (read(paths[key]) for key in CONFIGS)
    for key in ('protocol', 'split'):
        if digest(paths[key]) != experiment[key + '_sha256']:
            raise ValueError(f'Original {key} hash differs from the follow-up protocol')
    for name, expected in experiment['midpoint_source_sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Midpoint source differs from the pinned version: {name}')
    arms = {f'{objective}-{seed}' for objective, seed in
            product(protocol['objectives'], protocol['training_seeds'])}
    if (experiment['status'] != 'frozen' or split['status'] != 'frozen'
            or set(experiment['parents']) != arms
            or experiment['parent_round'] != protocol['rounds']
            or experiment['validation_rounds'][-1] != experiment['primary_round']):
        raise ValueError('Invalid frozen continuation')
    return experiment, protocol, split, digest(paths['continuation'])


def training_panel(songs, starts, batch, training_seed, round_id):
    index = round_id - 1
    slots = range(index * batch, (index + 1) * batch)
    panel = [(songs[(slot + training_seed) % len(songs)], (slot // len(songs)) % starts, slot)
             for slot in slots]
    return panel, training_seed * 100000 + index


def evaluation_panel(songs, starts, draws):
    return list(product(songs, range(starts), range(draws)))


def stages(experiment):
    budget = experiment['budget']
    plan = {'reference': budget['reference_timeout_seconds']}
    for round_id in experiment['validation_rounds']:
        for arm in experiment['parents']:
            plan[f'{arm}-r{round_id:03d}'] = budget['training_stage_timeout_seconds']
    if experiment['test_follow_up']:
        plan['follow-up'] = budget['follow_up_timeout_seconds']
    return plan


def stage_round(stage, experiment):
    arm, suffix = stage.rsplit('-r', 1)
    end = int(suffix)
    previous = [experiment['parent_round'], *experiment['validation_rounds']]
    return arm, previous[previous.index(end) - 1], end
