"""Shared fixed definitions for the 20 s and action-budget-matched 4.8 s curricula."""
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHORT = ROOT/'configs/track_a_short.json'


def run_id():
    name = os.environ.get('TRACK_A_RUN_ID','study1')
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,47}',name):
        raise ValueError('Invalid Track A run directory')
    return name


def lock_path(name):
    filename = 'track_a_locked.json' if name=='study1' else 'track_a_locked_'+name+'.json'
    return ROOT/'configs'/filename


def short_config():
    return json.loads(SHORT.read_text())


def arm_settings(base, arm):
    if arm in base['arms']:
        return base['arms'][arm], base['rounds'], 150, 'origin'
    extra = short_config()
    mode = extra['arms'][arm]
    assert extra['rounds']*extra['training_steps'] == base['rounds']*150
    return base['arms'][extra['parent_arm']], extra['rounds'], extra['training_steps'], mode


def scaled_arms(base, scale):
    return list(base['arms']) + (list(short_config()['arms']) if scale else [])
