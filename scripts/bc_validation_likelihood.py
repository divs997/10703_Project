"""Measure next-token imitation on validation performances with fixed trained actors."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F

from scripts.bc_update_probe import demonstration_batches, load_local_models
from scripts.midpoint_actor_critic import last_logits
from scripts.rescore_midpoint_pilot import ROOT, digest
from scripts.run_midpoint_beats_gpu import save_json


@torch.no_grad()
def evaluate(run, output, work):
    torch.set_num_threads(4)
    cfg = json.loads((ROOT / 'configs/bc_pilot.json').read_text())
    split_file = ROOT / 'configs/bc_exploration_split.json'
    assert digest(split_file) == cfg['split_sha256']
    songs = json.loads(split_file.read_text())['records_by_song']['validation']
    torch.manual_seed(cfg['critic_seed'])
    policy, decoder, hashes = load_local_models(work)
    del decoder
    policy.eval().requires_grad_(False)
    heads = {'frozen': policy.gpt_head}
    for arm in cfg['arms']:
        for seed in cfg['seeds']:
            label = f'{arm}-{seed}'
            checkpoint = run / label / 'actor.pt'
            meta = json.loads((checkpoint.parent / 'complete.json').read_text())
            assert meta['rounds'] == cfg['rounds'] and meta['checkpoints'] == hashes
            assert meta['sha256'] == digest(checkpoint)
            head = deepcopy(policy.gpt_head)
            head.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
            heads[label] = head
    rows = []
    records = json.loads((ROOT / 'reports/bc_exploration/validation_tokens.json').read_text())['records']
    assert [(r['song'], r['record']) for r in records] == [(s, n) for s, ns in songs.items() for n in ns]
    pad = policy.padding_size * policy.music_sample_size
    for r in records:
        path = ROOT / r['artifact']
        assert digest(path) == r['sha256']
        with np.load(path, allow_pickle=False) as data:
            codes = torch.from_numpy(data['codes']).long()
            native = data['music']
        music = torch.from_numpy(np.pad(np.concatenate((native, native[-1:])), ((pad, pad), (0, 0))))
        # Each head sees identical frozen states. Targets include every complete next token once.
        pairs = 0
        losses = {name:0.0 for name in heads}
        for state, target in demonstration_batches(policy, music, codes, range(1,len(codes)), microbatch=8):
            for name, head in heads.items():
                logits = last_logits(head, state)
                losses[name] += F.cross_entropy(logits.flatten(0, 1), target.flatten(), reduction='sum').item()
            pairs += len(target)
        assert pairs == r['targets'] and np.isfinite(list(losses.values())).all()
        rows.append(dict(song=r['song'], pairs=pairs, mean_pair_nll={n:v/pairs for n,v in losses.items()}))
        print(f'Validation imitation scored {r["song"]}, {pairs} token pairs', flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, dict(run_id=run.name, panel='validation', device='cpu', torch=str(torch.__version__),
              songs=rows, pairs=sum(r['pairs'] for r in rows),
              song_weighted_mean_pair_nll={n:float(np.mean([r['mean_pair_nll'][n] for r in rows])) for n in heads}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/bc_pilot/validation_imitation.json')
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        evaluate(args.run, args.output, Path(tmp))
