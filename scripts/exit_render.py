"""Render synchronized side-by-side clips: Frozen N=1 | ExIt head-only | ExIt music+LoRA | Frozen SMC-8.

N=1 panels are the CRN evaluation rollouts for (song, start 0, draw 0) -- all three share the same Gumbel noise --
decoded on CPU from their stored codes. The SMC-8 panel is the locked test-time-search output (start 0, run 0) from
runs/test_time_search/tts_locked-frozen (read-only).

python -m scripts.exit_render --eval runs/expert_iteration/<eval_run> --head exit_sft_head-42 \
    --repr exit_sft_repr-42 --output reports/expert_iteration
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts.exit_common import ROOT, STARTS, sha256_file
from scripts.render_midpoint_beat_clips import render_panel

TTS = ROOT / 'runs/test_time_search/tts_locked-frozen/lock_frozen_a/frozen'


def rollout_raw(decoder, job_dir, cond, song, start=0, draw=0):
    rows = json.loads((job_dir / f'{cond}.json').read_text())
    r = next(x for x in rows if x['song'] == song and x['start'] == start and x['draw'] == draw)
    codes = torch.tensor([[STARTS[start]] + r['codes']]).long()
    with torch.no_grad():
        raw = decoder.decode(([codes[:, :, 0].contiguous()], [codes[:, :, 1].contiguous()]))[0].numpy()
    return raw, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', type=Path, required=True)
    ap.add_argument('--head', required=True)
    ap.add_argument('--repr', required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--songs', nargs='+', default=['reserved_test:mHO2', 'reserved_test:mJB0', 'reserved_test:mJB3',
                                                     'finedance_test:fd_012'])
    args = ap.parse_args()
    from scripts.bc_update_probe import load_local_models
    rendered = []
    with TemporaryDirectory() as tmp:
        _, decoder, _ = load_local_models(Path(tmp))
        decoder.eval()
        for item in args.songs:
            panel, song = item.split(':')
            cond = 'fd_matched' if panel == 'finedance_test' else 'rt_matched'
            panels, labels, meta = [], [], []
            for job, label in (('frozen', 'Frozen N=1'), (args.head, 'ExIt head-only N=1'),
                               (args.repr, 'ExIt music+LoRA N=1')):
                raw, r = rollout_raw(decoder, args.eval / job, cond, song)
                panels.append(raw)
                labels.append(f'{label} F1={r["f1_100ms"]:.2f}')
                meta.append(dict(job=job, f1_100ms=r['f1_100ms'], code_sha256=r['code_sha256']))
            smc = TTS / f'{panel}_{song}_smc8_argmax.npy'
            panels.append(np.load(smc, allow_pickle=False))
            labels.append('Frozen SMC-8 (search)')
            meta.append(dict(job='tts_locked-frozen smc8 argmax', source=str(smc.relative_to(ROOT))))
            n = min(len(p) for p in panels)
            panels = [p[:n] for p in panels]
            if panel == 'finedance_test':
                audio = ROOT / 'data/track_b/finedance_test' / f'{song.split("_")[1]}_slice_0.wav'
            else:
                audio = ROOT / 'data/bc_exploration' / f'{song}.wav'
            dest = args.output / f'{song}_exit_comparison.mp4'
            render_panel(panels, labels, audio, 8, dest)
            rendered.append(dict(song=song, panel=panel, video=str(dest.resolve().relative_to(ROOT)), labels=labels,
                                 panels=meta, audio_sha256=sha256_file(audio), start=0, draw=0))
            print(f'rendered {dest}', flush=True)
    (args.output / 'rendered_videos.json').write_text(json.dumps(rendered, indent=2) + '\n')


if __name__ == '__main__':
    main()
