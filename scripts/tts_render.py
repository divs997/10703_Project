"""Render synchronized side-by-side clips: Frozen N=1 | Track B dpo_gated | Best-of-8 | SMC-8 (start 0, run 0).

python -m scripts.tts_render --run runs/test_time_search/<locked_run> --stage <stage> --smc <method> \
    --output reports/test_time_search
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.render_midpoint_beat_clips import render_panel

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--stage', required=True)
    parser.add_argument('--bon', default='bon16')
    parser.add_argument('--dpo-bon', default='bon8')
    parser.add_argument('--dpo-policy', default='dpo_gated-42')
    parser.add_argument('--dpo-run', type=Path, help='Run dir holding the dpo_gated stage (default: --run)')
    parser.add_argument('--dpo-stage', help='Stage name for dpo_gated (default: --stage)')
    parser.add_argument('--smc', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--songs', nargs='+', default=['reserved_test:mHO2', 'reserved_test:mJB0', 'reserved_test:mJB3',
                                                         'finedance_test:fd_012'])
    args = parser.parse_args()
    froz = args.run / args.stage / 'frozen'
    dpo = (args.dpo_run or args.run) / (args.dpo_stage or args.stage) / args.dpo_policy
    rendered = []
    for item in args.songs:
        panel, song = item.split(':')
        items = [
            ('Frozen N=1', froz / f'{panel}_{song}_{args.bon}_1.npy'),
            ('Track B dpo_gated N=1', dpo / f'{panel}_{song}_{args.dpo_bon}_1.npy'),
            ('Frozen Best-of-8', froz / f'{panel}_{song}_{args.bon}_8.npy'),
            ('Frozen SMC-8', froz / f'{panel}_{song}_{args.smc}_argmax.npy'),
        ]
        missing = [str(p) for _, p in items if not p.exists()]
        if missing:
            print(f'skip {song}: missing {missing}')
            continue
        if panel == 'finedance_test':
            audio = ROOT / 'data/track_b/finedance_test' / f'{song.split("_")[1]}_slice_0.wav'
        else:
            audio = ROOT / 'data/bc_exploration' / f'{song}.wav'
        dest = args.output / f'{song}_tts_comparison.mp4'
        render_panel([np.load(p, allow_pickle=False) for _, p in items], [l for l, _ in items], audio, 8, dest)
        rendered.append(dict(song=song, panel=panel, video=str(dest.resolve().relative_to(ROOT)),
                             labels=[l for l, _ in items], sources=[str(p.resolve().relative_to(ROOT)) for _, p in items],
                             audio_sha256=digest(audio), start=0, run=0))
        print(f'rendered {dest}')
    (args.output / 'rendered_videos.json').write_text(json.dumps(rendered, indent=2) + '\n')


if __name__ == '__main__':
    main()
