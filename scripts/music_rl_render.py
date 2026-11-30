"""Render synchronized side-by-side comparison clips (with soundtrack) from final CRN evaluation codes.

Every panel uses the same CRN slot (start 0, draw 0), i.e. identical sampling noise, matched music.
  python -m scripts.music_rl_render runs/musicality_rl/<final_run> --best mt_mus_demo-42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts.rescore_midpoint_pilot import ROOT, digest
from scripts.render_midpoint_beat_clips import render_panel

STARTS = [[436, 289], [179, 387]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', type=Path)
    ap.add_argument('--best', default='mt_mus_demo-42')
    ap.add_argument('--out', type=Path, default=ROOT / 'reports/musicality_rl')
    args = ap.parse_args()
    run = ROOT / args.run if not args.run.is_absolute() else args.run
    panels = [('Frozen', 'frozen'), ('Track B dpo_gated', 'trackb_dpo_gated-42'),
              ('head beat DPO', 'head_beat_dpo-42'), ('music_trans + musicality DPO + demos', args.best)]
    jobs = [('reserved_test', s, ROOT / f'data/bc_exploration/{s}.wav') for s in ('mHO2', 'mJB0', 'mJB3')]
    jobs.append(('finedance_test', 'fd_012', ROOT / 'data/track_b/finedance_test/012_slice_0.wav'))
    from scripts.bc_update_probe import load_local_models
    rendered = []
    with TemporaryDirectory() as tmp:
        _, dec, _ = load_local_models(Path(tmp))
        dec.eval()
        for panel, song, audio in jobs:
            raws, labels = [], []
            for label, ep in panels:
                d = next(iter(run.glob(f'eval_{ep}_*')), None)
                if d is None:
                    continue
                rows = json.loads((d / f'{panel}_matched.json').read_text())
                r = next(x for x in rows if x['song'] == song and x['start'] == 0 and x['draw'] == 0)
                codes = torch.tensor([[STARTS[0]] + r['codes']])
                with torch.no_grad():
                    raw = dec.decode(([codes[:, :, 0].contiguous()], [codes[:, :, 1].contiguous()]))[0].numpy()
                raws.append(raw)
                labels.append(f"{label}  acc={r['accent']:+.2f} F1={r['f1_100ms']:.2f}")
            dest = args.out / f'{song}_musicality_comparison.mp4'
            render_panel(raws, labels, audio, 8, dest)
            rendered.append(dict(song=song, panel=panel, video=str(dest.relative_to(ROOT)), labels=labels,
                                 crn_slot=dict(start=0, draw=0), audio_sha256=digest(audio)))
            print('rendered', dest, flush=True)
    (args.out / 'rendered_videos.json').write_text(json.dumps(rendered, indent=2) + '\n')


if __name__ == '__main__':
    main()
