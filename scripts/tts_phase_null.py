"""Off-phase beat null for saved review clips: is search-time F1 gain locked to the *actual* beat phase?

For each saved selected motion (start 0, run 0 of mHO2/mJB0/mJB3/fd_012), F1@100 is recomputed against the true
beats and against beat streams circularly shifted by +-12/15/18 frames (outside the 6-frame hit tolerance). A method
that merely adds motion events would raise the null too; true phase-locking raises only the matched score.

python -m scripts.tts_phase_null --output reports/test_time_search/phase_null.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.beat_metrics import score_motion

ROOT = Path(__file__).resolve().parents[1]
SHIFTS = (-18, -15, -12, 12, 15, 18)
RUN = ROOT / 'runs/test_time_search'
ARMS = [
    ('Frozen N=1', 'tts_locked-frozen/lock_frozen_a/frozen', 'bon16_1'),
    ('Frozen BoN-8', 'tts_locked-frozen/lock_frozen_a/frozen', 'bon16_8'),
    ('Frozen BoN-16', 'tts_locked-frozen/lock_frozen_a/frozen', 'bon16_16'),
    ('Frozen SMC-4', 'tts_locked-frozen/lock_frozen_a/frozen', 'smc4_argmax'),
    ('Frozen SMC-8', 'tts_locked-frozen/lock_frozen_a/frozen', 'smc8_argmax'),
    ('Frozen SMC-16', 'tts_locked-frozen/lock_frozen_b/frozen', 'smc16_argmax'),
    ('dpo_gated-42 N=1', 'tts_locked-dpo/lock_comp/dpo_gated-42', 'bon8_1'),
    ('dpo_gated-42 SMC-8', 'tts_locked-dpo/lock_comp/dpo_gated-42', 'smc8_argmax'),
]


def beats_for(panel, song):
    if panel == 'finedance_test':
        man = json.loads((ROOT / 'reports/track_b/finedance_test_manifest.json').read_text())
        row = next(r for r in man['records'] if r['song'] == song)
        with np.load(ROOT / row['artifact']) as d:
            return d['music'][:, 53], 712
    rows = json.loads((ROOT / 'reports/bc_exploration/reserved_test_tokens.json').read_text())['records']
    row = next(r for r in rows if r['song'] == song)
    with np.load(ROOT / row['artifact']) as d:
        return d['music'][:, 53], 1208


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/test_time_search/phase_null.csv')
    args = parser.parse_args()
    clips = [('reserved_test', 'mHO2'), ('reserved_test', 'mJB0'), ('reserved_test', 'mJB3'), ('finedance_test', 'fd_012')]
    rows = []
    for label, sub, key in ARMS:
        for panel, song in clips:
            path = RUN / sub / f'{panel}_{song}_{key}.npy'
            if not path.exists():
                continue
            raw = np.load(path)
            beats, stop = beats_for(panel, song)
            matched = score_motion(raw, beats, 8, stop, full=False)
            f1 = score_motion(raw, beats, 8, stop, full=True)['f1_100ms']
            nulls = [score_motion(raw, np.roll(beats, s), 8, stop, full=True)['f1_100ms'] for s in SHIFTS]
            rows.append(dict(arm=label, panel=panel, song=song, f1_100ms=f1, null_f1_100ms=float(np.mean(nulls)),
                             phase_lock_gain=f1 - float(np.mean(nulls)), events_per_s=matched['motion_events_per_s']))
    with args.output.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in r.items()})
    print(f'{"arm":22s} {"F1@100":>8s} {"null":>8s} {"gain":>8s}   (mean over {len(clips)} clips)')
    for label, _, _ in ARMS:
        rs = [r for r in rows if r['arm'] == label]
        if rs:
            print(f'{label:22s} {np.mean([r["f1_100ms"] for r in rs]):8.4f} {np.mean([r["null_f1_100ms"] for r in rs]):8.4f} '
                  f'{np.mean([r["phase_lock_gain"] for r in rs]):+8.4f}')


if __name__ == '__main__':
    main()
