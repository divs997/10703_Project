"""Q2 (zero-GPU part): phase-shift and song-swap *scoring* nulls on the stored locked rollouts.

For every stored locked rollout (draws=3, 2 starts, 8 reserved-test songs / 12 FineDance tracks) we rescore the
stored motion events with the exact locked matcher against
  * the true beat stream shifted by tau in [-60, 60] frames (phase curve, F1(tau)),
  * the beat streams of every *other* song in the panel (score-swap null).
A pure-cadence policy (right tempo, random phase) has F1(0) ~= mean_tau F1(tau); a phase-locked policy peaks at 0.
These nulls cannot by themselves prove *music* causality (phase could lock to the shared start frame) -- the GPU
conditioning swap/shift in scripts/diag_eval.py does that -- but they are free and calibrate it.

Run: conda run -n 10703 /bin/zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.diag_nulls_cpu"
"""
from __future__ import annotations

import json

import numpy as np

from scripts.diag_common import (
    DIAG_RUNS, FD_STOP, FIRST, LOCKED_A_EVAL, LOCKED_B_EVAL, LOCKED_STEM, ROOT, SEEDS, STOP, TEST_SONGS,
    beat_frames, native_beats, save_json, score_vs,
)

OUT = DIAG_RUNS / 'nulls_cpu'
SHIFTS = np.arange(-60, 61)


def fd_beats():
    man = json.loads((ROOT / 'reports/track_b/finedance_test_manifest.json').read_text())
    out = {}
    for r in man['records']:
        with np.load(ROOT / r['artifact'], allow_pickle=False) as d:
            out[r['song']] = d['music'][:, 53].copy()
    return out


def locked_files(panel):
    """Map endpoint name -> stored locked rollout json for a panel."""
    b_panel = 'reserved_test' if panel == 'reserved_test' else 'finedance_test'
    a_panel = 'reserved_test' if panel == 'reserved_test' else 'finedance12'
    files = {'frozen': LOCKED_B_EVAL / f'{b_panel}_frozen.json'}
    for fam, stem in LOCKED_STEM.items():
        for s in SEEDS:
            files[f'{fam}-{s}'] = LOCKED_B_EVAL / f'{b_panel}_{stem}-{s}.json'
    for s in SEEDS:
        files[f'ppo_causal_kl3-{s}'] = LOCKED_A_EVAL / f'{a_panel}_ppo_causal_kl3-{s}.json'
    return files


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = {}
    for panel in ('reserved_test', 'finedance_test'):
        beats = {s: native_beats('reserved_test', s) for s in TEST_SONGS} if panel == 'reserved_test' else fd_beats()
        stop = STOP if panel == 'reserved_test' else FD_STOP
        songs = sorted(beats)
        result[panel] = {}
        for name, path in locked_files(panel).items():
            rows = json.loads(path.read_text())
            out = []
            max_err = 0.0
            for r in rows:
                ev = r['motion_events']
                b = beats[r['song']]
                m0 = score_vs(ev, beat_frames(b), FIRST, stop)
                max_err = max(max_err, abs(m0['f1_100ms'] - r['f1_100ms']), abs(m0['bas'] - r['bas']))
                curve = [score_vs(ev, beat_frames(b, s), FIRST, stop) for s in SHIFTS]
                others = [score_vs(ev, beat_frames(beats[o]), FIRST, stop) for o in songs if o != r['song']]
                out.append(dict(
                    song=r['song'], start=r['start'], draw=r['draw'],
                    f1_100ms=m0['f1_100ms'], f1_50ms=m0['f1_50ms'], bas=m0['bas'],
                    events_per_s=r['motion_events_per_s'],
                    curve_f1_100=[c['f1_100ms'] for c in curve], curve_bas=[c['bas'] for c in curve],
                    curve_f1_50=[c['f1_50ms'] for c in curve],
                    swap_f1_100=float(np.mean([o['f1_100ms'] for o in others])),
                    swap_f1_50=float(np.mean([o['f1_50ms'] for o in others])),
                    swap_bas=float(np.mean([o['bas'] for o in others])),
                ))
            if max_err > 1e-9:
                raise ValueError(f'Rescore mismatch for {panel}/{name}: {max_err}')
            result[panel][name] = out
            f1 = np.mean([o['f1_100ms'] for o in out])
            ph = np.mean([np.mean(o['curve_f1_100']) for o in out])
            sw = np.mean([o['swap_f1_100'] for o in out])
            print(f'{panel:14s} {name:22s} F1={f1:.4f} phase-null={ph:.4f} score-swap={sw:.4f} '
                  f'(rescore err {max_err:.1e})', flush=True)
    save_json(OUT / 'locked_nulls.json', dict(shifts=SHIFTS.tolist(), panels=result))


if __name__ == '__main__':
    main()
