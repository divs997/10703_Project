"""Q1: Human & VQ-VAE oracle ceiling on reserved_test (8 songs) + validation (4 songs) + 105 adaptation clips.

For each ground-truth human dance we score, with the exact locked metric code (scripts/beat_metrics.py):
  * human_raw : the raw captured 3-D joints (danceba `dance_array`), converted to decoder raw format
  * human_vq  : the same dance VQ-VAE encoded (codes staged in the panel npz) then decoded by SepVQVAER,
                using exactly the rollout pipeline (151 tokens -> 1,208 frames, scored on [8, 1208)).
We also measure the per-event timing displacement raw -> VQ, and human phase / song-swap nulls.

CPU only. Run:
  conda run -n 10703 /bin/zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.diag_oracle"
"""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts.beat_metrics import motion_events, exported_positions, score_motion, score_events
from scripts.diag_common import (
    DIAG_RUNS, FIRST, ROOT, STOP, TEST_SONGS, VAL_SONGS, beat_frames, derangement, native_beats,
    panel_npz, save_json, score_vs, sha256_file, split_records, xyz_to_raw,
)

OUT = DIAG_RUNS / 'oracle'
KEYS = ('f1_100ms', 'f1_50ms', 'bas', 'rms_jerk', 'stationary_fraction', 'root_travel',
        'motion_events_per_s', 'mean_joint_speed')
SHIFTS = np.arange(-60, 61)


def decode(decoder, codes: np.ndarray) -> np.ndarray:
    c = torch.from_numpy(np.asarray(codes, dtype=np.int64))[None]
    with torch.no_grad():
        raw = decoder.decode(([c[:, :, 0].contiguous()], [c[:, :, 1].contiguous()]))
    return raw[0].cpu().numpy()


def summarize(raw, beats, start, stop):
    m = score_motion(raw, beats, start, stop, full=True)
    out = {k: float(m[k]) for k in KEYS}
    out['motion_events'] = m['motion_events']
    out['music_events'] = m['music_events']
    return out


def event_displacement(ev_raw, ev_vq):
    """Signed displacement (frames) from each raw-human motion event to the nearest VQ-recon event."""
    a, b = np.asarray(ev_raw), np.asarray(ev_vq)
    if not len(a) or not len(b):
        return []
    j = np.abs(a[:, None] - b[None, :]).argmin(axis=1)
    return (b[j] - a).tolist()


def phase_curve(motion_ev, beats, start, stop):
    return [score_vs(motion_ev, beat_frames(beats, s), start, stop)['f1_100ms'] for s in SHIFTS]


@torch.no_grad()
def main():
    from scripts.bc_update_probe import load_local_models
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with TemporaryDirectory() as tmp:
        _, decoder, hashes = load_local_models(Path(tmp))
        decoder.eval()

        # ---------------- 12 held-out human dances (raw + VQ)
        for panel, songs in (('reserved_test', TEST_SONGS), ('validation', VAL_SONGS)):
            for song in songs:
                rec = split_records(panel)[song][0]
                src = ROOT / 'data/bc_exploration/danceba' / f'{rec}.json'
                payload = json.loads(src.read_text())
                xyz = np.asarray(payload['dance_array'], dtype=np.float32)
                with np.load(panel_npz(panel, song), allow_pickle=False) as d:
                    codes, music = d['codes'], d['music']
                beats = music[:, 53]
                assert np.array_equal(beats, np.asarray(payload['music_array'], np.float32)[:, 53])
                raw_h = xyz_to_raw(xyz)[:STOP]
                raw_vq = decode(decoder, codes[:151])               # exact rollout pipeline
                raw_vq_full = decode(decoder, codes)[:STOP]         # full-context decode, cropped
                recon_err = float(np.linalg.norm(
                    (raw_h.reshape(-1, 24, 3)[:, 1:] - raw_vq.reshape(-1, 24, 3)[:, 1:]), axis=-1)[FIRST:STOP].mean())
                for kind, raw in (('human_raw', raw_h), ('human_vq', raw_vq), ('human_vq_fullctx', raw_vq_full)):
                    s = summarize(raw, beats, FIRST, STOP)
                    s12 = summarize(raw, beats, FIRST, 712)          # FineDance-length window
                    rows.append(dict(panel=panel, song=song, record=rec, kind=kind,
                                     **{k: s[k] for k in KEYS},
                                     f1_100ms_12s=s12['f1_100ms'], bas_12s=s12['bas'],
                                     music_beats=len(s['music_events']), motion_events=s['motion_events'],
                                     music_events=s['music_events'],
                                     phase_curve_f1_100=phase_curve(s['motion_events'], beats, FIRST, STOP),
                                     mpjpe_vs_raw=recon_err if kind != 'human_raw' else 0.0))
                print(f'{panel:13s} {song}: raw F1={rows[-3]["f1_100ms"]:.3f}  vq F1={rows[-2]["f1_100ms"]:.3f} '
                      f' vq_full F1={rows[-1]["f1_100ms"]:.3f}  mpjpe={recon_err:.4f}', flush=True)

        # timing displacement raw -> vq for each song
        disp = {}
        for r in rows:
            if r['kind'] == 'human_raw':
                vq = next(x for x in rows if x['song'] == r['song'] and x['kind'] == 'human_vq')
                disp[r['song']] = event_displacement(r['motion_events'], vq['motion_events'])

        # human song-swap null: score each human dance against a deranged song's beats (test panel)
        perm = derangement(TEST_SONGS, seed=0)
        swap = []
        for kind in ('human_raw', 'human_vq'):
            for song in TEST_SONGS:
                r = next(x for x in rows if x['song'] == song and x['kind'] == kind)
                other = native_beats('reserved_test', perm[song])
                s = score_vs(r['motion_events'], beat_frames(other), FIRST, STOP)
                all_other = [score_vs(r['motion_events'], beat_frames(native_beats('reserved_test', o)), FIRST, STOP)
                             for o in TEST_SONGS if o != song]
                swap.append(dict(kind=kind, song=song, swapped_with=perm[song], matched_f1_100=r['f1_100ms'],
                                 swap_f1_100=s['f1_100ms'], swap_bas=s['bas'], swap_f1_50=s['f1_50ms'],
                                 all_other_mean_f1_100=float(np.mean([a['f1_100ms'] for a in all_other])),
                                 all_other_mean_bas=float(np.mean([a['bas'] for a in all_other]))))

        # ---------------- 105 adaptation clips: raw (manifest) vs VQ (decode staged codes)
        manifest = json.loads((ROOT / 'reports/track_b/aist_expanded_tokens.json').read_text())
        adapt = []
        for row in manifest['records']:
            with np.load(ROOT / row['artifact'], allow_pickle=False) as d:
                codes, music = d['codes'].astype(np.int64), d['music']
            beats = music[:, 53]
            stop = min(len(music), 1208, 8 * len(codes))
            stop = FIRST + ((stop - FIRST) // 8) * 8
            if stop <= FIRST + 16 or not beats[FIRST:stop].any():
                continue
            raw_vq = decode(decoder, codes[:stop // 8])
            m = score_motion(raw_vq, beats, FIRST, stop, full=True)
            adapt.append(dict(record=row['record'], song=row['song'], genre=row['genre'], situation=row['situation'],
                              frames=stop, raw_f1_100ms=row.get('demo_f1_100ms'), raw_bas=row.get('demo_bas'),
                              raw_rms_jerk=row.get('demo_rms_jerk'),
                              raw_stationary=row.get('demo_stationary_fraction'),
                              vq_f1_100ms=float(m['f1_100ms']), vq_f1_50ms=float(m['f1_50ms']),
                              vq_bas=float(m['bas']), vq_rms_jerk=float(m['rms_jerk']),
                              vq_stationary=float(m['stationary_fraction']),
                              vq_phase_null_f1_100=float(np.mean(phase_curve(m['motion_events'], beats, FIRST, stop))),
                              vq_events_per_s=float(m['motion_events_per_s'])))
        print(f'adaptation clips decoded: {len(adapt)}', flush=True)

    save_json(OUT / 'oracle_rows.json', dict(rows=rows, displacement_frames=disp, swap=swap,
                                             derangement=perm, adaptation=adapt, hashes=hashes,
                                             phase_shifts=SHIFTS.tolist()))
    print('saved', OUT / 'oracle_rows.json')


if __name__ == '__main__':
    main()
