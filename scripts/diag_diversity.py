"""Q4: resolve the diversity paradox on the high-draw reserved_test rollouts (8 draws x 2 starts x 8 songs).

For every endpoint's rt_matched rollouts we decode the stored codes on CPU (deterministic SepVQVAER; verified
against the GPU-scored events) and compute, per (song, start) group of 8 same-prompt draws:
  * speed_distance          : locked definition (mean pairwise L2 of the 48-D clip speed signature)
  * speed_distance_shape    : same, after dividing each draw's signature by its own mean joint speed
  * mean-speed spread       : mean pairwise |mean_speed_i - mean_speed_j|
  * pose_l2                 : mean pairwise per-frame root-relative joint L2 (30 Hz)
  * pose_l2_shift           : min over time shifts |delta| <= 1 s of the same (alignment-tolerant)
  * dist_k / dist_g         : Bailando kinetic (72-D) / geometric-manual (32-D) feature spread
plus per-draw mean speed and stationary fraction for outlier analysis.

Run: conda run -n 10703 /bin/zsh -c "PYTHONPATH=.cache/pydeps:. python -m scripts.diag_diversity runs/diagnostics/<run_id>"
"""
from __future__ import annotations

from itertools import combinations
import json
from multiprocessing import Pool
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from scripts.diag_common import FIRST, ROOT, STOP

STARTS = [[436, 289], [179, 387]]
SHIFT_MAX = 30  # 30 Hz frames = 1 s


def _features(job_dir: str):
    import torch
    sys.path.insert(0, str(ROOT / 'third_party/Bailando/utils'))
    from features.kinetic import extract_kinetic_features
    from features.manual_new import extract_manual_features
    from scripts.bc_update_probe import load_local_models
    from scripts.beat_metrics import exported_positions, quality, score_motion

    torch.set_num_threads(1)
    job_dir = Path(job_dir)
    out_path = job_dir / 'diversity.npz'
    if out_path.exists():
        return str(out_path)
    rows = json.loads((job_dir / 'rt_matched.json').read_text())
    with TemporaryDirectory() as tmp:
        _, decoder, _ = load_local_models(Path(tmp))
        decoder.eval()
        sig, mspeed, stat, kin, man, pos, f1_err, keys = [], [], [], [], [], [], [], []
        for r in rows:
            codes = np.vstack([np.asarray(STARTS[r['start']])[None], np.asarray(r['codes'])]).astype(np.int64)
            c = torch.from_numpy(codes)[None]
            with torch.no_grad():
                raw = decoder.decode(([c[:, :, 0].contiguous()], [c[:, :, 1].contiguous()]))[0].numpy()
            beats = np.zeros(STOP + 8)
            beats[np.asarray(r['music_events'])] = 1
            m = score_motion(raw, beats, FIRST, STOP, full=True)
            f1_err.append(abs(m['f1_100ms'] - r['f1_100ms']))
            q = quality(raw[FIRST:STOP])
            sig.append(q['speed_signature'])
            mspeed.append(q['mean_joint_speed'])
            stat.append(q['stationary_fraction'])
            p = exported_positions(raw)[FIRST:STOP]
            p0 = p - p[:1, :1]
            kin.append(extract_kinetic_features(p0))
            man.append(np.asarray(extract_manual_features(p0), dtype=np.float32))
            rel = (p - p[:, :1])[::2]                       # root-relative, 30 Hz
            pos.append(rel.astype(np.float32))
            keys.append((r['song'], r['start'], r['draw']))
    pos = np.stack(pos)
    groups = sorted({(s, st) for s, st, _ in keys})
    pose_l2, pose_shift = [], []
    for g in groups:
        idx = [i for i, k in enumerate(keys) if (k[0], k[1]) == g]
        P = pos[idx]
        n = len(idx)
        M = np.zeros((n, n))
        Ms = np.zeros((n, n))
        for a, b in combinations(range(n), 2):
            d0 = np.linalg.norm(P[a] - P[b], axis=-1).mean()
            best = d0
            for s in range(1, SHIFT_MAX + 1):
                best = min(best, np.linalg.norm(P[a][s:] - P[b][:-s], axis=-1).mean(),
                           np.linalg.norm(P[a][:-s] - P[b][s:], axis=-1).mean())
            M[a, b] = M[b, a] = d0
            Ms[a, b] = Ms[b, a] = best
        pose_l2.append(M)
        pose_shift.append(Ms)
    np.savez_compressed(out_path, songs=np.array([k[0] for k in keys]), starts=np.array([k[1] for k in keys]),
                        draws=np.array([k[2] for k in keys]), sig=np.asarray(sig, np.float32),
                        mean_speed=np.asarray(mspeed), stationary=np.asarray(stat), kin=np.asarray(kin, np.float32),
                        man=np.asarray(man, np.float32), group_songs=np.array([g[0] for g in groups]),
                        group_starts=np.array([g[1] for g in groups]), pose_l2=np.stack(pose_l2),
                        pose_l2_shift=np.stack(pose_shift), f1_max_err=float(np.max(f1_err)))
    print(f'{job_dir.name}: {len(rows)} rollouts, CPU-vs-GPU F1 max err {np.max(f1_err):.2e}', flush=True)
    return str(out_path)


def main():
    run = Path(sys.argv[1])
    jobs = sorted(str(p.parent) for p in run.glob('*/rt_matched.json'))
    with Pool(min(8, len(jobs))) as pool:
        for path in pool.imap_unordered(_features, jobs):
            print('done', path, flush=True)


if __name__ == '__main__':
    main()
