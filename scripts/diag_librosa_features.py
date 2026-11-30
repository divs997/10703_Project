"""Q3: re-extract AIST++ reserved_test (+validation) audio with the exact modern Librosa pipeline used for FineDance.

Uses scripts/bc_audio_features.features (unchanged) on data/bc_exploration/<song>.wav, aligns to the native
55-D AIST++ features stored in the panel npz, and reports per-channel agreement + beat-track agreement.
Writes runs/diagnostics/features/aist_librosa/<song>.npz (music [N,55]) consumed by the GPU worker.

Run: conda run -n 10703 /bin/zsh -c "PYTHONPATH=.cache/pydeps:.cache/bc_audio NUMBA_CACHE_DIR=.cache/bc_numba \
     python -m scripts.diag_librosa_features"
"""
from __future__ import annotations

import numpy as np

from scripts.bc_audio_features import features
from scripts.diag_common import DIAG_RUNS, FIRST, ROOT, STOP, TEST_SONGS, VAL_SONGS, panel_npz, save_json, sha256_file

OUT = DIAG_RUNS / 'features/aist_librosa'
PARTS = [('mfcc', slice(0, 20)), ('mfcc_delta', slice(20, 40)), ('chroma', slice(40, 52)),
         ('onset', slice(52, 53)), ('beat', slice(53, 54)), ('tempogram_lag0', slice(54, 55))]


def beat_agreement(a, b, tol):
    a, b = np.flatnonzero(a > 0.5), np.flatnonzero(b > 0.5)
    if not len(a) or not len(b):
        return 0.0
    return float((np.abs(a[:, None] - b[None, :]).min(axis=1) <= tol).mean())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for panel, songs in (('reserved_test', TEST_SONGS), ('validation', VAL_SONGS)):
        for song in songs:
            wav = ROOT / 'data/bc_exploration' / f'{song}.wav'
            modern = features(wav).astype(np.float32)
            with np.load(panel_npz(panel, song), allow_pickle=False) as d:
                native = d['music']
            n = min(len(native), len(modern))
            if n < STOP + 8:
                raise ValueError(f'{song}: too short ({n})')
            modern = modern[:len(native)] if len(modern) >= len(native) else np.pad(
                modern, ((0, len(native) - len(modern)), (0, 0)), mode='edge')
            np.savez_compressed(OUT / f'{song}.npz', music=modern)
            win = slice(FIRST, STOP)
            row = dict(panel=panel, song=song, wav_sha256=sha256_file(wav), native_frames=len(native),
                       modern_frames_raw=int(n), artifact=str((OUT / f'{song}.npz').relative_to(ROOT)))
            for name, part in PARTS:
                diff = modern[win, part] - native[win, part]
                row[f'{name}_mae'] = float(np.abs(diff).mean())
                row[f'{name}_native_std'] = float(native[win, part].std())
                if part.stop - part.start == 1 or name in ('mfcc', 'chroma'):
                    x, y = modern[win, part].ravel(), native[win, part].ravel()
                    row[f'{name}_corr'] = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None
            nb, mb = native[win, 53], modern[win, 53]
            row.update(native_beats=int(nb.sum()), librosa_beats=int(mb.sum()),
                       exact_shared_beats=int(((nb > .5) & (mb > .5)).sum()),
                       native_beats_within_3f=beat_agreement(nb, mb, 3),
                       native_beats_within_6f=beat_agreement(nb, mb, 6))
            rows.append(row)
            print(f'{song}: mfcc_mae={row["mfcc_mae"]:.2f} chroma_mae={row["chroma_mae"]:.3f} '
                  f'onset_corr={row["onset_corr"]:.3f} beats native/librosa={row["native_beats"]}/{row["librosa_beats"]} '
                  f'within6f={row["native_beats_within_6f"]:.2f}', flush=True)
    save_json(OUT.parent / 'aist_librosa_manifest.json', dict(rows=rows))


if __name__ == '__main__':
    main()
