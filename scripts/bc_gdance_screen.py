"""Read the public GDance archive directory and a single track via HTTP ranges."""
import io
import json
from pathlib import Path
import pickle
import zipfile

import numpy as np

from scripts.public_archive import RangeReader

ROOT = Path(__file__).resolve().parents[1]
REPO = 'https://huggingface.co/datasets/aiozai/AIOZ-GDANCE'
SIZE = 12417304899


class NumpyArrays(pickle.Unpickler):
    """Permit only numpy's plain ndarray reconstruction primitives in third-party files."""
    def find_class(self, module, name):
        if module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name == '_reconstruct':
            return np._core.multiarray._reconstruct
        if module == 'numpy' and name in ('ndarray', 'dtype'):
            return getattr(np, name)
        raise ValueError(f'Unsupported pickle global {module}.{name}')


def main():
    revision = 'da2bccb35790a24297f56300cd1ce755994914c9'
    url = f'{REPO}/resolve/{revision}/GDANCE_Dataset.zip'
    with RangeReader(url, SIZE, block_size=1024**2) as reader, zipfile.ZipFile(reader) as archive:
        names = archive.namelist()
        motions = {Path(n).stem:n for n in names if n.endswith('.pkl') and '/._' not in n and '__MACOSX' not in n}
        audio = {Path(n).stem:n for n in names if n.endswith('.wav') and '/._' not in n and '__MACOSX' not in n}
        pairs = sorted(motions.keys() & audio.keys())
        sample = pairs[0]
        if archive.getinfo(motions[sample]).file_size > 32 * 1024**2:
            raise ValueError('Sample exceeds 32 MiB')
        item = NumpyArrays(io.BytesIO(archive.read(motions[sample]))).load()
        poses, root = item['smpl_poses'], item['root_trans']
        if poses.shape[:2] != root.shape[:2] or poses.shape[2] != 72 or root.shape[2] != 3:
            raise ValueError('Unexpected person/time axes')
        # Screen only the first person's first 100 frames. Identity continuity needs video review.
        p, r = poses[0,:100], root[0,:100]
        if len(r) != 100 or not np.isfinite(p).all() or not np.isfinite(r).all():
            raise ValueError('Incomplete 100-frame track')
        result = dict(revision=revision, archive_bytes=SIZE, bytes_transferred=reader.transferred,
                      performance_pairs=len(pairs), sample=sample, people=poses.shape[0], frames=poses.shape[1],
                      sample_frames=len(r), largest_root_step=float(np.linalg.norm(np.diff(r,axis=0),axis=1).max()),
                      matched_audio_member=audio[sample])
    (ROOT/'reports/bc_exploration/gdance.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
