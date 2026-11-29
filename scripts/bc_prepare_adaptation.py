"""Encode one verified panel with the frozen VQ model, keeping each split's artifacts separate."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from scripts import smoke_infer as smoke
from scripts.bc_stage_demo import ROOT
from scripts.explore_bc import load_model
from scripts.preflight_smoke_inputs import sha256_file

REPORT = ROOT/'reports/bc_exploration'
OUTPUT = ROOT/'data/bc_exploration/demonstrations'


def arrays(path):
    data = json.loads(path.read_text())
    return np.asarray(data['music_array'],np.float32), np.asarray(data['dance_array'],np.float32)


def encode(decoder, xyz):
    points = xyz.reshape(-1,24,3)
    pose = points - points[:,:1]
    pose[:,0] = points[:,0]
    padded = np.pad(pose, ((0,8-len(pose)%8),(0,0),(0,0)),mode='edge')
    branches = decoder.encode(torch.from_numpy(padded.reshape(1,-1,72)))
    return np.stack([part[0][0].numpy() for part in branches],axis=1)[:len(pose)//8]


@torch.no_grad()
def main(panel='adaptation'):
    torch.set_num_threads(4)
    records = json.loads((REPORT/f'{panel}_staging.json').read_text())['records']
    split = json.loads((ROOT/'configs/bc_exploration_split.json').read_text())['records_by_song'][panel]
    expected = {(song, name) for song, names in split.items() for name in names}
    if {(r['song'], r['record']) for r in records} != expected or len(records) != len(expected):
        raise ValueError(f'Staged data do not match the reserved {panel} list')
    original = json.loads((REPORT/'adaptation_record.json').read_text())
    output = OUTPUT if panel == 'adaptation' else OUTPUT.parent/panel
    output.mkdir(parents=True, exist_ok=True)
    rows, source_check = [], None
    smoke.use_cpu_placeholders()
    with TemporaryDirectory() as tmp:
        models = smoke.import_models(Path(tmp), ROOT/'third_party/Bailando')
        decoder = load_model(models,'SepVQVAER','structure','position_decoder')
        for r in records:
            if (not r['passes_audio_origin'] or min(r['seconds'],r['video_seconds']) < 1208/60
                    or abs(r['duration_difference_seconds']) > 1/60):
                raise ValueError('Timing or support check failed: '+r['record'])
            path = ROOT/r['path']
            smoke.require_hash(path, r['sha256'])
            music, motion = arrays(path)
            codes = encode(decoder, motion)
            if len(codes)-1 != r['complete_next_token_targets'] or codes.shape[1] != 2:
                raise ValueError('Invalid number of demonstrated tokens')
            if codes.min()<0 or codes.max()>=512 or not np.isin(music[:,53],[0.,1.]).all():
                raise ValueError('Invalid code IDs or beat stream')
            if r['record'] == original['record']:
                native = ROOT/'data/bc_exploration'/path.name
                smoke.require_hash(native, original['sha256'])
                ref_music, ref_motion = arrays(native)
                ref_codes = encode(decoder,ref_motion)
                source_check = dict(record=r['record'],music_max_abs=float(np.abs(ref_music-music).max()),
                                    motion_max_abs_m=float(np.abs(ref_motion-motion).max()),
                                    beat_stream_identical=bool(np.array_equal(ref_music[:,53],music[:,53])),
                                    identical_pairs=int(np.all(ref_codes==codes,axis=1).sum()),pairs=len(codes))
                if not source_check['beat_stream_identical'] or source_check['identical_pairs']!=len(codes):
                    raise ValueError(f'Cross-release control failed: {source_check}')
            if not music[8:1208,53].any():
                raise ValueError('No music beats in the pilot scoring interval')
            target = output/(r['record']+'.npz')
            with TemporaryDirectory(dir=output) as work:
                staged = Path(work)/target.name
                np.savez_compressed(staged, codes=codes, music=music[:,:55])
                with np.load(staged) as check:
                    np.testing.assert_array_equal(check['codes'], codes)
                    np.testing.assert_array_equal(check['music'], music[:,:55])
                staged.replace(target)
            rows.append(dict(song=r['song'],record=r['record'],targets=len(codes)-1,frames=len(motion),
                             artifact=str(target.relative_to(ROOT)),sha256=sha256_file(target)))
    if panel == 'adaptation' and source_check is None:
        raise ValueError('Missing cross-release control')
    result = dict(songs=len(split),records=rows,total_demonstrated_targets=sum(r['targets'] for r in rows))
    if source_check is not None:
        result['cross_release_control'] = source_check
    (REPORT/f'{panel}_tokens.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', choices=['adaptation','validation','reserved_test'], default='adaptation')
    main(parser.parse_args().panel)
