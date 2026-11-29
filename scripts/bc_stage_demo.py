"""Stage the first prospective adaptation record and verify its 20-second overlap."""
import json
from pathlib import Path
import zipfile
import zlib

import numpy as np

from scripts.public_archive import RangeReader
from scripts.preflight_smoke_inputs import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def stage_record(record):
    member = 'data/aistpp_train_wav/' + record + '.json'
    target = ROOT/'data/bc_exploration'/Path(member).name
    asset = json.loads((ROOT/'configs/public_assets.json').read_text())['archives']['preprocessed_data']
    index = json.loads((ROOT/'reports/batch01/preprocessed_data_index.json').read_text())['members']
    entry, = [e for e in index if e['name'] == member]
    if not target.exists():
        url = 'https://drive.usercontent.google.com/download?id='+asset['drive_id']+'&export=download&confirm=t'
        with RangeReader(url, asset['reported_bytes']) as remote, zipfile.ZipFile(remote) as archive:
            if archive.getinfo(member).CRC != int(entry['crc32'], 16) or entry['bytes'] > 40*1024**2:
                raise ValueError('Archive member changed')
            content = archive.read(member)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.partial')
        temporary.write_bytes(content)
        temporary.replace(target)
    content = target.read_bytes()
    assert len(content) == entry['bytes'] and zlib.crc32(content) == int(entry['crc32'],16)
    return dict(archive_member=member, **inspect_record(target, record))


def inspect_record(target, record):
    source = json.loads(target.read_bytes())
    music, motion = np.asarray(source['music_array']), np.asarray(source['dance_array'])
    assert source['id'] == record and len(music) == len(motion) and len(motion) >= 1208
    assert music.shape[1] == 438 and motion.shape[1] == 72
    assert np.isfinite(music).all() and np.isfinite(motion).all()
    result = dict(record=record, sha256=sha256_file(target),
                  motion_shape=list(motion.shape), native_features_shape=list(music.shape),
                  complete_next_token_targets=len(motion)//8-1, seconds=len(motion)/60)
    return result


def main():
    split = json.loads((ROOT/'configs/bc_exploration_split.json').read_text())['records_by_song']
    song = next(iter(split['adaptation']))
    result = stage_record(split['adaptation'][song][0])
    (ROOT/'reports/bc_exploration/adaptation_record.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
