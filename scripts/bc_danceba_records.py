"""Read selected non-solid RAR5 members using the pinned Danceba release's quick-open offsets."""
import json
from pathlib import Path
import struct
import subprocess
from tempfile import NamedTemporaryFile
import zlib

import requests

from scripts.bc_stage_demo import ROOT, inspect_record


def rar_block(payload):
    return struct.pack('<I', zlib.crc32(payload)) + payload


def stage_danceba_record(record):
    manifest = json.loads((ROOT/'configs/bc_adaptation_mirror.json').read_text())
    member = 'data/aistpp_train_wav/'+record+'.json'
    entry = manifest['ranges'][member]
    target = ROOT/'data/bc_exploration/danceba'/Path(member).name
    size = entry['mirror_bytes']
    crc = int(entry['mirror_crc32'],16)
    if not target.exists():
        start, length = entry['offset'], entry['length']
        end = start + length - 1
        with requests.get(manifest['url'], headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},
                          stream=True, timeout=(20,90)) as response:
            response.raise_for_status()
            if response.status_code != 206 or response.headers.get('Content-Range') != f"bytes {start}-{end}/{manifest['archive_bytes']}":
                raise ValueError('Mirror did not return the requested range')
            packed = response.raw.read(length+1)
        if len(packed) != length:
            raise ValueError('Incomplete mirror member')
        # Construct a one-member archive with plain main/end blocks. Extract by expected name to stdout.
        archive = (bytes.fromhex('526172211a070100') + rar_block(bytes.fromhex('03010000'))
                   + packed + rar_block(bytes.fromhex('03050400')))
        data = subprocess.check_output(['bsdtar','-xOf','-',member],input=archive)
        if len(data) != size or zlib.crc32(data) != crc:
            raise ValueError('Mirror payload failed its member checksum')
        target.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=target.parent) as tmp:
            tmp.write(data)
            tmp.flush()
            target.hardlink_to(tmp.name)
    if target.stat().st_size != size or zlib.crc32(target.read_bytes()) != crc:
        raise ValueError('Cached mirror member failed its checksum')
    return dict(source='Danceba', path=str(target.relative_to(ROOT)), archive_member=member,
                **inspect_record(target, record))
