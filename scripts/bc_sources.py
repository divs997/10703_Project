"""Verify exploration inputs and count source performances. --fetch restores missing small inputs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

from scripts.preflight_smoke_inputs import sha256_file

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/bc_exploration'
REPORT = ROOT/'reports/bc_exploration'
REV = 'c3f6c8eb8a4ba9e5ca521cdc0af9264756b66726'
BASE = f'https://huggingface.co/datasets/ZeyuLing/MotionHub/resolve/{REV}'


def verify_input(name, url, expected, fetch):
    path = DATA/name
    if fetch and not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        with requests.get(url, stream=True, timeout=(10,45)) as response, NamedTemporaryFile(dir=DATA) as tmp:
            response.raise_for_status()
            digest = hashlib.sha256()
            for block in response.iter_content(65536):
                if tmp.tell()+len(block) > 16*1024**2:
                    raise ValueError(f'{name} exceeds the sample download size')
                digest.update(block)
                tmp.write(block)
            if digest.hexdigest() != expected:
                raise ValueError(f'Source changed for {name}')
            tmp.flush()
            # Hard link the verified temporary file without replacing an existing input.
            try:
                path.hardlink_to(tmp.name)
            except FileExistsError:
                pass
    if sha256_file(path) != expected:
        raise ValueError(f'Unexpected input content at {path}')


def main(fetch):
    sources = json.loads((ROOT/'configs/bc_exploration_inputs.json').read_text())
    for name, source in sources.items():
        verify_input(name, source['url'], source['sha256'], fetch)
    members = json.loads((ROOT/'reports/batch01/preprocessed_data_index.json').read_text())['members']
    aist = {}
    groups = []
    for folder in ('aistpp_train_wav', 'aistpp_test_full_wav'):
        records = [Path(m['name']).stem.split('_') for m in members
                   if Path(m['name']).parent.name == folder and m['name'].endswith('.json')]
        ids = {r[4] for r in records}
        groups.append(ids)
        aist[folder] = dict(records=len(records), music_ids=len(ids), situations=dict(Counter(r[1] for r in records)))
    aist['music_id_overlap'] = sorted(set.intersection(*groups))

    performances, counts = [], {}
    for split in ('train','test'):
        path = DATA/f'{split}_dance.json'
        records = json.loads(path.read_text())['data_list']
        ids = {r.split('_')[1] for r in records}
        performances.append(ids)
        counts[split] = dict(slices=len(records), performance_ids=len(ids), sha256=sha256_file(path))
    ranked = dict(aist=aist, finedance=dict(release=REV, manifests=counts,
                                            performance_id_overlap=sorted(set.intersection(*performances))))
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT/'inventory.json').write_text(json.dumps(ranked, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch', action='store_true')
    main(parser.parse_args().fetch)
