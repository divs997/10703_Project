"""Verify the staged pilot panels, their source hashes, and cross-panel separation offline."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from scripts.bc_stage_demo import ROOT
from scripts.preflight_smoke_inputs import sha256_file

REPORT = ROOT/'reports/bc_exploration'
DATA = ROOT/'data/bc_exploration'


def check_panel(panel, selection):
    stage = json.loads((REPORT/f'{panel}_staging.json').read_text())['records']
    tokens = json.loads((REPORT/f'{panel}_tokens.json').read_text())['records']
    expected = {(song, record) for song, records in selection.items() for record in records}
    for inventory in (stage, tokens):
        if len(inventory) != len(expected) or {(r['song'],r['record']) for r in inventory} != expected:
            raise ValueError(f'Inventory differs from the reserved {panel} split')
    prepared = {r['record']:r for r in tokens}
    keys = {kind:set() for kind in ('songs','records','choreographies','wav_hashes','token_paths')}
    counts = []
    for row in stage:
        song, name = row['song'], row['record']
        genre, situation, _, _, music_id, choreography = name.split('_')
        if music_id != song:
            raise ValueError(f'Unexpected music ID in {name}')
        entry = prepared[name]
        asset = ROOT/entry['artifact']
        folder = 'demonstrations' if panel == 'adaptation' else panel
        if asset.parent != DATA/folder:
            raise ValueError(f'Incorrect token directory for {name}')
        for path, expected_hash in [(asset, entry['sha256']), (ROOT/row['path'],row['sha256']),
                                    (DATA/(song+'.wav'),row['wav_sha256']),
                                    (DATA/(name.replace('cAll','c02')+'.mp4'),row['camera_sha256'])]:
            if sha256_file(path) != expected_hash:
                raise ValueError(f'Hash mismatch for {path.name}')
        with np.load(asset, allow_pickle=False) as arrays:
            codes, music = arrays['codes'], arrays['music']
            frames = entry['frames']
            if (music.shape != (frames, 55) or codes.shape != (frames//8, 2)
                    or not np.issubdtype(codes.dtype, np.integer) or codes.min()<0 or codes.max()>=512
                    or not np.isfinite(music).all() or not np.isin(music[:,53], [0,1]).all()
                    or frames<1208 or not music[8:1208,53].any() or entry['targets'] != len(codes)-1
                    or frames != row['motion_shape'][0] or not row['passes_audio_origin']
                    or abs(row['duration_difference_seconds'])>1/60):
                raise ValueError(f'Technical eligibility failed for {name}')
        keys['songs'].add(song)
        keys['records'].add(name)
        keys['choreographies'].add((genre,situation,choreography))
        keys['wav_hashes'].add(row['wav_sha256'])
        keys['token_paths'].add(asset)
        counts.append(frames)
    summary = dict(songs=len(keys['songs']), performances=len(stage), min_seconds=min(counts)/60,
                   max_seconds=max(counts)/60, complete_target_pairs=sum(r['targets'] for r in tokens),
                   max_abs_camera_motion_ms=1000*max(abs(r['duration_difference_seconds']) for r in stage),
                   min_zero_offset_correlation=min(m['zero_offset_correlation'] for r in stage for m in r['matches']))
    return keys, summary


def main():
    split_file = ROOT/'configs/bc_exploration_split.json'
    groups = json.loads(split_file.read_text())['records_by_song']
    panels = {p:check_panel(p, records) for p, records in groups.items()}
    historical = set(json.loads((ROOT/'configs/midpoint_beat_split.json').read_text())['released_full_track_music_ids'])
    if any(keys['songs'] & historical for keys, _ in panels.values()):
        raise ValueError('Prior project music ID in pilot')
    overlaps = {}
    for a,b in combinations(panels,2):
        left,right = panels[a][0],panels[b][0]
        counts = {kind:len(values & right[kind]) for kind,values in left.items()}
        if any(counts.values()):
            raise ValueError(f'Overlap between {a} and {b}: {counts}')
        overlaps[f'{a} / {b}'] = counts
    summary = dict(split_sha256=sha256_file(split_file), panels={p:s for p,(_,s) in panels.items()},
                   cross_panel_overlap_counts=overlaps, prior_project_music_id_overlap=0)
    (REPORT/'split_checks.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
