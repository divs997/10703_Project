"""Stage Track B expanded AIST++ adaptation pool (strictly disjoint from val/test) and FineDance external test panel."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import NamedTemporaryFile, TemporaryDirectory
import zlib

import numpy as np
import requests
import torch

from scripts import smoke_infer as smoke
from scripts.beat_metrics import score_motion
from scripts.explore_bc import load_model
from scripts.preflight_smoke_inputs import sha256_file

ROOT = Path(__file__).resolve().parents[1]
SPLIT_FILE = ROOT / 'configs/bc_exploration_split.json'
MIRROR_FILE = ROOT / 'configs/bc_adaptation_mirror.json'
IGNORE_FILE = ROOT / 'third_party/Bailando/ignore_list.txt'
INDEX_FILE = ROOT / 'reports/batch01/preprocessed_data_index.json'

TRACK_B_DATA = ROOT / 'data/track_b'
TRACK_B_REPORTS = ROOT / 'reports/track_b'
TRACK_B_SPLIT = ROOT / 'configs/track_b_expanded_split.json'

FINEDANCE_REV = 'c3f6c8eb8a4ba9e5ca521cdc0af9264756b66726'
FINEDANCE_BASE = f'https://huggingface.co/datasets/ZeyuLing/MotionHub/resolve/{FINEDANCE_REV}'
# 12 diverse test performance IDs spanning Street (Jazz, Breaking, Locking, Popping, Hiphop),
# Classic (HanTang, ShenYun), Folk (Miao, Dai), and Mix (Choreography, Korean).
FINEDANCE_TEST_PIDS = ['012', '036', '037', '063', '065', '092', '098', '130', '132', '137', '143', '179']


def _read_vint(buf: bytes, pos: int):
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _parse_rar5_file_header(buf: bytes, pos: int, abs_offset: int):
    """Parse one RAR5 file header block starting at `pos` (CRC32 at buf[pos:pos+4])."""
    if pos + 8 > len(buf):
        return None
    stored_crc = struct.unpack_from('<I', buf, pos)[0]
    p = pos + 4
    hdr_size, p = _read_vint(buf, p)
    hdr_start = p
    hdr_end = hdr_start + hdr_size
    if hdr_end > len(buf):
        return None
    if zlib.crc32(buf[pos + 4:hdr_end]) != stored_crc:
        return None
    hdr_type, p = _read_vint(buf, p)
    hdr_flags, p = _read_vint(buf, p)
    extra_size = 0
    data_size = 0
    if hdr_flags & 0x0001:
        extra_size, p = _read_vint(buf, p)
    if hdr_flags & 0x0002:
        data_size, p = _read_vint(buf, p)
    if hdr_type != 2:
        return dict(type=hdr_type, next_pos=hdr_end + data_size)
    file_flags, p = _read_vint(buf, p)
    unpacked_size, p = _read_vint(buf, p)
    _attrs, p = _read_vint(buf, p)
    if file_flags & 0x0002:
        p += 4  # mtime
    file_crc = None
    if file_flags & 0x0004:
        file_crc = struct.unpack_from('<I', buf, p)[0]
        p += 4
    _comp_info, p = _read_vint(buf, p)
    _host_os, p = _read_vint(buf, p)
    name_len, p = _read_vint(buf, p)
    name = buf[p:p + name_len].decode('utf-8', errors='replace')
    total_block_len = (hdr_end - pos) + data_size
    return dict(
        type=2,
        name=name,
        offset=abs_offset,
        length=total_block_len,
        mirror_bytes=unpacked_size,
        mirror_crc32=f'{file_crc:08x}' if file_crc is not None else None,
        next_pos=hdr_end,
    )


def fetch_danceba_qo_index() -> dict:
    """Read the RAR5 Quick-Open (QO) service block at the tail of fancongyi/danceba/data.rar."""
    mirror = json.loads(MIRROR_FILE.read_text())
    url = mirror['url']
    total_bytes = int(mirror['archive_bytes'])
    # Fetch the last 512 KB (QO block sits immediately before the end-of-archive header).
    tail_size = 512 * 1024
    start = total_bytes - tail_size
    resp = requests.get(
        url,
        headers={'Range': f'bytes={start}-{total_bytes - 1}', 'Accept-Encoding': 'identity'},
        timeout=(20, 60),
    )
    resp.raise_for_status()
    tail = resp.content
    # Locate the QO service header ("QO" ASCII inside a type-3 service block)
    # Scan backwards for QO marker and parse the RAR5 service block header.
    qo_idx = tail.rfind(b'QO')
    if qo_idx < 0:
        raise RuntimeError('Could not locate RAR5 Quick-Open block in archive tail')
    # Find the service header block whose CRC matches and whose name is "QO"
    qo_payload = None
    for probe in range(max(0, qo_idx - 64), qo_idx):
        try:
            stored_crc = struct.unpack_from('<I', tail, probe)[0]
            p = probe + 4
            hdr_size, p = _read_vint(tail, p)
            hdr_end = p + hdr_size
            if hdr_end > len(tail):
                continue
            if zlib.crc32(tail[probe + 4:hdr_end]) != stored_crc:
                continue
            hdr_type, p = _read_vint(tail, p)
            hdr_flags, p = _read_vint(tail, p)
            if hdr_type != 3:
                continue
            if hdr_flags & 0x0001:
                _, p = _read_vint(tail, p)
            data_size = 0
            if hdr_flags & 0x0002:
                data_size, p = _read_vint(tail, p)
            file_flags, p = _read_vint(tail, p)
            _unpacked, p = _read_vint(tail, p)
            _attrs, p = _read_vint(tail, p)
            if file_flags & 0x0002:
                p += 4
            if file_flags & 0x0004:
                p += 4
            _comp, p = _read_vint(tail, p)
            _host, p = _read_vint(tail, p)
            nlen, p = _read_vint(tail, p)
            name = tail[p:p + nlen]
            if name == b'QO':
                qo_start_abs = start + probe
                qo_payload = tail[hdr_end:hdr_end + data_size]
                break
        except Exception:
            continue
    if qo_payload is None:
        raise RuntimeError('Failed to parse RAR5 QO service header')

    # QO payload is a sequence of records: [CRC32(4B)][struct_size(vint)][flags(vint)][offset(vint)][data_size(vint)][cached_header_bytes]
    # where `offset` is distance backwards from the QO service header start (`qo_start_abs`)!
    entries = {}
    pos = 0
    while pos + 4 < len(qo_payload):
        rec_crc = struct.unpack_from('<I', qo_payload, pos)[0]
        p = pos + 4
        rec_size, p = _read_vint(qo_payload, p)
        rec_end = p + rec_size
        if rec_end > len(qo_payload):
            break
        if zlib.crc32(qo_payload[pos + 4:rec_end]) != rec_crc:
            raise RuntimeError('Corrupt QO record CRC')
        _flags, p = _read_vint(qo_payload, p)
        back_offset, p = _read_vint(qo_payload, p)
        cached_len, p = _read_vint(qo_payload, p)
        cached = qo_payload[p:p + cached_len]
        abs_offset = qo_start_abs - back_offset
        parsed = _parse_rar5_file_header(cached, 0, abs_offset)
        if parsed and parsed.get('type') == 2:
            entries[parsed['name']] = dict(
                offset=int(parsed['offset']),
                length=int(parsed['length']),
                mirror_bytes=int(parsed['mirror_bytes']),
                mirror_crc32=parsed['mirror_crc32'],
            )
        pos = rec_end

    # Cross-check against ALL 28 entries in bc_adaptation_mirror.json!
    for member, expected in mirror['ranges'].items():
        if member not in entries:
            raise RuntimeError(f'Missing expected mirror member in QO index: {member}')
        got = entries[member]
        for k in ('offset', 'length', 'mirror_bytes', 'mirror_crc32'):
            if got[k] != expected[k]:
                raise RuntimeError(f'QO mismatch for {member}.{k}: {got[k]} != {expected[k]}')

    return dict(url=url, archive_bytes=total_bytes, ranges=entries)


def select_expanded_aist_records(qo_ranges: dict, *, core_sfm_per_song: int = 4, core_sbm_per_song: int = 2,
                                 other_sfm_per_song: int = 2, other_sbm_per_song: int = 0) -> dict:
    """Select a diverse, balanced AIST++ adaptation pool strictly disjoint from val/test."""
    split = json.loads(SPLIT_FILE.read_text())['records_by_song']
    ignored = set(line.strip() for line in IGNORE_FILE.read_text().splitlines() if line.strip())

    held_out_songs = set(split['validation']) | set(split['reserved_test'])
    held_out_choreos = set()
    for panel in ('validation', 'reserved_test'):
        for recs in split[panel].values():
            for rec in recs:
                g, sit, _, _, _, ch = rec.split('_')
                held_out_choreos.add((g, sit, ch))

    core_songs = set(split['adaptation'])
    pilot_records = {rec for recs in split['adaptation'].values() for rec in recs}

    by_song_sit = defaultdict(lambda: defaultdict(list))
    for member in sorted(qo_ranges):
        if not (member.startswith('data/aistpp_train_wav/') and member.endswith('.json')):
            continue
        rec = Path(member).stem
        if rec in ignored:
            continue
        parts = rec.split('_')
        if len(parts) != 6:
            continue
        genre, sit, _, dancer, song, ch = parts
        if song in held_out_songs:
            continue
        if (genre, sit, ch) in held_out_choreos:
            continue
        by_song_sit[song][sit].append(rec)

    selected = {}
    for song in sorted(by_song_sit):
        sits = by_song_sit[song]
        chosen = []
        if song in core_songs:
            # Always keep all original bc_pilot adaptation records first
            for rec in split['adaptation'][song]:
                if rec not in chosen:
                    chosen.append(rec)
            # Add additional sFM records (diverse dancers/choreographies)
            for rec in sorted(sits.get('sFM', [])):
                if len([r for r in chosen if '_sFM_' in r]) >= core_sfm_per_song:
                    break
                if rec not in chosen:
                    chosen.append(rec)
            # Add sBM records from distinct dancers for movement variety
            sbm_candidates = sorted(sits.get('sBM', []))
            seen_dancers = set()
            sbm_added = 0
            for rec in sbm_candidates:
                dancer = rec.split('_')[3]
                if dancer in seen_dancers and len(sbm_candidates) > core_sbm_per_song:
                    continue
                chosen.append(rec)
                seen_dancers.add(dancer)
                sbm_added += 1
                if sbm_added >= core_sbm_per_song:
                    break
        else:
            # Other 30 disjoint songs across BR, JS, KR, LH, MH, WA
            sfm_candidates = sorted(sits.get('sFM', []))
            for rec in sfm_candidates[:other_sfm_per_song]:
                chosen.append(rec)
            if other_sbm_per_song > 0:
                for rec in sorted(sits.get('sBM', []))[:other_sbm_per_song]:
                    chosen.append(rec)
        if chosen:
            selected[song] = sorted(chosen)

    # Final strict disjointness audit
    selected_songs = set(selected)
    assert not (selected_songs & held_out_songs), 'Song overlap with held-out splits!'
    for song, recs in selected.items():
        for rec in recs:
            g, sit, _, _, s2, ch = rec.split('_')
            assert s2 == song
            assert (g, sit, ch) not in held_out_choreos, f'Choreo overlap: {rec}'
    assert pilot_records.issubset({r for recs in selected.values() for r in recs}), 'Missing pilot baseline record'
    return selected


def _rar_block(payload: bytes) -> bytes:
    return struct.pack('<I', zlib.crc32(payload)) + payload


def fetch_danceba_member_bytes(url: str, archive_bytes: int, member: str, entry: dict) -> bytes:
    start, length = int(entry['offset']), int(entry['length'])
    end = start + length - 1
    size = int(entry['mirror_bytes'])
    crc = int(entry['mirror_crc32'], 16)
    with requests.get(
        url,
        headers={'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'},
        stream=True,
        timeout=(20, 90),
    ) as response:
        response.raise_for_status()
        if response.status_code != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{archive_bytes}':
            raise ValueError(f'Unexpected Content-Range for {member}')
        packed = response.raw.read(length + 1)
    if len(packed) != length:
        raise ValueError(f'Incomplete mirror member for {member}')
    archive = (
        bytes.fromhex('526172211a070100')
        + _rar_block(bytes.fromhex('03010000'))
        + packed
        + _rar_block(bytes.fromhex('03050400'))
    )
    data = subprocess.check_output(['bsdtar', '-xOf', '-', member], input=archive)
    if len(data) != size or zlib.crc32(data) != crc:
        raise ValueError(f'CRC/size check failed for {member}')
    return data


def _encode_motion(decoder, xyz: np.ndarray) -> np.ndarray:
    points = xyz.reshape(-1, 24, 3).astype(np.float32)
    pose = points - points[:, :1]
    pose[:, 0] = points[:, 0]
    rem = len(pose) % 8
    pad_len = (8 - rem) if rem else 0
    padded = np.pad(pose, ((0, pad_len), (0, 0), (0, 0)), mode='edge') if pad_len else pose
    branches = decoder.encode(torch.from_numpy(padded.reshape(1, -1, 72)))
    return np.stack([part[0][0].numpy() for part in branches], axis=1)[:len(pose) // 8]


def _score_demo_motion(xyz: np.ndarray, beats: np.ndarray, start: int = 8) -> dict:
    """Score a ground-truth demonstration's own beat alignment and motion speed signature."""
    points = xyz.reshape(-1, 24, 3).astype(np.float32)
    stop = min(len(points), len(beats), 1208)
    stop = start + ((stop - start) // 8) * 8
    source_raw = points - points[:, :1]
    source_raw[:-1, 0] = np.diff(points[:, 0], axis=0)
    source_raw[-1, 0] = 0.0
    if stop <= start + 16 or not beats[start:stop].any():
        return dict(demo_f1_100ms=0.0, demo_bas=0.0, demo_rms_jerk=0.0, demo_root_travel=0.0, demo_mean_speed=0.0)
    m = score_motion(source_raw.reshape(-1, 72), beats, start, stop, full=True)
    return dict(
        demo_f1_100ms=float(m['f1_100ms']),
        demo_bas=float(m['bas']),
        demo_rms_jerk=float(m['rms_jerk']),
        demo_root_travel=float(m['root_travel']),
        demo_mean_speed=float(m['mean_joint_speed']),
        demo_stationary_fraction=float(m['stationary_fraction']),
    )


@torch.no_grad()
def stage_aist_expanded(max_records: int | None = None):
    """Fetch, verify, encode, and store expanded AIST++ adaptation pool under data/track_b/aist_expanded."""
    TRACK_B_REPORTS.mkdir(parents=True, exist_ok=True)
    out_dir = TRACK_B_DATA / 'aist_expanded'
    out_dir.mkdir(parents=True, exist_ok=True)

    print('Fetching RAR5 Quick-Open index from fancongyi/danceba...', flush=True)
    qo = fetch_danceba_qo_index()
    print(f'Verified QO index: {len(qo["ranges"])} archive members (100% match with bc_adaptation_mirror.json)', flush=True)

    selected = select_expanded_aist_records(qo['ranges'])
    all_pairs = [(song, rec) for song, recs in sorted(selected.items()) for rec in recs]
    if max_records is not None:
        all_pairs = all_pairs[:max_records]
    print(f'Selected {len(all_pairs)} records across {len(selected)} disjoint AIST++ songs', flush=True)

    # Load existing bc_pilot adaptation manifest so we reuse verified records without redundant downloads
    existing_pilot = {
        r['record']: r
        for r in json.loads((ROOT / 'reports/bc_exploration/adaptation_tokens.json').read_text())['records']
    }

    torch.set_num_threads(4)
    smoke.use_cpu_placeholders()
    rows = []
    with TemporaryDirectory() as tmp:
        models = smoke.import_models(Path(tmp), ROOT / 'third_party/Bailando')
        decoder = load_model(models, 'SepVQVAER', 'structure', 'position_decoder')

        for idx, (song, rec) in enumerate(all_pairs, 1):
            genre, sit, _, dancer, _, ch = rec.split('_')
            target = out_dir / f'{rec}.npz'
            member = f'data/aistpp_train_wav/{rec}.json'
            entry = qo['ranges'][member]

            # If already staged in data/track_b/aist_expanded, verify integrity and reuse
            if target.exists():
                with np.load(target, allow_pickle=False) as d:
                    codes = d['codes']
                    music = d['music']
                    meta_json = str(d['meta_json']) if 'meta_json' in d else '{}'
                meta = json.loads(meta_json)
                rows.append(dict(
                    song=song, genre=genre, situation=sit, dancer=dancer, choreography=ch,
                    record=rec, targets=int(len(codes) - 1), frames=int(len(music)),
                    rl_eligible=bool(len(music) >= 1208 and music[8:1208, 53].any()),
                    artifact=str(target.relative_to(ROOT)), sha256=sha256_file(target),
                    **meta,
                ))
                continue

            # Check local danceba JSON cache first, else range-fetch from HuggingFace
            cached_json = ROOT / 'data/bc_exploration/danceba' / f'{rec}.json'
            if cached_json.exists() and cached_json.stat().st_size == entry['mirror_bytes']:
                raw_bytes = cached_json.read_bytes()
                if zlib.crc32(raw_bytes) != int(entry['mirror_crc32'], 16):
                    raw_bytes = fetch_danceba_member_bytes(qo['url'], qo['archive_bytes'], member, entry)
            else:
                raw_bytes = fetch_danceba_member_bytes(qo['url'], qo['archive_bytes'], member, entry)

            payload = json.loads(raw_bytes.decode('utf-8'))
            music = np.asarray(payload['music_array'], dtype=np.float32)[:, :55]
            motion = np.asarray(payload['dance_array'], dtype=np.float32)
            frames = min(len(music), len(motion))
            music = music[:frames]
            motion = motion[:frames]
            if frames < 64 or not np.isfinite(music).all() or not np.isfinite(motion).all():
                print(f'  Skipping invalid/short record {rec} (frames={frames})', flush=True)
                continue
            if not np.isin(music[:, 53], [0.0, 1.0]).all():
                print(f'  Skipping non-binary beat record {rec}', flush=True)
                continue

            codes = _encode_motion(decoder, motion).astype(np.int16)
            if rec in existing_pilot:
                with np.load(ROOT / existing_pilot[rec]['artifact'], allow_pickle=False) as old:
                    np.testing.assert_array_equal(codes, old['codes'])

            demo_stats = _score_demo_motion(motion, music[:, 53])
            with TemporaryDirectory(dir=out_dir) as work:
                staged = Path(work) / target.name
                np.savez_compressed(staged, codes=codes, music=music, meta_json=json.dumps(demo_stats))
                staged.replace(target)

            rl_ok = bool(frames >= 1208 and music[8:1208, 53].any())
            rows.append(dict(
                song=song, genre=genre, situation=sit, dancer=dancer, choreography=ch,
                record=rec, targets=int(len(codes) - 1), frames=int(frames),
                rl_eligible=rl_ok, artifact=str(target.relative_to(ROOT)),
                sha256=sha256_file(target), **demo_stats,
            ))
            if idx % 10 == 0 or idx == len(all_pairs):
                print(f'  [{idx}/{len(all_pairs)}] staged {rec} ({frames}f, {len(codes)-1} targets, F1={demo_stats["demo_f1_100ms"]:.3f})', flush=True)

    # Save split & manifest
    by_genre = defaultdict(int)
    by_sit = defaultdict(int)
    rl_songs = sorted({r['song'] for r in rows if r['rl_eligible']})
    for r in rows:
        by_genre[r['genre']] += 1
        by_sit[r['situation']] += 1

    split_manifest = dict(
        status='Track B expanded AIST++ adaptation pool, strictly disjoint from validation and reserved_test.',
        source_split_sha256=sha256_file(SPLIT_FILE),
        danceba_url=qo['url'],
        songs=len({r['song'] for r in rows}),
        rl_eligible_songs=len(rl_songs),
        records=len(rows),
        total_targets=sum(r['targets'] for r in rows),
        by_genre=dict(sorted(by_genre.items())),
        by_situation=dict(sorted(by_sit.items())),
        records_by_song={s: sorted(r['record'] for r in rows if r['song'] == s) for s in sorted({r['song'] for r in rows})},
    )
    TRACK_B_SPLIT.write_text(json.dumps(split_manifest, indent=2) + '\n')
    tokens_manifest = dict(
        split_sha256=sha256_file(TRACK_B_SPLIT),
        songs=split_manifest['songs'],
        rl_eligible_songs=split_manifest['rl_eligible_songs'],
        total_demonstrated_targets=split_manifest['total_targets'],
        by_genre=split_manifest['by_genre'],
        by_situation=split_manifest['by_situation'],
        records=rows,
    )
    (TRACK_B_REPORTS / 'aist_expanded_tokens.json').write_text(json.dumps(tokens_manifest, indent=2) + '\n')
    print(f'Done! Staged {len(rows)} records across {split_manifest["songs"]} songs '
          f'({split_manifest["total_targets"]} targets, {len(rl_songs)} RL-eligible songs).', flush=True)


def stage_finedance_test():
    """Fetch 12 diverse FineDance held-out test slices and extract 55-dim Bailando music features."""
    from scripts.bc_audio_features import features as extract_audio_features

    TRACK_B_REPORTS.mkdir(parents=True, exist_ok=True)
    out_dir = TRACK_B_DATA / 'finedance_test'
    out_dir.mkdir(parents=True, exist_ok=True)

    train_dl = json.loads((ROOT / 'data/bc_exploration/train_dance.json').read_text())['data_list']
    test_dl = json.loads((ROOT / 'data/bc_exploration/test_dance.json').read_text())['data_list']
    train_pids = {k.split('_')[1] for k in train_dl}

    rows = []
    seen_wav_hashes = set()
    for pid in FINEDANCE_TEST_PIDS:
        assert pid not in train_pids, f'FineDance test pid {pid} overlaps train!'
        key = f'finedance_{pid}_slice_0'
        info = test_dl[key]
        wav_path = out_dir / f'{pid}_slice_0.wav'
        npz_path = out_dir / f'{pid}_slice_0.npz'

        if not wav_path.exists():
            url = f'{FINEDANCE_BASE}/{info["music_path"]}'
            with requests.get(url, stream=True, timeout=(20, 60)) as resp, NamedTemporaryFile(dir=out_dir) as tmp:
                resp.raise_for_status()
                for chunk in resp.iter_content(65536):
                    tmp.write(chunk)
                tmp.flush()
                wav_path.hardlink_to(tmp.name)

        wav_hash = sha256_file(wav_path)
        assert wav_hash not in seen_wav_hashes, f'Duplicate FineDance test audio hash for {pid}'
        seen_wav_hashes.add(wav_hash)

        if npz_path.exists():
            with np.load(npz_path, allow_pickle=False) as d:
                feat = d['music']
        else:
            feat = extract_audio_features(wav_path)[:720].astype(np.float32)
            assert feat.shape == (720, 55) and np.isfinite(feat).all(), f'Bad features for {pid}: {feat.shape}'
            np.savez_compressed(npz_path, music=feat)

        beats_in_interval = int(feat[8:712, 53].sum())
        assert beats_in_interval >= 8, f'Too few beats in FineDance {pid}: {beats_in_interval}'
        rows.append(dict(
            song=f'fd_{pid}',
            pid=pid,
            slice_key=key,
            genre=info.get('genre', 'Unknown'),
            frames=int(len(feat)),
            scored_frames=[8, 712],
            beats_in_interval=beats_in_interval,
            wav_artifact=str(wav_path.relative_to(ROOT)),
            wav_sha256=wav_hash,
            artifact=str(npz_path.relative_to(ROOT)),
            sha256=sha256_file(npz_path),
        ))
        print(f'  FineDance test fd_{pid} ({info.get("genre")}): {beats_in_interval} beats in [8, 712)', flush=True)

    manifest = dict(
        release=FINEDANCE_REV,
        disjoint_from_train_pids=True,
        unique_audio_hashes=len(seen_wav_hashes),
        songs=len(rows),
        scored_frames=[8, 712],
        records=rows,
    )
    (TRACK_B_REPORTS / 'finedance_test_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Done! Staged {len(rows)} FineDance external test tracks.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aist', action='store_true', help='Stage expanded AIST++ adaptation pool')
    parser.add_argument('--finedance', action='store_true', help='Stage FineDance external test panel')
    parser.add_argument('--max-records', type=int, default=None)
    args = parser.parse_args()
    if not args.aist and not args.finedance:
        args.aist = args.finedance = True
    if args.aist:
        stage_aist_expanded(max_records=args.max_records)
    if args.finedance:
        stage_finedance_test()
