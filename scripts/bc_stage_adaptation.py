"""Stage one reserved panel and check timing against camera audio."""
import argparse
import json
import subprocess
from tempfile import NamedTemporaryFile

import requests
import numpy as np
from scipy.signal import correlate

from scripts.bc_stage_demo import ROOT
from scripts.bc_danceba_records import stage_danceba_record
from scripts.explore_bc import camera_alignment, waveform
from scripts.preflight_smoke_inputs import sha256_file

DATA = ROOT/'data/bc_exploration'
BASE = 'https://aistdancedb.ongaaccel.jp/v1.0.0'


def fetch(url, dest, limit):
    if dest.exists():
        return
    with requests.get(url, timeout=(15,60), stream=True) as response, NamedTemporaryFile(dir=dest.parent) as tmp:
        response.raise_for_status()
        for block in response.iter_content(1024**2):
            if tmp.tell() + len(block) > limit:
                raise ValueError('Download exceeded the size limit for '+dest.name)
            tmp.write(block)
        tmp.flush()
        dest.hardlink_to(tmp.name)


def full_track_alignment(camera, song):
    """Use full-signal energy for all lags so a short repeated passage cannot win on a partial match."""
    x, y = waveform(camera), waveform(song)
    n = min(len(x), len(y))
    x = x[:n] - x[:n].mean()
    y = y[:n] - y[:n].mean()
    corr = correlate(y, x, mode='full', method='fft') / (np.linalg.norm(x)*np.linalg.norm(y))
    peak = int(np.argmax(corr))
    return dict(overlap_seconds=n/8000, peak_lag_samples_at_8khz=peak-(n-1),
                peak_correlation=float(corr[peak]), zero_offset_correlation=float(corr[n-1]))


def main(media_only=False, panel='adaptation'):
    split = json.loads((ROOT/'configs/bc_exploration_split.json').read_text())['records_by_song']
    results = []
    for song, records in split[panel].items():
        audio = DATA/(song+'.wav')
        fetch(f'{BASE}/audio/wav/{audio.name}', audio, 24*1024**2)
        for name in records:
            row = dict(record=name) if media_only else stage_danceba_record(name)
            video = DATA/(name.replace('cAll','c02')+'.mp4')
            camera_url = f'{BASE}/video/2M/{video.name}'
            fetch(camera_url, video, 24*1024**2)
            probe = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                '-show_entries','stream=nb_frames,duration','-of','json',str(video)]))['streams'][0]
            support = min(float(probe['duration']), row.get('seconds', float('inf')))
            times = (0.25, support*.25, support*.5, support-2.0)
            matches = camera_alignment(video, audio, times, verify_origin=False)
            frame_count = int(probe['nb_frames'])
            row.update(song=song, video_frames=frame_count, camera_url=camera_url,
                       camera_sha256=sha256_file(video), wav_sha256=sha256_file(audio),
                       matches=matches, video_seconds=float(probe['duration']),
                       passes_audio_origin=(all(m['zero_offset_correlation'] is not None and
                           m['zero_offset_correlation'] >= .95 and
                           m['correlation'] - m['zero_offset_correlation'] < .002 for m in matches)
                           and sum(abs(m['offset_samples_at_8khz']) <= 66 for m in matches) >= 3))
            if not media_only:
                row['duration_difference_seconds'] = row['video_seconds'] - row['seconds']
            if panel != 'adaptation':
                full = full_track_alignment(video, audio)
                row['passes_short_window_check'] = row['passes_audio_origin']
                row['full_track'] = full
                row['passes_audio_origin'] = (full['zero_offset_correlation'] >= .95
                    and abs(full['peak_lag_samples_at_8khz']) <= 66
                    and all(m['zero_offset_correlation'] is not None and m['zero_offset_correlation'] >= .95
                            and m['correlation']-m['zero_offset_correlation'] < .002 for m in matches))
            results.append(row)
            print(name, frame_count, row['passes_audio_origin'], flush=True)
    filename = f'{panel}_media.json' if media_only else f'{panel}_staging.json'
    destination = ROOT/'reports/bc_exploration'/filename
    destination.write_text(json.dumps(dict(records=results),indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--media-only', action='store_true')
    parser.add_argument('--panel', choices=['adaptation', 'validation', 'reserved_test'], default='adaptation')
    args = parser.parse_args()
    main(args.media_only, args.panel)
