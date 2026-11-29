"""Render prespecified validation draws as synchronized 60 Hz comparison grids."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from scripts.beat_metrics import exported_positions
from scripts.longer_beats_protocol import ROOT, configs, digest
from scripts.render_midpoint_beat_clips import waveform
from scripts.render_skeleton import _probe, render_skeleton_mp4
from scripts.summarize_longer_beats import completed


def render_grid(poses, labels, span, audio, offset, destination):
    with TemporaryDirectory() as tmp:
        files = [Path(tmp) / f'{i}.mp4' for i in range(len(poses))]
        command = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-n']
        for file, pose, label in zip(files, poses, labels):
            render_skeleton_mp4(pose, file, None, size=(384, 320), projection_span=span, label=label)
            command.extend(['-i', str(file)])
        if len(poses) != 9 or len({len(pose) for pose in poses}) != 1:
            raise ValueError('Expected nine trajectories of identical duration')
        grid = '|'.join(f'{i % 3 * 384}_{i // 3 * 320}' for i in range(9))
        inputs = ''.join(f'[{i}:v]' for i in range(9))
        duration = len(poses[0]) / 60
        command.extend(['-ss', f'{offset/60:.9f}', '-i', str(audio), '-filter_complex',
                        f'{inputs}xstack=inputs=9:layout={grid}[v]', '-map', '[v]', '-map', '9:a:0',
                        '-t', f'{duration:.9f}', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                        '-c:a', 'aac', '-movflags', '+faststart', str(destination)])
        subprocess.run(command, check=True, timeout=180)
    streams = {s['codec_type']: s for s in json.loads(_probe(destination)['json'])['streams']}
    if (int(streams['video']['nb_frames']) != len(poses[0])
            or streams['video']['r_frame_rate'] != '60/1'
            or abs(float(streams['audio']['duration']) - duration) > 0.05):
        raise ValueError(f'Unexpected audio or frame support in {destination}')


def main(run, output):
    experiment, protocol, split, config_hash = configs(ROOT / 'configs')
    _, stages = completed(run, experiment, config_hash)
    first, stop = split['scored_interval']
    parent_round = experiment['parent_round']
    reference = stages['reference'][0]
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for song, start, draw in experiment['clip_conditions']:
        record, = (p for p in split['pairs'] if p['song_id'] == song)
        audio = waveform(song, record['music_frames'], False)

        def clip(directory, name):
            raw = np.load(directory / f'clip_{name}_{song}_{start}_{draw}.npy', allow_pickle=False)
            if raw.shape != (stop, 72):
                raise ValueError('Mismatched clip support')
            return exported_positions(raw)[first:stop]

        baseline = clip(reference, 'validation_baseline')
        grids = {}
        for seed in protocol['training_seeds']:
            poses, labels = [baseline], ['Frozen supervised']
            for objective in protocol['objectives']:
                arm = f'{objective}-{seed}'
                poses.append(clip(reference, f'validation_{arm}_{parent_round:03d}'))
                labels.append(f'{objective.upper()} round {parent_round}')
                for number in experiment['validation_rounds']:
                    poses.append(clip(stages[f'{arm}-r{number:03d}'][0], f'validation_{number:03d}'))
                    labels.append(f'{objective.upper()} round {number}')
            grids[seed] = poses, labels
        all_poses = [pose for poses, _ in grids.values() for pose in poses]
        relative = np.concatenate([pose - pose[:, :1] for pose in all_poses])
        span = float(np.percentile(np.abs(relative[..., :2]), 99))
        for seed, (poses, labels) in grids.items():
            file = output / f'{song}-start{start}-draw{draw}-seed{seed}.mp4'
            render_grid(poses, labels, span, audio, first, file)
            manifest.append(dict(song=song, start=start, draw=draw, seed=seed,
                                 file=file.name, grids=labels, start_frame=first, stop_frame=stop,
                                 projection_span=span, audio_sha256=digest(audio), sha256=digest(file)))
    (output / 'clips.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    main(args.run, args.output)
