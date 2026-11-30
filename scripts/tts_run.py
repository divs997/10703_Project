"""Test-time search worker: run Best-of-N / SMC method specs for one (stage, policy) on CPU or Modal T4.

Usage: python -m scripts.tts_run CONFIG ROOT STAGE POLICY [--cpu]
Outputs under ROOT/STAGE/POLICY/: results_<panel>_<method>.json, summary.json, timing, selected raw .npy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from scripts import benchmark_cycle_gpu as runtime
from scripts.rescore_midpoint_pilot import ROOT, digest
from scripts.track_b_train import TrackBRunner
from scripts.tts_search import MethodSpec, Run, aggregate, run_method, stable_seed

LOCKED_TEST_PANELS = ('reserved_test', 'finedance_test')


def save_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(obj, indent=1, default=float) + '\n')
    tmp.replace(path)


class TTSRunner(TrackBRunner):
    """Reuses Track B model loading and panel loaders (read-only); never trains."""

    def load_policy(self, name: str, spec: dict, frozen_sd):
        if name == 'frozen':
            self.actor.load_state_dict(frozen_sd)
            return dict(policy='frozen', actor=runtime.fingerprint(self.actor))
        path = Path(spec['path'])
        if not path.is_absolute():
            path = (Path('/vol') / path) if Path('/vol/runs').exists() else (ROOT / path)
        meta = json.loads((path.parent / 'complete.json').read_text())
        if digest(path) != meta['sha256']:
            raise ValueError(f'Checkpoint hash mismatch for {name}: {path}')
        self.actor.load_state_dict(torch.load(str(path), map_location='cpu'))
        if runtime.fingerprint(self.actor) != meta['actor']:
            raise ValueError(f'Actor fingerprint mismatch for {name}')
        return dict(policy=name, path=str(path), sha256=meta['sha256'], actor=meta['actor'])

    def load_panel(self, panel: str):
        if panel == 'finedance_test':
            first, stop = self.load_finedance_test()
        else:
            self.load_pilot_panel(panel)
            first, stop = self.first, self.stop
        return first, stop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('stage')
    parser.add_argument('policy')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())
    stage = cfg['stages'][args.stage]
    policy_spec = cfg['policies'][args.policy]
    if any(p in LOCKED_TEST_PANELS for p in stage['panels']) and not cfg.get('allow_test', False):
        raise ValueError('Locked test panels are forbidden unless config allow_test == true')

    out_dir = args.root / args.stage / args.policy
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / 'complete.json').exists():
        raise ValueError(f'Stage already complete: {out_dir}')

    with TemporaryDirectory() as work:
        runner = TTSRunner(args.config, args.root / '_runner', f'{args.stage}-{args.policy}', Path(work), cpu=args.cpu)
        mark = perf_counter if args.cpu else runtime.mark
        frozen_sd = {k: v.clone() for k, v in runner.actor.state_dict().items()}
        frozen_fp = runtime.fingerprint(runner.actor)
        provenance = runner.load_policy(args.policy, policy_spec, frozen_sd)
        decoder_fp = runtime.fingerprint(runner.decoder)
        base_fp = runtime.fingerprint(runner.policy.gpt_base)
        print(f'Policy {args.policy}: actor={provenance["actor"][:12]} device={runner.device}', flush=True)

        max_rows = int(cfg.get('max_rows', 512 if not args.cpu else 16))
        steps_override = stage.get('cpu_steps') if args.cpu else None
        summary = dict(policy=args.policy, stage=args.stage, provenance=provenance, panels={})
        t_stage = perf_counter()
        for panel in stage['panels']:
            first, stop = runner.load_panel(panel)
            if steps_override:
                stop = first + 8 * int(steps_override)
            songs = {s: v for s, v in sorted(runner.songs.items()) if not stage.get('songs') or s in stage['songs']}
            song_names = sorted(songs)
            song_index = {s: i for i, s in enumerate(song_names)}
            pad = runner.policy.padding_size * first
            music_u = torch.stack([songs[s][0][:stop + 2 * pad] for s in song_names])
            n_runs = int(stage.get('runs', 3))
            starts_idx = list(range(len(runner.starts)))[: int(stage.get('n_starts', len(runner.starts)))]
            runs = [Run(s, st, r) for s in song_names for st in starts_idx for r in range(n_runs)]
            review = {(s, 0, 0) for s in stage.get('review_songs', [])}
            seed = stable_seed(cfg['base_seed'], panel)
            summary['panels'][panel] = {}
            for mdict in stage['methods']:
                spec = MethodSpec.from_dict(mdict)
                if stage.get('latency'):
                    # Single-run latency: batch holds exactly one run's particles.
                    lat = []
                    for rep in range(int(stage.get('latency_reps', 3))):
                        lr = [Run(song_names[0], 0, 100 + rep)]
                        _, tm = run_method(spec, lr, policy=runner.policy, decoder=runner.decoder, songs=songs,
                                           song_index=song_index, music_u=music_u, starts=runner.starts,
                                           first=first, stop=stop, temperature=runner.temperature,
                                           seed=seed + 7 + rep, device=runner.device, max_rows=spec.K, mark=mark)
                        lat.append(tm)
                    summary['panels'][panel][spec.name] = dict(
                        spec=mdict, latency=lat,
                        latency_total_s=float(np.median([t['total_s'] for t in lat[1:] or lat])))
                    print(f'[latency] {panel} {spec.name}: {summary["panels"][panel][spec.name]["latency_total_s"]:.2f}s',
                          flush=True)
                    save_json(out_dir / 'summary.json', summary)
                    continue
                t0 = perf_counter()
                results, timing = run_method(
                    spec, runs, policy=runner.policy, decoder=runner.decoder, songs=songs, song_index=song_index,
                    music_u=music_u, starts=runner.starts, first=first, stop=stop,
                    temperature=runner.temperature, seed=seed, device=runner.device, max_rows=max_rows,
                    mark=mark, keep_raw=review,
                )
                timing['wall_s'] = perf_counter() - t0
                keys = sorted(results[0]['selected'], key=lambda x: (len(x), x))
                aggs = {}
                for key in keys:
                    agg, per_song = aggregate(results, key)
                    aggs[key] = dict(aggregate=agg, per_song=per_song)
                pop = {k: float(np.mean([r['population'][k] for r in results])) for k in results[0]['population']}
                diag = None
                if spec.kind == 'smc':
                    d = [r['diag'] for r in results]
                    diag = dict(
                        mean_ess_fraction=float(np.mean([np.mean(x['ess']) / spec.K for x in d if x['ess']] or [1.0])),
                        resample_rate=float(np.mean([np.mean(x['resampled']) for x in d if x['resampled']] or [0.0])),
                        final_unique_lineages=float(np.mean([x['final_unique_lineages'] for x in d])),
                        final_unique_codes=float(np.mean([x['final_unique_codes'] for x in d])),
                        gate_pass=float(np.mean([x['gate_pass'] for x in d])),
                    )
                for r in results:
                    for key, raw in r.pop('raw', {}).items():
                        np.save(out_dir / f'{panel}_{r["song"]}_{spec.name}_{key}.npy', raw)
                    r.pop('pose_seq', None)
                save_json(out_dir / f'results_{panel}_{spec.name}.json', results)
                summary['panels'][panel][spec.name] = dict(spec=mdict, timing=timing, population=pop, diag=diag,
                                                           keys={k: v['aggregate'] for k, v in aggs.items()},
                                                           per_song={k: v['per_song'] for k, v in aggs.items()})
                save_json(out_dir / 'summary.json', summary)
                for key in keys:
                    a = aggs[key]['aggregate']
                    print(f'{panel:14s} {spec.name:22s} [{key:>9s}] f1_100={a["f1_100ms"]:.4f} f1_50={a["f1_50ms"]:.4f} '
                          f'bas={a["bas"]:.4f} alt_f1={a["alt_f1_100ms"]:.4f} div={a["speed_distance"]:.3f} '
                          f'pose={a.get("pose_distance", 0):.3f} jerk={a["rms_jerk"]:.1f} '
                          f'stat={a["stationary_fraction"]:.4f} dup={a["duplicate_pairs"]}', flush=True)
                extra = f' diag={diag}' if diag else ''
                print(f'   timing: wall={timing["wall_s"]:.1f}s gen={timing["generation_s"]:.1f}s '
                      f'dec={timing["decode_s"]:.1f}s score={timing["score_s"]:.1f}s rows={timing["rows"]} '
                      f'pop_f1={pop["f1_100ms"]:.4f}{extra}', flush=True)

        if (runtime.fingerprint(runner.decoder) != decoder_fp or runtime.fingerprint(runner.policy.gpt_base) != base_fp):
            raise ValueError('Frozen modules changed during test-time search!')
        summary['stage_seconds'] = perf_counter() - t_stage
        summary['frozen_actor'] = frozen_fp
        summary['config_sha256'] = digest(args.config)
        save_json(out_dir / 'summary.json', summary)
        save_json(out_dir / 'complete.json', dict(stage=args.stage, policy=args.policy, seconds=summary['stage_seconds'],
                                                  device=str(runner.device), torch=str(torch.__version__)))


if __name__ == '__main__':
    main()
