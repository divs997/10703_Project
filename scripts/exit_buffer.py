"""ExIt Stage 1: generate the SMC-8 expert buffer + matched Frozen N=1 rollouts on the 38 training songs ONLY.

The locked SMC-8 operator (configs/tts_locked.json `smc8`: K=8, H=5, eta=60, lookahead margin 40, ESS-gated) is run
through scripts.tts_search.run_method unchanged. The only addition is a wrapper around tts_search._tag so the
selected output's token codes are returned alongside the scored case (run_method itself only kept their sha256).

Then a frozen-pi_0 teacher-forced pass caches the full per-step log-prob distributions of every buffer trajectory
(winners and losers), so the Forward-KL anchor KL(pi_0 || pi_theta) is exact even when music_trans / gpt_base move.

Usage: python -m scripts.exit_buffer <config.json> <out_dir> [--cpu] [--steps N] [--limit-songs N] [--runs N]
Outputs: buffer.json (rows: song,start,run,kind,codes,metrics), pi0_cache.pt, summary.json, complete.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from scripts import tts_search
from scripts.exit_common import FIRST, STOP, Model, save_json, step_windows, teacher_forced_logp, training_songs
from scripts.tts_search import MethodSpec, Run, run_method, stable_seed

_orig_tag = tts_search._tag


def _tag_with_codes(case, index, codes_row):
    out = _orig_tag(case, index, codes_row)
    out['codes'] = np.asarray(codes_row)[1:].astype(int).tolist()   # drop the start token (as _sha does)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('config', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--steps', type=int, default=0)
    ap.add_argument('--limit-songs', type=int, default=0)
    ap.add_argument('--runs', type=int, default=0)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    bcfg = cfg['buffer']
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'complete.json').exists():
        raise ValueError(f'Buffer already complete: {out}')
    tts_search._tag = _tag_with_codes

    from scripts import benchmark_cycle_gpu as runtime
    from scripts.track_b_train import TrackBRunner

    t_all = perf_counter()
    with TemporaryDirectory() as work:
        runner = TrackBRunner(args.config, out / '_runner', 'scratch', Path(work), cpu=args.cpu)
        runner.load_expanded_adaptation('expanded38')
        train = training_songs()
        if sorted(runner.songs) != train:
            raise ValueError(f'Loaded songs differ from the 38 training songs: {sorted(runner.songs)}')
        song_names = train[:args.limit_songs] if args.limit_songs else train
        songs = {s: runner.songs[s] for s in song_names}
        song_index = {s: i for i, s in enumerate(song_names)}
        first, stop = FIRST, STOP
        if args.steps:
            stop = first + 8 * args.steps
        pad = runner.policy.padding_size * first
        music_u = torch.stack([songs[s][0][:stop + 2 * pad] for s in song_names])
        n_runs = args.runs or int(bcfg['runs'])
        runs = [Run(s, st, r) for s in song_names for st in range(len(runner.starts)) for r in range(n_runs)]
        seed = stable_seed(cfg['base_seed'], 'exit_train38')
        mark = runtime.mark if not args.cpu else perf_counter
        dec_fp, base_fp, mt_fp, head_fp = (runtime.fingerprint(m) for m in (
            runner.decoder, runner.policy.gpt_base, runner.policy.music_trans, runner.policy.gpt_head))
        max_rows = int(cfg.get('max_rows', 512)) if not args.cpu else 16

        rows, timing = [], {}
        for kind, mdict in (('smc8', bcfg['smc']), ('frozen_n1', bcfg['frozen'])):
            spec = MethodSpec.from_dict(mdict)
            t0 = perf_counter()
            results, tm = run_method(spec, runs, policy=runner.policy, decoder=runner.decoder, songs=songs,
                                     song_index=song_index, music_u=music_u, starts=runner.starts, first=first,
                                     stop=stop, temperature=runner.temperature, seed=seed, device=runner.device,
                                     max_rows=max_rows, mark=mark)
            tm['wall_s'] = perf_counter() - t0
            timing[kind] = tm
            key = 'argmax' if spec.kind == 'smc' else '1'
            for r in results:
                sel = dict(r['selected'][key])
                row = dict(song=r['song'], start=r['start'], run=r['run'], kind=kind, codes=sel.pop('codes'),
                           population=r['population'], diag=r.get('diag'))
                row.update({k: v for k, v in sel.items() if k != 'speed_signature'})
                row['speed_signature'] = sel['speed_signature']
                rows.append(row)
            f1 = np.mean([x['f1_100ms'] for x in rows if x['kind'] == kind])
            print(f'[buffer] {kind}: {len(results)} runs, mean F1@100={f1:.4f}, wall={tm["wall_s"]:.1f}s', flush=True)

        # ---- frozen pi_0 cache over every buffer trajectory (winners first, then losers; order = rows order)
        t0 = perf_counter()
        steps = (stop - first) // 8
        windows = step_windows(runner.policy, 150)
        p = runner.policy
        pi0 = Model(p.music_trans, p.gpt_base, p.gpt_head, runner.temperature)
        codes = torch.tensor([[runner.starts[r['start']]] + r['codes'] for r in rows], device=runner.device).long()
        music = torch.stack([music_u[song_index[r['song']]] for r in rows])
        chosen, dist = teacher_forced_logp(pi0, music, codes, windows, chunk_rows=128 if not args.cpu else 16,
                                           full=True)
        assert chosen.shape == (len(rows), steps, 2)
        torch.save(dict(dist=dist.cpu(), chosen=chosen.cpu(), keys=[(r['kind'], r['song'], r['start'], r['run'])
                                                                    for r in rows]), str(out / 'pi0_cache.pt'))
        timing['pi0_cache_s'] = perf_counter() - t0
        for i, r in enumerate(rows):
            r['pi0_logp_sum'] = float(chosen[i].sum().item())
            r['pi0_logp_mean'] = float(chosen[i].sum(-1).mean().item())
        print(f'[buffer] pi0 cache {tuple(dist.shape)} in {timing["pi0_cache_s"]:.1f}s; mean logp/step '
              f'smc={np.mean([r["pi0_logp_mean"] for r in rows if r["kind"] == "smc8"]):.3f} '
              f'frozen={np.mean([r["pi0_logp_mean"] for r in rows if r["kind"] == "frozen_n1"]):.3f}', flush=True)

        after = tuple(runtime.fingerprint(m) for m in (
            runner.decoder, runner.policy.gpt_base, runner.policy.music_trans, runner.policy.gpt_head))
        if after != (dec_fp, base_fp, mt_fp, head_fp):
            raise ValueError('Frozen modules changed during buffer generation')
        save_json(out / 'buffer.json', rows)
        save_json(out / 'summary.json', dict(timing=timing, songs=song_names, runs=n_runs, steps=steps,
                                             seed=seed, smc=bcfg['smc'], frozen=bcfg['frozen'],
                                             fingerprints=dict(decoder=dec_fp, gpt_base=base_fp,
                                                               music_trans=mt_fp, gpt_head=head_fp)))
        save_json(out / 'complete.json', dict(seconds=perf_counter() - t_all, device=str(runner.device),
                                              torch=str(torch.__version__), rows=len(rows)))


if __name__ == '__main__':
    main()
