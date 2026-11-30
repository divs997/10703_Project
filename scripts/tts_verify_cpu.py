"""CPU verification for test-time search: resampling math, stepper equivalence, decoder prefix invariance,
exact causal potential identity, lookahead-twist accuracy, and an end-to-end BoN/SMC smoke run.

Usage: python -m scripts.tts_verify_cpu [--out reports/test_time_search/cpu_verification.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from scripts.track_b_rewards import causal_local_beat_rewards
from scripts.track_b_train import TrackBRunner, collect_track_b
from scripts.tts_search import (
    MethodSpec, Run, Stepper, aggregate, capped_counts, decode, ess, normalized, prefix_causal_score,
    run_method, systematic_counts,
)

ROOT = Path(__file__).resolve().parents[1]


def test_resampling():
    rng = np.random.default_rng(0)
    out = {}
    for K in (4, 8, 16):
        w = normalized(rng.normal(scale=1.5, size=K))
        trials = 20000
        acc = np.zeros(K)
        for _ in range(trials):
            c = systematic_counts(w, rng)
            assert c.sum() == K
            # Systematic resampling: every count is floor(Kw) or ceil(Kw)
            assert np.all(c >= np.floor(K * w) - 1e-9) and np.all(c <= np.ceil(K * w) + 1e-9)
            acc += c
        bias = float(np.abs(acc / trials - K * w).max())
        assert bias < 0.02, bias
        cap = max(2, int(np.ceil(0.25 * K)))
        peaked = normalized(np.r_[8.0, np.zeros(K - 1)])
        cc = capped_counts(systematic_counts(peaked, rng), peaked, cap)
        assert cc.sum() == K and cc.max() <= cap
        assert abs(ess(np.zeros(K)) - K) < 1e-9 and abs(ess(np.r_[50.0, np.zeros(K - 1)]) - 1.0) < 1e-6
        out[K] = dict(max_unbiasedness_err=bias, capped_max=int(cc.max()), cap=cap)
    print(f'[PASS] resampling: {out}', flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT / 'reports/test_time_search/cpu_verification.json')
    parser.add_argument('--gpu', action='store_true', help='Run the same checks on CUDA (Modal T4)')
    args = parser.parse_args()
    report = dict(resampling=test_resampling())
    t_all = perf_counter()
    torch.manual_seed(0)
    with TemporaryDirectory() as d:
        runner = TrackBRunner(ROOT / 'configs/tts_smoke.json', Path(d) / 'root', 'cpu', Path(d), cpu=not args.gpu)
        dev = runner.device

        def G(seed):
            g = torch.Generator(device=dev)
            g.manual_seed(seed)
            return g

        runner.load_pilot_panel('validation')
        pol, dec = runner.policy, runner.decoder
        songs = dict(sorted(runner.songs.items()))
        names = sorted(songs)
        first, steps = 8, 60
        stop = first + 8 * steps
        pad = pol.padding_size * first
        music_u = torch.stack([songs[s][0][:stop + 2 * pad] for s in names])

        # 1. Stepper vs released-equivalent collect_track_b (same seed, same batch) + chunk invariance
        init = torch.tensor([runner.starts[0]] * len(names), device=dev)
        col, _ = collect_track_b(pol, music_u, init, steps, 1.0, 1234)
        st = Stepper(pol, music_u, steps, 1.0)
        row_song = torch.arange(len(names), device=dev)
        g = G(1234)
        one = st.advance(init[:, None, :].long(), row_song, 0, steps, g)
        g = G(1234)
        c = init[:, None, :].long()
        for a, b in [(0, 7), (7, 33), (33, steps)]:
            c = st.advance(c, row_song, a, b, g)
        match_collect = float((one == col.codes).float().mean())
        assert torch.equal(one, c), 'Chunked advance must equal one-shot advance'
        # On CUDA, per-song music_trans batching may flip rare near-tie samples; require near-identity there.
        assert match_collect >= (1.0 if not args.gpu else 0.95), f'Stepper differs from collect_track_b: {match_collect}'
        report['stepper'] = dict(token_match_vs_collect=match_collect, chunked_equals_oneshot=True)
        print(f'[PASS] stepper: token match vs collect = {match_collect:.4f}; chunked == one-shot', flush=True)

        # 2. Decoder prefix invariance & 3. exact causal potential identity
        full = decode(dec, one)
        inv = {}
        ident = {}
        for n in (30, 40, 50, 61):
            pref = decode(dec, one[:, :n])
            safe = 8 * n - 198
            d_safe = float(np.abs(pref[:, :max(safe, 0)] - full[:, :max(safe, 0)]).max()) if safe > 0 else 0.0
            d_tail = float(np.abs(pref[:, max(safe, 0):8 * n] - full[:, max(safe, 0):8 * n]).max())
            inv[n] = dict(max_abs_diff_final_frames=d_safe, max_abs_diff_provisional_tail=d_tail)
            assert d_safe < 1e-4, f'Prefix decode changed finalized frames at n={n}: {d_safe}'
            errs = []
            for i, s in enumerate(names):
                beats = songs[s][1]
                r_vec, _ = causal_local_beat_rewards(full[i], beats, start=first, stop=stop, stride=8)
                want = float(r_vec[:n - 1].sum()) if n < steps + 1 else float(r_vec.sum())
                got = prefix_causal_score(pref[i], beats, first, stop, n, total_tokens=steps + 1)
                errs.append(abs(got - want))
            ident[n] = float(max(errs))
            assert ident[n] < 1e-5, f'Causal prefix potential != Track B causal reward cumsum at n={n}: {ident[n]}'
        report['prefix_invariance'] = inv
        report['causal_identity_max_err'] = ident
        print(f'[PASS] prefix invariance {inv}', flush=True)
        print(f'[PASS] causal identity (prefix potential == cumsum of track_b causal rewards): {ident}', flush=True)

        # 4. Lookahead twist accuracy: provisional prefix score vs final score of the same terms
        more = []
        for rep in range(2):
            g = G(77 + rep)
            more.append(st.advance(init[:, None, :].long(), row_song, 0, steps, g))
        allc = torch.cat([one] + more)
        full_all = decode(dec, allc)
        beats_all = [songs[names[i % len(names)]][1] for i in range(len(allc))]
        look = {}
        for margin in (0, 40, 80, 120, 160, 220):
            prov, fin = [], []
            for n in (35, 45, 55):
                pref = decode(dec, allc[:, :n])
                for i in range(len(allc)):
                    prov.append(prefix_causal_score(pref[i], beats_all[i], first, stop, n, margin=margin))
                    fin.append(prefix_causal_score(full_all[i], beats_all[i], first, stop, n, margin=margin))
            prov, fin = np.array(prov), np.array(fin)
            look[margin] = dict(corr=float(np.corrcoef(prov, fin)[0, 1]), mae=float(np.abs(prov - fin).mean()))
        assert look[220]['mae'] < 1e-6
        report['lookahead_accuracy_cpu'] = look
        print(f'[INFO] lookahead provisional-vs-final: {look}', flush=True)

        # 5. End-to-end smoke for BoN and SMC variants
        song_index = {s: i for i, s in enumerate(names)}
        runs = [Run(names[0], 0, 0), Run(names[0], 0, 1), Run(names[1], 1, 0)]
        specs = [
            MethodSpec(name='bon4', kind='bon', K=4, bon_ns=[1, 2, 4]),
            MethodSpec(name='smc4_sys', kind='smc', K=4, H=10, eta=30.0, resample='always'),
            MethodSpec(name='smc4_ess_look', kind='smc', K=4, H=10, eta=30.0, potential='lookahead', margin=80,
                       resample='ess'),
            MethodSpec(name='smc4_div', kind='smc', K=4, H=10, eta=30.0, resample='ess', cap_frac=0.5, rep_lambda=1.0),
        ]
        smoke = {}
        for spec in specs:
            t0 = perf_counter()
            res, tm = run_method(spec, runs, policy=pol, decoder=dec, songs=songs, song_index=song_index,
                                 music_u=music_u, starts=runner.starts, first=first, stop=stop, temperature=1.0,
                                 seed=5, device=dev, max_rows=16)
            keys = list(res[0]['selected'])
            agg, _ = aggregate(res, keys[-1] if spec.kind == 'bon' else 'argmax')
            smoke[spec.name] = dict(seconds=perf_counter() - t0, keys=keys, f1_100ms=agg['f1_100ms'],
                                    pose_distance=agg.get('pose_distance'),
                                    diag=[r.get('diag') for r in res], timing=tm)
            print(f'[PASS] smoke {spec.name}: keys={keys} f1={agg["f1_100ms"]:.3f} t={perf_counter() - t0:.1f}s '
                  f'diag={[r.get("diag", {}).get("ess") for r in res]}', flush=True)
        report['smoke'] = smoke
    report['seconds'] = perf_counter() - t_all
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=float) + '\n')
    print(f'All CPU checks passed in {report["seconds"]:.1f}s -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
