"""Build the frozen diagnostics evaluation plan (runs/diagnostics/plan_<tag>.json).

Every endpoint's checkpoint is hashed locally (read-only); the GPU worker re-verifies the hash of the copy on the
Modal volume before loading it.
"""
from __future__ import annotations

import argparse

from scripts.diag_common import DIAG_RUNS, ENDPOINTS, ROOT, SEEDS, TEST_SONGS, VAL_SONGS, derangement, save_json, sha256_file


Q2 = {'frozen', 'bc_only', 'ppo_causal_kl3', 'dpo_gated', 'dpo_curated_demos', 'awr_expanded'}
Q3 = {'frozen', 'bc_only', 'dpo_gated', 'dpo_curated_demos', 'awr_expanded'}
FD = {'frozen', 'bc_only', 'ppo_causal_kl3', 'dpo_gated', 'dpo_curated_demos', 'awr_expanded'}


def conditions_for(family, draws_main, draws_pert, smoke=False):
    c = [dict(name='rt_matched', panel='reserved_test', draws=draws_main if family != 'dpo_gated_v2' else draws_pert)]
    if family in Q2:
        c += [dict(name='rt_shift150', panel='reserved_test', shift=9, draws=draws_pert, kl=False),
              dict(name='rt_shift250', panel='reserved_test', shift=15, draws=draws_pert, kl=False),
              dict(name='rt_swap', panel='reserved_test', swap=True, draws=draws_pert, kl=False)]
    if family in Q3:
        c += [dict(name='rt_librosa', panel='reserved_test', source='librosa', draws=draws_pert, kl=False)]
    if family in FD:
        c += [dict(name='fd_matched', panel='finedance_test', draws=draws_main)]
    if smoke:
        c = [dict(c[0], limit_songs=2)]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='v1')
    ap.add_argument('--draws-main', type=int, default=8)
    ap.add_argument('--draws-pert', type=int, default=4)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()

    import json
    fd_songs = sorted(r['song'] for r in json.loads((ROOT / 'reports/track_b/finedance_test_manifest.json').read_text())['records'])
    jobs = {'frozen': dict(family='frozen', seed=None, ckpt=None, ckpt_local=None, sha256=None,
                           conditions=conditions_for('frozen', args.draws_main, args.draws_pert, args.smoke)
                           + [dict(name='repro_locked')])}
    for fam, (local, vol) in ENDPOINTS.items():
        for s in SEEDS:
            if args.smoke and not (fam == 'dpo_gated' and s == 42):
                continue
            path = ROOT / local.format(s=s)
            jobs[f'{fam}-{s}'] = dict(family=fam, seed=s, ckpt='/vol/' + vol.format(s=s), ckpt_local=str(path),
                                      sha256=sha256_file(path),
                                      conditions=conditions_for(fam, args.draws_main, args.draws_pert, args.smoke)
                                      )
    plan = dict(
        tag=args.tag,
        temperature=1.0,
        starts=[[436, 289], [179, 387]],
        batch=args.batch,
        noise_base=f'diag-{args.tag}' if not args.smoke else 'diag-v1',
        frozen_actor_fingerprint='4d0289125069667dbaceecfd3fa7a9f68e82a2ffb69bdced7cc6eec0b5d36998',
        panels=dict(reserved_test=TEST_SONGS, validation=VAL_SONGS, finedance_test=fd_songs),
        derangement=derangement(TEST_SONGS, seed=0),
        jobs=jobs,
    )
    path = DIAG_RUNS / 'plans' / f'plan_{args.tag}.json'
    save_json(path, plan)
    n = {j: sum(1 for _ in v['conditions']) for j, v in jobs.items()}
    print(path, n, plan['derangement'])


if __name__ == '__main__':
    main()
