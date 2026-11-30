"""Build an ExIt evaluation plan (runs/expert_iteration/plans/plan_<tag>.json).

The CRN protocol is the diagnostics one (reports/diagnostics/REPORT.md section 0): noise base `diag-v1`,
2 starts x 8 draws on reserved_test and FineDance-12 (16/song), 2 x 4 draws (8/song) for the +250 ms shift and the
swapped-song derangement (copied from runs/diagnostics/plans/plan_v1.json). Every endpoint checkpoint is hashed here
and re-verified by the worker.

Usage: python -m scripts.exit_plan --tag locked --endpoints <name>=<path> [...] [--frozen] [--smoke]
"""
from __future__ import annotations

import argparse
import json

from scripts.exit_common import EXIT_RUNS, ROOT, TEST_SONGS, VAL_SONGS, save_json, sha256_file


def conditions(draws_main=8, draws_pert=4):
    return [dict(name='rt_matched', panel='reserved_test', draws=draws_main, kl=True),
            dict(name='rt_shift250', panel='reserved_test', shift=15, draws=draws_pert, kl=False),
            dict(name='rt_swap', panel='reserved_test', swap=True, draws=draws_pert, kl=False),
            dict(name='fd_matched', panel='finedance_test', draws=draws_main, kl=False),
            # in-distribution diagnostic: 8 of the 38 *training* songs (one per genre), fresh CRN noise
            dict(name='tr_matched', panel='train_songs', draws=draws_pert, kl=False),
            dict(name='tr_shift250', panel='train_songs', shift=15, draws=2, kl=False)]

TRAIN_DIAG_SONGS = ['mBR1', 'mHO0', 'mJB1', 'mJS0', 'mKR0', 'mLH0', 'mLO1', 'mMH0']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--endpoints', nargs='*', default=[])
    ap.add_argument('--frozen', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--no-train-diag', action='store_true', help='drop the tr_* training-song conditions')
    ap.add_argument('--frozen-train-diag-only', action='store_true',
                    help='Frozen job runs only tr_* (+ teacher forcing); its test panels are the diag_v1 rollouts')
    args = ap.parse_args()
    diag = json.loads((ROOT / 'runs/diagnostics/plans/plan_v1.json').read_text())
    jobs = {}
    base = conditions()
    if args.no_train_diag:
        base = [c for c in base if not c['name'].startswith('tr_')]
    if args.frozen:
        fc = [c for c in conditions() if c['name'].startswith('tr_')] if args.frozen_train_diag_only else base
        jobs['frozen'] = dict(ckpt=None, sha256=None, conditions=fc)
    for item in args.endpoints:
        name, path = item.split('=', 1)
        local = ROOT / path
        # checkpoints that exist only on the Modal volume are hashed by the worker (recorded in complete.json)
        jobs[name] = dict(ckpt=path, sha256=sha256_file(local) if local.exists() else None, conditions=base)
    if args.smoke:
        for j in jobs.values():
            j['conditions'] = [dict(c, draws=2) for c in j['conditions'][:1]] + \
                [dict(j['conditions'][3], draws=1), dict(j['conditions'][4], draws=1)]
    plan = dict(tag=args.tag, noise_base=diag['noise_base'], derangement=diag['derangement'], batch=32,
                panels=dict(reserved_test=TEST_SONGS, validation=VAL_SONGS,
                            finedance_test=diag['panels']['finedance_test'], train_songs=TRAIN_DIAG_SONGS),
                jobs=jobs)
    assert plan['noise_base'] == 'diag-v1' and sorted(plan['derangement']) == sorted(TEST_SONGS)
    path = EXIT_RUNS / 'plans' / f'plan_{args.tag}.json'
    save_json(path, plan)
    print(path, {j: [c['name'] for c in v['conditions']] for j, v in jobs.items()})


if __name__ == '__main__':
    main()
