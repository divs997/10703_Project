"""Audit group structure and parameter-update diagnostics, and record current Modal billing."""
import argparse
from collections import Counter
from itertools import combinations
from decimal import Decimal
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts.track_a_protocol import arm_settings, scaled_arms
from scripts.track_a_results import CFG, ROOT, RUN, REPORT, aggregate, by_song, read, sha, table, write


def training_audit():
    cfg, lock = read(CFG), read(RUN/'lock.json')
    allowed = sorted(read(ROOT/'configs/bc_exploration_split.json')['records_by_song']['adaptation'])
    folds = {}
    validation = []
    validation_songs = []
    split = read(ROOT/'configs/bc_exploration_split.json')['records_by_song']['validation']
    fixed = ROOT/'runs/bc_pilot'/cfg['pilot_run']/'evaluation'
    names = ['frozen']+[arm+'-'+str(seed) for arm in ('bc','rl','rl_plus_bc') for seed in cfg['seeds']]
    def add_validation(name, folder):
        grouped = by_song(folder/('validation_'+name+'.json'),split)
        validation_songs.extend(dict(policy=name,song=song,**v) for song,v in grouped.items())
        validation.append(dict(policy=name, **aggregate(grouped.values())))
    for name in names:
        family = 'selected' if name=='frozen' else name.rsplit('-',1)[0]
        folder = RUN/('locked-'+family)
        assert [r['code_sha256'] for r in read(folder/('validation_'+name+'.json'))] == [
               r['code_sha256'] for r in read(fixed/('validation_'+name+'.json'))]
        add_validation(name, folder)

    for name in (arm+'-'+str(seed) for arm in scaled_arms(cfg,lock['scaled']) for seed in cfg['seeds']):
        arm, seed = name.rsplit('-',1)
        folder = RUN/name
        add_validation(name, folder)
        meta = read(folder/'complete.json')
        log = read(folder/'training.json')
        settings, rounds, actions, mode = arm_settings(cfg,arm)
        assert len(log)==rounds==meta['rounds'] and meta['study_sha256']==sha(CFG)
        assert meta['arm']==arm and meta['seed']==int(seed)
        appearances = Counter()
        max_adv_error = 0.0
        mins, maxes, positive, negative, flat = [],[],0,0,0
        for i, row in enumerate(log):
            assert row['round']==i+1 and row['likelihood_max_error']<=2e-5
            panel = row['conditions']
            assert len(panel)==cfg['groups_per_round']*cfg['group_size']
            g = cfg['group_size']
            ret = np.asarray(row['returns']).reshape(-1,g)
            adv = np.asarray(row['advantages']).reshape(-1,g)
            for j in range(0,len(panel),g):
                song,st,_ = panel[j]
                assert panel[j:j+g]==[[song,st,d] for d in range(g)] and song in allowed
                appearances[song,st]+=1
            # Recompute each leave-one-out mean independently in float64. Test in return units:
            # the normalization amplifies float32 rounding when four returns are almost tied.
            others = np.stack([np.delete(ret,j,axis=1).mean(axis=1) for j in range(g)],axis=1)
            target = ret-others
            scale = np.maximum(ret.std(axis=1,keepdims=True),1e-6) if settings['normalize'] else 1.
            residual = np.abs(adv*scale-target)
            bound = 8*np.finfo(np.float32).eps*np.maximum(1,abs(ret).max(axis=1,keepdims=True))
            assert np.all(residual <= bound)
            max_adv_error = max(max_adv_error,float(np.max(residual/scale)))
            mins.append(float(adv.min()))
            maxes.append(float(adv.max()))
            positive += int((adv>1e-6).sum())
            negative += int((adv< -1e-6).sum())
            flat += int((np.ptp(ret,axis=1)<1e-6).sum())
        assert len(appearances)==2*len(allowed) and len(set(appearances.values()))==1
        folds[name] = dict(rounds=len(log),actions_per_rollout=actions,rollouts=sum(len(r['returns']) for r in log),
                           group_visits_per_condition=min(appearances.values()),adv_min=min(mins),adv_max=max(maxes),
                           positive_advantages=positive,negative_advantages=negative,flat_groups=flat,
                           max_float64_advantage_difference=max_adv_error,
                           mean_grad_norm=float(np.mean([r['grad_norm'] for r in log])),
                           max_likelihood_error=max(r['likelihood_max_error'] for r in log),
                           final_collection_forward_kl=log[-1]['exact_forward_kl'],
                           initial_collection_entropy=log[0]['entropy'],final_collection_entropy=log[-1]['entropy'],
                           mean_return=float(np.mean([r['returns'] for r in log])))
    table(REPORT/'validation_by_song.csv',validation_songs)
    columns = list(dict.fromkeys(k for r in validation for k in r))
    table(REPORT/'validation_by_endpoint.csv', [{k:r.get(k) for k in columns} for r in validation])
    screen = read(RUN/'smoke/screen.json')
    reward_screen = {}
    for kind in ('original','stationary','jitter'):
        rows = [r for r in screen if r['variant']==kind]
        reward_screen[kind] = {k:float(np.mean([r[k] for r in rows])) for k in (
            'reward','f1_100ms','f1_50ms','bas','rms_jerk','stationary_fraction','motion_events_per_s','normalized_bin')}
    informative = []
    for song in sorted(split):
        original = [r for r in screen if r['song']==song and r['variant']=='original']
        best = max(original,key=lambda r:r['reward'])
        candidates = list(combinations(original,2))
        informative.append(dict(song=song, group_size=len(original),
            reward_range=float(np.ptp([r['reward'] for r in original])),
            bin_ties=sum(a['normalized_bin']==b['normalized_bin'] for a,b in candidates),
            rank_reversals=sum((a['normalized_bin']-b['normalized_bin'])*(a['reward']-b['reward']) < 0 for a,b in candidates),
            pairs=len(candidates), best_reward_minus_mean=best['reward']-float(np.mean([r['reward'] for r in original])),
            f1_100ms_at_best_minus_mean=best['f1_100ms']-float(np.mean([r['f1_100ms'] for r in original]))))
    write(REPORT/'training_audit.json',dict(endpoints=folds,mean_validation_controls=reward_screen,
                                            validation_reward_ranking=informative))


def billing():
    import json
    history = [entry for path in sorted(RUN.glob('launch*.json')) for entry in read(path)]
    ids = {app['app_id'] for app in history}
    args = [sys.executable,'-m','modal','billing','report','--start',min(a['utc'] for a in history)[:10],
            '--end',(datetime.now(timezone.utc).date()+timedelta(days=1)).isoformat(),'--resolution','h','--show-resources','--json']
    rows = [r for r in json.loads(subprocess.check_output(args,text=True)) if r['object_id'] in ids]
    charges = [r for r in rows if r['resource'] in {'T4','CPU','Memory'}]
    total = sum((Decimal(r['cost']) for r in charges),Decimal('0'))
    write(RUN/'billing.json',dict(queried_utc=datetime.now(timezone.utc).isoformat(),rows=rows,app_compute_usd=str(total),
                                  missing_apps=sorted(ids-{r['object_id'] for r in charges}),
                                  reserved_ceiling_usd=sum(a['reserved_usd'] for a in history),
                                  active_worker_estimate_usd=sum(a['hourly_usd']*s.get('seconds',0)/3600
                                                           for a in history for s in a['stages'].values())))
    print(RUN/'billing.json',total)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('part',choices=['training','billing'])
    if p.parse_args().part=='billing':
        billing()
    else:
        training_audit()
