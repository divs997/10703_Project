"""Validation-only selection, paired evaluation, and verified synchronized review."""
import argparse
import csv
import hashlib
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scripts.track_a_protocol import SHORT, arm_settings, lock_path, run_id, scaled_arms, short_config

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'runs/track_a'/run_id()
REPORT = ROOT/'reports/track_a'
if run_id() != 'study1':
    REPORT = REPORT/run_id()
REPORT.mkdir(parents=True,exist_ok=True)
CFG = ROOT/'configs/track_a_study.json'
KEYS = ('f1_100ms','f1_50ms','bas','speed_distance','rms_jerk','stationary_fraction',
        'root_travel','motion_events_per_s','token_entropy','unique_4gram_ratio')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def table(path, data):
    with path.open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def by_song(path, songs):
    cases = read(path)
    assert [(r['song'],r['start'],r['draw']) for r in cases] == list(product(sorted(songs),range(2),range(3)))
    result = {}
    for song in songs:
        rows = [r for r in cases if r['song']==song]
        pairs = [(a,b) for a,b in combinations(rows,2) if a['start']==b['start']]
        assert len(pairs) == 6
        dist = [np.linalg.norm(np.asarray(a['speed_signature'])-b['speed_signature']) for a,b in pairs]
        values = {k:float(np.mean([r[k] for r in rows])) for k in KEYS if k in rows[0]}
        result[song] = dict(**values,speed_distance=float(np.mean(dist)),
                            duplicate_pairs=sum(a['code_sha256']==b['code_sha256'] for a,b in pairs),pairs=len(pairs))
    return result


def aggregate(rows):
    rows = list(rows)
    return {k:(sum(r[k] for r in rows) if k in ('duplicate_pairs','pairs') else float(np.mean([r[k] for r in rows])))
            for k in rows[0] if k in KEYS or k in ('duplicate_pairs','pairs')}


def select(screen=False):
    cfg = read(CFG)
    split = read(ROOT/'configs/bc_exploration_split.json')['records_by_song']
    historical = ROOT/'runs/bc_pilot'/cfg['pilot_run']/'evaluation'
    base = aggregate(by_song(historical/'validation_frozen.json',split['validation']).values())
    scores = {}
    stages = {}
    first_rollouts = []
    decision = RUN/'scale_decision.json'
    scale = False
    if not screen:
        recorded = read(decision)
        assert recorded['config_sha256'] == sha(SHORT)
        scale = recorded['scale']
    for arm in scaled_arms(cfg, scale):
        name = arm+'-'+str(cfg['screen_seed'])
        folder = RUN/name
        meta = read(folder/'complete.json')
        assert meta['study_sha256'] == sha(CFG) and meta['rounds']==arm_settings(cfg,arm)[1]
        if arm not in cfg['arms']:
            assert meta['short_config_sha256'] == sha(SHORT)
        if arm in cfg['arms']:
            first_rollouts.append(read(folder/'training.json')[0]['codes_hash'])
        stages[arm] = sha(folder/'complete.json')
        rows = by_song(folder/('validation_'+name+'.json'), split['validation'])
        vals = aggregate(rows.values())
        cost = (max(0.,0.95 - vals['speed_distance']/base['speed_distance'])
                + max(0.,vals['rms_jerk']/base['rms_jerk']-1.1)
                + max(0.,vals['stationary_fraction']-base['stationary_fraction']-.02))
        alignment = sum(vals[k]*w for k,w in cfg['alignment_weights'].items())
        scores[arm] = dict(eligible=bool(cost==0 and vals['duplicate_pairs']==0),
                           score=alignment-cost,alignment=alignment,**vals)
    assert len(set(first_rollouts))==1
    if screen:
        thresholds = short_config()['thresholds']
        passing = [a for a,v in scores.items() if v['eligible'] and v['speed_distance'] >= base['speed_distance']
                   and all(v[k] >= base[k]+margin for k,margin in thresholds.items())]
        decision_row = dict(scale=not bool(passing),passing=passing,config_sha256=sha(SHORT),
                            validation_results=scores,frozen=base)
        if decision.exists() and read(decision)!=decision_row:
            raise ValueError('Scale decision changed')
        write(decision,decision_row)
        print(decision_row)
        return
    arm = max(scores,key=lambda a:(scores[a]['eligible'],scores[a]['score']))
    lock = dict(arm=arm,scaled=scale,short_config_sha256=sha(SHORT),training_rounds=arm_settings(cfg,arm)[1],config_sha256=sha(CFG),validation_stages=stages,
                selected_actor_sha256=read(RUN/(arm+'-42')/'complete.json')['sha256'],
                evaluation_protocol_sha256=sha(ROOT/'configs/bc_pilot.json'),
                split_sha256=sha(ROOT/'configs/bc_exploration_split.json'),
                frozen_validation=base,validation_results=scores,seeds=cfg['seeds'],
                external=cfg['finedance'],external_manifest_sha256=sha(ROOT/'runs/track_a/external/manifest.json'),
                code_sha256={name:sha(ROOT/'scripts'/name) for name in (
                    'track_a_objective.py','track_a_protocol.py','track_a_run.py','run_bc_pilot.py','midpoint_actor_critic.py',
                    'beat_metrics.py','run_midpoint_beats_gpu.py')},review_songs=cfg['review_songs'])
    path = RUN/'lock.json'
    if path.exists() and read(path)!=lock:
        raise ValueError('Existing selection differs')
    write(path,lock)
    write(lock_path(run_id()),lock)
    print(json.dumps(lock,indent=2))


def effect_figure(songs_table, selected):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1,3,sharey=True,figsize=(9,5.4),constrained_layout=True)
    order = list(dict.fromkeys((r['panel'],r['song']) for r in songs_table))
    lookup = {(r['panel'],r['song'],r['policy']):r for r in songs_table}
    for ax,key,label in zip(axes,('f1_100ms','f1_50ms','speed_distance'),
                            ('Beat F1 at 100 ms','Beat F1 at 50 ms','Speed distance')):
        ax.axvline(0,color='#888',ls='--',lw=0.9)
        for i,(panel,song) in enumerate(order):
            baseline = lookup[panel,song,'frozen'][key]
            delta = [lookup[panel,song,selected+'-'+str(seed)][key]-baseline for seed in (42,43)]
            ax.plot(delta,[i,i],color='#c4c8cc',lw=1.4,zorder=1)
            for d,seed,color,marker in zip(delta,(42,43),('#006388','#b35921'),('o','^')):
                ax.scatter(d,i,s=26,color=color,marker=marker,label=f'Seed {seed}' if i==0 else None,zorder=2)
        ax.axhline(7.5,color='#c4c8cc',lw=.8)
        ax.set_title(label)
        ax.set_xlabel('Track A minus frozen')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_yticks(range(len(order)),[s if panel=='reserved_test' else 'FineDance '+s for panel,s in order])
    axes[0].invert_yaxis()
    axes[-1].legend(frameon=False,fontsize=8)
    fig.savefig(REPORT/'paired_effects.png',dpi=160)
    plt.close(fig)


def summarize(render):
    cfg,lock = read(CFG),read(RUN/'lock.json')
    assert sha(CFG)==lock['config_sha256']
    def where(arm):
        family = 'selected' if arm in ('frozen', lock['arm']) else arm
        folder = RUN/('locked-' + family)
        assert read(folder/'complete.json')['lock'] == lock
        return folder
    split = read(ROOT/'configs/bc_exploration_split.json')['records_by_song']
    hist = ROOT/'runs/bc_pilot'/cfg['pilot_run']/'evaluation'
    rng = np.random.default_rng(10703)
    songs_table, endpoint_table, contrast_table = [],[],[]
    panels = {}
    for panel,songs in [('reserved_test',sorted(split['reserved_test'])),('finedance',cfg['finedance']['performance_ids'])]:
        arms = ['frozen','bc','rl','rl_plus_bc',lock['arm']]
        values = {}
        summary = {}
        for arm in arms:
            group = []
            for name in (['frozen'] if arm=='frozen' else [arm+'-'+str(s) for s in cfg['seeds']]):
                path = where(arm)/(panel+'_'+name+'.json')
                values[name] = by_song(path,songs)
                if panel=='reserved_test' and arm!=lock['arm']:
                    assert [r['code_sha256'] for r in read(path)]==[r['code_sha256'] for r in read(hist/path.name)]
                songs_table.extend(dict(panel=panel,policy=name,song=s,**v) for s,v in values[name].items())
                means = aggregate(values[name].values())
                endpoint_table.append(dict(panel=panel,policy=name,**means))
                group.append(means)
            summary[arm]=aggregate(group)
        panels[panel] = summary
        for comp in arms[:-1]:
            selected = lock['arm']
            for metric in KEYS:
                deltas = np.array([np.mean([values[selected+'-'+str(s)][song][metric]-
                                     values['frozen' if comp=='frozen' else comp+'-'+str(s)][song][metric]
                                     for s in cfg['seeds']]) for song in songs])
                # Descriptive paired song bootstrap, conditional on these two endpoints.
                draws = rng.choice(deltas,(20000,len(songs)),replace=True).mean(1)
                lo,hi = np.percentile(draws,[2.5,97.5])
                signs = np.asarray(list(product([-1,1],repeat=len(songs))))
                null = np.abs((signs*deltas).mean(axis=1))
                p_value = float(np.mean(null >= abs(deltas.mean())-1e-14))
                contrast_table.append(dict(panel=panel,reference=comp,metric=metric,delta=float(deltas.mean()),
                                           song_ci_low=float(lo),song_ci_high=float(hi),sign_flip_p=p_value,positive_songs=int((deltas>0).sum()),
                                           songs=len(songs)))
    write(REPORT/'summary.json',panels)
    table(REPORT/'by_song.csv',songs_table)
    table(REPORT/'by_endpoint.csv',endpoint_table)
    table(REPORT/'contrasts.csv',contrast_table)
    effect_figure(songs_table,lock['arm'])
    if render:
        from scripts.render_midpoint_beat_clips import render_panel
        for song in cfg['review_songs']:
            names = ['frozen','bc-42',lock['arm']+'-42']
            motions = [np.load((hist if n=='frozen' else where(n.rsplit('-',1)[0]))/(song+'_'+n+'.npy')) for n in names]
            assert all(m.shape==(1208,72) for m in motions)
            render_panel(motions,['Frozen','BC only','Track A'],ROOT/'data/bc_exploration'/(song+'.wav'),
                         8,REPORT/(song+'_review.mp4'))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage',choices=['screen','select','summarize'])
    p.add_argument('--render',action='store_true')
    args = p.parse_args()
    if args.stage in ('select','screen'):
        select(screen=args.stage=='screen')
    else:
        summarize(args.render)
