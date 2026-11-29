"""Study2 validation-only selection, locked paired evaluation and synchronized review."""
import argparse
import csv
import hashlib
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'runs/track_a/study2'
S1 = ROOT/'runs/track_a/study1'
TB = ROOT/'runs/track_b/track_b_final_locked-20261128T235729Z/locked_test_eval'
REPORT = ROOT/'reports/track_a/study2'
CFG = ROOT/'configs/track_a_study2.json'
LOCK = ROOT/'configs/track_a_locked_study2.json'
KEYS = ('f1_100ms', 'f1_50ms', 'bas', 'speed_distance', 'rms_jerk', 'stationary_fraction', 'root_travel',
        'motion_events_per_s', 'token_entropy', 'unique_4gram_ratio')
TRACK_B = ('bc_pilot', 'dpo_gated', 'dpo_curated_demos', 'awr_expanded')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def table(path, data):
    with Path(path).open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in data for k in r)))
        writer.writeheader()
        writer.writerows(data)


def token_stats(codes):
    codes = np.asarray(codes)
    ent = []
    for stream in codes.T:
        p = np.unique(stream, return_counts=True)[1]/len(stream)
        ent.append(float(-(p*np.log(p)).sum()))
    pairs = list(map(tuple, codes))
    grams = list(zip(pairs, pairs[1:], pairs[2:], pairs[3:]))
    return dict(token_entropy=float(np.mean(ent)), unique_4gram_ratio=len(set(grams))/len(grams))


def by_song(path):
    cases = read(path)
    songs = sorted({r['song'] for r in cases})
    assert [(r['song'], r['start'], r['draw']) for r in cases] == list(product(songs, range(2), range(3))), path
    result = {}
    for song in songs:
        rows = [r for r in cases if r['song'] == song]
        for r in rows:
            if 'token_entropy' not in r and 'codes' in r:
                r.update(token_stats(r['codes']))
        pairs = [(a, b) for a, b in combinations(rows, 2) if a['start'] == b['start']]
        dist = [np.linalg.norm(np.asarray(a['speed_signature'])-b['speed_signature']) for a, b in pairs]
        values = {k: float(np.mean([r[k] for r in rows])) for k in KEYS if k in rows[0]}
        values.update(speed_distance=float(np.mean(dist)),
                      duplicate_pairs=int(sum(a['code_sha256'] == b['code_sha256'] for a, b in pairs)), pairs=len(pairs))
        result[song] = values
    return result


def aggregate(rows):
    rows = list(rows)
    return {k: (int(sum(r[k] for r in rows)) if k in ('duplicate_pairs', 'pairs') else float(np.mean([r[k] for r in rows])))
            for k in rows[0]}


def hashes(path):
    return [r['code_sha256'] for r in read(path)]


# ------------------------------------------------------------------ selection
def validation_metrics(folder, name):
    panels = [aggregate(by_song(folder/(p+'_'+name+'.json')).values()) for p in ('validation', 'validation_alt')]
    out = {k: float(np.mean([p[k] for p in panels])) for k in panels[0] if k not in ('duplicate_pairs', 'pairs')}
    out.update(duplicate_pairs=sum(p['duplicate_pairs'] for p in panels), pairs=sum(p['pairs'] for p in panels),
               f1_100ms_standard=panels[0]['f1_100ms'], f1_100ms_alt=panels[1]['f1_100ms'])
    return out


CONFIGS = ('configs/track_a_study2.json', 'configs/track_a_study2b.json')
EVAL_CODE = ('track_a_study2_run.py', 'track_a_study2_objective.py', 'midpoint_actor_critic.py', 'beat_metrics.py',
             'run_bc_pilot.py', 'track_a_run.py')


def select():
    cfg = read(CFG)
    smoke = RUN/'smoke'
    # The smoke supplies only frozen validation baselines, which do not depend on the training config.
    assert read(smoke/'complete.json')['initial_actor'] == read(S1/'locked-selected/complete.json')['initial_actor']
    # The frozen standard-validation draws must reproduce study1/bc_pilot exactly.
    assert hashes(smoke/'validation_frozen.json') == hashes(S1/'locked-selected/validation_frozen.json')
    base = validation_metrics(smoke, 'frozen')
    results, actors, origin = {}, {}, {}
    for config in CONFIGS:
        sub = read(ROOT/config)
        for arm in sub['arms']:
            per_seed = {}
            for seed in sub['seeds']:
                stage = arm+'-'+str(seed)
                meta = read(RUN/stage/'complete.json')
                assert meta['config_sha256'] == sha(ROOT/config) and meta['rounds'] == sub['rounds']
                actors[stage] = dict(sha256=meta['sha256'], training_code=meta['code_sha256'])
                v = validation_metrics(RUN/stage, stage)
                cost = (max(0., 0.95-v['speed_distance']/base['speed_distance'])
                        + max(0., v['rms_jerk']/base['rms_jerk']-1.1)
                        + max(0., v['stationary_fraction']-base['stationary_fraction']-.02))
                alignment = sum(v[k]*w for k, w in cfg['alignment_weights'].items())
                per_seed[seed] = dict(eligible=bool(cost == 0 and v['duplicate_pairs'] == 0), score=alignment-cost,
                                      alignment=alignment, cost=cost, **v)
            origin[arm] = config
            results[arm] = dict(config=config, eligible=all(p['eligible'] for p in per_seed.values()),
                                score=float(np.mean([p['score'] for p in per_seed.values()])),
                                seeds={str(s): p for s, p in per_seed.items()})
    arm = max(results, key=lambda a: (results[a]['eligible'], results[a]['score']))
    frozen_alignment = sum(base[k]*w for k, w in cfg['alignment_weights'].items())
    lock = dict(arm=arm, config=origin[arm], config_sha256=sha(ROOT/origin[arm]),
                code_sha256={n: sha(ROOT/'scripts'/n) for n in EVAL_CODE},
                actors={k: v['sha256'] for k, v in actors.items() if k.rsplit('-', 1)[0] == arm},
                endpoint_training_code=actors,
                frozen_validation=dict(alignment=frozen_alignment, **base), validation_results=results,
                evaluation_protocol_sha256=sha(ROOT/'configs/bc_pilot.json'),
                split_sha256=sha(ROOT/'configs/bc_exploration_split.json'),
                external_manifest_sha256=sha(ROOT/'runs/track_a/external/manifest.json'),
                finedance12_manifest_sha256=sha(ROOT/cfg['finedance12_manifest']), seeds=cfg['seeds'])
    path = RUN/'lock.json'
    if path.exists() and read(path) != lock:
        raise ValueError('Existing selection differs')
    write(path, lock)
    write(LOCK, lock)
    print(json.dumps({a: (r['eligible'], round(r['score'], 4), {s: (round(p['f1_100ms'], 4), round(p['speed_distance'], 3))
                      for s, p in r['seeds'].items()}) for a, r in results.items()}, indent=1),
          'frozen', round(frozen_alignment, 4), round(base['speed_distance'], 3), '->', arm)


# ------------------------------------------------------------------ summary
def sources(lock):
    arm = lock['arm']
    locked = RUN/'locked'
    out = {'reserved_test': {}, 'finedance': {}, 'finedance12': {}, 'validation': {}}
    for panel in out:
        out[panel]['frozen'] = [locked/(panel+'_frozen.json')]
        out[panel]['study2:'+arm] = [locked/(panel+'_'+arm+'-'+str(s)+'.json') for s in (42, 43)]
    for panel in ('reserved_test', 'finedance', 'validation'):
        out[panel]['study1:spread'] = [S1/'locked-selected'/(panel+'_spread-'+str(s)+'.json') for s in (42, 43)]
        for a in ('bc', 'rl', 'rl_plus_bc'):
            out[panel]['bc_pilot:'+a] = [S1/('locked-'+a)/(panel+'_'+a+'-'+str(s)+'.json') for s in (42, 43)]
    for a in TRACK_B:
        if a != 'bc_pilot':
            out['reserved_test']['track_b:'+a] = [TB/('reserved_test_'+a+'-'+str(s)+'.json') for s in (42, 43)]
        out['finedance12']['track_b:'+a] = [TB/('finedance_test_'+a+'-'+str(s)+'.json') for s in (42, 43)]
    return out


def checks(lock):
    locked = RUN/'locked'
    assert read(locked/'complete.json')['lock'] == lock
    s1 = S1/'locked-selected'
    reproduced = {}
    for panel in ('validation', 'reserved_test', 'finedance'):
        reproduced[panel] = hashes(locked/(panel+'_frozen.json')) == hashes(s1/(panel+'_frozen.json'))
    reproduced['finedance12_vs_track_b'] = hashes(locked/'finedance12_frozen.json') == hashes(TB/'finedance_test_frozen.json')
    reproduced['reserved_test_vs_track_b'] = hashes(locked/'reserved_test_frozen.json') == hashes(TB/'reserved_test_frozen.json')
    return reproduced


def effect_figure(songs_table, arm):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    panels = [('reserved_test', 'AIST++ reserved test'), ('finedance12', 'FineDance-12 (12 s)')]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 9.5), constrained_layout=True,
                             gridspec_kw=dict(height_ratios=[8, 12]))
    lookup = {(r['panel'], r['song'], r['policy']): r for r in songs_table}
    for row, (panel, title) in enumerate(panels):
        songs = sorted({r['song'] for r in songs_table if r['panel'] == panel})
        for col, (key, label) in enumerate((('f1_100ms', 'Beat F1 at 100 ms'), ('f1_50ms', 'Beat F1 at 50 ms'),
                                            ('speed_distance', 'Speed distance'))):
            ax = axes[row, col]
            ax.axvline(0, color='#888', ls='--', lw=.9)
            for i, song in enumerate(songs):
                base = lookup[panel, song, 'frozen'][key]
                d = [lookup[panel, song, arm+'-'+str(s)][key]-base for s in (42, 43)]
                ax.plot(d, [i, i], color='#c4c8cc', lw=1.4, zorder=1)
                for v, s, c, m in zip(d, (42, 43), ('#006388', '#b35921'), ('o', '^')):
                    ax.scatter(v, i, s=26, color=c, marker=m, label='Seed %d' % s if i == 0 else None, zorder=2)
            ax.set_yticks(range(len(songs)))
            ax.set_yticklabels(songs if col == 0 else [])
            ax.invert_yaxis()
            ax.set_title(label if row == 0 else '')
            ax.set_xlabel('Study2 minus frozen')
            ax.spines[['top', 'right']].set_visible(False)
        axes[row, 0].set_ylabel(title)
    axes[0, -1].legend(frameon=False, fontsize=8)
    fig.savefig(REPORT/'paired_effects.png', dpi=160)
    plt.close(fig)


def summarize(render):
    cfg, lock = read(CFG), read(RUN/'lock.json')
    assert lock == read(LOCK) and lock['config_sha256'] == sha(ROOT/lock['config'])
    arm = lock['arm']
    REPORT.mkdir(parents=True, exist_ok=True)
    reproduced = checks(lock)
    rng = np.random.default_rng(10703)
    summary, songs_table, endpoint_table, contrasts = {}, [], [], []
    per_song = {}
    for panel, policies in sources(lock).items():
        summary[panel] = {}
        for policy, paths in policies.items():
            group = []
            for path in paths:
                seed = 'frozen' if policy == 'frozen' else path.stem[-2:]
                songs = by_song(path)
                per_song[panel, policy, seed] = songs
                if policy == 'frozen':
                    label = 'frozen'
                elif policy.startswith('study2'):
                    label = arm+'-'+seed
                else:
                    label = policy+'-'+seed
                songs_table.extend(dict(panel=panel, policy=label, song=s, **v) for s, v in songs.items())
                means = aggregate(songs.values())
                endpoint_table.append(dict(panel=panel, policy=label, **means))
                group.append(means)
            summary[panel][policy] = aggregate(group) if len(group) > 1 else group[0]
            if len(group) > 1:
                summary[panel][policy]['seed_values'] = {k: [g[k] for g in group] for k in ('f1_100ms', 'f1_50ms', 'bas', 'speed_distance')}
        target = 'study2:'+arm
        songs = sorted(per_song[panel, 'frozen', 'frozen'])
        for ref in policies:
            if ref == target:
                continue
            for metric in KEYS+('duplicate_pairs',):
                def val(pol, seed, song):
                    key = (panel, pol, 'frozen' if pol == 'frozen' else str(seed))
                    return per_song[key][song][metric]
                deltas = np.array([np.mean([val(target, s, song)-val(ref, s, song) for s in (42, 43)]) for song in songs])
                draws = rng.choice(deltas, (20000, len(songs)), replace=True).mean(1)
                lo, hi = np.percentile(draws, [2.5, 97.5])
                if len(songs) <= 16:
                    signs = np.asarray(list(product([-1, 1], repeat=len(songs))))
                    null = np.abs((signs*deltas).mean(axis=1))
                    p = float(np.mean(null >= abs(deltas.mean())-1e-14))
                else:
                    p = None
                contrasts.append(dict(panel=panel, reference=ref, metric=metric, delta=float(deltas.mean()),
                                      song_ci_low=float(lo), song_ci_high=float(hi), sign_flip_p=p,
                                      positive_songs=int((deltas > 0).sum()), songs=len(songs)))
    training = {}
    for a in lock['validation_results']:
        for s in cfg['seeds']:
            log = read(RUN/(a+'-'+str(s))/'training.json')
            q = max(1, len(log)//5)
            training[a+'-'+str(s)] = dict(
                return_first=float(np.mean([np.mean(r['returns']) for r in log[:q]])),
                return_last=float(np.mean([np.mean(r['returns']) for r in log[-q:]])),
                f1_first=float(np.mean([r['f1_100ms'] for r in log[:q]])), f1_last=float(np.mean([r['f1_100ms'] for r in log[-q:]])),
                final_forward_kl=log[-1]['updates'][-1]['forward_kl'], final_entropy=log[-1]['updates'][-1]['entropy'],
                initial_entropy=log[0]['updates'][0]['entropy'],
                adam_steps=int(sum(r['adam_steps'] for r in log)), early_stops=int(sum(r['early_stop'] for r in log)),
                mean_clip_fraction=float(np.mean([u['clip_fraction'] for r in log for u in r['updates']])),
                max_replay_error=float(max(r['replay_max_error'] for r in log)),
                mean_group_return_std=float(np.mean([r['group_return_std'] for r in log])),
                seconds=float(sum(r['seconds']['total'] for r in log)))
    write(REPORT/'summary.json', dict(lock_arm=arm, reproduced_frozen_hashes=reproduced, training=training, panels=summary))
    table(REPORT/'by_song.csv', songs_table)
    table(REPORT/'by_endpoint.csv', endpoint_table)
    table(REPORT/'contrasts.csv', contrasts)
    table(REPORT/'validation_screen.csv', [dict(arm=a, seed=s, **{k: v for k, v in p.items()})
                                           for a, r in lock['validation_results'].items() for s, p in r['seeds'].items()])
    effect_figure(songs_table, arm)
    print(json.dumps(reproduced), json.dumps(training, indent=1))
    if render:
        from scripts.render_midpoint_beat_clips import render_panel
        locked = RUN/'locked'
        for song in cfg['review_songs']:
            motions = [np.load(locked/('reserved_test_%s_frozen.npy' % song)),
                       np.load(S1/'locked-bc'/('%s_bc-42.npy' % song)),
                       np.load(S1/'locked-selected'/('%s_spread-42.npy' % song)),
                       np.load(TB/('reserved_test_%s_dpo_gated-42.npy' % song)),
                       np.load(locked/('reserved_test_%s_%s-42.npy' % (song, arm)))]
            assert all(m.shape == (1208, 72) for m in motions)
            render_panel(motions, ['Frozen', 'BC only', 'Study1', 'Track B dpo_gated', 'Study2'],
                         ROOT/'data/bc_exploration'/(song+'.wav'), 8, REPORT/(song+'_review.mp4'))
        for song in cfg['finedance_review_songs']:
            motions = [np.load(locked/('finedance12_%s_frozen.npy' % song)),
                       np.load(TB/('finedance_test_%s_bc_pilot-42.npy' % song)),
                       np.load(TB/('finedance_test_%s_awr_expanded-42.npy' % song)),
                       np.load(locked/('finedance12_%s_%s-42.npy' % (song, arm)))]
            assert all(m.shape == (712, 72) for m in motions)
            wav = ROOT/'data/track_b/finedance_test'/(song.split('_')[1]+'_slice_0.wav')
            render_panel(motions, ['Frozen', 'BC only', 'Track B awr_expanded', 'Study2'], wav, 8,
                         REPORT/(song+'_review.mp4'))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['select', 'summarize'])
    p.add_argument('--render', action='store_true')
    args = p.parse_args()
    select() if args.stage == 'select' else summarize(args.render)
