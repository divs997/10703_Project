"""Direct paired contrast (mt_mus_demo - mt_demo_only, seeds pooled) on test panels -> reports/musicality_rl/ablation/contrast_dpo_effect.csv.
  PYTHONPATH=. python scripts/music_rl_contrast.py
"""
import csv
from scripts.music_rl_summarize import load_run, per_song, ROOT, REPORT
from scripts.diag_common import paired_bootstrap, signflip_p
data = {}
for r in ('runs/musicality_rl/music_rl_final-20261130T141104Z', 'runs/musicality_rl/music_rl_ablation-20261130T162408Z'):
    data.update(load_run(ROOT / r))
def rows(eps, p, c):
    return [x for e in eps for x in data[(e, p, c)]['rows']]
A = ['mt_mus_demo-42', 'mt_mus_demo-43']; B = ['mt_demo_only-42', 'mt_demo_only-43']
out = []
for p in ('finedance_test', 'reserved_test'):
    for m in ('accent', 'f1_100ms', 'groove_plv', 'rms_jerk', 'kl_ref'):
        a, b = per_song(rows(A, p, 'matched'), m), per_song(rows(B, p, 'matched'), m)
        d = [a[s] - b[s] for s in sorted(set(a) & set(b))]
        mean, lo, hi = paired_bootstrap(d)
        out.append(dict(panel=p, contrast='mt_mus_demo - mt_demo_only (pooled s42+43)', metric=m, delta=mean, ci_lo=lo, ci_hi=hi, p_signflip=signflip_p(d), n_songs=len(d)))
    # dmusic contrast
    am, as_, bm, bs = (per_song(rows(X, p, c), 'accent') for X, c in ((A, 'matched'), (A, 'swap'), (B, 'matched'), (B, 'swap')))
    com = sorted(set(am) & set(as_) & set(bm) & set(bs))
    d = [(am[s] - as_[s]) - (bm[s] - bs[s]) for s in com]
    mean, lo, hi = paired_bootstrap(d)
    out.append(dict(panel=p, contrast='mt_mus_demo - mt_demo_only (pooled s42+43)', metric='dmusic_accent', delta=mean, ci_lo=lo, ci_hi=hi, p_signflip=signflip_p(d), n_songs=len(d)))
with open(REPORT / 'ablation/contrast_dpo_effect.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for o in out:
    print(f"{o['panel'][:8]} {o['metric']:14s} {o['delta']:+.4f} [{o['ci_lo']:+.4f},{o['ci_hi']:+.4f}] p={o['p_signflip']:.3f}")
