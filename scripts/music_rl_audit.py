"""Musicality RL, Phase 1 audit (CPU only, zero GPU spend).

Pre-registered protocol
-----------------------
1. SELECT the energy-coupling variant (audio envelope x kinetic envelope x smoothing scale) on the
   105 expanded AIST++ human clips (VQ-reconstructed, 38 songs): criterion = song-level effect size of
   matched-minus-swapped (each clip scored against its own song vs the mean over all other songs).
2. CONFIRM the selected variant on the 12 held-out human dances (raw mocap + VQ recon), which were never
   used for selection.
3. LOCATE policies (Frozen, dpo_gated, BC only, awr_expanded) relative to humans using the stored diagnostics
   CRN rollouts (16 draws x 8 reserved-test songs; FineDance-12), including the conditioning-swap control.
4. ADVERSARIAL controls: stationary, constant-speed jitter, time-reversed, swapped song, pure-noise
   amplitude-following motion, beat-metronome motion.

Run:
  conda run -n 10703 /bin/zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.music_rl_audit"
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.diag_common import ROOT, TEST_SONGS, VAL_SONGS, paired_bootstrap, signflip_p, panel_npz
from scripts.beat_metrics import score_motion
from scripts import music_rl_metrics as M

CACHE = ROOT / 'runs/musicality_rl/cache'
OUT = ROOT / 'runs/musicality_rl/phase1'
REPORT = ROOT / 'reports/musicality_rl'
AUDIO = ('rms', 'onset', 'flux', 'onset_flux', 'chroma_flux')
KIN = ('speed', 'speed_abs', 'kinetic', 'accel', 'speed_upper', 'speed_lower')
SIGMAS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
LAGS = tuple(range(-12, 13, 3))


def load_music(path):
    with np.load(path, allow_pickle=False) as d:
        return d['music'].astype(np.float64)


def fd_music():
    man = json.loads((ROOT / 'reports/track_b/finedance_test_manifest.json').read_text())
    return {r['song']: load_music(ROOT / r['artifact']) for r in man['records']}


class EnvBank:
    """Pre-smoothed, detrended envelopes so the many matched/swapped correlations are cheap."""

    def __init__(self):
        self.cache = {}

    def audio(self, key, music, a, s):
        k = ('a', key, a, s)
        if k not in self.cache:
            self.cache[k] = M.smooth_hp(M.audio_envelopes(music)[a], s)
        return self.cache[k]

    def kin(self, key, raw, kname, s):
        k = ('k', key, kname, s)
        if k not in self.cache:
            self.cache[k] = M.smooth_hp(M.kinetic_envelopes(raw)[kname], s)
        return self.cache[k]


def corr_window(a, k, start, stop, lagmax=False):
    if not lagmax:
        return M.pearson(a[start:stop], k[start:stop])
    # motion may lead/lag the audio by up to 200 ms; max over a fixed lag grid (same grid for matched & swapped)
    return max(M.pearson(a[start + 12:stop - 12], k[start + 12 + L:stop - 12 + L]) for L in LAGS)


def variant_score(bank, mkey, raw, skey, music, v, start, stop):
    """Score one variant for motion `raw` (cache key mkey) against song features `music` (cache key skey)."""
    parts = v.split('|')
    if parts[0].startswith('plv'):
        mult, kname = int(parts[0][3]), parts[1]
        kk = bank.cache.setdefault(('ke', mkey, kname), M.kinetic_envelopes(raw)[kname])
        return M.groove_plv(kk, music[:, 53], mult, start, stop)
    a, kname, s = parts[0], parts[1], float(parts[2])
    lm = len(parts) > 3
    return corr_window(bank.audio(skey, music, a, s), bank.kin(mkey, raw, kname, s), start, stop, lm)


def effect(diffs):
    d = np.asarray(diffs, float)
    mean, lo, hi = paired_bootstrap(d)
    return dict(mean=mean, ci_lo=lo, ci_hi=hi, d=float(d.mean() / (d.std(ddof=1) + 1e-12)),
                p=signflip_p(d) if len(d) <= 16 else _signflip_mc(d), n=len(d), n_pos=int((d > 0).sum()))


def _signflip_mc(d, n=200000):
    rng = np.random.default_rng(0)
    s = rng.choice([-1, 1], size=(n, len(d)))
    return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


# ------------------------------------------------------------------ step 1: selection on 105 human clips
def human_expanded(bank):
    meta = json.loads((CACHE / 'human_expanded_vq.json').read_text())
    raw = np.load(CACHE / 'human_expanded_vq.npz')['raw'].astype(np.float64)
    own_music = {m['record']: load_music(ROOT / m['artifact']) for m in meta}
    music = {}                                   # longest (sFM) feature track per song, used for swaps
    for m in meta:
        x = own_music[m['record']]
        if m['song'] not in music or len(x) > len(music[m['song']]):
            music[m['song']] = x
    songs = sorted(music)
    rows = []
    for i, m in enumerate(meta):
        mine = own_music[m['record']]
        stop = min(m['frames'], len(mine), M.STOP)
        r = dict(record=m['record'], song=m['song'], genre=m['genre'], stop=stop)
        for a in AUDIO:
            for kname in KIN:
                for s in SIGMAS:
                    kk = bank.kin(('hx', i), raw[i], kname, s)
                    for lm in ((False, True) if s <= 0.25 else (False,)):
                        matched = corr_window(bank.audio(('r', m['record']), mine, a, s), kk, M.FIRST,
                                              stop, lm)
                        others = [corr_window(bank.audio(('s', o), music[o], a, s), kk, M.FIRST, stop, lm)
                                  for o in songs if o != m['song']]
                        r[f'{a}|{kname}|{s}' + ('|lag' if lm else '')] = (matched, float(np.mean(others)),
                                                                          float(np.std(others)))
        # groove PLV on the clip's own beats vs other songs' beats
        ke = M.kinetic_envelopes(raw[i])
        for kname in ('speed', 'speed_abs', 'accel'):
            for mult in (1, 2):
                own = M.groove_plv(ke[kname], mine[:, 53], mult, M.FIRST, stop)
                oth = [M.groove_plv(ke[kname], music[o][:, 53], mult, M.FIRST, stop) for o in songs if o != m['song']]
                r[f'plv{mult}|{kname}'] = (own, float(np.mean(oth)), float(np.std(oth)))
        rows.append(r)
    variants = [k for k in rows[0] if '|' in k]
    table = []
    for v in variants:
        by_song = defaultdict(list)
        for r in rows:
            by_song[r['song']].append(r[v][0] - r[v][1])
        song_diff = [float(np.mean(x)) for x in by_song.values()]
        clip_z = [(r[v][0] - r[v][1]) / (r[v][2] + 1e-9) for r in rows]
        eff = effect(song_diff)
        table.append(dict(variant=v, matched=float(np.mean([r[v][0] for r in rows])),
                          swapped=float(np.mean([r[v][1] for r in rows])),
                          clip_auc=float(np.mean([r[v][0] > r[v][1] for r in rows])),
                          clip_mean_z=float(np.mean(clip_z)), **{f'song_{k}': x for k, x in eff.items()}))
    table.sort(key=lambda t: -t['song_d'])
    return rows, table, music


# ------------------------------------------------------------------ step 2: confirmation on 12 held-out humans
def human_heldout(bank, variants):
    meta = json.loads((CACHE / 'human_heldout.json').read_text())
    data = np.load(CACHE / 'human_heldout.npz')
    music = {m['song']: load_music(panel_npz(m['panel'], m['song'])) for m in meta}
    songs = [m['song'] for m in meta]
    out = []
    for kind in ('raw', 'vq'):
        arr = data[kind].astype(np.float64)
        for i, m in enumerate(meta):
            r = dict(kind=kind, song=m['song'], panel=m['panel'])
            for v in variants:
                own = variant_score(bank, (kind, i), arr[i], ('h', m['song']), music[m['song']], v, M.FIRST, M.STOP)
                oth = [variant_score(bank, (kind, i), arr[i], ('h', o), music[o], v, M.FIRST, M.STOP)
                       for o in songs if o != m['song']]
                r[v] = (own, float(np.mean(oth)))
            sc = score_motion(arr[i].astype(np.float32), music[m['song']][:, 53], M.FIRST, M.STOP)
            r.update(f1_100ms=sc['f1_100ms'], f1_50ms=sc['f1_50ms'], bas=sc['bas'])
            r.update(M.guardrails(arr[i]))
            out.append(r)
    summary = {}
    for kind in ('raw', 'vq'):
        rr = [r for r in out if r['kind'] == kind]
        summary[kind] = {v: dict(matched=float(np.mean([r[v][0] for r in rr])),
                                 swapped=float(np.mean([r[v][1] for r in rr])),
                                 **effect([r[v][0] - r[v][1] for r in rr])) for v in variants}
        summary[kind]['f1_100ms'] = float(np.mean([r['f1_100ms'] for r in rr]))
        for g in ('rms_jerk', 'foot_skate', 'stationary_fraction', 'mean_joint_speed'):
            summary[kind][g] = float(np.mean([r[g] for r in rr]))
    return out, summary, music


# ------------------------------------------------------------------ step 3: policies
def policy_rows(bank, variants, music, policies):
    res = {}
    for pol in policies:
        for cond, panel in (('rt_matched', 'test'), ('rt_swap', 'test'), ('fd_matched', 'fd')):
            p = CACHE / f'roll_{pol}_{cond}.npz'
            if not p.exists():
                continue
            raw = np.load(p)['raw'].astype(np.float64)
            meta = json.loads((CACHE / f'roll_{pol}_{cond}.json').read_text())
            stop = M.STOP if panel == 'test' else 712
            songs = sorted({m['song'] for m in meta})
            rows = []
            for i, m in enumerate(meta):
                r = dict(song=m['song'], cond_song=m['cond_song'], start=m['start'], draw=m['draw'],
                         f1_100ms=m['f1_100ms'], f1_50ms=m['f1_50ms'], bas=m['bas'])
                for v in variants:
                    f = lambda o: variant_score(bank, (pol, cond, i), raw[i], ('p', o), music[o], v, M.FIRST, stop)
                    own, cnd = f(m['song']), f(m['cond_song'])
                    oth = [f(o) for o in songs if o not in (m['song'], m['cond_song'])]
                    r[v] = dict(scored=own, cond=cnd, other=float(np.mean(oth)))
                r.update(M.guardrails(raw[i], M.FIRST, stop))
                rows.append(r)
            res[(pol, cond)] = rows
            print(f'  {pol:18s} {cond:11s} n={len(rows)}', flush=True)
    return res


# ------------------------------------------------------------------ step 4: adversarial controls
def adversarial(variants, music_by_song, human_raw, human_songs):
    """Synthetic motions that should NOT score as musical. Returns mean metric per control."""
    rng = np.random.default_rng(0)
    rows = defaultdict(list)
    for i, (raw, song) in enumerate(zip(human_raw, human_songs)):
        mus = music_by_song[song]
        other = music_by_song[human_songs[(i + 5) % len(human_songs)] if human_songs[(i + 5) % len(human_songs)] != song
                              else human_songs[(i + 7) % len(human_songs)]]
        T = M.STOP
        base = raw[:T].copy()
        stationary = np.repeat(base[:1], T, axis=0)
        stationary[:, :3] = 0.0
        jitter = stationary.copy()
        jitter[:, 3:] += rng.normal(0, 0.01, size=jitter[:, 3:].shape)           # constant-speed jitter
        reversed_ = base[::-1].copy()
        reversed_[:, :3] = -reversed_[:, :3]
        # envelope-follower: oscillate the pose with amplitude following the *audio* onset envelope
        env = M.smooth_hp(M.audio_envelopes(mus)['onset_flux'][:T], 0.25, 0)
        env = (env - env.min()) / (np.ptp(env) + 1e-9)
        follower = stationary.copy()
        t = np.arange(T)
        follower[:, 3:] += (0.15 * env * np.sin(2 * np.pi * 2.0 * t / M.FPS))[:, None]
        # beat metronome: bob the whole body with a speed minimum on every beat (perfect F1 cheat)
        b = np.flatnonzero(mus[:T, 53] > 0.5)
        ph = M.beat_phase(mus[:, 53], T)
        ph = np.where(np.isfinite(ph), ph, 0.0)
        metro = stationary.copy()
        metro[:, 3:] += (0.08 * (1 - np.cos(ph)))[:, None]
        controls = dict(human=base, stationary=stationary, jitter=jitter, reversed=reversed_,
                        audio_follower=follower, beat_metronome=metro)
        for name, mot in controls.items():
            ke = M.kinetic_envelopes(mot)
            r = dict(song=song)
            bank = EnvBank()
            for v in variants:
                r[v] = variant_score(bank, name, mot, 'own', mus, v, M.FIRST, M.STOP)
                r[v + '|swap'] = variant_score(bank, name, mot, 'other', other, v, M.FIRST, M.STOP)
            sc = score_motion(mot.astype(np.float32), mus[:, 53], M.FIRST, M.STOP)
            r.update(f1_100ms=sc['f1_100ms'], bas=sc['bas'], **M.guardrails(mot))
            rows[name].append(r)
        rows['swapped_song'].append(dict(song=song, **{
            v: rows['human'][-1][v + '|swap'] for v in variants}))
    summary = {}
    for name, rr in rows.items():
        summary[name] = {k: float(np.mean([r[k] for r in rr])) for k in rr[0] if k != 'song'}
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    bank = EnvBank()
    print('Step 1: 105 human clips (selection)', flush=True)
    if (OUT / 'selection.json').exists():
        sel = json.loads((OUT / 'selection.json').read_text())
        rows, table = sel['rows'], sel['table']
    else:
        rows, table, exp_music = human_expanded(bank)
    import csv
    with (REPORT / 'phase1_variant_selection.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    for t in table[:15]:
        print(f"  {t['variant']:32s} matched={t['matched']:+.3f} swapped={t['swapped']:+.3f} "
              f"d={t['song_d']:.2f} p={t['song_p']:.4f} auc={t['clip_auc']:.2f}", flush=True)
    # Pre-registered after selection (see REPORT): primary reward components + secondary/eval-only variants.
    variants = ['onset_flux|speed|0.05', 'plv1|speed_abs',                         # primary (reward)
                'rms|speed_lower|0.05', 'onset_flux|speed|0.05|lag', 'plv2|speed_abs',  # runner-ups
                'rms|speed_abs|1.0', 'onset_flux|speed_abs|0.5']                  # coarse energy_corr (failed)
    print('Step 2: 12 held-out humans (confirmation) on', variants, flush=True)
    held_rows, held_summary, held_music = human_heldout(bank, variants)
    for kind in ('raw', 'vq'):
        for v in variants:
            s = held_summary[kind][v]
            print(f"  {kind} {v:32s} matched={s['matched']:+.3f} swapped={s['swapped']:+.3f} "
                  f"d={s['d']:.2f} p={s['p']:.4f} pos={s['n_pos']}/{s['n']}", flush=True)
    music = dict(held_music)
    music.update(fd_music())
    print('Step 3: policies', flush=True)
    pols = ['frozen', 'dpo_gated-42', 'dpo_gated-43', 'bc_only-42', 'bc_only-43', 'awr_expanded-42', 'awr_expanded-43']
    pres = policy_rows(bank, variants, music, pols)
    print('Step 4: adversarial', flush=True)
    hraw = np.load(CACHE / 'human_heldout.npz')['vq'].astype(np.float64)
    hmeta = json.loads((CACHE / 'human_heldout.json').read_text())
    adv = adversarial(variants, held_music, hraw, [m['song'] for m in hmeta])
    payload = dict(selection_top=table[:40], variants=variants, heldout_summary=held_summary,
                   heldout_rows=held_rows, adversarial=adv,
                   policies={f'{p}|{c}': rr for (p, c), rr in pres.items()},
                   human_expanded_rows=rows)
    (OUT / 'audit.json').write_text(json.dumps(payload, default=float) + '\n')
    print('saved', OUT / 'audit.json', flush=True)


if __name__ == '__main__':
    main()
