"""Musicality evaluation & reward suite (CPU, numpy-only; identical on AIST++ and FineDance features).

All audio signals come from the 55-D Bailando music features the policy already consumes (60 Hz):
    0-19 MFCC (ch 0 = log-energy proxy, unnormalized)   20-39 delta-MFCC   40-51 chroma
    52 onset strength (percussive)   53 binary beat   54 tempogram lag-0 (constant 1, unused)
so the metric needs no raw WAVs at train time. Every metric is scale-free in the audio (Pearson / phase based),
so the absolute MFCC-0 offset difference between the native AIST++ extractor and the modern FineDance
Librosa port (power_to_db ref=max) does not matter.

Motion signals come from decoder-format raw motion [T, 72] (root delta + root-relative joints).

Metric families
---------------
energy_corr[a, k, s]   Pearson correlation of smoothed audio envelope `a` vs smoothed kinetic envelope `k`
                       (Gaussian sigma `s` seconds), after removing a slow trend (2.5 x sigma high-pass)
                       so 20-s drifts do not dominate.
groove_plv[k, m]       Beat-phase locking of the zero-mean kinetic envelope at m x beat rate:
                       |<z(t) e^{i m phi(t)}>| / <|z|>  where phi(t) is the beat phase interpolated between
                       consecutive native beats; m = 1 (beat), 2 (half-beat).
guardrails             rms_jerk, stationary_fraction, mean_joint_speed, foot skating (speed of the lowest foot
                       joint while in ground contact), speed CoV.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

FPS = 60
FIRST, STOP = 8, 1208

# SMPL 24-joint indices
LOWER = [0, 1, 2, 4, 5, 7, 8, 10, 11]
UPPER = [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
FEET = [7, 8, 10, 11]          # ankles + feet
L_FOOT, R_FOOT = [7, 10], [8, 11]


# ------------------------------------------------------------------ audio envelopes
def audio_envelopes(music: np.ndarray) -> dict:
    """music: [T, >=54] native features -> dict of 1-D envelopes (raw, unsmoothed)."""
    m = np.asarray(music, dtype=np.float64)
    mfcc0 = m[:, 0]
    onset = m[:, 52]
    flux = np.abs(m[:, 20:40]).sum(axis=1)                 # delta-MFCC magnitude = spectral change
    chroma_flux = np.r_[0.0, np.abs(np.diff(m[:, 40:52], axis=0)).sum(axis=1)]
    return dict(rms=mfcc0, onset=onset, flux=flux, chroma_flux=chroma_flux,
                onset_flux=_z(onset) + _z(flux))


def _z(x):
    x = np.asarray(x, dtype=np.float64)
    s = x.std()
    return (x - x.mean()) / (s if s > 1e-12 else 1.0)


# ------------------------------------------------------------------ motion envelopes
def positions(raw: np.ndarray) -> np.ndarray:
    """Decoder raw -> absolute joints [T,24,3] (root integrated from per-frame deltas)."""
    p = np.asarray(raw, dtype=np.float64).reshape(-1, 24, 3).copy()
    root = np.zeros_like(p[:, 0])
    root[1:] = np.cumsum(p[:-1, 0], axis=0)
    p[:, 1:] += root[:, None]
    p[:, 0] = root
    return p


def relative(raw: np.ndarray) -> np.ndarray:
    p = np.asarray(raw, dtype=np.float64).reshape(-1, 24, 3).copy()
    p[:, 0] = 0.0
    return p


def kinetic_envelopes(raw: np.ndarray) -> dict:
    """Per-frame kinetic signals of length T (first sample duplicated so length matches the music)."""
    rel = relative(raw)
    pos = positions(raw)
    v_rel = np.linalg.norm(np.diff(rel, axis=0), axis=-1) * FPS          # [T-1, 24]
    v_abs = np.linalg.norm(np.diff(pos, axis=0), axis=-1) * FPS
    acc = np.linalg.norm(np.diff(rel, n=2, axis=0), axis=-1) * FPS ** 2  # [T-2, 24]
    pad1 = lambda x: np.r_[x[:1], x]
    pad2 = lambda x: np.r_[x[:1], x[:1], x]
    return dict(
        speed=pad1(v_rel.mean(1)),
        speed_abs=pad1(v_abs.mean(1)),
        speed_upper=pad1(v_rel[:, UPPER].mean(1)),
        speed_lower=pad1(v_abs[:, LOWER].mean(1)),
        kinetic=pad1((v_rel ** 2).mean(1)),
        accel=pad2(acc.mean(1)),
    )


# ------------------------------------------------------------------ energy coupling
def smooth_hp(x, sigma_s, hp_factor=2.5):
    s = sigma_s * FPS
    lo = gaussian_filter1d(np.asarray(x, np.float64), s, mode='reflect')
    if hp_factor:
        lo = lo - gaussian_filter1d(lo, s * hp_factor, mode='reflect')
    return lo


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-12 else 0.0


def energy_corr(audio_env, kin_env, sigma_s=0.5, start=FIRST, stop=STOP, lag=0, hp_factor=2.5):
    """Pearson corr of smoothed+detrended envelopes on [start, stop). lag>0 = motion lags audio by `lag` frames."""
    a = smooth_hp(audio_env, sigma_s, hp_factor)
    k = smooth_hp(kin_env, sigma_s, hp_factor)
    if lag:
        a = a[start:stop - lag]
        k = k[start + lag:stop]
    else:
        a, k = a[start:stop], k[start:stop]
    return pearson(a, k)


# ------------------------------------------------------------------ beat-phase groove
def beat_phase(beats: np.ndarray, n: int):
    """Phase in [0, 2pi) of each frame between consecutive beats; NaN outside the first/last beat."""
    idx = np.flatnonzero(np.asarray(beats[:n]) > 0.5)
    phase = np.full(n, np.nan)
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a < 6:       # ignore degenerate double-detections (<100 ms)
            continue
        t = np.arange(a, b)
        phase[a:b] = 2 * np.pi * (t - a) / (b - a)
    return phase


def groove_plv(kin_env, beats, multiple=1, start=FIRST, stop=STOP, sigma_frames=2.0):
    """Normalized beat-rate modulation of the zero-mean kinetic envelope (0 = none, ~1 = pure sinusoid)."""
    k = gaussian_filter1d(np.asarray(kin_env, np.float64), sigma_frames, mode='reflect')[start:stop]
    ph = beat_phase(beats, stop)[start:stop]
    ok = np.isfinite(ph)
    if ok.sum() < 60:
        return 0.0
    z = k[ok] - k[ok].mean()
    denom = np.abs(z).mean()
    if denom < 1e-12:
        return 0.0
    return float(np.abs((z * np.exp(1j * multiple * ph[ok])).mean()) / denom)


def groove_phase(kin_env, beats, start=FIRST, stop=STOP, sigma_frames=2.0):
    """Complex beat-rate coefficient (angle = preferred phase of high kinetic energy within the beat)."""
    k = gaussian_filter1d(np.asarray(kin_env, np.float64), sigma_frames, mode='reflect')[start:stop]
    ph = beat_phase(beats, stop)[start:stop]
    ok = np.isfinite(ph)
    z = k[ok] - k[ok].mean()
    return complex((z * np.exp(1j * ph[ok])).mean() / max(np.abs(z).mean(), 1e-12))


# ------------------------------------------------------------------ guardrails
def guardrails(raw, start=FIRST, stop=STOP) -> dict:
    rel = relative(raw)[start:stop]
    pos = positions(raw)[start:stop]
    v = np.linalg.norm(np.diff(rel, axis=0), axis=-1) * FPS
    ms = v.mean(axis=1)
    jerk = np.sqrt(np.mean((np.diff(rel, n=3, axis=0) * FPS ** 3) ** 2))
    # foot skating: horizontal speed of each foot when it is within 2 cm-equivalent of its lowest height
    # (decoder units ~ metres; y is up in AIST++ SMPL export)
    skate = []
    vabs = np.diff(pos, axis=0) * FPS
    for f in FEET:
        h = pos[1:, f, 1]
        contact = h < (np.percentile(h, 10) + 0.03)
        horiz = np.linalg.norm(vabs[:, f][:, [0, 2]], axis=-1)
        if contact.any():
            skate.append(float(horiz[contact].mean()))
    return dict(
        mean_joint_speed=float(ms.mean()),
        speed_cov=float(ms.std() / max(ms.mean(), 1e-9)),
        stationary_fraction=float((ms < 0.05).mean()),
        rms_jerk=float(jerk),
        foot_skate=float(np.mean(skate)) if skate else 0.0,
    )


# ------------------------------------------------------------------ one-shot suite
DEFAULT_ENERGY = dict(audio='onset_flux', kin='speed_abs', sigma_s=0.5)


def suite(raw, music, start=FIRST, stop=STOP, energy=DEFAULT_ENERGY, extra=False) -> dict:
    """Primary musicality metrics for one rollout. `music` must be the scored song's native features."""
    ae = audio_envelopes(music[:stop])
    ke = kinetic_envelopes(raw[:stop])
    beats = np.asarray(music[:stop, 53])
    out = dict(
        energy_corr=energy_corr(ae[energy['audio']], ke[energy['kin']], energy['sigma_s'], start, stop),
        groove_plv=groove_plv(ke['speed_abs'], beats, 1, start, stop),
        groove_plv2=groove_plv(ke['speed_abs'], beats, 2, start, stop),
    )
    out.update(guardrails(raw, start, stop))
    if extra:
        for a in ('rms', 'onset', 'flux', 'onset_flux'):
            for k in ('speed', 'speed_abs', 'kinetic', 'accel', 'speed_upper', 'speed_lower'):
                for s in (0.25, 0.5, 1.0):
                    out[f'ec_{a}_{k}_{s}'] = energy_corr(ae[a], ke[k], s, start, stop)
        for k in ('speed', 'speed_abs', 'accel'):
            out[f'plv1_{k}'] = groove_plv(ke[k], beats, 1, start, stop)
            out[f'plv2_{k}'] = groove_plv(ke[k], beats, 2, start, stop)
    return out
