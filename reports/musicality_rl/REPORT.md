# Musicality RL: richer rewards and unfreezing the music representation

**Study:** Bailando++ (`CrossCondGPT2MWAC`) policy fine-tuning beyond beat-F1 · 10-703 project · 2026-11-30
**Compute:** $7.77 Modal billed for the pre-registered study (cap $8.00), plus $0.94 for the follow-up demo-only ablation (§3.5) the user approved; $8.71 in total. Phase 1 ran on CPU at zero GPU cost.
**Isolation:** every file is new, under `scripts/music_rl_*.py`, `configs/music_rl_*.json`, `infra/modal_music_rl.py`, `runs/musicality_rl/` and `reports/musicality_rl/`. No existing script, config, prior run or prior report was modified.

## TL;DR

1. **The first proposed signal failed the sanity gate.** That signal was coarse audio-energy ↔ kinetic-energy correlation at 0.5–2 s. On 105 human clips from 38 songs, matched music beat swapped music by at most d = 0.40, and the best variant **flipped sign** on 12 held-out humans. It is not a usable reward.
2. **A refined signal passed and replicated on held-out humans.** It has two parts:
   - **Accent coupling** = −Pearson(onset-flux, body speed), both band-passed at σ = 50 ms, lag 0.
     - Selection: d = 1.05, 30/38 songs.
     - Held-out: raw-mocap d = 0.89 (p = 0.012); VQ reconstruction d = 1.25 (p = 0.002).
     - The lag profile peaks at exactly 0 ms.
   - **Groove PLV**, i.e. beat-phase locking of speed (d = 1.24 on selection, d = 0.6 on held-out).
3. **Every existing policy sits at the swapped-music null.** This includes Frozen, Track B `dpo_gated`, BC and AWR.
   - Accent: humans ≈ 0.12, models ≈ 0.00.
   - PLV: humans ≈ 0.09–0.10, models ≈ 0.06.

   Beat-F1 is near human, yet the models do not move *with the music's accents*. This is the most important finding of the study.
4. **Locked test result for direction 2 (unfreezing `music_trans`).** The arm is musicality DPO plus a human demo anchor through an unfrozen `music_trans` (`mt_mus_demo`). On **FineDance-12 (out of domain)** it raised accent coupling by **+0.022** [+0.011, +0.032] (p = 0.005, 10/12 songs, seeds 42+43 pooled). Each seed is significant on its own (p = 0.007, p = 0.011). The result survives Holm correction across the 4 primary tests. Three caveats:
   - About half of the gain also appears with swapped music, so the music-specific part is +0.010 (n.s.).
   - It did **not** transfer to AIST `reserved_test` (+0.002).
   - It closes only about 15–20 % of the human–model gap.

   **Follow-up ablation (§3.5):** the human demos through `music_trans` are the main driver. Demos alone reach +0.016 on FineDance, about 75 % of the gain, but none of that is music-specific (Δmusic +0.000). Adding DPO is not significantly better on raw accent (+0.006, p = 0.54). It does keep the policy 3× closer to π₀ and carries the music-specific part, though that part is not significant.
5. **Head-only beat DPO** (`head_beat_dpo`) produced a small music-specific accent gain on `reserved_test`: Δmusic = +0.012 [+0.003, +0.020], p = 0.047, 6/8 songs, pooled. The gain is carried mostly by seed 42.
6. **Guardrails hold for all locked arms.** No F1 loss, no jerk increase, no foot-skate increase. Pose diversity is 98–104 % of Frozen. Stationary fraction rises by about 1 % of frames for `mt_mus_demo` on AIST.

The bottom line is a modest success:
- The new metric is real, validated and exposes a gap that F1 hides.
- Unfreezing the representation is the only intervention that moved it out of domain.
- No arm comes close to human musicality.

---

## 1. Phase 1: can a musicality signal be trusted? (CPU, $0)

### 1.1 Data and protocol
- **Human selection set:** 105 VQ-reconstructed clips over 38 songs (`human_expanded_vq.npz`).
- **Human confirmation set:** 12 held-out clips (raw mocap and VQ).
- **Null distribution:** the *same* motion scored against a *different* song's audio ("swapped").
- **Gate:** matched ≫ swapped at song level (paired bootstrap, exact sign-flip test).
- **Variant selection:** variants were chosen on the selection set only. The 7 finalists were pre-registered before held-out scoring.
- **Audio features:** taken from the 55-D features:

  | Feature | Source |
  |---|---|
  | rms | MFCC-0 |
  | onset | ch 52 |
  | spectral flux | Σ\|ΔMFCC\| |
  | onset_flux | z(onset) + z(flux) |

- **Kinetic envelopes:** computed from decoded joints (speed, |speed|, upper/lower-body, kinetic energy, acceleration).

### 1.2 Results

![signal selection](phase1_signal_selection.png)

| variant (held-out, 12 humans) | matched | swapped | d | p | songs + |
|---|---:|---:|---:|---:|---:|
| **accent: onset_flux ↔ speed, σ 50 ms** (raw) | −0.121 | −0.024 | −0.89 | 0.012 | 10/12 (sign: anti-corr) |
| **accent** (VQ recon) | −0.126 | −0.019 | −1.25 | 0.002 | 10/12 |
| **groove PLV, beat × 1, \|speed\|** (raw) | 0.103 | 0.058 | 0.61 | 0.045 | 8/12 |
| groove PLV (VQ) | 0.095 | 0.058 | 0.57 | 0.074 | 7/12 |
| coarse rms ↔ \|speed\|, σ 1 s (raw) | −0.174 | −0.056 | **−0.47 (sign flipped vs selection)** | 0.13 | 3/12 |
| rms ↔ lower-body speed, σ 50 ms | −0.043 | −0.005 | −0.33 | 0.28 | 4/12 |

The source is `phase1_heldout_confirmation.csv`; the full 100+ variant sweep is in `phase1_variant_selection.csv`.

**Interpretation.** Coarse loudness ↔ energy fails: dancers do not simply move more in louder passages. What does replicate is a beat-scale **accent** effect: body speed dips at onset/flux peaks (a "hit" or freeze on the accent), and the high-pass removes everything slower than ~125 ms. We report accent with the sign flipped (higher = more human-like). The lag profile has its extremum at exactly 0 ms, so this is not an artifact of anticipation or delay.

### 1.3 Where the models sit

![human vs models](phase1_human_vs_models.png)

| source | accent (matched) | accent (swapped null) | PLV (matched) | PLV null | F1@100 |
|---|---:|---:|---:|---:|---:|
| Human (raw mocap) | **0.116** | 0.019 | **0.099** | 0.055 | 0.436 |
| Human (VQ recon) | **0.125** | 0.014 | **0.088** | 0.053 | 0.414 |
| Frozen | −0.001 | 0.004 | 0.059 | 0.054 | 0.407 |
| Track B dpo_gated s42 / s43 | 0.020 / 0.009 | 0.002 / 0.003 | 0.061 / 0.061 | 0.055 / 0.053 | 0.404 / 0.418 |
| BC only s42 / s43 | 0.002 / −0.001 | ≈0.003 | 0.058 / 0.061 | ≈0.054 | 0.410 |
| AWR expanded s42 / s43 | 0.002 / −0.004 | ≈0.001 | 0.056 / 0.057 | ≈0.053 | 0.400 / 0.409 |

The VQ reconstruction keeps the human signal (0.125). The bottleneck is therefore the *policy*, not the tokenizer.

### 1.4 Adversarial controls (`phase1_adversarial_controls.csv`)

| control | accent | PLV | F1@100 | rms_jerk | note |
|---|---:|---:|---:|---:|---|
| human | 0.126 | 0.095 | 0.385 | 401 | reference |
| stationary | 0 | 0 | 0 | 0 | stationary_fraction = 1 |
| constant-speed jitter | −0.012 | 0.072 | **0.450** | **9472** | **hacks F1, not accent** |
| time-reversed human | −0.008 | 0.101 | 0.372 | 401 | accent is causal-direction sensitive, PLV is not |
| audio-follower (speed ∝ loudness) | −0.110 | 0.014 | 0.561 | 104 | wrong sign |
| beat-metronome bob | **0.454** | 0.005 | 0.426 | 126 | **hacks accent**, PLV ≈ 0, zero root travel |

The metronome shows that accent alone is hackable. The training reward is therefore a composite:
- **Score** = beat_composite/0.07 + accent/0.068 + 0.5·PLV/0.046. Each term is scaled by the within-group Frozen std, and corr(beat, accent) = 0.13, so accent is a new axis.
- It runs inside the Track B quality gate.
- Pair guards: min score margin 0.75, beat drop ≤ 0.015, jerk ratio ≤ 1.12, stationary Δ ≤ 0.025, mean-speed ratio ≥ 0.9.

---

## 2. Phase 2: training arms (Modal T4, validation only)

### 2.1 Method
- **Training data:** online DPO on the disjoint **train30** song pool (`configs/music_rl_split.json`). Validation is **val12** = 4 original validation songs + 8 held-out expanded songs (`val_ext`).
- **DPO update:** exact 2-pass chain rule.
  - Pass 1 uses cached on-policy and reference log-probs.
  - Pass 2 recomputes states with gradient through the adapted modules.
  - Plus a forward-KL(π₀‖π_θ) anchor and a winner NLL of 0.15.
- **Adaptation modes:**
  - `head`: `gpt_head` only.
  - `music_trans`: unfrozen MusicTrans plus head, with a separate rep LR.
  - `lora_base`: rank-8 LoRA on the top-2 `gpt_base` blocks, written in pure PyTorch 1.6. Zero-init identity was verified exactly (0.0).
- **Human demo anchor:** NLL + KL on accent-curated train30 human clips (45 clips with accent ≥ the 105-clip median, 11.3 k targets). Gradient flows through the adapted representation.
- **CPU gradient checks** (`cpu_verification.json`, all OK): relative gradient error 2e-7 (head), 6e-5 (music_trans) and 1.6e-5 (LoRA). Frozen modules received no gradient and references were unchanged.
- **Evaluation:** 16 CRN draws per song (2 starts × 8 Gumbel draws), with matched and swapped conditioning. Diffs vs Frozen are paired at song level on identical noise.

### 2.2 Screens (seed 42, val12)

**Screen 1 ($2.67).** Arms: head beat-DPO, head musicality-DPO, music_trans musicality-DPO, LoRA musicality-DPO, music_trans beat-DPO. Every arm landed within ±0.01 of Frozen on accent, PLV and F1. Training was under-powered: about 100 accepted pairs per arm, forward KL ≈ 0.002 nats/step, and training accent rose only about 0.01.

**Screen 2 ($2.64).** Arms: stronger head DPO, and head / music_trans / LoRA, each with the human demo anchor. KL grew 10× (≈0.02).

![val12 paired](confirm/paired_val12.png)

| arm (val12, Δ vs Frozen) | accent | PLV | F1@100 | Δmusic(accent) | speed-dist |
|---|---:|---:|---:|---:|---:|
| head beat DPO (s1) | +0.003 | +0.000 | +0.003 | +0.003 | — |
| **music_trans + musicality DPO + demos** | **+0.005** [−0.004, +0.014] | +0.002 | −0.000 | +0.005 | 90 % |
| head + demos | −0.000 | +0.005 | −0.007 | −0.004 | 95 % |
| LoRA + demos | −0.001 | −0.004 | −0.005 | −0.004 | 99 % |
| head strong | −0.002 | −0.007 | −0.007 | −0.012 | 98 % |
| other screen-1 arms | −0.006 … −0.001 | | | | |

**Pre-registered selection rule** (`configs/music_rl_screen2.json`, written before screen 2 trained): rank arms by val12 Δaccent among those passing ΔF1 ≥ −0.01, Δjerk ≤ +15, Δstationary ≤ +0.01 and pose L2 ≥ 90 %. The top 2 were **`mt_mus_demo`** and **`head_beat_dpo`**.

### 2.3 Seed-43 confirmation ($1.20, val12)

| arm | seed 42 Δaccent | seed 43 Δaccent | pooled Δaccent | pooled ΔF1 |
|---|---:|---:|---:|---:|
| head_beat_dpo | +0.003 | **+0.016** [+0.005, +0.026] p = 0.021 | +0.010 (p = 0.09) | +0.007 |
| mt_mus_demo | +0.005 | −0.002 | +0.002 (p = 0.74) | +0.001 |

On validation, neither arm was convincing. The final config (`configs/music_rl_final.json`) had been **locked before the seed-43 results were seen**, so both arms went to test as pre-registered.

---

## 3. Locked final test ($1.18)

- **Panels:** `reserved_test` (8 AIST songs never used anywhere) and `finedance_test` (12 out-of-domain tracks), each under matched and swapped conditioning.
- **Endpoints:** Frozen, both arms × seeds 42/43, and Track B `dpo_gated` 42/43 as a read-only reference.

**Primary tests:** Δaccent vs Frozen for the 2 pooled arms × 2 panels = 4 tests, Holm-corrected.

### 3.1 FineDance-12 (out of domain)

![finedance paired](final/paired_finedance_test.png)

| endpoint (pooled s42+43) | ΔF1@100 | **Δaccent** | ΔPLV | Δmusic(accent) | pose L2 | speed-dist |
|---|---:|---:|---:|---:|---:|---:|
| **mt_mus_demo** | +0.005 | **+0.022 [+0.011, +0.032], p = 0.005, 10/12 ✔ Holm** | +0.001 | +0.010 [−0.006, +0.026] | 104 % | 103 % |
| head_beat_dpo | **+0.012** [+0.001, +0.023] p = 0.063 | +0.010 [+0.001, +0.020] p = 0.065 | +0.004 | −0.001 | 101 % | 98 % |
| Track B dpo_gated | +0.006 | +0.006 (p = 0.41) | +0.003 | +0.000 | 101 % | 101 % |

Per seed, `mt_mus_demo` scored +0.026 (p = 0.007) and +0.018 (p = 0.011). Frozen's FineDance accent is −0.021, *below* the swap null; `mt_mus_demo` brings it to about 0.

### 3.2 AIST reserved_test (8 songs)

![reserved paired](final/paired_reserved_test.png)

| endpoint (pooled s42+43) | ΔF1@100 | Δaccent | ΔPLV | **Δmusic(accent)** | pose L2 | speed-dist |
|---|---:|---:|---:|---:|---:|---:|
| head_beat_dpo | +0.000 | +0.009 (p = 0.16) | −0.001 | **+0.012 [+0.003, +0.020] p = 0.047, 6/8** | 98 % | 90 % |
| mt_mus_demo | +0.004 | +0.002 (p = 0.78) | +0.002 | +0.003 | 98 % | 99 % |
| Track B dpo_gated | +0.004 | **+0.016 [+0.010, +0.021] p = 0.008, 8/8** | +0.002 | +0.012 (p = 0.11) | 100 % | 97 % |

**Holm over the 4 primary tests:**

| Test | p | Holm threshold | Result |
|---|---:|---:|---|
| mt_mus_demo / FineDance | 0.005 | 0.0125 | **passes** |
| head_beat_dpo / FineDance | 0.065 | — | fails |
| head_beat_dpo / reserved | 0.16 | — | fails |
| mt_mus_demo / reserved | 0.78 | — | fails |

### 3.3 Guardrails (paired Δ vs Frozen, pooled)

| endpoint · panel | rms_jerk | stationary frac. | foot skate | ΔF1@50 |
|---|---:|---:|---:|---:|
| mt_mus_demo · reserved | −14.8 (smoother) | **+0.010** [+0.003, +0.018] | −0.024 | −0.007 |
| mt_mus_demo · FineDance | −2.2 | −0.003 | −0.012 | +0.006 |
| head_beat_dpo · reserved | −3.4 | +0.005 | +0.002 | −0.012 |
| head_beat_dpo · FineDance | −0.3 | −0.002 | +0.011 | +0.007 |

No arm shows the hacked signatures from §1.4: no jitter-level jerk, no metronome-like loss of root travel, no collapse into stationarity. The one flag is `mt_mus_demo`'s +1 % stationary frames on AIST. It is small, but it is a measurable side effect.

### 3.4 Synchronized videos

All panels use the identical CRN slot (start 0, draw 0) with matched music and the soundtrack muxed in. Panels: Frozen | Track B dpo_gated | head beat-DPO | music_trans + musicality DPO + demos.

- [`mHO2_musicality_comparison.mp4`](mHO2_musicality_comparison.mp4)
- [`mJB0_musicality_comparison.mp4`](mJB0_musicality_comparison.mp4)
- [`mJB3_musicality_comparison.mp4`](mJB3_musicality_comparison.mp4)
- [`fd_012_musicality_comparison.mp4`](fd_012_musicality_comparison.mp4)

Per-clip labels are in `rendered_videos.json`. A single draw's accent has std ≈ 0.07, so each clip is illustrative, not evidence.

### 3.5 Follow-up ablation: what drives the FineDance gain? ($0.94, exploratory)

This was run after the locked test was reported, so these test-panel results are **exploratory, not confirmatory**.

**What it tests:**
- **New arm `mt_demo_only`** (`configs/music_rl_ablation.json`): identical to `mt_mus_demo` except preference pairs are removed (`dpo_off`). It keeps the same demo minibatches (seeded by round), demo weight, KL β, learning rates and 40 rounds. Only every 5th round runs on-policy rollouts, for monitoring.
- **Two existing seed-42 checkpoints** fill the rest of the factorial: `head_mus_demo` (head + DPO + demos) and `mt_musicality_dpo` (music_trans + DPO, no demos).
- **Frozen reference:** taken from the final run. The CRN noise is identical.

![ablation finedance](ablation/paired_finedance_test.png)

**FineDance-12, Δ vs Frozen:**

| arm | seeds | Δaccent | Δmusic(accent) | Δrms_jerk | KL(π₀‖π) at eval |
|---|---|---:|---:|---:|---:|
| music_trans · DPO + demos (`mt_mus_demo`) | 42+43 | **+0.022** [+0.011, +0.032] p = 0.005 | +0.010 | −2 | 0.025 |
| music_trans · demos only (`mt_demo_only`) | 42+43 | +0.016 [−0.001, +0.035] p = 0.11 (s42 +0.013, s43 +0.019) | **+0.000** | **−17** (p = 0.05) | **0.075** |
| head · DPO + demos (`head_mus_demo`) | 42 | +0.014 [+0.001, +0.030] p = 0.10 | +0.006 | −8 | 0.023 |
| music_trans · DPO only (`mt_musicality_dpo`, screen-1 hyper-params) | 42 | +0.010 (p = 0.24) | −0.000 | +1 | 0.002 |

**Direct paired contrasts on FineDance** (`ablation/contrast_dpo_effect.csv`, from `scripts/music_rl_contrast.py`):

| contrast | Δaccent | Δmusic(accent) | other |
|---|---:|---:|---|
| (DPO + demos) − (demos only), pooled | +0.006 [−0.012, +0.022], p = 0.54 | +0.010 [−0.012, +0.031], p = 0.41 | KL −0.050 (p < 0.001); jerk +14 (p = 0.04) |
| seed 42: (DPO + demos) − (DPO only) | +0.016 [+0.003, +0.030], p = 0.048 | | |
| seed 42: music_trans − head (both DPO + demos) | +0.012 [−0.003, +0.027], p = 0.19 | | |

On AIST `reserved_test`, no arm differs from Frozen or from the others: all |Δaccent| ≤ 0.009, all p ≥ 0.12.

**Attribution:**
- **Human demos are the main ingredient.** Removing demos costs the most (−0.016, p = 0.048, single seed). Demos alone recover about 75 % of the raw accent gain.
- **The demo-only gain is not music-specific.** Demos alone make motion smoother (jerk −17) and change how the body behaves around onsets in general, but they do not couple motion to *this* song (Δmusic 0.000). They also drift 3× further from π₀, because without DPO there is no forward-KL anchor on on-policy states.
- **DPO is a modest but useful partner.** It keeps the policy close to π₀ and preserves jerk. It contributes whatever music-specific gain exists (+0.010), but no contrast isolating DPO is significant at 12 songs.
- **Representation (music_trans vs head) is unresolved.** The single-seed contrast of +0.012 (p = 0.19) is suggestive. Settling it would need head + demos at seed 43, plus more test songs.

---

## 4. Interpretation and caveats

- **What the result supports.** Changing the *music representation* is the only intervention that moved the validated musicality metric out of domain:
  - Both seeds moved it.
  - It survived multiple-testing correction.
  - It came at no F1, jerk or diversity cost.

  This is consistent with the "frozen-representation bottleneck" hypothesis. However, the ablation (§3.5) shows the head-only DPO + demos arm also gained +0.014 on FineDance (single seed, p = 0.10). The representation's share is therefore suggestive, not established; **the human demos are the dominant ingredient.**
- **What it does not support.**
  - The FineDance gain is only half music-specific (Δmusic +0.010, n.s.). Part of it is a generic change in how motion behaves around any onset.
  - It did not appear on AIST `reserved_test`.
  - It was not visible on validation either (+0.002 pooled). Validation is AIST-only, so val12 could not have predicted an out-of-domain-only effect.
  - The online DPO signal was weak: `mt_mus_demo`'s on-policy training accent stayed flat (−0.012 → −0.008). The demo-only ablation (§3.5) confirms the **demo NLL** is the main driver, and that its effect is not music-specific on its own.
- **Track B `dpo_gated` already raises AIST accent.** It gives +0.016 on reserved_test, 8/8 songs. Optimizing beat alignment under a quality gate partially aligns accents in-domain. The same effect is not seen on FineDance.
- **Scale of the gap.** The best gain is 0.02 accent against a human–model gap of about 0.12. None of these models dances on the music's accents the way humans do. The F1 metric (models ≈ 0.41, humans ≈ 0.44) hides this.
- **Power.** 8–12 test songs give 95 % CIs of about ±0.01 on accent. Effects smaller than ~0.01 are undetectable here.

**Recommended next steps** (not run):
1. Head + demos at seed 43 and a larger test pool, to settle whether unfreezing `music_trans` matters beyond the demos.
2. Larger accent-curated demo sets, including FineDance-style genres.
3. An accent term with a swap-contrast inside the reward, rewarding (matched − swapped) directly so the generic component gets no credit.

---

## 5. Compute ledger

| run | contents | ledger $ |
|---|---|---:|
| `music_rl_screen-20261130T105240Z` | 5 arms × s42 train + 7 evals (val12) | 2.668 |
| `music_rl_screen2-20261130T114917Z` | 4 arms × s42 train + evals (val12) | 2.642 |
| `music_rl_confirm-20261130T130136Z` | 2 arms × s43 train + evals (val12) | 1.198 |
| `music_rl_final-20261130T141104Z` | 7 endpoints × test panels, matched + swap | 1.180 |
| `music_rl_ablation-20261130T162408Z` | demo-only arm × s42, s43 train + 4 endpoints × test panels | 0.920 |
| **total** | launcher ledger 8.608 · **Modal billing API (app `bailandopp-music-rl`) 8.709** | **8.71** |

T4 + 2 CPU + 8 GB costs $0.7486/h. Phase 1, all metric work, CPU verification and video rendering ran locally at no GPU cost.

## 6. Files and reproduction

| path | role |
|---|---|
| `scripts/music_rl_metrics.py` | audio/kinetic envelopes, accent coupling, groove PLV, guardrails |
| `scripts/music_rl_decode_cache.py`, `scripts/music_rl_audit.py` | Phase 1 decode + gate / held-out / adversarial audit |
| `scripts/music_rl_lora.py` | pure-PyTorch-1.6 LoRA wrapper (zero-init identity verified) |
| `scripts/music_rl_train.py` | `MusicRLRunner`: online DPO + FKL + demo anchor, CRN evaluation |
| `scripts/music_rl_verify_cpu.py` | gradient / isolation checks → `cpu_verification.json` |
| `scripts/music_rl_summarize.py` | Phase 1 figures; run summaries (`--extra` merges runs, `--pool` pools seeds) |
| `scripts/music_rl_render.py` | synchronized comparison videos |
| `infra/modal_music_rl.py` | budget-guarded Modal launcher |
| `configs/music_rl_{split,demo_accent,smoke,smoke_demo_only,screen,screen2,confirm,final,ablation}.json` | split, demo curation, arms, pre-registration, locked test config |
| `reports/musicality_rl/{screen,screen2,confirm,final,ablation}/` | per-stage CSVs (`summary_by_endpoint`, `paired_vs_frozen`, `by_song`), figures |

```bash
# Phase 1 (CPU)
conda run -n 10703 zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.music_rl_decode_cache"
conda run -n 10703 python -m scripts.music_rl_audit
conda run -n 10703 python -m scripts.music_rl_summarize phase1
conda run -n 10703 zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.music_rl_verify_cpu"
```

```bash
# Phase 2 (Modal)
modal run -m infra.modal_music_rl --config configs/music_rl_screen.json  --panels validation,val_ext --max-budget-usd 4.0
modal run -m infra.modal_music_rl --config configs/music_rl_screen2.json --panels validation,val_ext --max-budget-usd 3.8
modal run -m infra.modal_music_rl --config configs/music_rl_confirm.json --panels validation,val_ext --max-budget-usd 1.6 --no-include-refs --no-include-frozen
modal run -m infra.modal_music_rl --config configs/music_rl_final.json --skip-train --panels reserved_test,finedance_test --max-budget-usd 1.6 \
  --endpoints "head_beat_dpo-42=music_rl_screen-20261130T105240Z/train_head_beat_dpo_42/adapt.pt;head_beat_dpo-43=music_rl_confirm-20261130T130136Z/train_head_beat_dpo_43/adapt.pt;mt_mus_demo-42=music_rl_screen2-20261130T114917Z/train_mt_mus_demo_42/adapt.pt;mt_mus_demo-43=music_rl_confirm-20261130T130136Z/train_mt_mus_demo_43/adapt.pt;trackb_dpo_gated-42;trackb_dpo_gated-43"
```

```bash
# Follow-up ablation (§3.5)
modal run -m infra.modal_music_rl --config configs/music_rl_ablation.json --panels reserved_test,finedance_test --max-budget-usd 2.5 \
  --no-include-frozen --no-include-refs \
  --endpoints "mt_demo_only-42;mt_demo_only-43;head_mus_demo-42=music_rl_screen2-20261130T114917Z/train_head_mus_demo_42/adapt.pt;mt_musicality_dpo-42=music_rl_screen-20261130T105240Z/train_mt_musicality_dpo_42/adapt.pt"
conda run -n 10703 python -m scripts.music_rl_summarize run runs/musicality_rl/music_rl_ablation-20261130T162408Z --tag ablation \
  --extra runs/musicality_rl/music_rl_final-20261130T141104Z --groups "reserved_test:reserved_test;finedance_test:finedance_test" \
  --pool "mt_demo_only-pooled=mt_demo_only-42,mt_demo_only-43;mt_mus_demo-pooled=mt_mus_demo-42,mt_mus_demo-43"
```

```bash
# Summaries + videos
conda run -n 10703 python -m scripts.music_rl_summarize run runs/musicality_rl/music_rl_final-20261130T141104Z --tag final \
  --groups "reserved_test:reserved_test;finedance_test:finedance_test" \
  --pool "head_beat_dpo-pooled=head_beat_dpo-42,head_beat_dpo-43;mt_mus_demo-pooled=mt_mus_demo-42,mt_mus_demo-43;trackb_dpo_gated-pooled=trackb_dpo_gated-42,trackb_dpo_gated-43"
conda run -n 10703 zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.music_rl_render runs/musicality_rl/music_rl_final-20261130T141104Z --best mt_mus_demo-42"
```
