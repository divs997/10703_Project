# Zero-training causal and mechanistic diagnostics of the Bailando++ DRL policies

**Summary.** None of the trained policies has a measurable AIST++ beat-timing advantage over Frozen Bailando++ once each policy gets 16 draws per song and every policy shares the same sampling noise. The AIST++ wins in the locked 3-draw tables, and the "diversity paradox", came mostly from sampling noise. The policies do not detectably respond to the music, and neither does Frozen. Their beat F1 sits at the value a dancer with the right tempo but random phase would get. Human dances, even after VQ-VAE reconstruction, beat that chance level by about +0.06 F1@100. The 8-frame tokenizer is therefore not the limit: phase-locking is. The one result that holds up is FineDance transfer. The two demonstration-anchored policies, `BC only` and `awr_expanded`, gain about +0.015 F1@100 and +0.010–0.014 BAS on FineDance-12. That gain tracks how much each policy raised the likelihood of held-out human dances, not how far it moved from π0 or which RL algorithm trained it.

Spend: **$1.77 of Modal T4 compute** (≈8,500 worker-seconds) against the $2.50 budget. No training was run, and no file from an earlier phase was modified.

---

## 0. Protocol: what changed relative to the locked evaluation, and how it was verified

| | Locked evaluation (earlier reports) | This study |
|---|---|---|
| Draws per song | 6 (2 starts × 3) | **16** (2 starts × 8) on reserved test and FineDance-12; 8 (2 × 4) for the music interventions |
| Sampler | `torch.multinomial` with one batch generator per batch | **Gumbel-max common random numbers (CRN)**: one noise tensor per slot (panel, scored song, start, draw), shared by every policy and every condition |
| Endpoints | 2 training seeds per family | Same 2 seeds, all read-only, with SHA-256 verified on the Modal volume |
| Extra logging | none | Per-step KL in both directions, per branch; both entropies; action log-ratios; a teacher-forced NLL pass over 12 held-out human dances |

Verification:
* **Bit-exact reproduction.** The worker replayed the locked Frozen protocol with the legacy sampler. All 48/48 stored reserved-test rollouts matched by code hash (`runs/diagnostics/diag_v1-*/frozen/repro_locked.json`).
* **Determinism across devices.** A CPU smoke run and the T4 produce identical CRN token sequences (`runs/diagnostics/cpu_smoke`).
* **Exact metrics.** Every rescoring used either the locked `scripts/beat_metrics.py` or a greedy O(n) matcher. The greedy matcher was checked bit-exact against the locked matcher on 3,000 random event sets (worst error 0.0). Every stored locked rollout also rescored with error 0.
* **What CRN buys.** Under shared noise, `dpo_gated` and Frozen pick the same token on about 88 of 150 steps. Policy contrasts therefore pair cleanly at the slot level.

All CIs are song-level paired bootstraps (20,000 resamples) with exact sign-flip p-values: 8 reserved-test songs, 12 FineDance tracks, training seeds averaged within song. `q5_high_draw_cis.csv` adds a two-level (song × draw) bootstrap. No multiplicity correction is applied; there are 6 to 30 contrasts per question.

---

## 1. Human and VQ-VAE oracle ceiling (CPU only)

The 12 held-out human dances (8 reserved test, 4 validation) were scored raw (danceba `dance_array`) and after VQ-VAE encode→decode. The decode used the rollout pipeline exactly: 151 tokens → 1,208 frames, scored on [8, 1208).

| Reserved test, 8 songs | F1@100 | F1@50 | BAS | RMS jerk | Stationary | Root travel | Events/s | **Phase null** | **F1 − null** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Human (raw) | **0.4356** | **0.2489** | **0.2374** | 1454 | 0.0008 | 12.07 | 1.73 | 0.3978 | **+0.038** |
| Human (VQ recon) | 0.4139 | 0.2221 | 0.2256 | 388 | 0.0000 | 12.06 | 1.72 | 0.4003 | +0.014 |
| Frozen (16 draws) | 0.4072 | 0.2283 | 0.2245 | 376 | 0.0055 | 8.73 | 1.76 | 0.4050 | +0.002 |
| BC only | 0.4104 | 0.2153 | 0.2206 | 379 | 0.0100 | 8.88 | 1.76 | 0.4051 | +0.005 |
| PPO causal KL3 (Track A) | 0.4141 | 0.2201 | 0.2212 | 368 | 0.0107 | 8.66 | 1.77 | 0.4063 | +0.008 |
| DPO gated | 0.4109 | 0.2247 | 0.2227 | 377 | 0.0120 | 8.62 | 1.77 | 0.4066 | +0.004 |
| DPO + curated demos | 0.4083 | 0.2186 | 0.2201 | 374 | 0.0106 | 8.92 | 1.76 | 0.4045 | +0.004 |
| AWR expanded | 0.4046 | 0.2174 | 0.2197 | 367 | 0.0161 | 8.48 | 1.76 | 0.4041 | +0.000 |
| DPO gated v2 (8 draws) | 0.4147 | 0.2260 | 0.2258 | 371 | 0.0171 | 8.47 | 1.79 | 0.4071 | +0.008 |

The *phase null* is the mean F1@100 against the true beat track shifted by τ ∈ [−1 s, +1 s]. That is the score of a dance with the same events and tempo but random phase relative to the music.

![F1 vs phase null](fig_q1_ceiling.png)

**(a) How close are the policies to humans?** On raw F1@100, Frozen sits 0.028 below raw human and 0.007 below VQ human. The locked 3-draw numbers (Frozen 0.4096, `dpo_gated` 0.4254, `dpo_curated_demos` 0.4286) would put both DPO variants *above* VQ-reconstructed humans. At 16 draws they fall back to 0.411 and 0.408. The comparison that matters, though, is against chance:
* **Humans phase-lock.** Over all 105 adaptation clips (38 songs, 10 genres), VQ-reconstructed human dances beat their own phase null by **+0.055 F1@100** [0.029, 0.080], p = 6×10⁻⁵, 73/105 clips. At song level it is +0.067, 30/38 songs, p < 10⁻⁴. On the 8 test songs raw humans gain +0.038 (p = 0.30; 8 songs and one human per song is underpowered, and the gain is concentrated in mLO3, mLO0, mJB0 and mHO2).
* **Policies do not.** Every policy is within +0.008 of its own null. Most of the policies' small F1 gains over Frozen come from a slightly higher *null* (more motion events per second raises chance-level F1), not from better phase.

So the policies have closed 0–15% of the human phase-locking gap, not the 40–50% the synthesis estimated from raw F1.

**(b) What does the tokenizer cost?** Very little timing precision, despite the 133 ms token grid:
* **Event timing.** Motion events are extrema of the decoded *continuous* speed curve, so they are not snapped to 8-frame tokens. 87% of raw-human motion events reappear within ±50 ms after VQ recon and 91% within ±100 ms. The median displacement is 1 frame (17 ms); the mean signed shift is −6 ms. Reconstruction MPJPE is 0.027 (decoder units).
* **Score loss.** On the 8 test songs VQ costs −0.022 F1@100, −0.027 F1@50 and −0.012 BAS. Over the 105 adaptation clips the cost is only −0.009 F1@100 [−0.021, +0.003], and raw and VQ F1 correlate at r = 0.90.
* **Smoothing.** VQ removes mocap jitter: RMS jerk falls from 1454 to 388, the same range as every policy.
* **Validation is odd.** All 4 validation human dances score *below* their phase null (raw 0.386 vs null 0.398). Validation was a weak selection panel for beat timing, not only a small one.

*Files:* `q1_oracle_ceiling.csv`, `q1_oracle_by_song.csv`, `q1_adaptation_raw_vs_vq.csv`, `fig_q1_phase_and_displacement.png`.

---

## 2. Causal music-responsiveness: matched vs shifted vs swapped music

On the reserved test (8 songs × 2 starts × 4 CRN draws per seed), each policy was conditioned on one of three music streams:
* the matched music;
* the matched music with all 55 feature channels delayed by +150 ms (9 frames) or +250 ms (15 frames);
* a deterministic derangement of the 8 songs (mHO2→mJB3, mHO4→mJB0, mJB0→mHO4, mJB3→mPO4, mLO0→mPO0, mLO3→mHO2, mPO0→mLO3, mPO4→mLO0; no same-genre pairs).

Scoring always uses the scored song's true beats. Shared noise per slot makes every contrast paired.

| Policy | F1 matched | +150 ms | +250 ms | swapped | phase null | Δ swap (p) | Δ +250 ms (p) | DiD vs Frozen, +250 ms (p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 0.4094 | 0.3962 | 0.4084 | 0.4085 | 0.4065 | +0.001 (0.98) | +0.001 (0.93) | — |
| BC only | 0.4118 | 0.3930 | 0.3954 | 0.4340 | 0.4073 | −0.022 (0.48) | +0.016 (0.15) | +0.015 (0.25) |
| PPO causal KL3 | 0.4192 | 0.4103 | 0.4145 | 0.4150 | 0.4083 | +0.004 (0.86) | +0.005 (0.63) | +0.004 (0.80) |
| DPO gated | 0.4108 | 0.3979 | 0.3962 | 0.4127 | 0.4088 | −0.002 (0.95) | +0.015 (0.23) | +0.014 (0.13) |
| DPO + curated | 0.4192 | 0.4164 | 0.4097 | 0.4062 | 0.4063 | +0.013 (0.66) | +0.010 (0.23) | +0.008 (0.43) |
| AWR expanded | 0.3997 | 0.4051 | 0.4162 | 0.4091 | 0.4057 | −0.009 (0.78) | −0.017 (0.32) | −0.018 (0.07) |

Context for these numbers:
* **Human reference.** Raw human F1 against the other 7 songs' beats is 0.403, versus 0.436 matched (+0.033).
* **Locked rollouts.** The locked draws=3 rollouts, rescored for free against phase and score-swap nulls (`q2_locked_scoring_nulls.csv`), show 0.01–0.03 F1 above null for the locked `dpo_gated` / `dpo_curated_demos` seed-42 panels. That is the same panel-specific luck that inflated their locked scores.

![Music interventions](fig_q2_music_causality.png)

**Answer.** On AIST++, swapping, delaying or matching the music changes F1@100, F1@50 or BAS by an amount indistinguishable from zero, for Frozen and for every fine-tuned policy. No difference-in-differences against Frozen is significant: the best is AWR at +250 ms, −0.018, p = 0.07, in the *wrong* direction.
* **Point estimates.** The curve-alignment test fits the lag that best maps each shifted condition's F1(τ) curve onto the matched curve (`q2_curve_alignment.csv`). Point estimates lean the right way for PPO (+9 / +11 frames for the 9 / 15-frame delays), `dpo_gated` (+14 / +14) and AWR (+9 / +9), and not for Frozen, BC or curated.
* **But unresolved.** Every bootstrap interval spans almost the whole ±14-frame search window.

The defensible conclusion: **fine-tuning did not measurably improve causal music-to-motion synchronization. The AIST++ F1 gains in the locked tables reflect changes in cadence and event density plus sampling noise.** Any music-following that exists is below what 8 songs × 4 draws can resolve; it should be re-tested with more songs, not more draws.

*Files:* `q2_music_causality.csv`, `q2_contrasts.csv` (all three metrics, both contrasts, DiD), `q2_lag_curves.csv`, `q2_curve_alignment.csv`, `q2_locked_scoring_nulls.csv`.

---

## 3. Feature-extractor shift vs musical/dataset OOD (the FineDance question)

The 8 AIST++ reserved-test WAVs were re-extracted with the unchanged modern Librosa pipeline (`scripts/bc_audio_features.py`), the same one used for FineDance-12.

**How different are the features?**
* MFCC MAE against native features is 2.2 on average (range 0.04–4.6).
* Chroma MAE ≤ 0.08; onset envelope r ≥ 0.994.
* Beat tracks agree within 100 ms for ≥95% of beats on 11 of 12 songs. On mJB3 the modern tracker locks to the *off-beat* (0% within 100 ms).

To compare like with like, all cells use the FineDance length (12 s, [8, 712)). Both factors were crossed: which features condition the policy, and which beat track scores it.

| Policy | AIST native | native cond. / Librosa beats | Librosa cond. / native beats | **AIST Librosa** | **FineDance-12** | F1 − null, AIST native / Librosa / FD |
|---|---:|---:|---:|---:|---:|---|
| Frozen | 0.4082 | 0.3931 | 0.3996 | 0.4018 | 0.3781 | +0.003 / +0.003 / −0.001 |
| BC only | 0.4005 | 0.4039 | 0.4029 | 0.4102 | **0.3934** | −0.006 / +0.011 / +0.012 |
| DPO gated | 0.4030 | 0.3876 | 0.4073 | 0.4047 | 0.3838 | −0.003 / +0.009 / +0.002 |
| DPO + curated | 0.4110 | 0.4046 | 0.4148 | 0.4156 | 0.3888 | +0.006 / +0.019 / +0.006 |
| AWR expanded | 0.3928 | 0.3983 | 0.3922 | 0.4061 | **0.3919** | −0.011 / +0.007 / +0.011 |

![Feature shift](fig_q3_feature_shift.png)

**Each policy's advantage over Frozen, decomposed** (`q3_decomposition.csv`):

| Policy | Advantage, AIST native | → AIST Librosa | → FineDance | Extractor effect | Dataset effect |
|---|---:|---:|---:|---:|---:|
| BC only | −0.008 | +0.008 | **+0.015** (p = 0.006, 11/12) | +0.016 | +0.007 |
| DPO gated | −0.005 | +0.003 | +0.006 (p = 0.47) | +0.008 | +0.003 |
| DPO + curated | +0.003 | +0.014 | +0.011 (p = 0.13) | +0.011 | −0.003 |
| AWR expanded | −0.015 | +0.004 | **+0.014** (p = 0.056, 8/12) | +0.020 | +0.010 |

**Answer.**
1. **Frozen's own drop is mostly dataset shift.** Native→Librosa costs only −0.006 F1@100 on the same AIST songs; AIST→FineDance under the same extractor costs −0.024. FineDance is ≈80% dataset/genre OOD and ≈20% extractor. On FineDance, Frozen sits exactly at its phase null.
2. **"dpo_gated drops on FineDance" does not replicate.** With 16 draws, `dpo_gated` is +0.006 over Frozen on FineDance (n.s.). The locked "drop" (0.4254 → 0.3856) compared a lucky AIST panel with a lucky Frozen FineDance panel: Frozen FD is 0.3948 locked vs 0.3781 here.
3. **The relative extractor effect is shared, not AWR-specific.** All four fine-tuned policies improve *relative to Frozen* when the AIST pipeline switches to Librosa (+0.008 to +0.020). Pooled across the four policies this is +0.014 [−0.006, +0.035], p = 0.29: suggestive, not significant.
4. **The robust FineDance gain belongs to the demonstration-anchored policies.** `BC only` (+0.015 F1@100, +0.0097 BAS, p ≤ 0.006) and `awr_expanded` (+0.014 F1@100, +0.014 BAS, p ≈ 0.02–0.06) are the only policies whose FineDance F1 and BAS clearly beat Frozen; `dpo_curated_demos` is third (BAS +0.008, p = 0.045). Both leaders are also the only policies above their phase null on FineDance (+0.011/+0.012). The pattern points to *human-demonstration supervision*, not AWR as an algorithm and not 10-genre breadth alone: `BC only` saw just 16 clips from 4 genres and matches AWR. Section 5 gives the mechanism.

*Files:* `q3_feature_shift.csv`, `q3_contrasts.csv`, `q3_decomposition.csv`, `q3_librosa_vs_native_features.csv`, `synthesis_pooled_extractor.csv`.

---

## 4. The diversity paradox (token entropy ↑ while `speed_distance` ↓)

Every endpoint's 128 reserved-test rollouts were decoded on CPU and compared within each (song, start) group of 8 same-prompt draws. CPU decoding reproduces the GPU-scored F1 exactly for 9 of 13 jobs; for the other four, float rounding moves single events by one frame (≤ 0.024 F1 on a few rollouts).

| % of Frozen (8 draws per start) | Speed dist. (locked def.) | Drop slowest draw | Shape only (÷ draw mean speed) | Mean-speed spread | Pose L2 | Shift-tolerant pose L2 | Dist_k | Dist_g | Stationary | Slow draws per group | Token entropy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen (absolute) | 1.78 | 1.63 | 1.68 | 0.181 | 0.242 | 0.237 | 6.96 | 5.17 | 0.0055 | 0.50 | 4.84 |
| BC only | **92%** | 93% | 102% | **90%** | 101% | 101% | 100% | 107% | 0.0100 | 0.81 | 4.78 |
| PPO causal KL3 | 97% | 98% | 103% | 97% | 97% | 97% | 98% | 100% | 0.0107 | 0.97 | 4.82 |
| DPO gated | 97% | 98% | 100% | 96% | 100% | 100% | 99% | 101% | 0.0120 | 0.84 | 4.83 |
| DPO + curated | 99% | 99% | 102% | 96% | 100% | 100% | 104% | 104% | 0.0106 | 0.78 | 4.80 |
| AWR expanded | 101% | 101% | 106% | 101% | 99% | 99% | 101% | 111% | 0.0161 | 1.22 | 4.74 |
| DPO gated v2 | 102% | 97% | 111% | 101% | 100% | 100% | 102% | 107% | 0.0171 | 0.34 | 4.70 |

Metric definitions:
* **Dist_k / Dist_g:** mean pairwise distance between draws of Bailando's kinetic (72-D) and geometric (32-D) features, z-scored with pooled statistics.
* **Pose L2:** per-frame root-relative joint distance at 30 Hz. The shift-tolerant version takes the minimum over time shifts within ±1 s.
* **Slow draw:** mean speed below 0.6× the Frozen group median, or stationary fraction above 5%.

![Diversity](fig_q4_diversity.png)
![Per-draw speeds](fig_q4_draw_speeds.png)

**Answer: neither homogenized choreography nor removed frozen outliers. At adequate sample size there is no robust diversity collapse.**
* **The locked drops do not replicate.** Locked 3-draw `speed_distance` put AWR at −26% and curated at −24% of Frozen; at 8 draws per start they are +1% and −1.5%. No policy's drop in `speed_distance`, pose L2, Dist_k or Dist_g is significant: every p ≥ 0.16 except AWR's Dist_g *increase*, p = 0.07.
* **Why 3 draws misled.** Three draws give only three pairs per group, which is a very noisy estimate of spread. The locked Frozen panel also happened to contain slow, near-frozen draws: stationary 0.0181 locked vs 0.0055 here.
* **Outliers run the other way.** Every policy has *more* slow draws and stationary frames than Frozen, not fewer, so the "removed slow/frozen draws" hypothesis is refuted.
* **The one consistent effect is BC only (~−8%).** It lies entirely in *between-draw energy level* (mean-speed spread 90%). Shape-only speed diversity (102%), pose L2 (101%) and Dist_g (107%) are intact. On mJB3, BC draws cluster tightly in mean speed (figure above). BC narrows the *intensity* of the dance across samples, not its choreography.
* **Token entropy does not rise either.** Pooled per song over 16 rollouts, Frozen is highest (4.84). The rise in the locked table was also small-sample. Track A's per-draw entropy definition was not re-run.

*Files:* `q4_diversity.csv`, `q4_contrasts.csv`, `q4_diversity_by_group.csv`, `q4_draw_speeds.csv`.

---

## 5. Mechanistic logit/KL anatomy, and high-draw confidence intervals

At every one of the 150 steps of each policy's own 128 reserved-test rollouts, the same `gpt_base` state was passed through both the endpoint head πθ and the frozen head π0. This gives exact per-step, per-branch KL. A teacher-forced pass gives the change in NLL of the 8 held-out human test dances (baseline 8.05 nats per step, upper + lower token).

| Family (mean of 2 seeds) | KL(π0‖πθ) per sequence | KL(πθ‖π0) per sequence | Upper / lower share | Near-beat / off-beat KL | Top 5% of steps' KL share | ΔH per step | Argmax agreement | **Δ human NLL per step** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DPO gated | **0.225** | 0.228 | 49 / 51% | 0.93 | 46% | +0.001 | 99.3% | −0.018 (−0.2%) |
| DPO gated v2 | 0.304 | 0.307 | 50 / 50% | 0.98 | 43% | −0.000 | 99.2% | +0.003 (0.0%) |
| BC only | 0.649 | 0.680 | 49 / 51% | **1.09*** | 37% | +0.026 | 98.8% | **−0.454 (−5.6%)** |
| DPO + curated | 0.654 | 0.684 | 49 / 51% | 1.05 | 39% | +0.022 | 98.8% | −0.349 (−4.3%) |
| PPO causal KL3 | 0.952 | 0.962 | 49 / 51% | 1.04 | 41% | +0.006 | 98.4% | −0.063 (−0.8%) |
| AWR expanded | **2.664** | 2.940 | 50 / 50% | 1.05 | 36% | **+0.058** | 97.5% | **−0.900 (−11.2%)** |

\*The near-beat KL concentration is significant only for BC: per-song log ratio +0.063 (p = 0.039) and +0.074 (p = 0.008, 8/8 songs) for seeds 42/43 (`q5_near_vs_off_beat_tests.csv`). "Near-beat" means a beat falls inside the generated token's 8 frames; "off-beat" means the token centre is more than 8 frames from any beat.

![KL anatomy](fig_q5_kl_anatomy.png)

**Mechanistic findings.**
1. **Fine-tuning is a small, temporally uniform logit edit, not beat-targeted control.** In every family the KL divides about 50/50 between the upper-body and lower-body heads, and is as large off the beat as on it (near/off ratio 0.86–1.09). Only BC, trained directly on human tokens, puts slightly more mass near beats (+7%). None of the RL objectives taught the policy to act differently *at* beats, which agrees with the null music-causality result.
2. **DPO is the most conservative editor.** `dpo_gated` moves least (0.22 nats per 20 s sequence, 99.3% argmax agreement), and its edits are the sparsest: the top 5% of steps carry 46% of its KL. PPO moves 4× further, AWR 12×.
3. **"Why DPO beats PPO" does not survive higher draws.** At 16 draws PPO KL3 (0.4141) is nominally *above* DPO gated (0.4109) on AIST++. Neither differs from Frozen (both p > 0.3). DPO's real advantage is staying closer to π0 at equal outcome, not better outcomes.
4. **`dpo_gated_v2` did not collapse.** It moved only 1.35× further than `dpo_gated` and showed no entropy loss (ΔH ≈ 0) and no likelihood displacement on human data (Δ NLL ≈ 0). At 8 draws its reserved-test F1 is 0.4147 (seed 43: 0.4218), at least as good as `dpo_gated`. The locked 0.4254 → 0.4061 "collapse" was panel noise.
5. **What predicts FineDance transfer is how much a policy raises held-out human likelihood, not how far it drifts.** Across the 10 endpoints evaluated on FineDance (`synthesis_correlations.csv`):

   | Predictor | Spearman ρ with FineDance ΔF1@100 | p |
   |---|---:|---:|
   | Δ held-out human NLL (more negative = more human-like) | **−0.76** | **0.011** |
   | Entropy increase ΔH | **+0.67** | 0.033 |
   | KL drift magnitude | −0.03 | 0.93 |

   On AIST++, none of these predicts anything (ρ with ΔF1 at most 0.54, p ≥ 0.07). Demonstration-trained heads (AWR, BC, curated) spread probability onto human-like tokens that π0 under-weights (on 29% of held-out human steps, AWR's log-likelihood gain exceeds 1 nat) and raise entropy. Self-play preference or policy-gradient heads (DPO, PPO) do neither. The endpoints are 5 families × 2 seeds, so treat this as ~5 independent points.

### High-draw confidence intervals (16 draws per song; Δ vs Frozen, song-level 95% CI, sign-flip p)

| Policy | AIST F1@100 | AIST BAS | FineDance F1@100 | FineDance BAS |
|---|---|---|---|---|
| BC only | +0.003 [−0.012, +0.022], p = 0.82 | −0.004, p = 0.45 | **+0.015 [+0.007, +0.024], p = 0.006** | **+0.010 [+0.005, +0.014], p = 0.004** |
| PPO causal KL3 | +0.007 [−0.004, +0.018], p = 0.31 | −0.003, p = 0.45 | +0.004 [−0.009, +0.018], p = 0.59 | +0.002, p = 0.74 |
| DPO gated | +0.004 [−0.003, +0.010], p = 0.34 | −0.002, p = 0.56 | +0.006 [−0.008, +0.021], p = 0.47 | +0.005, p = 0.37 |
| DPO + curated | +0.001 [−0.008, +0.010], p = 0.83 | −0.004, p = 0.48 | +0.011 [−0.002, +0.024], p = 0.13 | **+0.008, p = 0.045** |
| AWR expanded | −0.003 [−0.010, +0.005], p = 0.55 | −0.005, p = 0.30 | **+0.014 [+0.002, +0.026], p = 0.056** | **+0.014 [+0.005, +0.023], p = 0.023** |
| DPO gated v2 (8 draws) | +0.005 [−0.008, +0.021], p = 0.63 | −0.003, p = 0.59 | — | — |

On AIST++, F1@50 is *below* Frozen for every policy (−0.004 to −0.013; BC −0.013, p = 0.09). The two-level (song × draw) bootstrap intervals in `q5_high_draw_cis.csv` are wider still. BC's FineDance F1@100 gain is the only result here that would survive a Bonferroni correction over the five policies.

![High-draw CIs](fig_q5_high_draw_cis.png)

*Files:* `q5_kl_by_endpoint.csv`, `q5_kl_by_beat_bin.csv`, `q5_kl_beat_curve.csv`, `q5_near_vs_off_beat_tests.csv`, `q5_high_draw_cis.csv`, `synthesis_endpoints.csv`, `synthesis_correlations.csv`.

---

## 6. What this changes in the synthesis (`reports/SYNTHESIS_AND_NEXT_STEPS.md`; not edited here)

| Earlier claim | Status after diagnostics |
|---|---|
| `dpo_gated` / `dpo_curated_demos` beat Frozen on AIST++ beat F1 | **Not supported** at 16 draws (+0.004 / +0.001, p ≥ 0.34). The locked panels were favourable draws. |
| They "close 40–50% of the gap to the human ceiling" | **Withdrawn.** Against chance-level F1, policies close ≤ 15% of the human phase-locking gap. Humans beat their null by +0.055 (105 clips); policies by ≤ +0.008. |
| The 133 ms tokenizer bounds timing precision | **Mostly no.** VQ shifts events by a median of 17 ms and costs −0.009 F1@100 over 105 clips (−0.022 on the 8 test songs). The binding limit is missing phase-locking. |
| DPO beats PPO; `dpo_gated_v2` collapsed via likelihood displacement | **Not supported.** All are within noise of each other and of Frozen. v2 shows no entropy loss and no likelihood displacement. DPO's only distinct property is the smallest, sparsest drift from π0. |
| Fine-tuning improved music-to-motion synchronization | **No evidence.** Swap and shift interventions have no detectable effect for any policy, Frozen included. |
| `awr_expanded` uniquely transfers to FineDance; `dpo_gated` drops there | **Revised.** `BC only` transfers as well as AWR; the `dpo_gated` drop does not replicate. FineDance gains track human-likelihood gain (ρ = −0.76). |
| Token entropy ↑ while `speed_distance` ↓ | **Mostly sampling noise.** At 8 draws per start no diversity metric drops significantly. BC alone narrows between-draw energy (~−10%) while keeping choreographic shape. |
| Seed and sampling-seed noise is large | **Confirmed, and larger than thought.** Frozen moves by 0.017 on FineDance between the locked panel and the 16-draw panel. Decision-relevant contrasts need ≥ 16 draws per song and CRN pairing. |

---

## 7. Limitations

* **Few units.** 8 test songs and 12 FineDance tracks. Human phase-locking on the 8 test songs alone is not significant (p = 0.30); the powered human estimate comes from the 105 adaptation clips, which are different songs. More songs would buy far more power than more draws.
* **Coarse metric.** F1@100 against a binary beat track is a weak musicality measure: chance level is about 0.40 at ~1.75 events/s against ~2 beats/s. The phase null and the interventions expose that, but they cannot replace richer musicality metrics (onset/energy coupling, human ratings).
* **Few perturbation draws.** Music interventions used 4 draws per start, and KL was logged only on matched rollouts. The curve-alignment test is underpowered: every bootstrap interval spans almost the whole lag window.
* **Feature mismatch on mJB3.** Librosa locks to the off-beat there; the "Librosa beats" cells include that song unchanged.
* **Few independent points.** The cross-endpoint correlations rest on 5 families × 2 seeds.
* **Different draws from the locked tables.** CRN draws differ from the locked multinomial draws, so values are fresh estimates, not re-scorings. The pipeline itself was verified bit-exact on the locked Frozen panel (48/48).

---

## 8. Compute ledger and reproduction

| Run | Scope | Worker seconds | Modal compute (USD) |
|---|---|---:|---:|
| Local CPU | Oracle (Q1), locked scoring nulls, Librosa re-extraction, CPU smoke, diversity decoding, analysis | — | $0.00 |
| `diag_smoke-20261130T082918Z` | Frozen locked replay (48/48 bit-exact) + `dpo_gated-42` CRN batch | 293 | $0.061 |
| `diag_v1-20261130T083338Z` | 13 endpoints: Frozen; BC, PPO, DPO, curated, AWR (×2 seeds), with matched / shifted / swapped / Librosa reserved-test runs and FineDance; v2 (×2) matched | 8,204 | $1.706 |
| **Total** | | **8,497** | **$1.767** (budget $2.50) |

The reproduction commands below are run from the project root. They all use the same environment prefix:

```sh
ENV="/Users/zhengfeili/opt/anaconda3/bin/conda run --no-capture-output -n 10703"
```

```sh
# CPU: Q1 oracle, zero-GPU scoring nulls, Q3 Librosa re-extraction
$ENV /bin/zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.diag_oracle"
$ENV /bin/zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.diag_nulls_cpu"
$ENV /bin/zsh -c "PYTHONPATH=.cache/pydeps:.cache/bc_audio NUMBA_CACHE_DIR=.cache/bc_numba python -m scripts.diag_librosa_features"
```

```sh
# Frozen evaluation plan (hashes every checkpoint) and Modal T4 runs
$ENV /bin/zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.diag_plan --tag smoke --smoke"
$ENV modal run -m infra.modal_diag --plan runs/diagnostics/plans/plan_smoke.json --max-budget-usd 0.3
$ENV /bin/zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.diag_plan --tag v1"
$ENV modal run -m infra.modal_diag --plan runs/diagnostics/plans/plan_v1.json --max-budget-usd 3.0
```

```sh
# CPU: Q4 decoding + kinematic features, then all analyses, CSVs and figures
$ENV /bin/zsh -c "PYTHONPATH=.cache/pydeps:. python -m scripts.diag_diversity runs/diagnostics/diag_v1-20261130T083338Z"
$ENV /bin/zsh -c "MPLBACKEND=Agg MPLCONFIGDIR=.cache/mpl PYTHONPATH=.cache/pydeps:. python -m scripts.diag_analyze runs/diagnostics/diag_v1-20261130T083338Z"
```

Code: `scripts/diag_common.py`, `diag_oracle.py`, `diag_nulls_cpu.py`, `diag_librosa_features.py`, `diag_plan.py`, `diag_eval.py` (GPU worker), `diag_diversity.py`, `diag_analyze.py`, `infra/modal_diag.py`.

Isolation: all new files live under `scripts/diag_*`, `infra/modal_diag.py`, `runs/diagnostics/` and `reports/diagnostics/`. Earlier checkpoints, configs, runs and reports were only read; checkpoint hashes are re-verified in each worker. Machine-readable results for every number above are in `summary.json`.
