# Expert Iteration for Bailando++: distilling Causal SMC-8 into a single-pass N=1 policy (gpt_head vs music_trans + gpt_base LoRA)

**Summary.**
* **Teacher.** We generated 228 SMC-8 dances on the 38 disjoint training songs with the locked operator from `configs/tts_locked.json`. The buffer is genuinely phase-locked: F1@100 is 0.632, against a phase null of 0.402, a gain of +0.230. Every song beats its null (38/38), and so do 227/228 trajectories.
* **Students learn the teacher, and phase-lock on the training songs.** The single-pass N=1 students fit this buffer almost perfectly: train NLL falls 0.75 → 0.15 nats/step, with 99% next-token accuracy. On those same training songs, rendered with fresh noise, the SFT students do phase-lock: +0.050 F1@100 above the phase null (seed 42, p ≤ 0.023). The locking is causal: a +250 ms music delay removes it (difference-in-differences vs Frozen +0.066 to +0.073).
* **None of it transfers to unseen music.** On the AIST++ reserved test, every ExIt arm sits at its phase null (−0.008 to +0.008) and does not respond to swapped or delayed music. On FineDance-12, SFT-head seed 42 gained +0.022 F1@100 (p = 0.03), but seed 43 did not replicate it (−0.004).
* **The architectural question (RQ2) has a clean answer: representation was not the bottleneck.** Unfreezing `music_trans` and adding LoRA to `gpt_base` gives *the same* in-distribution phase-locking as `gpt_head` alone (+0.051 vs +0.050) and the same null transfer. The earlier RL failures were therefore not caused by a frozen trunk that cannot read beat phase. A `gpt_head`-only student reads beat phase well enough to lock to music it has seen. What fails is generalising that skill from 38 songs to new ones.
* **DPO vs SFT (RQ3).** Contrastive DPO+KL (SMC-8 winner vs Frozen N=1 loser) adds nothing. At the validation-selected settings it barely moves π0 (0.47–0.62 nats KL per sequence), and it phase-locks nowhere, not even on the training songs.

**Spend and replication caveats.**
* **Over budget.** Modal compute was **$5.19**, which is **$0.19 over the $5.00 cap**. A launcher ledger bug hid about $1.3 of finished jobs; when the per-job logs exposed it, I stopped the last two evaluation apps (§8).
* **Seed 43 is incomplete.** The seed-43 replication is complete for SFT-head, AIST++ only for DPO-head, and missing for the two music+LoRA arms. Every music+LoRA number is a single training seed.

---

## 0. Protocol and what is comparable to earlier reports

| | This study |
|---|---|
| Training data | Only the 38 Track B expanded songs (`configs/track_b_expanded_split.json`). Verified in code (`exit_common.training_songs`) to be disjoint from the 4 validation songs, the 8 reserved-test songs and FineDance-12. |
| Teacher | Locked SMC-8 (`K=8, H=5, η=60`, lookahead margin 40, ESS-gated), run through `scripts/tts_search.run_method` *unchanged*. The only addition is a wrapper on `tts_search._tag` that also returns the selected tokens. Settings: 2 starts × 3 disjoint runs → 228 dances, 34,200 (state, action) pairs. Matched Frozen N=1 rollout on every (song, start, run) slot. |
| Students | Bailando++ policy, single pass, N=1 (0.67 s per 20 s dance on a T4, same as Frozen). `head`: only `gpt_head` trains (43.3 M parameters). `repr`: `gpt_head` + full `music_trans` + zero-init rank-8 LoRA (α = 16) on all 36 Linear layers of the 6 `gpt_base` blocks (attn q/k/v/proj, MLP fc1/fc2; 0.66 M LoRA parameters; 70.2 M trainable). The VQ-VAE decoder, `critic_net` and every frozen base weight are fingerprint-checked after every epoch. |
| Objectives | **ExIt-SFT+KL**: −log πθ(a\*\|s) + β·KL(π0‖πθ) on SMC-8 winner states. **ExIt-DPO+KL**: −log σ(β_DPO Δ) + 0.15·NLL(winner) + β·KL(π0‖πθ) on winner and loser states. Δ is the per-step-mean log-ratio margin between the SMC-8 winner and the Frozen N=1 loser on the same slot; the gradient is the exact two-pass chain rule, as in Track B. π0 log-probs come from a frozen cache of full 512-way distributions (456 trajectories × 150 steps × 2 branches), so Forward-KL stays exact when `music_trans` / `gpt_base` move. |
| Evaluation | The diagnostics CRN protocol unchanged: Gumbel-max noise keyed by (`diag-v1`, panel, song, start, draw). Draws: 16/song (2 starts × 8) on reserved_test and FineDance-12; 8/song for the +250 ms shift and the swapped-song derangement. Statistics: song-level paired bootstrap (20,000 resamples), exact sign-flip p-values, plus a two-level bootstrap (`main_contrasts.csv`, `hier_ci_*`). New: an **in-distribution diagnostic** on 8 of the 38 training songs (one per genre, fresh CRN noise; 8 draws/song matched, 4 draws/song at +250 ms). |
| Frozen arm | The stored `runs/diagnostics/diag_v1-*/frozen` CRN rollouts. My worker reproduces them **bit-exactly**: 8/8 + 4/4 code hashes on the T4, 16/16 + 2/2 on CPU. Phase null comes from the stored GPU motion events (exact). Alt-F1 comes from a CPU re-decode, which reproduces the GPU F1@100 exactly on all 448 rollouts. |

Every Frozen number below therefore equals `reports/diagnostics/REPORT.md` (AIST++ F1@100 0.4072, FineDance 0.3781), and every policy contrast is CRN-paired with it.

## 1. Stage 2 exactness checks (CPU, then the Modal T4 with legacy PyTorch 1.6.0+cu101)

All 23 checks pass on both devices (`cpu_verification.json`, `gpu_verification.json`):

| Check | CPU | T4 |
|---|---:|---:|
| Teacher-forced log-probs = released autoregressive rollout log-probs (Frozen) | 0.0 | 0.0 |
| … for a randomly perturbed `music_trans` + LoRA + head student, and for the frozen reference | 0.0 / 0.0 | 0.0 / 0.0 |
| Zero-init LoRA identity (logits vs Frozen) | 0.0 | 0.0 |
| Float64 batched trainer forward = per-step teacher forcing (exact indexing of tokens and music windows) | 2.6e-13 | 3.1e-13 |
| Float32 batched forward vs the π0 cache (tokens with p > 1e-6; batch-shape rounding only) | 5.7e-5 | 8.0e-5 |
| Analytic ∂KL(π0‖πθ)/∂logits = πθ − π0 | 2e-17 | 7e-18 |
| Float64 central finite differences of the SFT+KL loss (head / music_trans / LoRA coordinates), relative error | 2.4e-7 / 1.4e-5 | 6.9e-8 / 6.7e-6 |
| Exact two-pass DPO gradient = direct autograd (relative) | 8e-16 / 1e-14 | 8e-15 / 2e-16 |
| Only intended parameters move after real optimizer steps (frozen base weights, reference copy, decoder, critic) | pass | pass |
| Endpoint save → load round trip (logits) | 0.0 | 0.0 |

Two implementation facts matter for anyone reusing this code:
* **No fp16 AMP.** It overflowed to NaN in this model's forward, so the scaler skipped every update and the weights stayed untouched. All training is fp32.
* **Float64 checks are truncated.** Float64 runs at about 1/32 speed on a T4, so those checks use 40 steps (12 for the direct-autograd DPO graph).

## 2. Stage 1: the expert buffer is clean and genuinely phase-locked

`buffer_audit_summary.csv` and `buffer_audit_contrasts.csv`. 38 songs × 2 starts × 3 runs; every dance re-decoded on CPU (the CPU F1 matches GPU within 0.008).

| 38 training songs | F1@100 | F1@50 | BAS | Alt end-effector F1\* | Phase null | **F1 − null** | RMS jerk | Stationary | Events/s | Duplicates | log π0 per step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SMC-8 winner (teacher) | **0.632** | 0.382 | 0.389 | 0.583 | 0.402 | **+0.230** (38/38 songs, 227/228 dances) | 401 | 0.005 | 1.87 | 0 | −0.645 |
| Frozen N=1 (same slots) | 0.387 | 0.218 | 0.228 | 0.441 | 0.389 | −0.003 (18/38) | 396 | 0.007 | 1.79 | 0 | −0.584 |
| SMC − Frozen (song-level) | +0.246 [+0.225, +0.266] | +0.164 | +0.161 | +0.143 | +0.013 | +0.233 [+0.214, +0.253], 38/38 | +5 (n.s.) | −0.002 (n.s.) | +0.08 | | −0.062 [−0.096, −0.027] |

\* held out from the verifier.

How to read this:
* **The gain is real phase-locking, not event inflation.** The SMC gain is 95% phase (the null rises by only +0.013), and it transfers to the held-out detector.
* **Quality is unchanged.** Jerk and stationary fraction match Frozen.
* **The target is close to π0.** SMC tokens are only 0.06 nats/step less likely under π0 than π0's own samples. Distillation does not have to leave the model's support.

## 3. Stage 3: validation screen (seed 42, 4 AIST++ validation songs) and the locked 2×2

Pre-registered rule (`configs/exit_screen.json`): per family, pick the (config, epoch) with the highest validation F1@100 − phase null, subject to stationary ≤ 0.02, jerk ≤ 1.15 × Frozen, and 0 duplicates; break ties by Δ_shift250.

Budget forced two changes:
* **Fewer draws:** 8 CRN draws/song (not 16) for matched music, 4 for the shift.
* **One DPO epoch:** DPO was screened at 1 epoch, since one DPO epoch costs about 2.7 SFT epochs of compute.

Full table: `screen_validation.csv`.

| Family | Configs (lr_head / lr_music_trans / lr_lora, β_KL) | Validation F1 − null by epoch (Frozen −0.011 on the same slots) | Selected | KL(π0‖πθ)/step on val rollouts | Train NLL at end |
|---|---|---|---|---:|---:|
| SFT head | a: 3e-5, β 0.1 · b: 1e-4, β 0.02 | a: −0.015 / −0.013 / −0.032 · b: +0.005 / −0.001 / **+0.006** | b, epoch 3 | 0.18 | 0.15 |
| SFT music+LoRA | a: 3e-5 / 1e-5 / 3e-4, β 0.1 · b: 1e-4 / 3e-5 / 1e-3, β 0.02 | a: −0.006 / −0.004 / −0.013 · b: +0.010 / +0.000 / **+0.017** | b, epoch 3 | 0.30 | 0.16 |
| DPO head | a: 3e-5, β_KL 0.3 · b: 1e-4, β_KL 0.1 (β_DPO = 5, w_nll = 0.15) | a: **+0.013** · b: −0.000 | a, epoch 1 | 0.003 | — |
| DPO music+LoRA | as above with music_trans / LoRA LRs | a: **+0.015** · b: −0.003 | a, epoch 1 | 0.005 | — |

Two observations from the screen:
* **Selection was noise.** Every validation gain is within about ±0.03 of Frozen, the noise level of 32 rollouts. The selection rule picked the noise maximum, as it must.
* **DPO barely learned.** At 1 epoch its pair accuracy on unseen groups was 0.48–0.56, with margin ≈ 0.

The locked configs were retrained with seed 43; seed 42 is the selected screen checkpoint.

**Round 2 was not run.** Its precondition was validation F1 − null > +0.03 for some Round-1 arm, and none met it. The budget was also exhausted.

## 4. Stage 4 locked results (16 CRN draws/song; seed 42, the complete 2×2)

`main_table.csv`; per-seed values in `main_by_seed.csv` and `seed43/`.

| AIST++ reserved test (8 songs) | F1@100 | F1@50 | BAS | Alt-F1\* | Phase null | **F1 − null** | RMS jerk | Stationary | Root travel | Dups |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen N=1 | 0.4072 | 0.2283 | 0.2245 | 0.4848 | 0.4050 | +0.002 | 376 | 0.0055 | 8.73 | 0 |
| ExIt-SFT+KL, head | 0.3986 | 0.2139 | 0.2141 | 0.4671 | 0.4063 | −0.008 | 373 | 0.0109 | 8.49 | 0 |
| ExIt-SFT+KL, music+LoRA | 0.4001 | 0.2251 | 0.2221 | 0.4711 | 0.4033 | −0.003 | 372 | 0.0260 | 8.52 | 0 |
| ExIt-DPO+KL, head | 0.4125 | 0.2218 | 0.2211 | 0.4826 | 0.4043 | +0.008 | 373 | 0.0096 | 8.95 | 0 |
| ExIt-DPO+KL, music+LoRA | 0.3985 | 0.2180 | 0.2157 | 0.4718 | 0.4015 | −0.003 | 378 | 0.0101 | 8.86 | 0 |
| *Seed 43 (replication):* SFT head / DPO head | 0.4035 / 0.4171 | | | 0.4745 / 0.4814 | 0.4055 / 0.4094 | −0.002 / +0.008 | 389 / 374 | 0.0185 / 0.0071 | | 0 / 0 |
| *Reference:* Frozen SMC-8 (`reports/test_time_search`, 3 runs) | 0.632 | 0.364 | 0.364 | 0.615 | — | — | 370 | 0.011 | 8.90 | 0 |

| FineDance-12 (zero-shot) | F1@100 | F1@50 | BAS | Alt-F1\* | Phase null | **F1 − null** | RMS jerk | Stationary |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen N=1 | 0.3781 | 0.2024 | 0.2039 | 0.4458 | 0.3796 | −0.002 | 427 | 0.0033 |
| ExIt-SFT+KL, head (seed 42) | **0.4005** | 0.2162 | 0.2156 | 0.4615 | 0.3796 | **+0.021** (p = 0.004, 11/12) | 426 | 0.0005 |
| ExIt-SFT+KL, head (seed 43) | 0.3741 | | 0.1982 | 0.4526 | 0.3775 | −0.003 | 434 | 0.0054 |
| ExIt-SFT+KL, music+LoRA | 0.3818 | 0.2035 | 0.2073 | 0.4502 | 0.3806 | +0.001 | 424 | 0.0059 |
| ExIt-DPO+KL, head | 0.3767 | 0.2061 | 0.2075 | 0.4457 | 0.3805 | −0.004 | 431 | 0.0018 |
| ExIt-DPO+KL, music+LoRA | 0.3839 | 0.2110 | 0.2112 | 0.4518 | 0.3806 | +0.003 | 435 | 0.0028 |
| *Reference:* Frozen SMC-8 | 0.649 | 0.386 | 0.386 | 0.602 | — | — | 438 | 0.000 |

![F1 vs phase null](fig_f1_vs_phase_null.png)

**Contrasts vs Frozen** (song-level 95% CI, sign-flip p; `main_contrasts.csv`).
* **AIST++:** no arm differs from Frozen on F1@100, BAS or F1 − null; every p ≥ 0.27. The SFT arms are slightly *below* Frozen on the held-out detector (alt-F1 −0.018, p = 0.09, head; −0.014, p = 0.27, music+LoRA).
* **FineDance:** only SFT-head seed 42 is positive (F1@100 +0.022 [+0.006, +0.039], p = 0.031; alt-F1 +0.016, p = 0.029). Seed 43 gives −0.004 [−0.024, +0.017], so the seed mean is +0.009: not robust. The FineDance 2×2 interaction (+0.027, p = 0.008) is driven entirely by that one seed.

## 5. The key diagnostic: phase-locking on the training songs vs unseen songs

`train_songs_diag.csv`, `train_songs_contrasts.csv`. 8 of the 38 training songs (one per genre), fresh CRN noise.

| Training songs (seen music) | F1@100 matched | Phase null | **F1 − null** | F1 at +250 ms | **Δ_shift = matched − shifted** | DiD vs Frozen (shift) |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 0.386 | 0.385 | +0.001 (p = 0.97) | 0.398 | −0.009 (p = 0.70) | — |
| SFT head (seed 42) | 0.438 | 0.388 | **+0.050** [+0.022, +0.081], p = 0.023, 7/8 | 0.380 | **+0.057** [+0.017, +0.092], p = 0.039 | +0.066 [+0.002, +0.117], p = 0.078 |
| SFT head (seed 43) | | | +0.023 [p = 0.055, 7/8] | *not run (stopped)* | | |
| SFT music+LoRA (seed 42) | 0.453 | 0.402 | **+0.051** [+0.035, +0.067], p = 0.008, 8/8 | 0.387 | **+0.063** [+0.019, +0.109], p = 0.055 | +0.073 [+0.027, +0.119], p = 0.039 |
| DPO head (seed 42) | 0.378 | 0.387 | −0.009 (p = 0.21) | 0.419 | −0.047 (p = 0.08) | −0.038 (p = 0.40) |
| DPO music+LoRA (seed 42) | 0.380 | 0.385 | −0.004 (p = 0.66) | 0.401 | −0.026 (p = 0.09) | −0.017 (p = 0.54) |
| SMC-8 teacher (buffer, 38 songs) | 0.632 | 0.402 | +0.230 | — | — | — |

![Generalization gap](fig_generalization_gap.png)

**Causal music interventions on the unseen AIST++ test songs** (`causal_music.csv`, `causal_contrasts.csv`; 8 draws/song). Every Δ is consistent with zero:

| | Frozen | SFT head | SFT music+LoRA | DPO head | DPO music+LoRA |
|---|---:|---:|---:|---:|---:|
| Δ_swap = F1(matched) − F1(swapped) | +0.001 (p = 0.98) | −0.008 (0.77) | +0.020 (0.38) | +0.010 (0.77) | +0.004 (0.87) |
| Δ_+250ms | +0.001 (0.93) | −0.016 (0.38) | +0.010 (0.69) | +0.009 (0.26) | −0.004 (0.77) |
| DiD vs Frozen (+250 ms) | — | −0.017 (0.38) | +0.009 (0.75) | +0.008 (0.70) | −0.005 (0.73) |

Seed 43: SFT-head Δ_+250 = −0.011 (p = 0.47); DPO-head +0.017 (p = 0.20).

![Causal music](fig_causal_music.png)

## 6. Answers to the research questions

**RQ1: Can single-pass N=1 learning amortize SMC-8's phase-locking?**
*Only on music it has been trained on.*
* **On training songs:** ExIt-SFT recovers about 22% of the teacher's gain (+0.050 of +0.230; seed 43 head +0.023, about 10%). That gain is causally tied to the music: delaying the music by 250 ms removes it.
* **On unseen music:** the recovered fraction is ≈ 0%. AIST++ reserved test F1 − null is −0.008 / −0.003, with Δ_music ≈ 0. FineDance is a seed-42-only +0.021 that seed 43 did not reproduce.
* **How the student learned it:** it learned the buffer, not the skill. Train NLL fell to 0.15 nats/step with 99% next-token accuracy, and KL(π0‖πθ) on buffer states reached 1.8 nats/step. With 38 songs × 6 dances, the cheapest solution is song-specific music→motion associations.

**RQ2: Optimization or representation?**
*Not representation, at least not in the sense the hypothesis needed.*
* **Same in-distribution result.** `gpt_head` alone and `music_trans` + `gpt_base` LoRA + `gpt_head` reach statistically identical in-distribution phase-locking: +0.050 vs +0.051, with Δ_shift +0.057 vs +0.063.
* **Same null transfer.** On AIST++, music+LoRA − head is +0.004 [−0.028, +0.035] in F1 − null. On FineDance it is −0.020 (p = 0.04, against seed-42 head's lucky +0.021).
* **What this rules in and out.** A frozen trunk does not stop the head from reading beat phase: the head-only student locks to seen music, causally. With a clean, phase-locked teacher and a low-variance supervised signal, the old RL failure mode is therefore not a capacity limit of `gpt_head` on frozen features. The binding constraint is **generalization across songs** from a 38-song buffer. Neither architecture nor optimization fixes that; it needs more songs or a beat-relative inductive bias.
* **Caveat.** The music+LoRA arm is one training seed.

**RQ3: SFT+KL vs contrastive DPO+KL.**
*DPO adds nothing here.*
* **It barely moves.** At the validation-selected settings (β_DPO = 5, w_nll = 0.15, β_KL = 0.3, 1 epoch), DPO moves π0 by only 0.47–0.62 nats per 150-step sequence, about 50–80× less than SFT.
* **It phase-locks nowhere.** No gain on training songs (−0.009 / −0.004) and none on test.
* **Its contrast doesn't generalize.** On *unseen* (song, start) groups during training, the winner-over-loser margin stayed at ≈ 0 (pair accuracy 0.48–0.56). Sequence-level preferences between two whole dances did not generalize even across training groups.
* **The more aggressive config was worse.** It (b: lr 1e-4, β_KL 0.1) had a negative held-out margin and no validation gain.
* **Diversity:** DPO is closest to Frozen on every diversity metric (§7). Its OOD FineDance result is +0.004 / +0.006 over Frozen, n.s.

## 7. Mechanism, diversity and human likelihood

`kl_anatomy.csv`, `kl_anatomy_by_endpoint.csv`, `kl_near_off_tests.csv`, `diversity*.csv`, `fig_kl_beat_curve.png`.

| Seed 42, reserved test | KL(π0‖πθ) per sequence | Upper-body share | Top-5%-steps share | ΔH per step | Argmax agreement | **Near-beat / off-beat KL** | **Δ held-out human NLL** (8.05 nats/step baseline) |
|---|---:|---:|---:|---:|---:|---:|---:|
| SFT head | 27.3 | 47% | 46% | +0.011 | 92.2% | **0.89** (log ratio −0.21, p = 0.031, 2/8 songs) | **−0.30** (−3.7%) |
| SFT music+LoRA | 40.4 | 47% | 44% | +0.012 | 90.4% | **0.90** (−0.13, p = 0.023, 1/8) | **−0.23** (−2.9%) |
| DPO head | 0.47 | 51% | 44% | −0.001 | 98.9% | 0.96 (−0.08, p = 0.09) | +0.017 |
| DPO music+LoRA | 0.62 | 50% | 45% | −0.001 | 98.7% | 0.94 (−0.11, p = 0.016) | +0.013 |
| *Seed 43:* SFT head / DPO head | 27.6 / 0.38 | | | | 91.9% / 99.0% | 1.00 (p = 0.73) / 0.98 (p = 0.36) | −0.33 / +0.016 |
| *Diagnostics reference:* dpo_gated / AWR expanded / BC only | 0.23 / 2.66 / 0.65 | | | | 99.3 / 97.5 / 98.8% | 0.93 / 1.05 / 1.09 | −0.02 / −0.90 / −0.45 |

![KL beat curve](fig_kl_beat_curve.png)

* **Unfreezing did not concentrate edits at beats.** The ExIt students moved 10–175× further from π0 than any earlier policy. Yet on unseen songs their edits are spread uniformly in time, or are even slightly *depleted* near beats (near/off < 1, p ≈ 0.02–0.03 at seed 42; 1.00 at seed 43). Unfreezing `music_trans` + LoRA did not concentrate edits near beats. On new music the students rewrite the dance everywhere, not just the beat-timed moves.
* **SMC distillation makes the policy more human-like.** Held-out human-dance NLL falls by 0.23–0.33 nats/step, a "human likelihood" gain on par with BC only (−0.45) at a fraction of AWR's drift. This fits the diagnostics finding that FineDance gains track human-likelihood gains. It also suggests the seed-42 FineDance bump could be real but small; with two seeds it is not resolved.
* **Diversity does not collapse** (8 draws per prompt, % of Frozen; all p ≥ 0.13):

  | | speed distance | pose L2 | Dist_k | Dist_g |
  |---|---:|---:|---:|---:|
  | SFT head | 95% | 103% | 96% | 111% |
  | SFT music+LoRA | 96% | 103% | 99% | 121% |
  | DPO head | 97% | 100% | 103% | 98% |
  | DPO music+LoRA | 98% | 100% | 104% | 97% |

  0 duplicate pairs in every arm.
* **Quality:** jerk is unchanged (all |Δ| < 8, n.s.). The one thing to watch is stationary fraction: SFT music+LoRA reaches 0.026 on AIST++ vs 0.0055 for Frozen (+0.021 [+0.001, +0.047], p = 0.22), still under the 0.03 guardrail.

## 8. Videos for human review

Side by side with synchronized audio, start 0, draw 0: **Frozen N=1 | ExIt-SFT head-only N=1 | ExIt-SFT music+LoRA N=1 | Frozen SMC-8 (search)**. The three N=1 panels share the same Gumbel noise; the SMC-8 panel is the locked test-time-search output.
* [mHO2_exit_comparison.mp4](mHO2_exit_comparison.mp4) (House)
* [mJB0_exit_comparison.mp4](mJB0_exit_comparison.mp4) (Ballet Jazz)
* [mJB3_exit_comparison.mp4](mJB3_exit_comparison.mp4) (Ballet Jazz)
* [fd_012_exit_comparison.mp4](fd_012_exit_comparison.mp4) (FineDance, zero-shot)

Provenance (endpoint, code sha256, audio sha256) is in `rendered_videos.json`. Spot-checked stills show distinct, plausible full-body poses in all four panels. Per-clip F1 is printed in each panel label. These are single draws: on mJB0, for example, the head-only draw happens to score 0.64. Judge beat feel by watching, not by one clip's F1.

## 9. Compute ledger and the budget overrun

`compute_ledger.csv`, from `modal billing report` per app (authoritative; includes container start-up):

| Stage | USD |
|---|---:|
| Smoke runs and GPU verification. Six apps: fp64 too slow → stopped; float64 DPO-graph OOM; check-7 index bug; AMP → NaN discovered; fp32 throughput; final GPU verify, all pass | 0.345 |
| Stage 1 buffer (228 SMC-8 + 228 N=1 + π0 cache; 2,977 s) | 0.620 |
| Frozen validation baseline | 0.043 |
| Stage 3 validation screen (8 runs) | 2.126 |
| Locked seed-43 training (4 runs) | 0.940 |
| Stage 4 evaluation, seed 42 (4 endpoints) + Frozen training-song diagnostic | 0.723 |
| Stage 4 evaluation, seed 43, stopped early: head arms partial, music+LoRA arms no output | 0.388 |
| **Total** | **$5.185** (cap $5.00, **over by $0.19**) |

**Why it went over.** `infra/modal_exit.py` keyed its ledger entries by `run_id:mode`. Concurrent launches that shared a run_id (head/repr screen halves, head/repr locked training, Frozen/endpoint evals) overwrote each other, so the running ledger showed $3.46 when the true spend was about $4.74. On that basis I launched the seed-43 evals (about $0.7). When the per-job log lines showed the real total, I stopped both seed-43 eval apps at 13:49:39 UTC and kept what they had already committed:
* SFT-head seed 43: every condition except `tr_shift250`.
* DPO-head seed 43: the AIST++ conditions.

The launcher now writes a unique key and file per launch, and the ledger was rebuilt from Modal's billing report (`runs/expert_iteration/ledger.json`). Separately, two budget-driven choices shaped the design: no fp16 AMP (it produced NaN), and a smaller screen (8 validation draws/song, 1 DPO epoch).

## 10. Limitations

1. **Seeds.**
   * The music+LoRA arms have one training seed; seed 43 was trained but never evaluated.
   * Seed 43 for the head arms is partial.
   * Training seeds only change data order and the LoRA A initialization. All arms share one 228-dance buffer, so seed variance understates buffer variance.
2. **Small panels.** 8 AIST++ songs, 12 FineDance tracks, 4 validation songs and 8 training-song probes. The in-distribution effect is clear at seed 42 (p = 0.008–0.04), but it rests on 8 songs.
3. **Underpowered screen.** 8 draws × 4 songs; the selected (config, epoch) pairs are effectively noise-picked among near-identical validation results. A different selection would not have changed the qualitative picture: no screened config showed validation F1 − null above +0.017.
4. **DPO got little compute.** One epoch of 76 updates at the conservative selected config. A longer or larger-β DPO might move more, but the aggressive config (b) was not better.
5. **Memorization vs beat reading.** The training-song Δ_shift shows the students *use* the music causally on seen songs. It cannot tell a general beat-phase rule that failed to transfer apart from song-specific associations keyed on music content. The null transfer to 8 + 12 unseen songs, and the absence of beat-concentrated KL, favour the second reading.
6. **Single buffer.** No data-scaling curve: 38 songs, 6 dances each. The natural next experiment is more songs, for example the full AIST++ training split or FineDance training music. The question it answers is whether held-out phase-locking appears as the number of distinct songs grows; it is likely the decisive variable. Round-2 ExIt was not run (no arm met its +0.03 validation trigger).

## 11. Reproduction

```sh
ENV="/Users/zhengfeili/opt/anaconda3/bin/conda run --no-capture-output -n 10703"
# Stage 2 (CPU): toy buffer + all exactness checks
$ENV /bin/zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.exit_buffer configs/exit_buffer.json runs/expert_iteration/cpu_smoke/buffer --cpu --steps 40 --limit-songs 2 --runs 1"
$ENV /bin/zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.exit_verify --buffer runs/expert_iteration/cpu_smoke/buffer --cpu --out runs/expert_iteration/cpu_smoke/verify_cpu.json"
# GPU verify (T4, legacy torch 1.6) on a 2-song full-length smoke buffer
$ENV modal run -m infra.modal_exit --mode smoke_verify --run-id exit_smoke --timeout 900 --max-budget-usd 0.25
# Stage 1: SMC-8 buffer + Frozen N=1 + pi0 cache on the 38 training songs; audit on CPU
$ENV modal run -m infra.modal_exit --mode buffer --config configs/exit_buffer.json --run-id buffer_v1 --timeout 3000 --max-budget-usd 0.7
$ENV /bin/zsh -c "PYTHONPATH=.cache/pydeps:. python -m scripts.exit_audit runs/expert_iteration/buffer_v1/buffer"
# Stage 3: Frozen val baseline, screen, selection (writes configs/exit_locked.json), seed-43 training
$ENV modal run -m infra.modal_exit --mode eval --plan runs/expert_iteration/plans/plan_frozenval.json --run-id frozen_val --timeout 900 --max-budget-usd 0.25
$ENV modal run -m infra.modal_exit --mode train --config configs/exit_screen.json --arms sft_head_a,sft_head_b,dpo_head_a,dpo_head_b --seeds 42 --run-id screen_v1 --timeout 1500 --max-budget-usd 1.4
$ENV modal run -m infra.modal_exit --mode train --config configs/exit_screen.json --arms sft_repr_a,sft_repr_b,dpo_repr_a,dpo_repr_b --seeds 42 --run-id screen_v1 --timeout 2100 --max-budget-usd 1.9
$ENV /bin/zsh -c "PYTHONPATH=.cache/pydeps:. python -m scripts.exit_select runs/expert_iteration/screen_v1 runs/expert_iteration/frozen_val/frozen_val"
$ENV modal run -m infra.modal_exit --mode train --config configs/exit_locked.json --arms exit_sft_head,exit_dpo_head --seeds 43 --run-id locked_v1 --timeout 1300 --max-budget-usd 0.6 --extra "--skip-eval"
$ENV modal run -m infra.modal_exit --mode train --config configs/exit_locked.json --arms exit_sft_repr,exit_dpo_repr --seeds 43 --run-id locked_v1 --timeout 1900 --max-budget-usd 0.85 --extra "--skip-eval"
# Stage 4: plans (scripts.exit_plan), CRN evals, Frozen rows from diag_v1, diversity, analysis, videos
$ENV modal run -m infra.modal_exit --mode eval --plan runs/expert_iteration/plans/plan_locked42.json --run-id eval_v1 --timeout 1400 --max-budget-usd 1.3
$ENV /bin/zsh -c "PYTHONPATH=.cache/pydeps:. python -m scripts.exit_frozen_rows runs/expert_iteration/eval_v1"
$ENV /bin/zsh -c "PYTHONPATH=.cache/pydeps:. python -m scripts.diag_diversity runs/expert_iteration/eval_v1"
$ENV /bin/zsh -c "MPLBACKEND=Agg MPLCONFIGDIR=.cache/mpl PYTHONPATH=.cache/pydeps:. python -m scripts.exit_analyze runs/expert_iteration/eval_v1 --seeds 42"
$ENV /bin/zsh -c "MPLBACKEND=Agg MPLCONFIGDIR=.cache/mpl PYTHONPATH=.cache/pydeps:. python -m scripts.exit_analyze runs/expert_iteration/eval_v1 --seeds 43 --out seed43"
$ENV /bin/zsh -c "PATH=/opt/homebrew/bin:\$PATH PYTHONPATH=.cache/pydeps:. python -m scripts.exit_render --eval runs/expert_iteration/eval_v1 --head exit_sft_head-42 --repr exit_sft_repr-42 --output reports/expert_iteration"
```

**Isolation.** New files only:
* `scripts/exit_{common,buffer,verify,train,eval,plan,select,audit,frozen_rows,analyze,render}.py`
* `configs/exit_{buffer,screen,locked}.json`
* `infra/modal_exit.py`
* `runs/expert_iteration/`
* `reports/expert_iteration/`

Earlier code was imported read-only: `tts_search`, `track_b_train`, `diag_*`, `beat_metrics`, `render_midpoint_beat_clips`. Earlier runs were read only: the diagnostics Frozen rollouts and the TTS SMC-8 raw outputs. No existing script, config, run or report was modified, and nothing under `musicality_rl` was touched. Checkpoints live on the Modal volume (`runs/expert_iteration/{screen_v1,locked_v1}/*/endpoint_e*.pt`). Each one's sha256 and training metadata were verified and recorded at evaluation time.

**Artifacts:**
* Buffer audit: `buffer_audit*.csv/json`, `buffer_trajectories.csv`
* Screen: `screen_validation.csv`, `screen_selection.json`
* Main results: `main_table.csv`, `main_contrasts.csv`, `main_by_seed.csv`
* Music interventions and training-song diagnostic: `causal_*.csv`, `train_songs_*.csv`
* KL anatomy and diversity: `kl_*.csv`, `diversity*.csv`
* Seed-43 replication: `seed43/`
* Everything machine-readable: `summary.json`
* Verification and cost: `cpu_verification.json`, `gpu_verification.json`, `compute_ledger.csv`
* Figures and videos: `fig_*.png`, `*_exit_comparison.mp4`, `rendered_videos.json`
