# Test-Time Verifier-Guided Search for Bailando++: Best-of-N vs. Causal SMC Particle Steering

**With zero weight updates, sequential Monte Carlo (SMC) steering of Frozen Bailando++ by its own decoder and the Track B causal beat verifier raises locked F1@100 ms from `0.417` to `0.632` on AIST++ reserved_test and from `0.408` to `0.649` on unseen FineDance-12 at K = 8 particles. Every test song improves (8/8 and 12/12). Held-out F1@50 ms and an independent end-effector beat detector also improve, and across-run diversity does not collapse.** At a matched token budget, SMC-8 beats quality-gated Best-of-8 by `+0.114` (AIST++) and `+0.131` (FineDance) F1@100, and it beats Best-of-16 while using 32–39% less GPU time. Training-time RL (`dpo_gated`, `awr_expanded`, `BC only`) moved F1@100 by at most `+0.016` and did not replicate under a fresh sampling seed. Stacking `dpo_gated` under SMC-8 adds nothing (`−0.004` / `+0.004`, n.s.): search saturates what RL contributed. The open question is no longer *whether* the verifier can be satisfied. Search pushes F1@100 far above human dancers (`0.436` raw on these songs), so the open question is whether *humans want* hyper-synchronized dance. That needs perceptual evaluation (videos below).

All numbers: locked evaluation, 8 AIST++ `reserved_test` songs / 12 FineDance tracks × 2 fixed start-token pairs × **3 independent runs** (disjoint RNG streams), so 48 / 72 outputs per arm. Configuration was frozen on validation + training-side songs before any test panel was touched. Total Modal spend: **$3.34** (cap $4.50).

---

## 1. Methods

All search methods reuse the released Bailando++ policy (or a Track B `gpt_head` checkpoint), the frozen `SepVQVAER` decoder, and one verifier, without changing any of them.

**Verifier (pre-specified, `scripts/tts_search.py`).** Candidates are first filtered by Track B's multi-axis `passes_quality_gate` (jerk, stationary fraction, root travel, event rate vs. the candidate pool's medians). Survivors are ranked by `0.7·F1@100 + 0.3·BAS`. F1@50, F1@150, normalized_bin, an **alternative end-effector beat detector** (ankles/wrists/head, σ = 3 smoothing) and all diversity metrics are never seen by the verifier. They are the held-out checks.

**Best-of-N (BoN).** For each `(song, start, run)`, draw 16 independent rollouts and select with the gated verifier among the first N ∈ {1, 2, 4, 8, 16} (nested subsets). N = 1 is plain sampling, the matched baseline.

**SMC particle steering.** K particles advance autoregressively in lock-step. Every H tokens the prefixes are decoded and each particle's cumulative beat potential S_c is computed. Incremental importance weights are `w ∝ exp(η (S_c − S_{c−1}))`, and particles are resampled (systematic) when ESS < K/2. At the end, the full exact verifier picks the output (argmax, matched to BoN). A posterior draw from the final weights is also reported. Two potentials were compared:

* **Strict causal (zero leakage):** S_c scores only beats/events finalized before frontier `8n − 220` frames. This uses Track B's exact 198-frame decoder receptive field plus 22-frame smoothing delay. `prefix_causal_score` is verified identical to the cumulative sum of `track_b_rewards.causal_local_beat_rewards` (max error 1.5e−8, CPU and T4).
* **Lookahead twist:** the same score up to frontier `8n − margin` on the *provisional* prefix decode. Because the final step always scores the full sequence exactly, every potential telescopes to the same target `p(x)·exp(η S_final)`. Lookahead changes only how informative the intermediate weights are, not what SMC targets. Provisional-vs-final score correlation was measured on CPU: 0.960 at margin 0, 0.995 at margin 40–80, and exact at ≥ 120 frames.

**Why the lookahead matters (key mechanism).** The 220-frame causal delay is 27.5 tokens. With chunk H = 25, the exact-causal increment at checkpoint c is decided almost entirely by tokens generated *before checkpoint c−1*. Siblings duplicated at the previous resampling therefore receive near-identical weights, so steering always lags one chunk behind. The lookahead twist evaluates the chunk just generated.

**Diversity-aware SMC.** Lineage-preserving resampling (offspring cap ⌈K/4⌉) plus a repulsive RBF penalty on kinematic speed signatures of the newly finalized window (λ = 1, median-heuristic bandwidth).

**Exactness checks (`scripts/tts_verify_cpu.py`, run on CPU and on the Modal T4):**

* Stepper tokens are bit-identical to `collect_track_b` (1.0000 match), and chunked advancing equals one-shot advancing.
* Prefix decode leaves finalized frames unchanged (max |Δ| = 0.0 on T4).
* Systematic resampling is unbiased (max |E[count] − Kw| < 0.01 over 20k trials), and the offspring cap is respected.
* No frozen module fingerprint changed during any run.

## 2. Validation-first tuning (no test leakage)

Frozen only. Panels: the 4 AIST++ validation songs + the 8 `bc_pilot` adaptation songs (training-side, disjoint from val/test), × 2 starts × 3 runs. **Selection rule (written into `configs/tts_val.json` before round 2):** maximize mean(0.7·F1@100 + 0.3·BAS) over both panels, subject to jerk ≤ 1.1 × N=1 and stationary ≤ 0.01.

| Method (K = 8 unless BoN) | Selection objective | Val F1@100 | Adapt F1@100 | Val F1@50* | Adapt F1@50* | Val speed div | Adapt speed div | Mean ESS frac | Resample rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N=1 | 0.3279 | 0.3982 | 0.3633 | 0.1962 | 0.1910 | 2.167 | 1.756 | — | — |
| BoN-8 | 0.4256 | 0.4889 | 0.4848 | 0.2862 | 0.2697 | 1.734 | 1.756 | — | — |
| BoN-16 | 0.4626 | 0.5402 | 0.5186 | 0.3015 | 0.2898 | 1.718 | 1.414 | — | — |
| **`smc8_look40_ess_H5_eta60`** | **0.5541** | 0.6253 | 0.6288 | 0.3682 | 0.3936 | 1.523 | 1.719 | 0.60 | 0.32 |
| `smc8_look80_ess_H10_eta60` | 0.5444 | 0.6305 | 0.6112 | 0.3626 | 0.3545 | 2.016 | 1.542 | 0.54 | 0.46 |
| `smc8_look80_ess_H10_eta120` | 0.5349 | 0.6253 | 0.5965 | 0.3612 | 0.3481 | 1.598 | 2.101 | 0.47 | 0.59 |
| `smc8_look80_ess_H10` | 0.5197 | 0.6244 | 0.5567 | 0.3718 | 0.3157 | 1.757 | 1.784 | 0.66 | 0.21 |
| `smc8_look80_sys_H10` | 0.5139 | 0.5894 | 0.5716 | 0.3729 | 0.3458 | 1.601 | 1.507 | 0.78 | 1.00 |
| `smc8_look120_ess_H10_eta60` | 0.5014 | 0.5890 | 0.5612 | 0.3355 | 0.3104 | 1.831 | 1.629 | 0.58 | 0.38 |
| `smc8_look80_div_H10_eta60` | 0.4958 | 0.5631 | 0.5661 | 0.3272 | 0.3188 | 1.947 | 1.887 | 0.54 | 0.47 |
| `smc8_causal_sys_H25` | 0.4835 | 0.5628 | 0.5381 | 0.3369 | 0.3018 | 1.468 | 1.730 | 0.63 | 1.00 |
| `smc8_causal_ess_H10` | 0.4765 | 0.5322 | 0.5532 | 0.2954 | 0.3103 | 2.225 | 1.516 | 0.69 | 0.17 |
| `smc8_look80_div_H10` | 0.4754 | 0.5413 | 0.5423 | 0.3168 | 0.3050 | 1.852 | 1.959 | 0.67 | 0.21 |

**Locked:** `lookahead margin 40, H = 5, η = 60, ESS-gated` (`configs/tts_locked.json`). Three arms were carried to test unchanged: the locked SMC at K ∈ {4, 8, 16}; the diversity-aware variant at K = 8 with the same η/H/margin; and the strict-causal H = 25 systematic SMC-8 (the zero-leakage reference).

What tuning already showed:

* Lookahead > strict causal (+0.04–0.07 objective).
* ESS gating > always-resample.
* Larger η helped up to 60.
* The diversity-aware variant *lost* alignment without a consistent diversity gain.

## 3. Locked results

`*` = held out from the verifier. GPU s/output = amortized T4 seconds per generated dance including decode and scoring (BoN-N pro-rated from the 16-pool). Δ = song-level paired difference vs the matched Frozen N=1 with bootstrap 95% CI over songs and number of songs improved. dpo_gated / awr_expanded rows average training seeds 42 & 43. Training-time reference rows are copied from `reports/track_b/summary.json` (different sampling seed).

#### AIST++ reserved_test (8 songs)

| Method | Particles | GPU s/output | F1@100 ↑ | F1@50* ↑ | BAS ↑ | Alt-F1@100* ↑ | NormBin* ↑ | Speed div ↑ | Pose div ↑ | Jerk ↓ | Stationary ↓ | Root travel | ΔF1@100 vs Frozen N=1 [95% CI], wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen N=1 | 1 | 0.67 | 0.4166 | 0.2166 | 0.2176 | 0.4830 | 0.7821 | 1.571 | 0.263 | 378.5 | 0.0052 | 8.729 | — |
| Frozen BoN-2 | 2 | 1.34 | 0.4585 | 0.2325 | 0.2357 | 0.5151 | 0.7881 | 1.754 | 0.255 | 388.9 | 0.0055 | 9.512 | +0.0419 [+0.0292, +0.0595], 8/8 |
| Frozen BoN-4 | 4 | 2.68 | 0.4885 | 0.2626 | 0.2583 | 0.5182 | 0.7993 | 1.499 | 0.246 | 383.5 | 0.0030 | 9.346 | +0.0719 [+0.0517, +0.0903], 8/8 |
| **Frozen BoN-8** | 8 | 5.37 | 0.5180 | 0.2989 | 0.2884 | 0.5424 | 0.8036 | 1.331 | 0.251 | 379.9 | 0.0019 | 9.439 | +0.1013 [+0.0856, +0.1151], 8/8 |
| Frozen BoN-16 | 16 | 10.74 | 0.5477 | 0.3254 | 0.3124 | 0.5500 | 0.8086 | 1.659 | 0.245 | 369.4 | 0.0009 | 9.619 | +0.1310 [+0.1109, +0.1517], 8/8 |
| Frozen SMC-4 | 4 | 3.44 | 0.5403 | 0.2958 | 0.2972 | 0.5463 | 0.8072 | 1.774 | 0.245 | 371.1 | 0.0056 | 8.724 | +0.1236 [+0.0959, +0.1481], 8/8 |
| **Frozen SMC-8** | 8 | 7.34 | 0.6320 | 0.3639 | 0.3635 | 0.6150 | 0.8268 | 2.182 | 0.242 | 370.4 | 0.0113 | 8.895 | +0.2154 [+0.1805, +0.2501], 8/8 |
| Frozen SMC-16 | 16 | 14.96 | 0.6859 | 0.4137 | 0.4007 | 0.6412 | 0.8369 | 1.466 | 0.252 | 378.5 | 0.0086 | 8.909 | +0.2693 [+0.2314, +0.3071], 8/8 |
| Frozen SMC-8 posterior draw | 8 | 7.34 | 0.6237 | 0.3594 | 0.3633 | 0.6141 | 0.8272 | 2.061 | 0.237 | 360.7 | 0.0122 | 8.958 | +0.2071 [+0.1742, +0.2366], 8/8 |
| Frozen SMC-8 diversity-aware | 8 | 7.81 | 0.5911 | 0.3411 | 0.3308 | 0.5797 | 0.8147 | 1.632 | 0.271 | 398.6 | 0.0035 | 8.897 | +0.1744 [+0.1383, +0.2071], 8/8 |
| Frozen SMC-8 strict-causal (H=25) | 8 | 6.25 | 0.5667 | 0.3114 | 0.3131 | 0.5758 | 0.8087 | 2.074 | 0.246 | 386.4 | 0.0000 | 9.237 | +0.1501 [+0.1262, +0.1707], 8/8 |
| dpo_gated N=1 | 1 | 0.74 | 0.4049 | 0.2186 | 0.2194 | 0.4844 | 0.7852 | 1.707 | 0.259 | 366.0 | 0.0159 | 8.474 | -0.0117 [-0.0278, +0.0034], 2/8 |
| dpo_gated BoN-4 | 4 | 2.97 | 0.4670 | 0.2602 | 0.2542 | 0.5083 | 0.7964 | 1.568 | 0.256 | 372.8 | 0.0008 | 8.855 | +0.0503 [+0.0306, +0.0718], 8/8 |
| dpo_gated BoN-8 | 8 | 5.94 | 0.5095 | 0.2862 | 0.2828 | 0.5362 | 0.8023 | 1.606 | 0.253 | 372.2 | 0.0017 | 9.002 | +0.0929 [+0.0728, +0.1099], 8/8 |
| dpo_gated SMC-4 | 4 | 3.69 | 0.5687 | 0.3233 | 0.3229 | 0.5659 | 0.8144 | 1.700 | 0.245 | 375.9 | 0.0043 | 8.846 | +0.1520 [+0.1336, +0.1705], 8/8 |
| dpo_gated SMC-8 | 8 | 7.99 | 0.6279 | 0.3744 | 0.3662 | 0.6006 | 0.8275 | 1.558 | 0.244 | 366.4 | 0.0083 | 9.138 | +0.2112 [+0.1797, +0.2397], 8/8 |
| awr_expanded N=1 | 1 | 0.66 | 0.4040 | 0.2188 | 0.2175 | 0.4808 | 0.7840 | 1.707 | 0.243 | 355.9 | 0.0191 | 8.571 | -0.0127 [-0.0457, +0.0314], 2/8 |
| awr_expanded BoN-4 | 4 | 2.63 | 0.4774 | 0.2626 | 0.2596 | 0.5115 | 0.7956 | 1.516 | 0.240 | 357.4 | 0.0018 | 8.853 | +0.0607 [+0.0352, +0.0889], 8/8 |
| awr_expanded SMC-4 | 4 | 3.57 | 0.5634 | 0.3151 | 0.3156 | 0.5629 | 0.8110 | 1.833 | 0.240 | 353.9 | 0.0187 | 8.385 | +0.1468 [+0.1260, +0.1656], 8/8 |
| *Training-time references (Track B locked eval, eval seed 10703, 2 training seeds)* | | | | | | | | | | | | | |
| Frozen (locked eval) | 1 | — | 0.4096 | 0.2382 | 0.2292 | — | 0.7842 | 2.101 | — | 378.9 | 0.0181 | 8.395 | — |
| BC only | 1 | — | 0.4238 | 0.2376 | 0.2335 | — | 0.7865 | 1.646 | — | 369.0 | 0.0253 | 8.391 | — |
| dpo_gated | 1 | — | 0.4254 | 0.2363 | 0.2351 | — | 0.7873 | 1.929 | — | 377.6 | 0.0087 | 8.414 | — |
| awr_expanded | 1 | — | 0.4111 | 0.2237 | 0.2244 | — | 0.7835 | 1.562 | — | 379.5 | 0.0119 | 8.687 | — |
| dpo_curated_demos | 1 | — | 0.4286 | 0.2395 | 0.2369 | — | 0.7884 | 1.598 | — | 374.7 | 0.0108 | 8.526 | — |

#### FineDance-12 (zero-shot)

| Method | Particles | GPU s/output | F1@100 ↑ | F1@50* ↑ | BAS ↑ | Alt-F1@100* ↑ | NormBin* ↑ | Speed div ↑ | Pose div ↑ | Jerk ↓ | Stationary ↓ | Root travel | ΔF1@100 vs Frozen N=1 [95% CI], wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen N=1 | 1 | 0.37 | 0.4080 | 0.2351 | 0.2325 | 0.4652 | 0.8040 | 1.838 | 0.286 | 449.8 | 0.0002 | 5.851 | — |
| Frozen BoN-2 | 2 | 0.74 | 0.4444 | 0.2441 | 0.2450 | 0.4821 | 0.8068 | 1.641 | 0.285 | 433.3 | 0.0002 | 5.848 | +0.0364 [+0.0172, +0.0582], 9/12 |
| Frozen BoN-4 | 4 | 1.49 | 0.4760 | 0.2631 | 0.2623 | 0.4936 | 0.8120 | 1.947 | 0.291 | 422.7 | 0.0000 | 5.874 | +0.0680 [+0.0484, +0.0890], 12/12 |
| **Frozen BoN-8** | 8 | 2.97 | 0.5181 | 0.2959 | 0.2904 | 0.5147 | 0.8191 | 1.754 | 0.285 | 414.1 | 0.0000 | 5.809 | +0.1101 [+0.0894, +0.1327], 12/12 |
| Frozen BoN-16 | 16 | 5.95 | 0.5616 | 0.3171 | 0.3122 | 0.5427 | 0.8232 | 1.514 | 0.272 | 410.3 | 0.0000 | 5.962 | +0.1536 [+0.1308, +0.1781], 12/12 |
| Frozen SMC-4 | 4 | 1.84 | 0.5722 | 0.3161 | 0.3286 | 0.5527 | 0.8321 | 2.131 | 0.290 | 441.3 | 0.0001 | 6.079 | +0.1642 [+0.1457, +0.1818], 12/12 |
| **Frozen SMC-8** | 8 | 3.63 | 0.6486 | 0.3863 | 0.3858 | 0.6022 | 0.8483 | 2.155 | 0.281 | 437.5 | 0.0000 | 5.719 | +0.2407 [+0.2094, +0.2682], 12/12 |
| Frozen SMC-16 | 16 | 7.62 | 0.7507 | 0.4648 | 0.4615 | 0.6485 | 0.8654 | 1.740 | 0.280 | 430.0 | 0.0000 | 5.690 | +0.3427 [+0.3056, +0.3782], 12/12 |
| Frozen SMC-8 posterior draw | 8 | 3.63 | 0.6390 | 0.3746 | 0.3794 | 0.5974 | 0.8472 | 2.164 | 0.281 | 439.8 | 0.0000 | 5.795 | +0.2310 [+0.1974, +0.2599], 12/12 |
| Frozen SMC-8 diversity-aware | 8 | 3.87 | 0.6152 | 0.3385 | 0.3432 | 0.5619 | 0.8355 | 1.973 | 0.286 | 432.9 | 0.0000 | 6.040 | +0.2072 [+0.1810, +0.2342], 12/12 |
| Frozen SMC-8 strict-causal (H=25) | 8 | 3.31 | 0.5605 | 0.3263 | 0.3268 | 0.5590 | 0.8329 | 2.327 | 0.285 | 445.8 | 0.0000 | 6.074 | +0.1525 [+0.1244, +0.1827], 12/12 |
| dpo_gated N=1 | 1 | 0.41 | 0.3692 | 0.2026 | 0.2070 | 0.4494 | 0.8002 | 1.972 | 0.296 | 430.8 | 0.0000 | 5.702 | -0.0387 [-0.0753, -0.0029], 6/12 |
| dpo_gated BoN-4 | 4 | 1.64 | 0.4837 | 0.2690 | 0.2779 | 0.4990 | 0.8193 | 1.646 | 0.281 | 419.8 | 0.0000 | 5.878 | +0.0757 [+0.0455, +0.1091], 11/12 |
| dpo_gated BoN-8 | 8 | 3.29 | 0.5244 | 0.2952 | 0.3021 | 0.5221 | 0.8239 | 1.673 | 0.281 | 417.7 | 0.0000 | 5.853 | +0.1164 [+0.0889, +0.1475], 12/12 |
| dpo_gated SMC-4 | 4 | 1.99 | 0.5748 | 0.3319 | 0.3343 | 0.5514 | 0.8300 | 2.148 | 0.292 | 440.8 | 0.0000 | 5.623 | +0.1669 [+0.1411, +0.1898], 12/12 |
| dpo_gated SMC-8 | 8 | 3.94 | 0.6525 | 0.3965 | 0.3956 | 0.5926 | 0.8464 | 1.955 | 0.295 | 441.2 | 0.0000 | 5.674 | +0.2446 [+0.2209, +0.2681], 12/12 |
| awr_expanded N=1 | 1 | 0.40 | 0.3927 | 0.2124 | 0.2152 | 0.4376 | 0.7992 | 2.239 | 0.296 | 419.8 | 0.0005 | 5.315 | -0.0152 [-0.0448, +0.0110], 4/12 |
| awr_expanded BoN-4 | 4 | 1.61 | 0.4623 | 0.2459 | 0.2558 | 0.4783 | 0.8125 | 1.857 | 0.279 | 400.6 | 0.0000 | 5.615 | +0.0543 [+0.0289, +0.0826], 9/12 |
| awr_expanded SMC-4 | 4 | 1.92 | 0.5777 | 0.3435 | 0.3395 | 0.5546 | 0.8309 | 2.216 | 0.303 | 442.5 | 0.0017 | 5.955 | +0.1698 [+0.1446, +0.1922], 12/12 |
| *Training-time references (Track B locked eval, eval seed 10703, 2 training seeds)* | | | | | | | | | | | | | |
| Frozen (locked eval) | 1 | — | 0.3948 | 0.1974 | 0.2031 | — | 0.7943 | 2.423 | — | 439.9 | 0.0000 | 5.737 | — |
| BC only | 1 | — | 0.3900 | 0.2022 | 0.2065 | — | 0.7966 | 2.135 | — | 416.8 | 0.0000 | 5.498 | — |
| dpo_gated | 1 | — | 0.3856 | 0.1940 | 0.2023 | — | 0.7968 | 2.234 | — | 431.0 | 0.0006 | 5.575 | — |
| awr_expanded | 1 | — | 0.4100 | 0.2099 | 0.2197 | — | 0.8023 | 1.869 | — | 405.5 | 0.0000 | 5.460 | — |
| dpo_curated_demos | 1 | — | 0.3894 | 0.1983 | 0.2050 | — | 0.7971 | 2.174 | — | 418.7 | 0.0006 | 5.512 | — |

![Compute vs F1](scaling_compute_vs_f1.png)

![Wall-clock vs F1](scaling_wallclock_vs_f1.png)

### 3.1 Hypothesis 1: stronger alignment than training-time RL? **Yes, by an order of magnitude.**

| Contrast (F1@100, paired by song) | AIST++ reserved_test | FineDance-12 |
|---|---:|---:|
| SMC-4 − BoN-4 | +0.052 [+0.023, +0.081], 6/8 | +0.096 [+0.076, +0.117], 12/12 |
| **SMC-8 − BoN-8** | **+0.114 [+0.085, +0.144], 8/8** | **+0.131 [+0.108, +0.154], 12/12** |
| SMC-16 − BoN-16 | +0.138 [+0.107, +0.175], 8/8 | +0.189 [+0.167, +0.210], 12/12 |
| SMC-8 lookahead − SMC-8 strict-causal | +0.065 [+0.043, +0.085], 8/8 | +0.088 [+0.065, +0.111], 12/12 |
| Best training-time RL vs Frozen (Track B locked) | +0.019 (`dpo_curated_demos`) | +0.015 (`awr_expanded`) |

* BoN scales roughly log-linearly (+0.03 per doubling of N).
* SMC scales about twice as steeply: SMC-4 ≈ BoN-16 at ¼ the tokens, and SMC-16 reaches 0.686 / 0.751.
* **Even the strict zero-leakage SMC-8 (0.567 / 0.561) beats BoN-16 on AIST++ and matches it on FineDance at half the tokens.**
* The steering moves the *whole population*, not just the argmax. Mean F1@100 over all final particles is 0.603 (AIST++) / 0.611 (FD) for SMC-8, vs a 0.405 / 0.387 prior mean.
* **Compute:** SMC-8 costs 7.3 / 3.6 GPU-s per output vs 0.67 / 0.37 for plain sampling (~11×, ≈ $0.0015 per 20 s dance on a T4). Single-run T4 latency for a 20 s dance is 1.9 s (N=1), 6.2 s (BoN-8) and 7.1 s (SMC-8, measured for the H = 10 variant), so generation is still faster than real time. At equal K, SMC's decode-and-score overhead is 22–37% over BoN, because H = 5 decodes the prefix about 29 times.

### 3.2 Hypothesis 2: zero OOD degradation? **Yes. Gains are *larger* on unseen FineDance.**

* Training-time RL traded domains: `dpo_gated` was +0.016 on AIST++ but −0.009 on FineDance in Track B. Under our fresh seed it was −0.012 [−0.028, +0.003] on AIST++ and **−0.039 [−0.075, −0.003]** on FineDance vs Frozen N=1.
* Search is song-local: it optimizes the verifier *on the test music itself*, so it has nothing domain-specific to overfit. SMC-8 improves 12/12 FineDance tracks (+0.241) and 8/8 AIST++ songs (+0.215).
* Jerk stays at or below N=1 on both panels (370 vs 379; 438 vs 450). Stationary fraction stays ≤ 0.012 for every Frozen arm.

### 3.3 Hypothesis 3: diversity preserved across independent runs? **Yes for locked SMC. BoN-16 shrinks it on FineDance. The diversity-aware variant did not help.**

![Diversity vs compute](diversity_vs_compute.png)

Across-run speed-signature distance (3 independent runs per `(song, start)`), paired vs Frozen N=1:

| Arm | AIST++ | FineDance-12 |
|---|---:|---:|
| BoN-8 | −0.240 [−0.511, +0.005] | −0.083 [−0.337, +0.197] |
| BoN-16 | +0.088 [−0.250, +0.486] | **−0.324 [−0.572, −0.067]** |
| **SMC-8** | **+0.611 [+0.094, +1.094]** | +0.318 [−0.024, +0.675] |
| SMC-16 | −0.105 [−0.409, +0.181] | −0.098 [−0.355, +0.158] |
| SMC-8 diversity-aware | +0.061 [−0.129, +0.257] | +0.136 [−0.201, +0.530] |

* Pose diversity (mean joint L2 across runs) is flat for every arm (0.24–0.29; SMC-8 vs BoN-8 −0.009 / −0.004, n.s.).
* No duplicate outputs in any arm (0/48, 0/72 pairs).
* **Why diversity survives even though SMC lineages collapse:** within a run, the final particles descend from ~1.0–1.3 of the original lineages (ESS gating keeps 50–70% ESS between resamples). The independent runs, however, start from disjoint RNG streams, and the verifier admits *many* beat-locked solutions per song. Collapse inside one run does not become collapse across runs.
* **This is why the diversity-aware resampling was unnecessary and slightly harmful.** It retained more lineages (1.5 vs 1.1–1.3) and raised AIST++ pose diversity (+0.028 [+0.005, +0.047], 7/8). It also cost alignment (−0.041 / −0.033 F1@100, CIs exclude 0), raised AIST++ jerk (+28), and did not raise across-run speed diversity.
* **Caveat:** `speed_distance` is a noisy 3-draw statistic. The same Frozen policy gives 1.57 under our seed vs 2.10 in the Track B locked eval. Treat single-panel diversity differences without a CI excluding zero as noise.

![Alignment–diversity Pareto](pareto_alignment_diversity.png)

### 3.4 Composition with training-time RL: saturation, not compounding

* At K = 8, `dpo_gated` + SMC-8 = 0.628 / 0.653 vs Frozen SMC-8 = 0.632 / 0.649 (Δ −0.004 [−0.018, +0.012] / +0.004 [−0.010, +0.017]).
* At K = 4, `dpo_gated` gives a small AIST++-only boost (+0.028, 8/8) that disappears on FineDance (+0.003, n.s.). `awr_expanded` + SMC-4 behaves the same way (+0.023 AIST++, +0.006 FD, n.s.).
* Once the verifier steers sampling, what RL baked into the weights is redundant. RL's in-domain edge mainly shifts the prior that small particle counts start from.

### 3.5 Verifier-hacking and generalization check

![Verifier hacking check](verifier_hacking_check.png)

* **Held-out timing metrics move with the verifier, at reduced but substantial rates.** For SMC-8 on AIST++ / FineDance:
  * F1@50: +0.147 / +0.151 (8/8 and 12/12 songs).
  * Alternative end-effector detector F1@100: +0.132 / +0.137, i.e. 61% / 57% of the optimized +0.215 / +0.241.
  * normalized_bin: +0.045 / +0.044.
  * BoN transfers at a similar ratio (alt-detector 59% / 45%). The gap between optimized and held-out gains is the measurable "verifier-specific" component; most of the gain transfers.
* **Gains are phase-locked to the actual music** (`phase_null.csv`, 4 review clips, indicative only). Against beats circularly shifted ±12–18 frames, null F1@100 stays at 0.33–0.44 for every arm, while matched F1 rises (SMC-16 gain over null +0.40; Frozen N=1 +0.02; dpo_gated N=1 +0.02). Search does not win by adding motion events: the event rate rises only 1.76 → 1.90 /s.
* **Quality metrics hold:** jerk ≤ N=1, stationary ≤ 0.012, root travel unchanged.
* **The real concern is style, not degeneracy.** The parallel diagnostics (`reports/diagnostics/q1_oracle_ceiling.csv`) put human motion at 0.436 F1@100 (raw) / 0.414 (VQ-reconstructed), against an off-phase null of ≈ 0.40. SMC-8 at 0.632 is far *more* beat-locked than the humans the model was trained on. Whether that reads as "musical" or "metronomic" is a perceptual question the metrics cannot answer.

### 3.6 Videos for human review

Side-by-side, synchronized audio, start 0 / run 0: **Frozen N=1 | Track B `dpo_gated` N=1 | Frozen Best-of-8 | Frozen SMC-8**.

* [mHO2_tts_comparison.mp4](mHO2_tts_comparison.mp4) (House)
* [mJB0_tts_comparison.mp4](mJB0_tts_comparison.mp4) (Ballet Jazz)
* [mJB3_tts_comparison.mp4](mJB3_tts_comparison.mp4) (Ballet Jazz)
* [fd_012_tts_comparison.mp4](fd_012_tts_comparison.mp4) (FineDance Street Jazz, zero-shot)

Provenance is in `rendered_videos.json`. Spot-checked stills show plausible, distinct full-body poses in all four panels. Beat feel must be judged by watching.

## 4. Limitations

1. **The verifier is (almost) the metric.** F1@100/BAS are both optimized and reported. The held-out timing metrics, the alternative detector and the phase null mitigate this, but they share the music-beat stream (`native[:, 53]` / Librosa) and the velocity-minimum notion of a motion beat.
2. **No perceptual evaluation yet.** Hyper-synchronization above the human level may be undesirable.
3. **Small panels:** 8 + 12 songs × 2 starts × 3 runs. Song-level CIs are reported throughout, and every headline contrast has a CI excluding zero with ≥ 8/8 or 12/12 wins. Diversity contrasts are mostly within noise.
4. **Tuning breadth:** 10 SMC configurations were tried on validation/adaptation (K = 8 only), so the locked config is good but not necessarily optimal. Larger K was not tuned; it was only evaluated.
5. **Test-time requirements:** the music beat stream must be available before generation (true for offline choreography, not for live audio). SMC is still causal in the token stream, and the lookahead twist only scores already-generated tokens.

## 5. Compute ledger, isolation, reproduction

| Run | Scope | Worker s | USD |
|---|---|---:|---:|
| `tts_smoke-20261130T083110Z` | T4 exactness checks, full-length smoke, single-run latency, throughput (timed out by design after BoN-16) | 1,821 | $0.379 |
| `tts_val-20261130T084309Z` | Tuning round 1 (Frozen; val + adaptation; BoN-16 + 6 SMC) | 3,765 | $0.783 |
| `tts_val-20261130T091433Z` | Tuning round 2 (4 SMC) | 1,933 | $0.402 |
| `tts_locked-frozen` | Locked test, Frozen, all arms | 4,352 | $0.905 |
| `tts_locked-dpo` | Locked test, `dpo_gated` 42/43 | 3,066 | $0.637 |
| `tts_locked-awr` | Locked test, `awr_expanded` 42/43 | 1,144 | $0.238 |
| **Total** | | **16,081** | **$3.344** |

New files only: `scripts/tts_{search,run,verify_cpu,summarize,report,render,phase_null}.py`, `configs/tts_{smoke,val,locked}.json`, `infra/modal_tts.py`, `runs/test_time_search/`, `reports/test_time_search/`. Existing code and checkpoints were imported or read only (checkpoint SHA-256 and actor fingerprints were verified before use). No existing file under `runs/`, `reports/`, `configs/` or `scripts/` was modified.

```sh
ENV="/Users/zhengfeili/opt/anaconda3/bin/conda run --no-capture-output -n 10703"
# 1. Exactness checks (CPU)
$ENV /bin/zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.tts_verify_cpu"
# 2. T4 smoke + latency (also re-runs the exactness checks on CUDA)
$ENV modal run -m infra.modal_tts --config configs/tts_smoke.json --stages smoke,throughput,latency --policies frozen --verify --max-budget-usd 1.0 --timeout 1500
# 3. Validation-first tuning (no test panels; allow_test=false)
$ENV modal run -m infra.modal_tts --config configs/tts_val.json --stages va_bon,va_smc1,va_smc2 --policies frozen --max-budget-usd 1.6 --timeout 2400
$ENV modal run -m infra.modal_tts --config configs/tts_val.json --stages va_r2a,va_r2b --policies frozen --max-budget-usd 1.5 --timeout 2700
# 4. Locked test
$ENV modal run -m infra.modal_tts --config configs/tts_locked.json --stages lock_frozen_a,lock_frozen_b --policies frozen --run-id tts_locked-frozen --max-budget-usd 1.6 --timeout 3500
$ENV modal run -m infra.modal_tts --config configs/tts_locked.json --stages lock_comp --policies dpo_gated-42,dpo_gated-43 --run-id tts_locked-dpo --max-budget-usd 1.6 --timeout 3000
$ENV modal run -m infra.modal_tts --config configs/tts_locked.json --stages lock_comp_small --policies awr_expanded-42,awr_expanded-43 --run-id tts_locked-awr --max-budget-usd 1.0 --timeout 1800
# 5. Report artifacts, phase null, videos
$ENV /bin/zsh -c "MPLBACKEND=Agg MPLCONFIGDIR=.cache/mpl PYTHONPATH=.cache/pydeps python -m scripts.tts_summarize --runs runs/test_time_search/tts_val-20261130T084309Z runs/test_time_search/tts_val-20261130T091433Z --output reports/test_time_search/validation"
$ENV /bin/zsh -c "MPLBACKEND=Agg MPLCONFIGDIR=.cache/mpl PYTHONPATH=.cache/pydeps python -m scripts.tts_report --runs runs/test_time_search/tts_locked-frozen runs/test_time_search/tts_locked-dpo runs/test_time_search/tts_locked-awr --latency runs/test_time_search/tts_smoke-20261130T083110Z --output reports/test_time_search"
$ENV /bin/zsh -c "PYTHONPATH=.cache/pydeps python -m scripts.tts_phase_null"
$ENV /bin/zsh -c "PATH=/opt/homebrew/bin:\$PATH PYTHONPATH=.cache/pydeps python -m scripts.tts_render --run runs/test_time_search/tts_locked-frozen --stage lock_frozen_a --smc smc8 --dpo-run runs/test_time_search/tts_locked-dpo --dpo-stage lock_comp --output reports/test_time_search"
```

**Artifacts:** `results.csv` (seed-averaged), `results_by_seed.csv`, `by_song.csv`, `paired_differences.csv`, `phase_null.csv`, `tables.md`, `summary.json` (incl. SMC ESS/lineage diagnostics and single-run latencies), `cpu_verification.json`, `validation/` (tuning entries, `selection.json`, CSVs), figures (`scaling_*.png`, `diversity_vs_compute.png`, `pareto_alignment_diversity.png`, `verifier_hacking_check.png`), videos (`*_tts_comparison.mp4`, `rendered_videos.json`).
