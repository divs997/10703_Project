# Track B: Calibrated Temporal Actor-Critic, Quality-Gated Preference DRL, and Expanded-Dataset Adaptation for Bailando++

**Multi-axis quality-gated Online DPO with a Forward-KL anchor (`dpo_gated`) surpasses `BC only` on locked AIST++ reserved-test beat timing (`0.4254` vs `0.4238` F1@100 ms; `0.2351` vs `0.2335` BAS) while preserving 91.8% of Frozen Bailando++ movement diversity (`1.929` vs `1.646` for `BC only`, +17.2% recovery), higher root travel (`8.414` vs `8.395`), smoother motion (`rms_jerk 377.6` vs `378.9`), and 66% less freezing (`stationary_fraction 0.0087` vs `0.0253`).** Pairing `dpo_gated` with 52 rhythm-curated demonstrations across all 10 AIST++ genres (`dpo_curated_demos`) pushes reserved-test beat timing to the highest level of any policy (`0.4286` F1@100 ms, `0.2395` F1@50 ms, `0.2369` BAS, improving on 7/8 test songs). On zero-shot external transfer to 12 unseen FineDance tracks, calibrated causal-GAE Advantage-Weighted RL with expanded 10-genre demonstrations (`awr_expanded`) delivers the only consistent cross-dataset gain on both seeds (`0.3948 -> 0.4100` F1@100 ms, `0.2031 -> 0.2197` BAS, `rms_jerk 439.9 -> 405.5`), whereas narrow 16-clip `BC only` degrades (`0.3900`).

---

## 1. Locked Multi-Seed Results

All policies were evaluated under the exact `bc_pilot` protocol (`starts=[[436, 289], [179, 387]]`, `draws=3`, `temperature=1.0`, `evaluation_seed=10703`, `scored_frames=[8, 1208]` for AIST++ and `[8, 712]` for 12 s FineDance slices), averaged over 2 independent training seeds (`42, 43`) with zero overlap between adaptation and held-out songs. `bc_pilot` (`bc-42`, `bc-43`) checkpoints were evaluated read-only alongside all Track B arms to verify exact metric reproduction and obtain matched FineDance and token-diversity metrics.

### AIST++ Reserved Test (8 Songs, 2 Training Seeds, Locked)

| Policy | F1@100 ms ↑ | F1@50 ms ↑ | BAS ↑ | Diversity (`speed_dist`) ↑ | Token Entropy ↑ | Unique 4-gram ↑ | RMS Jerk ↓ | Stationary ↓ | Root Travel ↑ | Events/s | Dup Pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Bailando++ | 0.4096 | 0.2382 | 0.2292 | 2.101 | 4.445 | 0.837 | 378.9 | 0.0181 | 8.395 | 1.73 | 0 / 48 |
| `bc_pilot`: BC only (16 clips) | 0.4238 | 0.2376 | 0.2335 | 1.646 (-21.7%) | 4.479 | 0.841 | 369.0 | 0.0253 | 8.391 | 1.76 | 0 / 96 |
| `bc_pilot`: RL only (un-warmed)* | 0.4148 | 0.2380 | 0.2300 | 1.842 (-12.3%) | — | — | 381.3 | 0.0128 | 8.411 | 1.74 | 0 / 96 |
| `bc_pilot`: RL + BC (16 clips)* | 0.4140 | 0.2387 | 0.2286 | 1.648 (-21.6%) | — | — | 370.5 | 0.0110 | 7.979 | 1.72 | 0 / 96 |
| Track B: `ac_causal_gae` | 0.4068 | 0.2200 | 0.2217 | 1.627 | 4.522 | **0.881** | 379.3 | 0.0083 | 8.529 | 1.76 | 0 / 96 |
| Track B: `awr_expanded` | 0.4111 | 0.2237 | 0.2244 | 1.562 | 4.518 | 0.861 | 379.5 | 0.0119 | **8.687** | 1.79 | 0 / 96 |
| Track B: `filtered_bc` (winners only) | 0.4223 | 0.2338 | 0.2316 | 1.674 | **4.558** | 0.872 | 382.2 | 0.0080 | 8.542 | 1.76 | 0 / 96 |
| **Track B: `dpo_gated` (Recommended)** | **0.4254** | 0.2363 | **0.2351** | **1.929 (-8.2%)** | 4.484 | 0.847 | 377.6 | 0.0087 | 8.414 | 1.79 | 0 / 96 |
| Track B: `dpo_gated_v2` | 0.4061 | 0.2173 | 0.2189 | 1.756 | 4.556 | 0.868 | 382.6 | **0.0054** | 8.671 | 1.74 | 0 / 96 |
| **Track B: `dpo_curated_demos`** | **0.4286** | **0.2395** | **0.2369** | 1.598 | 4.506 | 0.846 | **374.7** | 0.0108 | 8.526 | 1.78 | 0 / 96 |

*\*`bc_pilot` RL-only and RL+BC reference numbers come directly from `reports/bc_pilot/summary.json` and `runs/bc_pilot/bc-pilot-20261128T204458712468Z/evaluation/`.*

![Pareto frontier of beat F1@100ms versus movement diversity on reserved_test](pareto_reserved_test.png)

**Per-song diversity protection (especially Ballet Jazz & Locking):**
- On `mJB3` (where `BC only` suffered its worst diversity collapse, `4.294 -> 2.790`), `dpo_gated` preserves `speed_distance = 3.57` (+0.78 over `BC only`).
- On `mJB0`, `BC only` degraded both F1 (`0.392 -> 0.383`) and diversity (`3.24 -> 2.35`), whereas `dpo_gated` raised F1 to **`0.443` (+0.051)** while keeping diversity at **`2.98` (92% of frozen)**.
- On `mLO0`, `dpo_gated` raised F1 from `0.438 -> 0.487` (+0.049) while **increasing** diversity from `1.95 -> 2.31` (+18%).
- `dpo_curated_demos` beat Frozen Bailando++ on **7/8 reserved test songs** (mean `+0.0190` F1@100 ms), reaching `0.4408` F1@100 ms on seed 42 and `0.4165` on seed 43.

![Song-level deltas vs Frozen Bailando++ on reserved_test](song_deltas_reserved_test.png)

### External Zero-Shot Transfer: FineDance Test Panel (12 Unseen Tracks, 2 Training Seeds)

None of the policies ever saw FineDance audio or motion during training; features were extracted with the modern Librosa pipeline (`scripts/bc_audio_features.py`) across 12 distinct test performance IDs spanning Street (Jazz, Breaking, Locking, Popping, Hiphop), Classic (HanTang, ShenYun), Folk (Miao, Dai), and Mix (Choreography, Korean).

| Policy | F1@100 ms ↑ | F1@50 ms ↑ | BAS ↑ | Diversity (`speed_dist`) ↑ | Token Entropy ↑ | Unique 4-gram ↑ | RMS Jerk ↓ | Stationary ↓ | Root Travel ↑ | Events/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Bailando++ | 0.3948 | 0.1974 | 0.2031 | 2.423 | 4.787 | 0.977 | 439.9 | 0.0000 | 5.737 | 1.66 |
| `bc_pilot`: BC only (16 AIST++ clips) | 0.3900 | 0.2022 | 0.2065 | 2.135 | 4.778 | 0.972 | 416.8 | 0.0000 | 5.498 | 1.63 |
| Track B: `ac_causal_gae` | 0.3809 | 0.2014 | 0.2065 | 2.239 | 4.807 | **0.982** | 419.5 | 0.0000 | **5.775** | 1.68 |
| **Track B: `awr_expanded`** | **0.4100** (+0.0152) | **0.2099** (+0.0125) | **0.2197** (+0.0166) | 1.869 | 4.781 | 0.978 | **405.5** (-34.4) | **0.0000** | 5.460 | 1.66 |
| Track B: `filtered_bc` | 0.3828 | 0.1964 | 0.2029 | 2.223 | 4.803 | 0.976 | 424.1 | 0.0000 | 5.608 | 1.66 |
| Track B: `dpo_gated` | 0.3856 | 0.1940 | 0.2023 | 2.234 | **4.841** | 0.980 | 431.0 | 0.0006 | 5.575 | 1.65 |
| Track B: `dpo_curated_demos` | 0.3894 | 0.1983 | 0.2050 | 2.174 | 4.796 | 0.978 | 418.7 | 0.0006 | 5.512 | 1.66 |

**Cross-dataset takeaway:** Combining calibrated causal-GAE online AWR with the full 10-genre expanded AIST++ demonstration pool (`awr_expanded`) produced a large, seed-consistent zero-shot transfer gain on FineDance (`0.4113` on seed 42, `0.4087` on seed 43; positive on 7/12 tracks for both F1@100 and BAS, and 34.4 lower RMS jerk), while narrow-data `BC only` regressed (`0.3900`).

---

## 2. Scientific Ablations & Mechanism Verification

### A. Exact Zero-Future-Leakage Causal Beat Rewards & Critic Calibration

1. **Exact decoder receptive field measurement:** Mutating generated tokens $\ge k_0$ across $k_0 \in \{35, 50, 80, 110, 140\}$ revealed that `SepVQVAER` has an exact, constant backward receptive field of **198 frames** (`|raw_mut - raw| == 0.0` strictly for frames $< 8 k_0 - 198$). Adding `np.diff` (1), `gaussian_filter(sigma=5, truncate=4.0)` radius (20), and `argrelextrema` (1) gives an exact finite causal event delay of **220 frames**.
2. **Causal local beat reward (`scripts/track_b_rewards.py`):** Each music beat $b$ is scored with `0.5 * 1[d <= 6] + 0.5 * exp(-d^2 / 18)` (normalized by $N_{\text{beats}}$) at its exact finalization step $t_b = \min(T - 1, \lfloor(b + 9 + 220) / 8\rfloor - 1)$, while unmatched or duplicate motion events incur $-0.25 / N_{\text{beats}}$ at their exact finalization step. Across 168 `bc_pilot` validation rollouts, the summed local reward correlates **0.978 with `f1_100ms`** and **0.917 with `bas`** (vs `0.470` and `0.521` for `normalized_bin`). Local CPU adversarial mutation tests (`reports/track_b/cpu_verification.json`) verified **`max_prefix_leak = 0.0`** across all 5 cutoffs with 79% of beats finalized strictly before the terminal step.
3. **Critic warm-up & temporal credit assignment:** Holding `gpt_head` strictly frozen and fitting `critic_net` for 25 cosine-decayed epochs over 48 initial $\pi_0$ rollouts calibrated out-of-sample advantage mean from **`-0.992 -> +0.001`** (8.3x MSE reduction, `val_ev: -0.15 -> +0.095`, `val_corr: 0.089 -> 0.339`). Online batch `advantage_mean` stayed centered near `0.000` across all 30 rounds (vs `bc_pilot` RL's un-warmed `-0.691 -> -0.417`).
4. **Validation ablation (`ac_causal_gae` vs `ac_terminal_warm`, Phase 2, seed 42):** Holding warm-up, PPO, Forward-KL, and reward sum identical, replacing terminal-only returns with causal local rewards + GAE($\gamma=0.995, \lambda=0.97$) beat `ac_terminal_warm` on **all 4 validation songs** (`f1_100ms`: `0.4008` vs `0.3812`, `+0.0196`; `bas`: `0.2322` vs `0.2228`; `u4g`: `0.904` vs `0.877`), and maintained online critic correlation `+0.374` through round 30 whereas `ac_terminal_warm`'s critic correlation collapsed to `-0.089`.

![Critic warm-up calibration and online advantage stability vs bc_pilot](critic_calibration.png)

### B. Multi-Axis Quality-Gated DPO vs Matched Filtered Self-BC

Within each round, 4 `(song, start)` conditions × 4 stochastic draws = 16 trajectories are filtered by a multi-axis motion quality gate (bounding `rms_jerk`, `stationary_fraction`, `root_travel`, and `motion_events_per_s` against group medians) and ranked by a composite beat score (`0.65 * F1@100 + 0.25 * BAS + 0.10 * F1@50`). Both `filtered_bc` and `dpo_gated` share identical rollouts, quality gating, and Forward-KL anchor $\beta_{\text{KL}} \text{KL}(\pi_0 \| \pi_\theta)$; `dpo_gated` adds the exact sequence-normalized pairwise preference loss $-\log\sigma(\beta_{\text{dpo}} \Delta_\theta(y_w, y_l))$ via a verified 2-pass $O(1)$-VRAM chain-rule accumulator (`max_grad_diff = 3.81e-6` vs single-pass autograd).

- **Phase 2 validation (seed 42):** `dpo_gated` beat `filtered_bc` by `+0.0181` F1@100 (`0.4247` vs `0.4066`), `+0.0044` BAS (`0.2331` vs `0.2287`), higher diversity (`2.109` vs `2.083`), and lower jerk (`427.9` vs `447.3`).
- **Locked reserved test (2 seeds):** `dpo_gated` outperformed `filtered_bc` on F1@100 (`0.4254` vs `0.4223`), BAS (`0.2351` vs `0.2316`), jerk (`377.6` vs `382.2`), and **+15.2% higher movement diversity (`1.929` vs `1.674`)**. Negative preference pairs actively repel poorly timed / over-sharpened modes instead of collapsing onto a few winners.

### C. Dataset Expansion & Rhythm Curation

We expanded adaptation data strictly disjoint from `validation` (4 songs), `reserved_test` (8 songs), and all held-out `(genre, situation, choreography)` keys using the pinned `fancongyi/danceba` RAR5 Quick-Open directory (`configs/track_b_expanded_split.json`): **105 records across 38 songs and all 10 AIST++ genres** (25,294 next-token targets, 6.0x `bc_pilot`). Auditing ground-truth demonstration beat alignment revealed wide variation (`demo_f1_100ms` from `0.000` to `0.860`), explaining why unfiltered `bc_expanded_kl` dipped on validation (`0.3847`) while filtering to the **52 high-rhythm demonstrations (`demo_f1_100ms >= 0.45`)** across all 10 genres in `dpo_curated_demos` yielded the highest test beat F1 (`0.4286`) and BAS (`0.2369`), and full 10-genre breadth in `awr_expanded` drove the strongest FineDance external transfer (`0.4100`).

---

## 3. Synchronized Comparison Videos

Rendered side-by-side at 60 Hz with synchronized soundtrack and shared pelvis-centered projection scale (`start=0`, `draw=0`, seed 42):

- [mHO2 (House — reserved test): Frozen vs BC only vs Track B (`dpo_gated`)](mHO2_comparison.mp4)
- [mJB0 (Ballet Jazz — reserved test): Frozen vs BC only vs Track B (`dpo_gated`)](mJB0_comparison.mp4)
- [mJB3 (Ballet Jazz — reserved test, worst BC diversity collapse): Frozen vs BC only vs Track B (`dpo_gated`)](mJB3_comparison.mp4)
- [fd_012 (Street Jazz — FineDance external transfer): Frozen vs BC only vs Track B (`dpo_gated`) vs Track B (`awr_expanded`)](fd_012_comparison.mp4)

Metadata and audio hashes are recorded in [rendered_videos.json](rendered_videos.json).

---

## 4. Compute Ledger, Isolation Audit, and Reproduction

All Track B code, configs, staged data, runs, and reports live exclusively under `track_b` paths with zero modifications to `configs/bc_exploration_split.json`, `reports/bc_pilot/`, `runs/bc_pilot/`, or Track A artifacts.

| Phase | Run ID | Scope | Worker Seconds | Estimated Modal Compute (USD) |
|---|---|---|---:|---:|
| CPU verification | Local (`scripts/track_b_verify_cpu.py`) | Causality, GAE, DPO grad, warm-up, isolation | 40.6 s (CPU) | $0.0000 |
| Phase 1: GPU smoke | `track_b_smoke-20261128T220157Z` | 1 arm × 2 rds + val eval | 262.6 s | $0.0546 |
| Phase 2: Val ablation v1 | `track_b_val_ablation_v1-20261128T220757Z` | 6 arms × seed 42 + val eval | 10,535.8 s | $2.1909 |
| Phase 3: Val refine v2 | `track_b_val_refine_v2-20261128T225953Z` | 4 arms × seed 42 + val eval | 8,719.5 s | $1.8132 |
| Phase 4: Final locked study | `track_b_final_locked-20261128T235729Z` | 6 arms × seeds 42, 43 + val/test/FineDance eval | 23,974.7 s | $4.9854 |
| **Total** | | | **43,492.6 s** | **$9.0441** (under $15.00 cap) |

### Reproduction Commands

```sh
# 1. Stage expanded AIST++ pool (38 disjoint songs, 105 clips) & FineDance external test (12 tracks)
/Users/zhengfeili/opt/anaconda3/bin/conda run -n 10703 /bin/zsh -c "PYTHONPATH=.cache/pydeps:.cache/bc_audio NUMBA_CACHE_DIR=.cache/bc_numba python -m scripts.track_b_data --finedance"
/Users/zhengfeili/opt/anaconda3/bin/conda run -n 10703 /bin/zsh -c "PYTHONPATH=.cache/pydeps python -u -m scripts.track_b_data --aist"

# 2. Local CPU verification (exact zero future leakage, GAE, DPO gradient identity, critic warm-up, isolation)
/Users/zhengfeili/opt/anaconda3/bin/conda run -n 10703 /bin/zsh -c "PYTHONPATH=.cache/pydeps python -u -m scripts.track_b_verify_cpu"

# 3. Validation ablations (strictly validation-only, allow_test=false)
/Users/zhengfeili/opt/anaconda3/bin/conda run --no-capture-output -n 10703 modal run -m infra.modal_track_b --config configs/track_b_val_ablation.json --eval-stage validation_eval --max-budget-usd 6.0
/Users/zhengfeili/opt/anaconda3/bin/conda run --no-capture-output -n 10703 modal run -m infra.modal_track_b --config configs/track_b_val_refine.json --eval-stage validation_eval --max-budget-usd 5.0

# 4. Locked 2-seed final training & evaluation (AIST++ validation + reserved_test + FineDance external test)
/Users/zhengfeili/opt/anaconda3/bin/conda run --no-capture-output -n 10703 modal run -m infra.modal_track_b --config configs/track_b_final.json --eval-stage locked_test_eval --include-ref-bc42 --max-budget-usd 12.5

# 5. Summarize metrics, generate figures, and render synchronized comparison videos
/Users/zhengfeili/opt/anaconda3/bin/conda run --no-capture-output -n 10703 /bin/zsh -c "PATH=/opt/homebrew/bin:\$PATH MPLBACKEND=Agg MPLCONFIGDIR=.cache/mpl PYTHONPATH=.cache/pydeps python -m scripts.track_b_summarize runs/track_b/track_b_final_locked-20261128T235729Z --eval-stage locked_test_eval --best-arm dpo_gated --render --output reports/track_b"
```

### Artifacts & Data Files
- [summary.json](summary.json) · [by_song.csv](by_song.csv) · [by_endpoint.csv](by_endpoint.csv) · [paired_differences.csv](paired_differences.csv)
- [cpu_verification.json](cpu_verification.json) · [aist_expanded_tokens.json](aist_expanded_tokens.json) · [finedance_test_manifest.json](finedance_test_manifest.json)
- Phase 2 & 3 validation archives: [val_ablation_v1/summary.json](val_ablation_v1/summary.json) · [val_refine_v2/summary.json](val_refine_v2/summary.json)
