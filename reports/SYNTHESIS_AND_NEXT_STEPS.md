# Bailando++ DRL Project Synthesis and Next Steps

**Across four post-midpoint phases (`longer_beats`, `bc_pilot`, Track A `study1`/`study2`, and Track B), pairwise preference optimization (`dpo_gated`) and expanded-data advantage-weighted RL (`awr_expanded`) solved the beat-timing vs. movement-diversity trade-off that stalled both naive `RL + BC` and pure on-policy policy-gradient methods.**

---

## 1. Master Comparison (Locked Evaluation, 2 Training Seeds: 42 & 43)

All AIST++ rows use the locked `bc_pilot` evaluation protocol (`8` reserved-test songs, `2` fixed starting token pairs, `3` stochastic draws, `20 s` / `1,200` scored frames, identical Frozen code hashes). FineDance-12 evaluates zero-shot transfer across `12` unseen tracks (`12 s` / `704` scored frames).

| Family | Policy | AIST++ F1@100 ↑ | AIST++ F1@50 ↑ | AIST++ BAS ↑ | AIST++ Speed Dist. ↑ | AIST++ RMS Jerk ↓ | AIST++ Stationary ↓ | FD-12 Zero-Shot F1@100 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pretrained | **Frozen Bailando++** | 0.4096 | 0.2382 | 0.2292 | **2.101** | 378.9 | 0.0181 | 0.3948 |
| Imitation | `bc_pilot`: BC only (16 clips) | 0.4238 | 0.2376 | 0.2335 | 1.646 (-21.7%) | 369.0 | 0.0253 | 0.3900 |
| On-policy AC (un-warmed) | `bc_pilot`: RL only | 0.4148 | 0.2380 | 0.2300 | 1.842 (-12.3%) | 381.3 | 0.0128 | — |
| On-policy AC + BC | `bc_pilot`: RL + BC (16 clips) | 0.4140 | 0.2387 | 0.2286 | 1.648 (-21.6%) | 370.5 | 0.0110 | — |
| Calibrated AC (causal GAE) | Track B: `ac_causal_gae` | 0.4068 | 0.2200 | 0.2217 | 1.627 (-22.6%) | 379.3 | 0.0083 | 0.3809 |
| Critic-free PG (archived) | Track A `study1`: `spread` | 0.4083 | 0.2243 | 0.2243 | 1.856 (-11.7%) | 391.2 | **0.0055** | — *(FD-4: 0.3825)* |
| Critic-free PPO (causal) | Track A `study2`: `ppo_causal_kl3` | 0.4029 | 0.2171 | 0.2185 | 1.871 (-10.9%) | 375.8 | 0.0079 | 0.3915 |
| Filtered Self-BC | Track B: `filtered_bc` | 0.4223 | 0.2338 | 0.2316 | 1.674 (-20.3%) | 382.2 | 0.0080 | 0.3828 |
| **Preference RL (Pareto)** | **Track B: `dpo_gated`** | **0.4254** | 0.2363 | **0.2351** | **1.929** (-8.2%) | 377.6 | 0.0087 | 0.3856 |
| **Preference + Curated BC** | **Track B: `dpo_curated_demos`** | **0.4286** | **0.2395** | **0.2369** | 1.598 (-23.9%) | **374.7** | 0.0108 | 0.3894 |
| **Offline-to-Online AWR** | **Track B: `awr_expanded`** | 0.4111 | 0.2237 | 0.2244 | 1.562 (-25.7%) | 379.5 | 0.0119 | **0.4100** |

*Sources: [bc_pilot report](bc_pilot/REPORT.md), [Track A report](track_a/REPORT.md), [Track A study2 report](track_a/study2/REPORT.md), and [Track B report](track_b/REPORT.md).*

---

## 2. Four Core Findings

1. **Pure on-policy policy gradients hit a generalization wall, not an optimization wall.**
   Track A `study2` ruled out optimization failure: expanding to 38 songs across 10 genres, `G = 8`, PPO-clip with ~285 Adam steps, exact 198-frame causal beat credit assignment, and a Forward-KL anchor raised training beat F1 across all 8 endpoints—yet `reserved_test` F1@100 (`0.4029`) stayed below Frozen (`0.4096`). The same pattern appeared in `longer_beats` (`100` rounds), `bc_pilot` RL, and Track B `ac_causal_gae`.
2. **Multi-axis quality-gated Online DPO (`dpo_gated`) resolves the AIST++ timing–diversity trade-off.**
   On identical rollouts, quality gates, and Forward-KL anchors, `dpo_gated` beat `filtered_bc` on F1@100 (`0.4254` vs `0.4223`), BAS (`0.2351` vs `0.2316`), jerk (`377.6` vs `382.2`), and **+15.2% higher movement diversity (`1.929` vs `1.674`)**, recovering 91.8% of Frozen diversity while cutting freezing by 66% relative to `BC only`. Explicitly repelling poorly timed / over-sharpened negative modes prevents the mode collapse of positive-only imitation.
3. **10-genre data breadth drives out-of-distribution FineDance transfer (`awr_expanded`).**
   Training on 105 clips across 38 AIST++ songs (all 10 genres) with calibrated causal-GAE Advantage-Weighted RL (`awr_expanded`) gave the only seed-consistent zero-shot gain on FineDance-12 (`0.3948 → 0.4100` F1@100, `0.2031 → 0.2197` BAS, `439.9 → 405.5` jerk), whereas narrow 16-clip `BC only` degraded (`0.3900`).
4. **Token diversity does not protect decoded-motion diversity, and small validation panels are noisy.**
   Track A `study2` showed token entropy and unique 4-gram ratios rising while decoded `speed_distance` fell. Meanwhile, switching only the evaluation sampling seed (`10703` vs `20703`) shifted Frozen validation F1@100 by `0.025`, and seeds `42`/`43` swapped ranks between validation and test in both `study1` and `study2`.

---

## 3. Compute Ledger Across Phases

| Phase | Modal Compute (USD) | Report |
|---|---:|---|
| Midpoint beat-objective comparison | $1.24 | [midpoint_beats/MIDPOINT_REPORT.md](midpoint_beats/MIDPOINT_REPORT.md) |
| Longer-training follow-up (100 rounds) | $3.69 | [longer_beats/REPORT.md](longer_beats/REPORT.md) |
| Four-way BC pilot | $1.37 | [bc_pilot/REPORT.md](bc_pilot/REPORT.md) |
| Track A `study1` (archived) | $2.74 | [track_a/REPORT.md](track_a/REPORT.md) |
| Track A `study2` | $12.17 | [track_a/study2/REPORT.md](track_a/study2/REPORT.md) |
| Track B (all 4 phases) | $9.04 | [track_b/REPORT.md](track_b/REPORT.md) |
| **Total post-midpoint + midpoint** | **$30.25** | *(within $50 project budget, excl. storage/egress)* |

---

## 4. Next Steps for Teammate Collaboration

1. **Human audiovisual review (zero GPU cost):**
   Review the rendered comparison clips (kept out of Git due to binary size; share via Drive/Box or regenerate locally with `track_a_study2_results summarize --render` / `track_b_summarize --render`):
   - `reports/track_a/study2/{mHO2_review,mJB0_review,fd_012_review}.mp4`
   - `reports/track_b/{mHO2_comparison,mJB0_comparison,mJB3_comparison,fd_012_comparison}.mp4`
   Record blinded per-clip ratings for beat synchronization, motion naturalness, and movement variety.
2. **Tighten statistical CIs via higher-draw evaluation (< $1 Modal):**
   Re-evaluate the top 5 existing checkpoints (`Frozen`, `BC only`, `Track A ppo_causal_kl3`, `Track B dpo_gated`, `Track B awr_expanded`) with `8–10` stochastic draws per start on `reserved_test` and `FineDance-12` (no new training needed).
3. **Optional unified experiment (~$3–$5 Modal):**
   `dpo_gated` won AIST++ (trained on 8 songs) while `awr_expanded` won FineDance-12 (trained on 38 songs / 10 genres). Running **`dpo_gated` on the 38-song / 10-genre expanded pool** tests whether a single policy captures both wins simultaneously.
4. **Final write-up division:**
   - Methodological framing & reward/causality audits (`midpoint_beats`, `longer_beats`, `track_b` 198-frame causal proof).
   - Controlled negative result on pure on-policy PG (`bc_pilot` RL, `ac_causal_gae`, `Track A study1/study2`).
   - Positive results on preference/offline-to-online DRL (`dpo_gated`, `dpo_curated_demos`, `awr_expanded`) + human review table.
