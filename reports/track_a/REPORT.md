# Does critic-free online RL improve beat alignment while preserving dance variety?

**Not on held-out music, in either Track A study.** Study1 (archived) and study2 each locked a policy on validation alone, trained at seeds 42 and 43. Neither locked policy beat Frozen Bailando++ on AIST++ reserved-test beat F1. Each lost about 11% of decoded-motion diversity.

Study2 fixed study1's optimization failure: it used 38 training songs, groups of 8, PPO-clip with a KL guard, and causal per-step group baselines. Its endpoints learned the training reward and moved 4–7× further from π0. The gains still did not transfer to held-out songs.

On this project, the policies that improve timing over Frozen are imitation or preference methods: bc_pilot BC and Track B `dpo_gated` / `dpo_curated_demos` on AIST++, and Track B `awr_expanded` on FineDance.

## Locked test results, side by side (two training seeds each)

All rows use the bc_pilot evaluation protocol: 2 starting token pairs, 3 draws, seed 10703, batches of 16. Every policy is rescored from its stored rollouts with the same metric code, and Frozen reproduces identical code hashes across bc_pilot, study1, study2 and Track B. Token entropy uses the per-draw code-frequency definition for every row. Duplicate pairs were 0 everywhere.

### AIST++ reserved test (8 songs, 20 s)

| Policy | F1@100 ↑ | F1@50 ↑ | BAS ↑ | Speed dist. ↑ | Token ent. | Uniq. 4-gram | RMS jerk ↓ | Stationary ↓ | Root travel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Bailando++ | 0.4096 | 0.2382 | 0.2292 | 2.101 | 3.436 | 0.847 | 378.9 | 0.0181 | 8.395 |
| bc_pilot: BC only | 0.4238 | 0.2376 | 0.2335 | 1.646 | 3.500 | 0.860 | 369.0 | 0.0253 | 8.391 |
| bc_pilot: RL only | 0.4148 | 0.2380 | 0.2300 | 1.842 | 3.498 | 0.862 | 381.3 | 0.0128 | 8.411 |
| bc_pilot: RL + BC | 0.4140 | 0.2387 | 0.2286 | 1.648 | 3.466 | 0.856 | 370.5 | 0.0110 | 7.979 |
| **Track A study1 `spread`** (archived) | 0.4083 | 0.2243 | 0.2243 | 1.856 | 3.634 | 0.899 | 391.2 | 0.0055 | 8.676 |
| **Track A study2 `ppo_causal_kl3`** | 0.4029 | 0.2171 | 0.2185 | 1.871 | 3.589 | 0.893 | 375.8 | 0.0079 | 8.153 |
| Track B `dpo_gated` | 0.4254 | 0.2363 | 0.2351 | 1.929 | 3.514 | 0.863 | 377.6 | 0.0087 | 8.415 |
| Track B `dpo_curated_demos` | 0.4286 | 0.2395 | 0.2369 | 1.598 | 3.526 | 0.863 | 374.7 | 0.0108 | 8.526 |
| Track B `awr_expanded` | 0.4111 | 0.2237 | 0.2244 | 1.562 | 3.586 | 0.876 | 379.5 | 0.0119 | 8.687 |

Seed-level reserved-test F1@100 diverged in both Track A studies:

| Study | Seed 42 | Seed 43 |
|---|---:|---:|
| Study1 | 0.3980 | 0.4186 |
| Study2 | 0.3936 | 0.4122 |

In both studies the validation ranking of the two seeds was reversed on test.

Study2 minus Frozen on the reserved test:

| Metric | Δ | 95% song-bootstrap CI | Sign-flip p |
|---|---:|---|---:|
| F1@100 | −0.0067 | [−0.032, +0.016] | 0.63 |
| F1@50 | −0.0210 | [−0.039, −0.003] | 0.09 |
| Speed distance | −0.230 | [−0.47, −0.01] | — |

Study1 minus Frozen was −0.0013 for F1@100 and −0.0139 for F1@50 (p = 0.016).

### FineDance zero-shot

| Policy | FD-4 F1@100 (20 s) | FD-4 speed dist. | FD-12 F1@100 (12 s) | FD-12 BAS | FD-12 speed dist. | FD-12 jerk |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 0.3852 | 2.286 | 0.3948 | 0.2031 | 2.423 | 439.9 |
| BC only | 0.3759 | 1.736 | 0.3900 | 0.2065 | 2.135 | 416.8 |
| Study1 `spread` | 0.3825 | 1.895 | not evaluated | | | |
| Study2 `ppo_causal_kl3` | 0.3871 | 2.176 | 0.3915 | 0.2077 | 2.175 | 433.0 |
| Track B `dpo_gated` | — | — | 0.3856 | 0.2023 | 2.234 | 431.0 |
| Track B `awr_expanded` | — | — | 0.4100 | 0.2197 | 1.869 | 405.5 |

FD-4 is Track A's 4-performance, 20 s panel. FD-12 is Track B's 12-track, 12 s panel.

## Why study1 failed and what study2 tested

Study1 trained only the `gpt_head`. It used 8 songs from 4 genres, groups of 4, one REINFORCE step per batch, 24 updates, and selected from one seed on 4 validation songs. Its training return stayed flat (0.292 → 0.289), and final forward KL was only 0.003 nats. Its validation win (0.4325 vs 0.4005) matched the seed-to-seed spread of 0.032 and reversed on test. A second validation sampling seed alone moves Frozen's F1@100 by 0.025.

Study2 changed several things at once:

* the 38-song, 10-genre disjoint pool;
* G = 8, with 64 trajectories per round;
* PPO-clip with multi-epoch minibatches, exact behavior log-probs, a target-KL stop and a forward-KL anchor;
* an exactly decomposed return, with causal per-step leave-one-out baselines;
* selection that required both seeds and two validation panels.

Main findings:

1. **Optimization is no longer the limit.** All 8 study2 endpoints raised training F1 (+0.001 to +0.025). Each made 283–287 Adam steps with 4–5% clipping.
2. **Credit assignment.** Causal credit beat terminal credit on validation alignment and BAS, but it reduced diversity faster.
3. **Anchor strength.** A stronger anchor (β = 0.3) narrowed the diversity gap but did not close it.
4. **Diversity bonus.** A group-relative diversity bonus did not protect speed distance.
5. **Diversity gate.** No arm passed the 95% validation diversity gate at both seeds. The pre-registered fallback locked `ppo_causal_kl3` by a 0.0025 margin over `ppo_terminal`.

Validation panels of 4 songs × 6 rollouts cannot resolve effects of ±0.01–0.02. Every validation-selected Track A gain so far has disappeared on test.

Study2 cost $12.17 in Modal app compute, within the raised budget. Study1 cost $2.74.

* **Study2 (current):** [report](study2/REPORT.md) · [diagnosis and pre-specified design](study2/PROTOCOL.md) · [CPU checks](study2/cpu_checks.json) · [contrasts](study2/contrasts.csv) · [by song](study2/by_song.csv) · [validation screen](study2/validation_screen.csv)
* **Study2 review clips:** [mHO2](study2/mHO2_review.mp4) · [mJB0](study2/mJB0_review.mp4) · [fd_012](study2/fd_012_review.mp4)
* **Study1 (archived):** [summary](summary.json) · [contrasts](contrasts.csv) · [by song](by_song.csv) · [paired effects](paired_effects.png) · [mHO2 clip](mHO2_review.mp4) · [mJB0 clip](mJB0_review.mp4) · [protocol](PROTOCOL.md)

---

# Study1 (archived; runs/track_a/study1 is read-only)

## Validation screen

The 24-update, seed-42 actor with standardized leave-one-out advantages, forward KL and an entropy bonus improved all three timing measures on the four validation songs. Its mean within-start movement distance was 0.38% below frozen. Removing the entropy bonus from the matched arm reduced movement distance to 2.049 and F1 at 100 ms to 0.3971. This comparison changed one loss coefficient. Selection still depends on only four songs and one seed.

| Seed-42 validation method | F1 at 100 ms ↑ | F1 at 50 ms ↑ | BAS ↑ | Speed distance | RMS jerk |
|---|---:|---:|---:|---:|---:|
| Frozen | 0.4005 | 0.2082 | 0.2169 | 2.276 | 423.1 |
| Raw leave-one-out | 0.3829 | 0.2241 | 0.2228 | 2.363 | 451.2 |
| Add group std normalization | 0.4048 | 0.2125 | 0.2211 | 2.585 | 445.8 |
| Add forward KL | 0.3971 | 0.2232 | 0.2280 | 2.049 | 438.7 |
| Add entropy bonus | 0.4325 | 0.2359 | 0.2394 | 2.268 | 434.2 |
| Same KL and entropy, 4.8 s at track origin | 0.3806 | 0.2008 | 0.2078 | 1.870 | 435.8 |
| Same KL and entropy, 4.8 s at varying offsets | 0.3894 | 0.2167 | 0.2314 | 1.386 | 450.2 |

The stricter scale-up criterion required reaching the frozen speed distance. The second screen therefore compared a 4.8-second training horizon at fixed and varying music offsets, matching the original sampled-action budget. At seed 42, varying offsets increased empirical token entropy to 4.025 nats from 3.687 for the long-horizon KL-plus-entropy arm, while decoded speed distance fell 39%. The lock retained the long-horizon arm. Its independent seed-43 validation F1 at 100 ms was 0.4007, close to frozen at 0.4005. Its 50 ms F1, BAS and speed distance exceeded frozen at that seed. All evaluations used the same 20-second protocol. [Prospective scale rule](../../configs/track_a_short.json) · [Recorded decision](../../runs/track_a/study1/scale_decision.json)

## Reward and update checks

The frozen validation reward screen used four draws on each of four songs, followed by a stationary and a high-frequency jitter control for each draw. Every original outscored both of its controls. Mean returns were 0.305 for the original, −0.776 for the stationary control and −2.650 for injected jitter. The within-condition reward ranges were 0.071–0.102. The best of four original draws averaged 0.053 above its group mean. That headroom is an observation about the reward and frozen sampler. All evaluation tables use every prespecified draw.

A synthetic control inserted one unmatched motion event between every pair of perfectly matched beats. The original bin score stayed at 1.00 while the new reward fell from 1.00 to 0.75. The CPU check matched the exact-vocabulary gradient to an independent categorical-distribution implementation in all four arms and reproduced 200 dynamic-programming event counts. The one-update T4 smoke had zero behavior log-probability replay error, a nonzero head gradient and unchanged reference, decoder, base, music encoder and critic weights. The historical RL-only arms had negative mean advantages in all 50 seed-rounds, ranging from −0.691 to −0.417. Their largest logged reverse KL was 0.000645 nats. Track A optimizes forward KL on current rollout states. [CPU checks](cpu_checks.json) · [Validation controls](../../runs/track_a/study1/smoke/screen.json) · [Objective and metric definitions](PROTOCOL.md)

## Study1 locked outcome

The reserved test opened after the lock. On it, `spread` averaged 0.4083 F1@100 across seeds, against 0.4096 for frozen. Speed distance was 1.856 (−11.7%), and F1@50 was 0.2243 versus 0.2382 (paired p = 0.016). On FineDance-4, F1@100 was 0.3825 versus 0.3852. These summaries were produced during the study2 audit with `track_a_results summarize --render`, which had never been run; `runs/track_a/study1/` was not modified.
