# Track A study2: stronger critic-free optimization learned the training reward, but did not beat Frozen on held-out music

**Study2 fixed study1's optimization failure. Its locked endpoint still did not improve beat timing on held-out songs, and it lost diversity.** All eight study2 endpoints raised their training beat F1. Study1's training return had stayed flat. Each endpoint moved 4–7× further from π0 than study1's did.

The pre-registered validation rule locked `ppo_causal_kl3`. On the 8-song AIST++ reserved test, averaged over seeds 42 and 43:

| Metric | Locked arm | Frozen |
|---|---:|---:|
| F1@100 | 0.4029 | 0.4096 |
| F1@50 | 0.2171 | 0.2382 |
| Speed distance | 1.871 (89%) | 2.101 |

FineDance changed little: F1@100 was +0.002 on the 4-track 20 s panel and −0.003 on Track B's 12-track panel.

No study2 arm reached the 95%-of-frozen validation diversity gate at both seeds. The 1.95 test speed-distance target was met by seed 42 (1.961) but not by seed 43 (1.782). Track B's `dpo_gated` remains the best Track A/B trade-off on AIST++ (0.4254 F1@100 at 1.929 speed distance). Track B's `awr_expanded` remains the best on FineDance-12 (0.4100).

## Locked results (two training seeds; identical prompts, draws and sampling seeds)

Every frozen rollout reproduced the code hashes of study1 (validation, reserved test, FineDance-4) and Track B (reserved test, FineDance-12). Track B and bc_pilot rows are rescored from their stored rollouts with the same metric code. Token entropy uses Track A's per-draw code-frequency definition for every policy; Track B's report used a different one. All panels had 0 duplicate pairs.

### AIST++ reserved test (8 songs, 20 s)

| Policy | F1@100 ↑ | F1@50 ↑ | BAS ↑ | Speed dist. ↑ | Token ent. | Uniq. 4-gram | RMS jerk ↓ | Stationary ↓ | Root travel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen Bailando++ | 0.4096 | 0.2382 | 0.2292 | 2.101 | 3.436 | 0.847 | 378.9 | 0.0181 | 8.395 |
| bc_pilot BC only | 0.4238 | 0.2376 | 0.2335 | 1.646 | 3.500 | 0.860 | 369.0 | 0.0253 | 8.391 |
| bc_pilot RL only | 0.4148 | 0.2380 | 0.2300 | 1.842 | 3.498 | 0.862 | 381.3 | 0.0128 | 8.411 |
| Track A study1 `spread` (archived) | 0.4083 | 0.2243 | 0.2243 | 1.856 | 3.634 | 0.899 | 391.2 | 0.0055 | 8.676 |
| **Track A study2 `ppo_causal_kl3`** | 0.4029 | 0.2171 | 0.2185 | 1.871 | 3.589 | 0.893 | 375.8 | 0.0079 | 8.153 |
| Track B `dpo_gated` | 0.4254 | 0.2363 | 0.2351 | 1.929 | 3.514 | 0.863 | 377.6 | 0.0087 | 8.415 |
| Track B `dpo_curated_demos` | 0.4286 | 0.2395 | 0.2369 | 1.598 | 3.526 | 0.863 | 374.7 | 0.0108 | 8.526 |
| Track B `awr_expanded` | 0.4111 | 0.2237 | 0.2244 | 1.562 | 3.586 | 0.876 | 379.5 | 0.0119 | 8.687 |

The seed endpoints of `ppo_causal_kl3` diverged:

| Seed | F1@100 | F1@50 | Speed distance |
|---:|---:|---:|---:|
| 42 | 0.3936 | 0.2122 | 1.961 |
| 43 | 0.4122 | 0.2221 | 1.782 |

On validation, seed 42 had been the stronger endpoint, with F1@100 of 0.4125 versus 0.3823 for seed 43.

Paired song contrasts against frozen use 8 songs, the seed-averaged difference within song, a 20,000-draw bootstrap and an exact sign-flip test:

| Metric | Δ vs frozen | 95% CI | p | Songs improved |
|---|---:|---|---:|---:|
| F1@100 | −0.0067 | [−0.032, +0.016] | 0.63 | 4/8 |
| F1@50 | −0.0210 | [−0.039, −0.003] | 0.09 | 2/8 |
| BAS | −0.0107 | — | 0.19 | — |
| Speed distance | −0.230 | [−0.47, −0.01] | — | — |

[Contrasts](contrasts.csv) · [By song](by_song.csv) · [By endpoint](by_endpoint.csv)

### FineDance zero-shot transfer

| Policy | FD-4 F1@100 (20 s) | FD-4 speed dist. | FD-12 F1@100 (12 s) | FD-12 F1@50 | FD-12 BAS | FD-12 speed dist. | FD-12 jerk |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen | 0.3852 | 2.286 | 0.3948 | 0.1974 | 0.2031 | 2.423 | 439.9 |
| BC only | 0.3759 | 1.736 | 0.3900 | 0.2022 | 0.2065 | 2.135 | 416.8 |
| Study1 `spread` | 0.3825 | 1.895 | not evaluated | | | | |
| **Study2 `ppo_causal_kl3`** | 0.3871 | 2.176 | 0.3915 | 0.2018 | 0.2077 | 2.175 | 433.0 |
| Track B `dpo_gated` | — | — | 0.3856 | 0.1940 | 0.2023 | 2.234 | 431.0 |
| Track B `awr_expanded` | — | — | **0.4100** | 0.2099 | 0.2197 | 1.869 | 405.5 |

On FineDance-12, study2 raised F1@100 on 8 of 12 tracks. One large loss (fd_098, about −0.15) made the mean negative. F1@50 and BAS each rose by about +0.005.

![Per-song differences from frozen, both seeds](paired_effects.png)

## Validation screen (selection data; test panels closed)

Values are means over two validation panels: 4 songs × 2 starts × 3 draws at evaluation seeds 10703 and 20703. Frozen is 0.3881 F1@100 and 2.240 speed distance on this basis. The two frozen panels alone differ by 0.025 F1@100 (0.4005 vs 0.3758), purely from sampling seeds.

| Arm | Seed | F1@100 | F1@50 | BAS | Speed dist. (% frozen) | RMS jerk | Gate | Score |
|---|---:|---:|---:|---:|---:|---:|:-:|---:|
| `ppo_terminal` | 42 | 0.3996 | 0.2272 | 0.2298 | 2.004 (89%) | 408 | ✗ | 0.250 |
| `ppo_terminal` | 43 | 0.3917 | 0.2012 | 0.2135 | 2.016 (90%) | 420 | ✗ | 0.240 |
| `ppo_causal` | 42 | 0.3993 | 0.2266 | 0.2346 | 1.710 (76%) | 409 | ✗ | 0.120 |
| `ppo_causal` | 43 | 0.4006 | 0.2107 | 0.2261 | 1.963 (88%) | 409 | ✗ | 0.226 |
| **`ppo_causal_kl3`** (locked) | 42 | 0.4125 | 0.2165 | 0.2265 | 2.133 (95.2%) | 421 | ✓ | 0.307 |
| **`ppo_causal_kl3`** (locked) | 43 | 0.3823 | 0.2082 | 0.2156 | 1.903 (85%) | 414 | ✗ | 0.188 |
| `ppo_causal_kl3_div` | 42 | 0.4013 | 0.2050 | 0.2186 | 1.953 (87%) | 423 | ✗ | 0.219 |
| `ppo_causal_kl3_div` | 43 | 0.3930 | 0.2112 | 0.2167 | 1.793 (80%) | 425 | ✗ | 0.145 |

No arm passed the gates at both seeds. The pre-registered fallback therefore ranked by mean score: weighted alignment minus the proportional diversity, jerk and stationarity violations. That ranking locked `ppo_causal_kl3` at 0.2476, ahead of `ppo_terminal` at 0.2451. The 0.0025 margin is far smaller than the seed spread. [Screen table](validation_screen.csv) · [Lock](../../../runs/track_a/study2/lock.json)

## What study2 changed, and what it showed

| | Study1 `spread` | Study2 (all arms) |
|---|---|---|
| Training songs / genres | 8 / 4 | 38 / 10, genre-stratified, disjoint from validation and test |
| Trajectories per endpoint | 384 (G = 4) | 1,536 (G = 8, 8 conditions × 24 rounds) |
| Update | 1 REINFORCE step per batch | PPO-clip ε = 0.2, 3 epochs × 4 minibatches, target-KL 0.03 stop, grad clip 1.0 |
| Adam steps | 24 | 283–287 |
| Final forward KL per action | 0.003 | 0.011–0.021 |
| Training F1@100, first vs last fifth | flat (return 0.292 → 0.289) | +0.001 to +0.025 on all 8 endpoints (mean +0.012; genre-stratified rounds, so the songs differ between fifths) |
| Selection | max over 6 arms at seed 42, one 24-rollout panel | both seeds × two 24-rollout panels; gates at both seeds |

1. **Optimization is no longer the bottleneck.** Behavior log-probs replayed to ≤ 8.7e-5 on GPU. Mean clip fraction was 4–5%. The target-KL guard fired once per run. Every endpoint improved on its training songs.
2. **Training gains do not transfer reliably to held-out songs.** Validation F1@100 improved over frozen by +0.004 to +0.024 (mean over seeds). It then fell by −0.007 on test for the locked arm. Its seeds swapped rank between validation and test, as study1's did. With 4 validation songs and 6 rollouts per song, the panels cannot resolve effects of ±0.01–0.02. A second sampling seed alone moved frozen validation F1 by 0.025.
3. **Causal (sub-window) credit assignment sharpened timing but also collapsed diversity faster.** This is a matched contrast at β = 0.12. `ppo_causal` beat `ppo_terminal` on validation alignment (0.3032 vs 0.2977 mean) and BAS (0.2303 vs 0.2216). Its speed distance was lower (1.84 vs 2.01). A stronger forward-KL anchor (β = 0.3) narrowed but did not close the diversity gap.
4. **A group-relative diversity bonus did not preserve decoded diversity.** The bonus was λ = 0.1 × each draw's mean speed-signature distance to its 7 siblings. Validation speed distance was 1.953 and 1.793, against 2.133 and 1.903 without the bonus. The likely cause is that, at this weight, maximizing the bonus within a training group did not oppose the reward's pull toward a shared tempo profile on new songs. That explanation is untested. Token entropy and unique 4-grams rose in every arm while speed distance fell. Token-level diversity therefore does not protect decoded-motion diversity.
5. **Capacity was not tested by unfreezing `gpt_base`.** Every study2 endpoint learned the training reward with the existing 6-block `gpt_head`. Generalization, not capacity, is the observed limit.

The diagnosis of study1 and the full pre-specified design are in [PROTOCOL.md](PROTOCOL.md).

## Synchronized review clips (seed 42, start 0, draw 0)

- [mHO2](mHO2_review.mp4) and [mJB0](mJB0_review.mp4): Frozen | BC only | Study1 | Track B `dpo_gated` | Study2, shared soundtrack and pelvis-centered scale, 20 s.
- [fd_012](fd_012_review.mp4): Frozen | BC only | Track B `awr_expanded` | Study2 on FineDance-12, 12 s.

Human preference was not measured.

## Execution, checks and cost

- **CPU checks** ([cpu_checks.json](cpu_checks.json)).
  * The decoder's receptive field measured 198 frames on 20 mutations.
  * The decomposed return equals study1's terminal return to 6e-17.
  * No reward increment before the causal cutoff moved under 20 token mutations.
  * Terminal advantages equal study1's normalized leave-one-out values, and causal step-0 advantages equal the terminal ones.
  * The PPO-clip gradient at ratio 1 equals study1's REINFORCE + KL + entropy gradient, and it vanishes outside the trust region.
  * The genre schedule covers all 38 songs at both seeds, with no held-out overlap.
  * The runner change for study2b reproduces the original CPU smoke bit-for-bit when λ = 0.
- **GPU smoke.** Two full-size rounds ran at 213–271 s per round and 8.1 GB peak.
  * Two earlier attempts failed before any training. One was a container import path. The other was a 5e-5 replay bound, raised to 2e-4 because the PPO pass batches steps through the head in float32.
  * After the smoke, the round count was fixed at 24 and `ppo_causal_kl3` was added. This happened before any endpoint existed.
- **Screen.** Three of six workers landed on slow hosts (≈ 340 s per round) that would have exceeded the timeout. They were cancelled after 16 minutes and relaunched unchanged, and they reproduced their round-1 statistics exactly ([cancellation record](../../../runs/track_a/study2/cancelled-screen.json)).
  * `ppo_causal_kl3_div` (`configs/track_a_study2b.json`) was added after the first six validation endpoints, with the raised budget. The test panels were still closed at that point.
- **Cost.** Modal billed **$12.17** in study2 app compute (T4, CPU, memory), including the failed, cancelled and follow-up launches. This is $0.17 over the original $12 cap, within the raised budget. [Billing](../../../runs/track_a/study2/billing.json) · [Launch ledgers](../../../runs/track_a/study2/)

### Reproduction

```sh
cd /Users/zhengfeili/2026_Fall/10703/10703_Project
C=/Users/zhengfeili/opt/anaconda3/bin/conda
"$C" run --no-capture-output -n 10703 env PYTHONPATH=.cache/pydeps python -m scripts.track_a_study2_check
"$C" run --no-capture-output -n 10703 env PYTHONPATH=.cache/pydeps python -m scripts.track_a_study2_run runs/track_a/study2/cpu smoke --cpu
"$C" run --no-capture-output -n 10703 python -m modal run -m infra.modal_track_a_study2 --phase smoke
"$C" run --no-capture-output -n 10703 python -m modal run -m infra.modal_track_a_study2 --phase screen
"$C" run --no-capture-output -n 10703 python -m modal run -m infra.modal_track_a_study2 --phase screen2
"$C" run --no-capture-output -n 10703 python -m scripts.track_a_study2_results select
"$C" run --no-capture-output -n 10703 python -m modal run -m infra.modal_track_a_study2 --phase locked
MPLBACKEND=Agg MPLCONFIGDIR=.cache/mpl "$C" run --no-capture-output -n 10703 python -m scripts.track_a_study2_results summarize --render
```

Locked actor weights are in `runs/track_a/study2/ppo_causal_kl3-{42,43}/actor.pt` (SHA-256 in [lock.json](../../../runs/track_a/study2/lock.json)). All other endpoint weights are on the `bailandopp-batch01` Modal volume under `runs/track_a/study2/`.
