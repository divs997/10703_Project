# Why Best-of-N works and RL does not: four zero-training checks on existing logs

**Question (TA office hours, 2 December 2026).** RL moves probability mass toward the rollouts that scored better. Picking the best of N rollouts clearly works. So why does rewarding the best rollouts (PPO, DPO) not improve the policy? Is it a bug?

**Answer.** Search never has to generalize; training has to generalize twice, and it fails at both steps.

1. **Best-of-N is selection on sampling noise.** Frozen's beat F1 varies by SD 0.082 between draws of the same song and start. The expected maximum of N such draws predicts the Best-of-N gain with no fitted parameter: +0.117 predicted against +0.101 measured at N = 8, and +0.145 against +0.131 at N = 16.
2. **That luck is local and song-specific, so a winning rollout carries no reusable property.** Within one rollout, beat alignment in the first 10 s does not predict the last 10 s (r = +0.03). A Best-of-8 winner scores 0.525 on its own song and 0.400 against other songs' beats, the same as any draw (0.405).
3. **Gap 1, sampled rollouts to the rest of the same song: PPO barely crosses it.** On revisits of the same training song and start, PPO's training return rose by +0.007 ± 0.001 over 24 rounds (6/6 runs positive). The best of the 8 rollouts in each of those batches sat +0.107 above the batch mean, so PPO captured 6% of the headroom that selection gets for free. Track B's training-rollout F1 is flat over training in 12 runs (0.388 to 0.388).
4. **Gap 2, seen songs to unseen songs.** When gap 1 is forced closed with dense supervised targets from search (Expert Iteration), the student recovers 22% of the teacher's gain on songs it trained on and −3% on unseen songs. This part was already established in `reports/expert_iteration/REPORT.md`.

It is not the trust region and it is unlikely to be a bug. PPO's 0.95 nats of KL per sequence would allow about +0.11 of return if spent along the reward; it got +0.006, so roughly 0.3% of its movement was aligned with the reward (§3). The reward code, the evaluation and the gradients each have an independent positive control (§5).

No GPU was used, no model was run, and no earlier file was modified. Every number below is in `summary.json`.

![Where the gain goes](fig_where_the_gain_goes.png)

---

## 0. Protocol

| Check | Data (all written by earlier phases) | Units |
|---|---|---|
| 1, 2 | Frozen CRN rollouts from the diagnostics study: 8 Gumbel-max draws per (song, start). AIST++ reserved test: 8 songs × 2 starts = 16 slots, scored on [8, 1208). FineDance-12: 12 tracks × 2 starts = 24 slots, scored on [8, 712). | 128 and 192 rollouts |
| 1 (measured side) | Best-of-N gains from `reports/test_time_search/paired_differences.csv`: 3 independent runs, nested subsets of a 16-rollout pool, song-level bootstrap CI | 8 and 12 songs |
| 3 | PPO study2 training logs: 24 rounds × 8 (song, start) conditions × 8 draws = 1,536 trajectories per run over 76 conditions (20.2 per condition). Six runs whose return is the beat reward only: `ppo_terminal`, `ppo_causal`, `ppo_causal_kl3` × seeds 42, 43. The two `ppo_causal_kl3_div` runs add a diversity bonus to the return and are listed separately. | 6 runs |
| 4 | Track B locked training logs: 6 arms × 2 seeds, 30 to 40 rounds each | 12 runs |

Stored F1@100 values were recomputed from the stored event lists with the locked `scripts/beat_metrics.py` and reproduced exactly (max error 0) before any analysis. Bootstraps use 10,000 resamples, seed 10703.

## 1. Best-of-N gain is the expected maximum of sampling noise

Frozen is music-blind in its timing (F1 minus phase null +0.002; swapping or delaying the music changes nothing: `reports/diagnostics/REPORT.md` §1–2). The F1 of a rollout is therefore a draw from a noise distribution around the slot mean. If Best-of-N does nothing but keep the luckiest draw, its gain should equal the expected maximum of N draws from that distribution.

Two predictions, neither fitted to the search results:

* **Gaussian:** within-slot SD × E[max of N standard normals].
* **Resampled:** the exact expectation over every N-subset of the 8 stored draws, selecting with the search verifier (0.7·F1@100 + 0.3·BAS) and reading off F1@100. No distributional assumption; available for N ≤ 8.

| | Within-slot SD | N | Predicted, Gaussian | Predicted, resampled [95% CI] | **Measured** [95% CI] |
|---|---:|---:|---:|---:|---:|
| AIST++ | 0.082 | 2 | +0.046 | +0.047 [+0.043, +0.052] | **+0.042** [+0.029, +0.060] |
| | | 4 | +0.085 | +0.085 [+0.075, +0.098] | **+0.072** [+0.052, +0.090] |
| | | 8 | +0.117 | +0.116 [+0.094, +0.144] | **+0.101** [+0.086, +0.115] |
| | | 16 | +0.145 | — | **+0.131** [+0.111, +0.152] |
| FineDance-12 | 0.094 | 2 | +0.053 | +0.052 [+0.048, +0.057] | **+0.036** [+0.017, +0.058] |
| | | 4 | +0.097 | +0.095 [+0.087, +0.103] | **+0.068** [+0.048, +0.089] |
| | | 8 | +0.134 | +0.131 [+0.116, +0.147] | **+0.110** [+0.089, +0.133] |
| | | 16 | +0.166 | — | **+0.154** [+0.131, +0.178] |

Noise alone accounts for the whole Best-of-N gain and its log-linear growth in N. The measured gain is 87–90% of the Gaussian prediction on AIST++ and 69–93% on FineDance. The shortfall is expected: the search study first discards candidates with its quality gate, which the prediction ignores, and the two sides use different draws. Nothing beyond selection on noise is needed to explain Best-of-N.

For scale, the between-slot SD of slot means is 0.054 (AIST++) and 0.048 (FineDance): one rollout's luck is larger than the difference between songs.

*File:* `bon_order_statistics.csv`.

## 2. The luck is local in time and specific to the song

If a high-scoring rollout were a *better dancer* in some persistent sense, its good timing should show up throughout the clip, and RL would have a mode to shift mass toward. It does not.

| | AIST++ (16 slots × 8 draws) | FineDance-12 (24 × 8) |
|---|---:|---:|
| Correlation of F1 in the first half vs the second half of the same rollout, slot level removed [95% CI over slots] | **+0.03** [−0.11, +0.18] | −0.15 [−0.29, +0.01] |
| Mean correlation between quarters of the same rollout | −0.00 | −0.05 |
| Slot mean F1@100 | 0.407 | 0.378 |
| Best-of-8 winner, scored on its own song | **0.525** | 0.511 |
| The same winning dance, scored against the other songs' beats | **0.400** | 0.388 |
| Any draw, scored against the other songs' beats | 0.405 | 0.387 |

* **No persistence.** A rollout that is on the beat for its first 10 s is no more likely to be on the beat for the next 10 s. Its total F1 is a sum of unrelated local coincidences.
* **No transfer.** The winner is not a better dance; it is a typical dance whose phase happens to match this song. Against any other song it is at chance, exactly like a non-winner.

This is also why SMC beats Best-of-N at the same budget. Selecting whole dances can only keep a rollout that was lucky on average. Because luck is local, selecting every 5 tokens harvests it piece by piece. As an illustration only (segments cannot be spliced, so this is not an achievable procedure): taking the best of the 8 draws separately in each quarter of the clip gives 0.642 on AIST++ and 0.654 on FineDance, against 0.632 and 0.649 for the real SMC-8.

*File:* `luck_locality.csv`.

## 3. PPO on its own training songs: 6% of the headroom

PPO study2 visits each of 76 (song, start) conditions about 2.5 times, with 8 draws per visit. A condition-fixed-effects regression of the group-mean return on round number isolates learning from the song schedule. (The round-level "first fifth vs last fifth" comparison in `reports/track_a/study2/REPORT.md` does not: the songs differ between fifths.)

| Run | Fitted gain over 24 rounds | Last visit − first visit | Within-group SD | Best-of-8 − group mean |
|---|---:|---:|---:|---:|
| `ppo_terminal`-42 | +0.0064 | +0.0030 | 0.079 | 0.108 |
| `ppo_terminal`-43 | +0.0060 | +0.0038 | 0.081 | 0.108 |
| `ppo_causal`-42 | +0.0092 | +0.0035 | 0.078 | 0.105 |
| `ppo_causal`-43 | +0.0066 | +0.0022 | 0.082 | 0.111 |
| `ppo_causal_kl3`-42 | +0.0044 | +0.0012 | 0.078 | 0.106 |
| `ppo_causal_kl3`-43 | +0.0077 | +0.0027 | 0.080 | 0.107 |
| **Mean of the 6 beat-reward runs** | **+0.0067 ± 0.0007 (SE), 6/6 positive** | +0.0027 | 0.080 | **0.107** |
| `ppo_causal_kl3_div`-42 / -43 (return includes a diversity bonus) | +0.0273 / −0.0058 | +0.0213 / −0.0088 | 0.091 | 0.136 / 0.142 |

Return = 0.45·F1@100 + 0.30·F1@50 + 0.25·BAS minus jerk and stationarity guards.

* **The policy did move toward better rollouts, and the effect is real** (6/6 runs, one-sample t-test p = 0.0002; see the dependence caveat in §6).
* **It is small against what selection gets from the same batches.** Every batch contained a rollout +0.107 above its group mean. After 1,536 trajectories the policy's mean had moved +0.007: **6%** of that headroom.
* **Sample thinness.** 1,536 trajectories over 76 conditions is 20 trajectories per (song, start). Best-of-8 uses 8 trajectories for one output on one condition and then discards them.

**What the KL budget would have allowed (locked arm `ppo_causal_kl3`).** For a reward with standard deviation σ, the largest shift in mean reward that any policy within KL ≤ d of π0 can produce is σ·√(2d), attained by exponential tilting (Gaussian approximation). With σ = 0.079 and the measured 0.95 nats per sequence, that bound is **+0.109**, about the Best-of-8 gain. The policy got +0.006, which is 5.6% of the bound. Inverting the bound, a +0.006 shift needs 0.003 nats: **0.3% of the KL the policy spent was aligned with the reward.** The other 99.7% moved the policy in directions that did not change its expected return, which matches the diagnostics finding that the edits are spread evenly over time and over both token streams, not concentrated at beats (`reports/diagnostics/REPORT.md` §5). The trust region did not bind; the gradient estimate did.

**Why the gradient is weak.** Rewarding a winning rollout raises the probability of one 150-step sequence. Under π0 a typical sequence has log-probability near −88 nats (−0.58 per step, `reports/expert_iteration/REPORT.md` §2), so the sampled winners are a vanishing share of what the policy will draw next time. Expected return rises only if the update generalizes from the sampled sequences to the unsampled ones in the same context, which requires knowing *which* of the 300 token choices made the motion events land on beats. By §2 the answer is a set of unrelated local coincidences, each filtered through a decoder with a 198-frame receptive field. In-sample learning is already a generalization problem, and 20 trajectories per context do not resolve it.

*File:* `ppo_in_sample_by_run.csv`.

## 4. Track B: flat training F1, and a preference that does not carry to the next batch

Track B logs the mean F1@100 of each round's on-policy training rollouts.

| 12 runs (6 arms × 2 seeds) | First third | Middle third | Last third | Last − first [± SE over runs] | Runs that rose |
|---|---:|---:|---:|---:|---:|
| Training-rollout F1@100 | 0.388 | 0.397 | 0.388 | +0.001 ± 0.003 | 5/12 |

The six DPO runs also log, before each update, whether the current policy already assigns a higher likelihood ratio (vs π0) to this round's winners than to its losers. Round 1 is excluded (the policy is π0 there, so every margin is exactly 0). Over the remaining rounds this pre-update pair accuracy is **0.52 ± 0.02** against 0.50 for no learning. What DPO learns from one batch of winners says almost nothing about the next batch's winners, even though both come from training songs. `reports/expert_iteration/REPORT.md` §6 found the same for ExIt-DPO on unseen groups (0.48–0.56).

Round-level F1 is not corrected for the song schedule (Track B does not log conditions per round), so this table is weaker evidence than §3. It rules out a training-song gain of more than about +0.01. Track B draws 4 rollouts per condition, and Best-of-4 is worth about +0.07 (§1).

*File:* `track_b_training_by_run.csv`.

## 5. Is it a bug?

Each component has a positive control that uses the same code path:

| Component | Positive control |
|---|---|
| Reward code | Search optimizes the identical verifier to +0.215 F1@100 on AIST++ (8/8 songs) and +0.241 on FineDance, with gains on held-out detectors. |
| Evaluation | The phase null and the 250 ms music delay detect locking where it exists: humans (+0.055), the SMC-8 buffer (+0.230), and distilled students on seen songs (+0.050, removed by the delay). |
| Gradients | Finite-difference and autograd identities pass on CPU and T4 (`track_a/study2/cpu_checks.json`, `track_b/cpu_verification.json`, `expert_iteration/*_verification.json`); behaviour log-probabilities replay to ≤ 8.7e-5. |
| Optimizer direction | PPO's in-sample gain is positive in 6/6 runs (§3): the update points the right way and is too weak, not wrong. |

A bug that silently zeroed the learning signal would not produce a consistent positive in-sample slope.

## 6. What this changes in the write-up

| Earlier statement | Status |
|---|---|
| Synthesis hypothesis 3, "Noisy online RL gradients: **ruled out**" | **Overclaims.** The policy-gradient signal is measurably weak: 6% of the in-batch headroom and 0.3% of the spent KL. What Expert Iteration rules out is that fixing it is *sufficient*: a clean supervised signal still does not transfer. |
| Track A study2, "Optimization is no longer the bottleneck. Every endpoint improved on its training songs." | **Half right.** Every endpoint did improve (6/6), by +0.007 of return. Optimization is mechanically correct and remains a bottleneck in the sense of sample efficiency. |
| "The bottleneck is cross-song generalization from 38 songs" | **Stands, as the second of two gaps.** It is the binding limit for the distilled students. PPO and DPO never reached it. |

## 7. Limitations

* **Return, not F1 minus null, for PPO.** The training logs keep per-rollout returns and round-level F1, not motion events, so the in-sample gain cannot be tested against the phase null. Part of the +0.007 could be event-rate change rather than phase. That would make the true phase-locking gain smaller, not larger.
* **Dependent runs.** The six PPO runs share two seeds; runs with the same seed share the song schedule and their first batch. The SE and p-value in §3 treat runs as independent and are optimistic. The sign consistency (6/6) and the size relative to headroom are the robust parts.
* **The KL bound is a Gaussian approximation**, and the measured KL is on reserved-test rollouts, not training rollouts. Read "0.3%" as an order of magnitude.
* **Prediction and measurement use different draws and protocols** (§1): 8 CRN draws per slot vs nested subsets of 16 over 3 runs, and the quality gate is not modelled.
* **Small panels.** 16 and 24 slots. The FineDance split-half correlation is slightly negative with an interval that touches zero; the claim is "no positive persistence", not an exact zero.
* **No experiment was run.** The decisive test is a single-(song, start) PPO overfit control: concentrate all rollouts on one context and evaluate with fresh noise, the phase null and the 250 ms delay. If it locks, the failure is sample thinness; if not, within-song credit assignment is the wall. It is feasible on CPU (about 9 s per rollout on an M1) and has not been run.

## 8. Reproduction

```sh
conda activate 10703
python scripts/rl_vs_search_analysis.py       # ~1 minute, CPU only
```

The script reads `runs/diagnostics/diag_v1-20261130T083338Z/frozen/`, `runs/track_a/study2/` and `runs/track_b/track_b_final_locked-20261128T235729Z/`, which are not in git; the committed files in this folder are the reference. The cited statistics are registered in `scripts/final_data.py` under the `rlvs.` prefix and checked by `scripts/verify_final_numbers.py`.

**Artifacts:** `summary.json` · `bon_order_statistics.csv` · `luck_locality.csv` · `ppo_in_sample_by_run.csv` · `track_b_training_by_run.csv` · `fig_where_the_gain_goes.{png,pdf}`.
