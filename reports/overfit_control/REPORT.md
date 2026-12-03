# Single-context PPO overfit control: PPO can lock to a song it sees 1,536 times, and what it learns is one memorised dance

**Question.** `reports/rl_vs_search/REPORT.md` found that study2's PPO kept 6% of the gain that picking the best of its 8 rollouts gives, on its own training songs, from about 20 rollouts per (song, start). It left one confound open: were the rollouts spread too thin, or can a policy gradient not extract this reward signal even with many rollouts on one piece of music?

**Answer.** The rollouts were spread too thin. Given about 200 or more rollouts per context, the same PPO code gains on its training music well beyond the phase null, with or without its KL anchor. But what it learns is a single dance tied to that exact input. Nothing carries over to anything else we tested.

1. **Concentrated on one context, the same PPO code locks to it.** All 1,536 rollouts of a run went to one (song, start) instead of 76. With study2's settings unchanged, beat F1@100 rose from 0.354 to 0.554 while the phase null of the same rollouts stayed at 0.371: a beat-lock gain of +0.182 (95% CI +0.162 to +0.201). Without the KL anchor and with a 5 times larger step, F1 reached 0.944 (gain +0.621). Both arms meet the decision rule that was fixed before training ("locks"). Both pass the best-of-8 level of the frozen policy (0.466), at rounds 8 and 5.
2. **It replicates on three more songs, strongly only without the anchor.** The unanchored arm gains +0.085 to +0.621 on 4 of 4 songs. Study2's settings gain on 4 of 4 as well, but only +0.029 to +0.049 on the other three. A second seed on the primary context locks under both settings (+0.193 and +0.152), so the lock is robust, but the size of the unanchored gain is not: +0.621 was one seed's outcome.
3. **The lock is one memorised dance for one exact input.** On its training context the unanchored policy emits the same motion-event sequence in all 64 evaluation draws (draw agreement 1.00; the frozen policy scores 0.22). Shift the same music by 250 ms and it is back at chance: F1 0.370 against the original beats and 0.358 against the shifted ones. Over the four songs, the gain on the other excerpt of the same song averages −0.001 under both settings, and the gain on the 8 held-out songs averages −0.004 and −0.010.
4. **Sharing the budget across songs locates the thin-sample regime.** Under study2's settings the gain per song is about the same whether a song gets all 1,536 rollouts or 192 of them (+0.074 and +0.056 over the phase null; 1.01 and 0.68 of the best-of-8 headroom in return units). At study2's own 20 rollouts per song it is 0.06 of the headroom. Training on 8 songs at once brought no transfer either: −0.002 and −0.001 on held-out songs.

So the first of the two gaps in `rl_vs_search` is a sample-cost gap, and closing it does not help: the policy learns the lucky rollout for one context, which is what Best-of-N finds with 8 samples at test time. The binding constraint is generalization, and it already fails between two excerpts of the same song.

Every number below is in `summary.json`; the tables are generated into `tables.md`.

![Overfit control](fig_overfit_control.png)

---

## 0. Protocol

Everything in this section except the secondary arms was fixed in `configs/overfit_control.json` before the first training round.

| Item | Setting |
|---|---|
| Code | `scripts/overfit_control.py` subclasses study2's trainer and calls its `ppo_round` unchanged: same reward (0.45·F1@100 + 0.30·F1@50 + 0.25·BAS minus guards), causal credit, leave-one-out baseline in groups of 8, 3 epochs of 4 minibatches of 16, clip 0.2, target-KL stop 0.03, Adam, gradient clip 1.0 |
| Budget | 24 rounds × 64 rollouts = 1,536 rollouts per run, the same as one study2 run |
| The one change | Schedule. Study2 gave each round 8 different (song, start) conditions drawn from 76, about 20 rollouts per condition over a run. Here all 8 groups of every round are the same condition, so it receives all 1,536 |
| Primary context | `mKR1`, start 1: the first condition of round 1 in study2's seed-42 schedule |
| Arm `study2` | study2's `ppo_causal` settings: forward-KL anchor 0.12, entropy bonus 0.025, learning rate 2e-5 |
| Arm `loose` | PPO given every chance to overfit: no anchor, no entropy bonus, learning rate 1e-4 |
| Primary outcome | Beat-lock = F1@100 minus the shifted-beat phase null (mean F1 against the beat track shifted by −60 to +60 frames in steps of 4), on the 64 fresh rollouts each round samples before its update |
| Evaluation of the final actor | 64 Gumbel-max draws per condition with common random numbers against Frozen: the training context; the same context with the music delayed by 15 frames (250 ms); the other start of the same song; the 8 reserved-test songs × 2 starts |

**Decision rule (written before training).** "Locks" if the mean beat-lock over the last quarter of rounds exceeds the frozen baseline by at least +0.05 F1, about half of the best-of-8 gain, with a 95% interval above zero, and the CRN evaluation of the final actor agrees in sign. "Does not lock" if the 95% interval lies below +0.05. Otherwise inconclusive.

**Secondary arms.** Sixteen further runs were added on 2 December 2026 while the two primary arms were at rounds 2 to 3 of 24: the same two settings on three other single contexts (`mLO1`:1, `mMH4`:0, `mJB1`:0), a second seed on the primary context, a dose series in which 2, 4 or 8 contexts share every round, and a 36-round extension. Their contexts are the first 8 conditions of the same study2 schedule, taken in order. The decision rule applies to the primary arms; the secondary arms are reported as replication, dose-response and extension.

All runs used Modal T4 workers. The frozen policy evaluated on the T4 reproduced the local numbers under the same noise before any training.

## 1. Primary result: both arms lock

| | Frozen | `study2` settings | `loose` |
|---|---|---|---|
| F1@100, rounds 19–24 (384 on-policy rollouts) | 0.354 | 0.554 | 0.944 |
| Phase null of the same rollouts | 0.353 | 0.371 | 0.321 |
| Beat-lock gain over Frozen [95% CI] | | +0.182 [+0.162, +0.201] | +0.621 [+0.605, +0.637] |
| Same, against the frozen CRN evaluation only (the rule's baseline) | | +0.189 [+0.163, +0.215] | +0.628 [+0.605, +0.652] |
| Final actor, 64 CRN draws, paired with Frozen | | +0.177 [+0.138, +0.215], 54 of 64 draws | +0.635 [+0.613, +0.659], 64 of 64 |
| Decision | | **locks** | **locks** |
| First round at or above Frozen's best-of-8 level (0.466) | | 8 | 5 |
| Training-return gain as a multiple of the round-1 best-of-8 headroom (study2 spread: 0.06) | | 2.1 | 4.7 |

The gain is timing and not event count. The phase null moves by +0.018 (`study2`) and −0.032 (`loose`) while F1 moves by +0.200 and +0.590. Motion-event rate goes from 1.85 to 2.09 and 1.55 events per second, and RMS jerk falls from 399 to 296 and 326.

The frozen baseline in the gain rows pools the 64 round-1 rollouts, which are sampled before any update, with the 64-draw frozen CRN evaluation (128 rollouts, beat-lock +0.002).

`loose` plateaus from round 13 at F1 0.94 to 0.95 and its PPO update stops early on the KL threshold in 14 of 24 rounds. `study2` levels off at about 0.55 (§5).

## 2. Replication on three more songs

The same two settings and seed on three more single contexts from the study2 schedule (Table 1 in `tables.md` has every column).

| Context | Frozen F1 | `study2` settings: beat-lock gain [95% CI] | `loose`: beat-lock gain [95% CI] |
|---|---|---|---|
| `mKR1`:1 (primary) | 0.354 | +0.182 [+0.162, +0.201] | +0.621 [+0.605, +0.637] |
| `mLO1`:1 | 0.332 | +0.029 [+0.011, +0.046] | +0.205 [+0.188, +0.222] |
| `mMH4`:0 | 0.440 | +0.038 [+0.025, +0.051] | +0.085 [+0.073, +0.097] |
| `mJB1`:0 | 0.362 | +0.049 [+0.034, +0.064] | +0.192 [+0.179, +0.206] |
| Mean of 4 | | +0.074 | +0.276 |

* **`loose` locks on 4 of 4 contexts.** Every gain exceeds +0.05 and is 1.7 to 5.3 times that context's best-of-8 gap.
* **`study2` settings gain on 4 of 4, and clear the +0.05 threshold on one.** The primary context turned out to be the most favourable of the four. In study2's own units, the training-return gain is 0.2 to 2.1 times the round-1 best-of-8 headroom, against 0.06 when the same budget was spread over 76 contexts.
* **At this seed the unanchored settings extract more.** Given the same 1,536 rollouts, `loose` gains 2 to 7 times what `study2` settings gain (ratios of the two columns: 3.4, 7.2, 2.2, 3.9). The second seed on the primary context reverses the order (§5), so this is a tendency in 4 of 5 paired comparisons and not a fixed factor.
* **Raw F1 would overstate one of these.** On `mMH4` both settings raise the motion-event rate, from 2.2 per second to 3.0 and 3.5, and the phase null rises with it, from 0.446 to 0.511 and 0.554. The raw F1 gains of +0.103 and +0.193 shrink to +0.038 and +0.085 once the null is subtracted. RMS jerk rises on `mMH4` and `mJB1` (450 to 570 and 537 to 623 under `loose`) and falls on the primary context.

## 3. What the policy learned: one dance for one input

Table 2 (`tables.md`) evaluates each final actor against Frozen on the same noise. Three things stand out.

**The lock is a collapse onto one dance.** Draw agreement is the share of one draw's motion events that fall within 50 ms of an event in another draw of the same context. Independent frozen draws agree at 0.20 to 0.26. On their training contexts the `loose` actors agree at 1.00, 0.57, 0.96 and 0.85, and the `study2`-settings actors at 0.49, 0.22, 0.37 and 0.21. For the primary `loose` actor all 64 draws give one identical event list; on `mMH4` there are 5 distinct lists in 64. The actors sit 24 to 59 nats per sequence from Frozen on their training context (`loose`) and 3.5 to 6.7 (`study2` settings).

**The dance is tied to the exact audio, and it does not follow the music.** Delay the same music by 250 ms and 7 of the 8 single-song actors of seed 42 return to the frozen level: paired gains of −0.013 to +0.028, none with an interval clear of zero. A policy that followed the beat would now score against the delayed beats, and one that replayed its dance regardless of the input would keep its score against the original beats. The primary `loose` actor does neither: F1 0.370 against the original beats and 0.358 against the delayed ones, where it scored 0.951 without the delay. Its draws also disagree again (0.22) and its distance from Frozen falls from 43 to 16 nats. The memorised dance is a response to one specific input sequence; a 15-frame shift is an input it has not seen. The one exception points the same way. `loose` on `mJB1` keeps +0.096 under the delay by partly replaying its dance: 0.517 against the original beats and 0.289 against the delayed ones, below Frozen's 0.383. No actor follows the shifted music. Across all 18 runs, raw F1 against the delayed beat track is within −0.104 to +0.039 of Frozen (Table 2). The two intervals above zero, +0.039 and +0.024, are runs that include `mMH4`, where the event rate rose.

**Nothing transfers to other music.**

| Evaluation condition | `study2` settings, mean of 4 runs (range) | `loose`, mean of 4 runs (range) |
|---|---|---|
| Training context | +0.075 (+0.029 to +0.177) | +0.295 (+0.095 to +0.635) |
| Same music, +250 ms | −0.002 (−0.013 to +0.012) | +0.028 (−0.010 to +0.096) |
| Other start of the same song | −0.001 (−0.017 to +0.033) | −0.001 (−0.015 to +0.026) |
| 8 held-out songs | −0.004 (−0.015 to +0.012) | −0.010 (−0.014 to −0.004) |

Apart from the delayed `mJB1` case above, the only intervals clear of zero outside the training context are also on `mJB1`: its other start gains +0.033 [+0.010, +0.056] under `study2` settings and +0.026 [+0.003, +0.048] under `loose`. Both are a tenth to a half of the gain on the training excerpt of that song. On held-out songs every interval includes zero, and the actors stay close to Frozen there (1 to 13 nats per sequence, against 24 to 59 on the training context): the edit to the policy is local to the input it was trained on.

## 4. Sharing rollouts across songs (dose series)

Six runs split the same 1,536 rollouts over 2, 4 or 8 contexts, with every context present in every round (Table 3 in `tables.md` has each song). Study2 itself is the 76-context end of this series, with 8 of its 76 contexts in any one round.

| Rollouts per context (contexts sharing the run) | about 20 (76, study2) | 192 (8) | 384 (4) | 768 (2) | 1,536 (1, mean of 4 songs) |
|---|---|---|---|---|---|
| `study2` settings: training-return gain / best-of-8 headroom | 0.06 | 0.68 | 0.69 | 0.67 | 1.01 |
| `study2` settings: beat-lock gain, mean over the run's songs | not logged | +0.056 | +0.056 | +0.086 | +0.074 |
| `loose`: training-return gain / best-of-8 headroom | | 0.96 | 1.83 | 3.86 | 2.85 |
| `loose`: beat-lock gain, mean over the run's songs | | +0.095 | +0.139 | +0.460 | +0.276 |
| `loose`: songs × mean gain | | 0.76 | 0.56 | 0.92 | 0.28 |

* **With the anchor, 192 rollouts per song buy as much as 1,536.** The per-song gain under `study2` settings is +0.056, +0.056, +0.086 and +0.074 across an eightfold range of rollouts per song. Eight songs sharing one run each gain about as much as one song given all of it. In this range samples are not the limit; the anchor is, which is also why 12 extra rounds add nothing (§5).
* **Between 192 and 20 rollouts per song the gain falls about tenfold.** The training-return gain is +0.071 with 8 songs and +0.007 in study2, for about ten times fewer rollouts per song. This is the thin-sample regime, and study2 ran in it. The step compares two experiments: in study2 a context also comes back only about every tenth round, so its updates are not reinforced in between.
* **Without the anchor, more songs means less per song but not less in total.** The per-song gain falls from +0.460 with 2 songs to +0.139 with 4 and +0.095 with 8, while songs × mean gain stays between 0.56 and 0.92, above the single-song average. PPO memorises several songs at once without loss; 7 of the 8 songs gain individually when 8 share the run.
* **More training songs did not bring transfer.** With 8 songs the final actors gain −0.002 and −0.001 on held-out songs and −0.011 and −0.002 on the other excerpts of their own songs. With 4 songs the held-out gains are −0.010 and −0.027 (the second interval just excludes zero, on the negative side), and with 2 songs +0.019 and −0.020. Going from 1 to 8 contexts shows no sign of a rule that carries over; 8 is of course far from many.
* **Per-song entries are noisy.** At 192 rollouts per song a song's estimate rests on 48 late rollouts and 16 frozen ones. For example `mMH4` gains +0.262 under `study2` settings when 8 songs share the run and +0.038 on its own. The run means are the stable quantity.

With two songs the unanchored actor again shows the replay signature under the 250 ms delay: it keeps +0.200 against the original beats (F1 0.553) and scores 0.236 against the delayed ones.

## 5. Second seed and 36 rounds

**Second seed on the primary context.**

| | `study2` settings | `loose` |
|---|---|---|
| Seed 42: beat-lock gain [95% CI], F1 at rounds 19–24 | +0.182 [+0.162, +0.201], 0.554 | +0.621 [+0.605, +0.637], 0.944 |
| Seed 43: beat-lock gain [95% CI], F1 at rounds 19–24 | +0.193 [+0.172, +0.215], 0.571 | +0.152 [+0.136, +0.168], 0.502 |
| Seed 43: final actor on delayed music / other start / held-out songs | +0.004 / −0.015 / −0.009 | +0.011 / −0.004 / −0.011 |

All four runs meet the +0.05 rule and none transfers. The `study2`-settings result is stable across seeds. The unanchored result is not. At seed 42 the policy fell onto one high-scoring dance between rounds 6 and 9 (F1 0.511 to 0.843) and every draw then repeats it. At seed 43 it climbed steadily, was still rising at round 24 (0.528 in that round) and its draws agree at 0.67. With no anchor, which dance the policy collapses onto, and how soon, depends on the sampling noise of the early rounds. The headline value of 0.944 should be read as what unanchored PPO can reach on one context, not what it reliably reaches in 24 rounds.

**36 rounds instead of 24.** The extension uses the same seed, and its first 24 rounds reproduce the primary runs exactly. Neither arm gains from 12 more rounds: `study2` settings sit at F1 0.557 in rounds 31–36 against 0.554 in rounds 19–24, and `loose` at 0.951 against 0.944. Transfer is unchanged: +0.002 and −0.005 on held-out songs, +0.011 and +0.020 under the delay. The anchored policy is not on its way to the unanchored one's level; the anchor holds it at an intermediate point where about half of the draws' events agree (0.54).

## 6. What this changes in the project's account

| Earlier statement | Status |
|---|---|
| `rl_vs_search` §7: "The decisive test is a single-(song, start) PPO overfit control ... If it locks, the failure is sample thinness; if not, within-song credit assignment is the wall." | **Run, and it locks.** The failure at study2's sample density is sample thinness plus a conservative update, not within-song credit assignment. |
| `rl_vs_search` gap 1: PPO captured 6% of its best-of-8 headroom on training songs | **Stands as measured at about 20 rollouts per context.** At 192 to 768 rollouts per context the same update captures about 0.7 of the headroom, at 1,536 it captures 0.2 to 2.1 times the headroom depending on the song, and without the anchor 1.9 to 4.7 times. |
| "The update is too weak, not wrong" | **Confirmed.** The same code, reward and credit assignment lock when given the samples. This is also a positive control for the training pipeline. |
| Hypothesis 5, "RL collapses diversity: refuted" | **Stands for the spread-trained policies it was measured on.** Under concentration the lock is itself a collapse on the training context (draw agreement up to 1.00), with diversity untouched everywhere else. |
| "The bottleneck is cross-song generalization from 38 songs" | **Sharpened.** Generalization already fails between two excerpts of one song and across a 250 ms shift of the same audio. What a weight update learns here is a lookup from an audio excerpt to a dance. |

The two gaps of `rl_vs_search` are therefore one obstacle met at two sample densities. With few rollouts per context PPO learns almost nothing. With many it learns each context separately, as Expert Iteration's students did with supervised targets. In neither case does it learn a rule that moves with the beat.

It also puts a price on the RL route. Memorising study2's 76 training contexts at this rate would take about 117,000 rollouts, 76 study2 runs, and on this evidence would still not help on a new song. Causal SMC reaches a better-than-best-of-8 dance for any song with 8 particles at test time, because it searches on the song it is asked about and nothing has to transfer.

This control does not show that RL cannot learn beat-following in principle. It shows that with this reward, this policy and tens to thousands of rollouts per context, the cheapest solution PPO finds is per-context memorisation. The untested alternative is unchanged from the earlier reports: far more distinct songs, or an input encoding that is relative to the beat so that song identity is not available as a key.

## 7. Limitations

* **One context per run, four songs.** The single-context result rests on four (song, start) contexts and, for the primary context, two seeds. The primary context is the most favourable of the four under both settings; the size of the lock varies by a factor of six to seven across songs and, without the anchor, by a factor of four across two seeds.
* **The primary context was not chosen blind to the model.** It is the first condition of study2's schedule, fixed before training, but it was fixed by rule and not at random.
* **Two settings differ in three things.** `loose` removes the anchor, removes the entropy bonus and raises the step size together, so their separate effects are not identified.
* **Transfer is tested on 64 draws per condition.** The intervals in Table 2 are about ±0.03 wide, so a transfer effect smaller than that would not be seen. The 8 held-out songs get 4 draws per (song, start).
* **The "other start" is not independent music.** It is another excerpt of the same recording, which makes the null transfer more informative, not less, but it is one excerpt per song.
* **Quality was not rated.** RMS jerk and event rate are reported; nobody watched these dances. On `mMH4` the unanchored policy raises its event rate from 2.2 to 3.5 per second, which the phase null corrects for and a viewer might not forgive.
* **The dose series confounds two things, and has a gap.** When K contexts share a round, each gets fewer rollouts and the update also averages K gradients. That is study2's situation, so it is the right comparison, but it cannot say which of the two matters. Nothing was run between 192 and 20 rollouts per song, so the location of the drop inside that decade is unknown, and the study2 point is in training-return units because study2 did not log motion events.
* **Eight songs is not many.** The absence of transfer with 1 to 8 training contexts says nothing about hundreds.
* **Compute hardware.** Modal ran at most 10 T4 workers at a time, so the late arms queued; this changes when they ran, not what they computed.

## 8. Cost and reproduction

The 18 runs, two one-round smoke tests and one evaluation-only rerun were billed $27.60 in total, against $39.14 reserved by the launch caps. The figure is from Modal's billing report, filtered to this app, and is recorded in `billing.json` (`scripts/overfit_control_billing.py`) with the launch reservations for cross-checking. This control ran after the project's original GPU budget was spent; the team raised the budget for it on 2 December 2026.

```sh
# training and evaluation (Modal T4; needs the project volume and an explicit cap)
modal run --detach -m infra.modal_overfit_control --arms study2,loose --cap-usd 3.60
modal run --detach -m infra.modal_overfit_control --jobs <names from configs/overfit_control.json> --cap-usd <cap>
modal run -m infra.modal_overfit_control --retrieve-only [--jobs <names>]     # fetch results from the volume

# analysis (CPU, about a minute)
python scripts/overfit_control_analysis.py
python scripts/overfit_control_billing.py
```

The analysis reads `runs/overfit_control/<run>/{training.json, eval_final.json}`, which are not in git; the committed files in this folder are the reference. The statistics the poster, paper and Q&A sheet cite are in `headline.json`, registered in `scripts/final_data.py` under the `oc.` prefix and checked by `scripts/verify_final_numbers.py`.

The `study2`-settings primary arm reached its time limit during the evaluation step, after training had finished and been saved. Its evaluation was rerun from the saved actor with the same noise seeds; the two conditions that had completed before the limit reproduced exactly.

**Artifacts:** `summary.json` · `headline.json` · `tables.md` · `runs.csv` · `learning_curve.csv` · `eval_contrasts.csv` · `billing.json` · `fig_overfit_control.{png,pdf}`.
