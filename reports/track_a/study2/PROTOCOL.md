# Track A study2: diagnosis of study1 and pre-specified design

Written before any study2 GPU endpoint was trained. Selection uses validation only; the test
panels open once, for the locked arm, at both training seeds.

## Why study1 did not generalize

| Evidence (study1, read-only) | Value |
|---|---|
| Training return, first vs last quarter of 24 rounds (spread-42) | 0.292 → 0.289 |
| Training return, first vs last quarter (spread-43) | 0.285 → 0.296 |
| Final exact forward KL from π0 per action | 0.0032 nats |
| Within-group return std / best-of-4 headroom (validation screen) | 0.062 / 0.053 |
| Trajectories seen per endpoint | 384 (16 per round × 24 rounds, 8 songs) |
| Validation F1@100, spread-42 vs spread-43 | 0.4325 vs 0.4007 |
| Reserved-test F1@100, spread-42 vs spread-43 | 0.3980 vs 0.4186 |

1. **The policy never learned the training reward.** The return stayed flat, and the policy moved
   only 0.003 nats from π0. A single Adam step per batch at lr 2.5e-5 for 24 batches is too small
   an optimization budget to change behavior. The extra Adam steps are what PPO-style batch reuse
   adds.
2. **The selection margin was noise.** Two seeds of the same arm differed by 0.032 F1@100 on
   validation, and their order flipped on test. spread-42 won the seed-42, 4-song screen by 0.032
   over norm. That margin equals the seed-to-seed spread. Picking the max over six seed-42
   endpoints therefore favored a lucky draw (winner's curse).
3. **Terminal credit is very noisy.** One scalar per 150-action trajectory with G = 4 gives a
   leave-one-out baseline that mostly re-centers noise. Every action gets the same sign, even
   when its token can no longer affect the beats that decided the return.
4. **Capacity was not the limiting factor.** `gpt_head` is 6 of the 12 transformer blocks
   (≈43M parameters). The endpoints moved 0.003 nats, far short of what that capacity allows.
   Study2 therefore spends its budget on signal and optimization, not on unfreezing `gpt_base`.
5. **8 training songs from 4 genres.** FineDance transfer (−0.024 F1@100 for spread-42) suggests
   that the head drifted toward those 4 genres.

## Study2 design

* **Data.** The 38-song, 10-genre AIST++ pool from `configs/track_b_expanded_split.json` (read-only
  reuse of Track B's staged npz and manifest). The pool is disjoint from the 4 validation and 8
  reserved-test songs (checked in `cpu_checks.json`). Each round draws 8 conditions from 8
  distinct genres. Songs cycle within each genre, and the start index alternates. The audio
  offset is the track origin, matching evaluation.
* **Groups.** G = 8 independent draws per (song, start), 8 conditions per round, so 64
  trajectories per round. 24 rounds give 1,536 trajectories (4× study1). The round count was fixed at 24 after the 2-round GPU smoke (213–271 s per round, 8.1 GB peak) so that three arms × two seeds fit the $12 reservation cap.
* **Optimizer.** PPO-clip surrogate on the joint upper/lower action, ε = 0.2. Exact behavior
  log-probs come from the rollout and are verified to 2e-4 (joint, float32 GPU batching) at the first minibatch. 3 epochs × 4
  minibatches per round (≤ 288 Adam steps, vs 24 in study1). An early stop fires when the k3
  approximate KL(behavior‖current) exceeds 0.03. Gradient-norm clip 1.0, lr 2e-5. Exact
  full-vocabulary forward KL to π0 (β = 0.12) and an entropy bonus (0.025) keep study1's
  spread regularizers.
* **Return.** Identical to study1: 0.45 F1@100 + 0.30 F1@50 + 0.25 BAS minus the jerk and
  stationarity guards.
* **Arms (both seeds 42 and 43).**
  * `ppo_terminal`: every action's advantage is the group leave-one-out terminal return divided
    by the group return std.
  * `ppo_causal`: the return is written as exact per-frame increments. F1 telescopes over event
    prefixes, BAS is booked 30 frames after each beat, and guards are booked at the last frame.
    The action that samples token j is credited only with increments at frames ≥ 8j − 198 − 22.
    198 is the measured decoder receptive field, and 22 is the event-detector context. The
    baseline is the leave-one-out mean of the same step's reward-to-go across the 7 other draws
    of the same condition. The scale is the same per-group return std as `ppo_terminal`, so the
    arms differ only in credit assignment. At step 0 the two advantages coincide (checked on CPU).
  * `ppo_causal_kl3`: `ppo_causal` with Track B's anchor strength, forward-KL β = 0.3, as a
    diversity-protection contrast. This arm was added together with the 24-round decision,
    before any study2 endpoint existed.
* **Selection.** Validation only: 4 songs × 2 starts × 3 draws at evaluation seeds 10703 and
  20703, averaged. Both seeds must pass the study1 quality gates. Among eligible arms, the arm
  with the higher mean over seeds of weighted alignment minus the violation cost wins. No
  single-seed selection.
* **Locked evaluation.** Frozen plus the locked arm at seeds 42 and 43 on validation, the 8-song
  reserved test (20 s), Track A's 4-track FineDance panel (20 s), and Track B's 12-track FineDance
  panel (12 s, `[8,712)`). Prompts, draws, seeds and batches are identical, so frozen code
  hashes must reproduce study1 and Track B exactly. Track B and bc_pilot endpoints are rescored
  from their stored rollouts with the same metric code.
* **Budget.** Cumulative worker reservations are capped at $12 in `infra/modal_track_a_study2.py`.
