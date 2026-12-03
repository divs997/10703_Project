# Poster session: 5-minute talk, demo playback, and Q&A

Written for the simplified poster, `poster_v2.pdf` (40 × 30 in). Every number here is checked against `reports/` by `scripts/verify_final_numbers.py`. The talk follows the rubric order, motivation → method → results → impact, and walks the poster left to right.

## 1. Five-minute talk

About 860 words, which is about 5:20 at 160 words a minute. Without the italic sentences (about 110 words) it is about 4:45, so plan to drop them and add one back only if you are ahead of time. Point at the panel in brackets as you speak. The contributions are named once in Motivation and are listed in the green box.

**0:00–0:50 · Motivation and contributions** [strip, top row; then the green box]

> A dance that ignores the beat is not really a dance. Bailando++ turns music into motion that looks plausible, but look at the top row of the strip: these are the frozen model's poses at nine music beats, and a dot is green when a motion beat lands within 100 milliseconds of a music beat. It hits about as many as chance. The beat score cannot be differentiated through discrete pose tokens and a beat detector, so RL is the natural tool. Our question: can deep RL fine-tune this model to dance on the beat of songs it has never heard? We contribute three things: an evaluation against chance in which no RL method follows unseen music, a test-time sampler that does, and a diagnosis of why RL fails. *We expected to end with a ranking of RL methods. We ended with a different tool.*

**0:50–1:55 · Method** [panel 1: MDP table, timeline, then cards A and B]

> As an MDP, the state is the music plus the tokens so far, the action is the next pose tokens, and the reward is a beat verifier: the F1 of those hits. Chance is about 0.405, which we measure by scoring the same dance against shifted beats, and human dancers score 0.436. *The scale is narrow, so we evaluate with sixteen draws per song and shared sampling noise.*
>
> The goal is more reward while staying close to the pretrained policy, and we solved it in two ways. A: train. We updated the policy with six RL methods, from actor-critic and PPO to Expert Iteration, then sampled once. *One technical point: a reward is final only 220 frames after its token, because of the decoder and the beat detector, and every method uses that exact delay for credit assignment.*
>
> B: keep the weights frozen and steer. We run eight particles, score the partial dances with the verifier, drop the off-beat ones and copy the rest. That is sequential Monte Carlo, and it targets the optimum of a KL-regularized RL objective: the pretrained policy reweighted by the exponential of the reward. Our addition is a lookahead twist: it scores each new chunk right away instead of waiting out the 220-frame delay. Training stores the solution in the weights. Steering solves it again for each song.

**1:55–2:50 · Result** [panel 2]

> Here is what happened on unseen music. Each blue dot is one trained policy. On AIST++ the best one gains 0.007 over the frozen model, which is noise: every trained policy is within 0.008 of its chance level, and humans are 0.055 above theirs. Picking the best of eight samples gains 0.101. Steering gains 0.215: beat F1 goes from 0.417 to 0.632, on 8 of 8 songs. On FineDance, a dataset the model never saw, it goes from 0.408 to 0.649, on 12 of 12 tracks. No weight updates, and at 7.3 GPU-seconds for a twenty-second dance it is faster than real time.
>
> *Is it just gaming the verifier? About 60% of the gain transfers to a different beat detector that steering never saw, and motion quality and diversity hold.*

**2:50–4:05 · Why** [panel 3]

> The obvious question, and the one our TA asked: if picking the best of eight rollouts already helps, and RL rewards the best rollouts, why does RL not get there? Our answer is that RL does learn the beat, but only for music it trained on.
>
> The top chart is a control. We took the same PPO code and gave one song the whole run, 1,536 rollouts. It locks: beat F1 on that song goes from 0.354 to 0.554. But look at the next two bars. Delay the same music by 250 milliseconds and the lock is gone. Play new songs and the gain is zero. PPO has memorized one dance for one input. On the right, students distilled from the steering teacher do the same: +0.050 on songs they trained on, nothing on new songs.
>
> The bottom chart shows the cost. In our real runs each song excerpt got about 20 rollouts, and PPO learned 6% of what best-of-eight finds in the same batch. It needs hundreds of rollouts per song to catch up. Best-of-eight needs eight, at test time, on any song.
>
> So search only has to find a lucky rollout for the song in front of it. Training has to turn that luck into a rule that carries across songs, and from 38 songs it memorizes instead.

**4:05–4:30 · See it** [strip, then the laptop]

> You can see the difference in the strip. Same music, one sample each: the frozen model hits 5 of 9 beats, the RL fine-tuned one 3, the steered one 7. *These are single draws; the evidence is the 8 of 8 and 12 of 12 above.* Let me play ten seconds of the clip.

**4:30–5:00 · Impact** [the green box]

> So what does this change? For anyone fine-tuning a pretrained generator against a cheap verifier, steering at test time is a strong baseline that needs no training, and an RL method has to beat it on unseen inputs, not on training ones. And check any RL gain against chance: our own early wins were sampling noise. The open question is perceptual. Steered dances score 0.632 where human dancers score 0.436, so are they musical or metronomic? That is what our human study will test. Happy to take questions.

### Shorter versions

**Two minutes** (if the judge is in a hurry): say Motivation up to and including the contributions sentence, the "A" and "B" paragraphs of Method without the italics, the Result paragraph without the verifier-gaming sentence, the first two paragraphs of Why, and the first sentence of Impact.

**Thirty seconds:** "RL fine-tuning never made Bailando++ follow unseen music; it memorizes training songs. Steering the frozen model with causal SMC at test time does it on every test song, 0.417 to 0.632, with no training."

### Delivery checklist

- Rehearse aloud with a timer until the full talk lands between 4:40 and 5:10.
- Decide who speaks which block. A natural split is Motivation and Method, then Result and Why, then See it and Impact.
- Stand to the side of the panel you are describing and point at one thing per sentence.
- Queue the clip before the session, with the laptop volume up (section 2).
- Keep the backup figures (`qa_backup_figures.pdf`, section 4) open in a second window.

## 2. Demo video playback guide

All clips are four panels side by side with synchronized audio, start 0, first draw or run. Per-clip F1 values are single draws: use them to choose clips, not as evidence.

Queue these in a playlist before the session, laptop volume up, in this order:

| Order | File | Panels (left to right) | What to say | Per-clip F1@100 |
|---|---|---|---|---|
| 1 (lead) | `reports/test_time_search/mJB3_tts_comparison.mp4` | Frozen N=1 · DPO N=1 · Best-of-8 · SMC-8 | "Watch the right panel land on the beat. Same model, no training." | Frozen 0.42, DPO 0.49, SMC-8 0.67 |
| 2 | `reports/test_time_search/fd_012_tts_comparison.mp4` | same | "This is FineDance, a dataset the model never saw." Matches the keyframe strip in Figure 6. | Frozen 0.50, DPO 0.42, SMC-8 0.72 |
| 3 | `reports/expert_iteration/mJB3_exit_comparison.mp4` | Frozen · ExIt-SFT head · ExIt-SFT music+LoRA · SMC-8 | "The two middle panels were trained to imitate the right one. On a new song they look like the left one." | see panel labels |
| 4 (if asked about musicality) | `reports/musicality_rl/fd_012_musicality_comparison.mp4` | Frozen · DPO · beat DPO · music_trans + demos | "The right panel is the only trained policy that moved our accent metric out of domain. The effect is small; you may not see it." | see panel labels |

Clips to avoid as an opener:

- `reports/test_time_search/mHO2_tts_comparison.mp4`: on this one draw Frozen happens to score 0.57 and SMC-8 0.48. It is a fair example of single-clip noise if someone asks, and a bad first impression otherwise.
- `reports/test_time_search/mJB0_tts_comparison.mp4`: Best-of-8 (0.63) beats SMC-8 (0.49) on this draw.

Honest framing to use every time: "These are single samples. The claim is the 8 of 8 and 12 of 12 songs in Figure 4, not this clip."

Useful prompt for the visitor: "Does the right panel look musical to you, or robotic?" Their answer is exactly our open question, and it leads into the human study.

## 3. Q&A cheat sheet

**Answer shape for every question:** one-sentence answer, one number, point at one figure. Stop there unless asked for more.

**Rehearse these five aloud first:** questions 1, 2, 4, 6 and 11. They are the most likely.

**1. Picking the best of N rollouts works, and RL rewards the best rollouts. Why doesn't RL get there? Is it a bug?**
Search only has to *find* a lucky rollout. Training has to learn *why* it was lucky, and it has to generalize twice. Point at poster panel 3, then show backup pages B2 and B3.

- **Best-of-N is selection on sampling noise.** The frozen model's F1 varies by SD 0.082 between draws of the same song. The expected maximum of 8 such draws predicts a gain of +0.117; we measured +0.101.
- **The luck is local and song-specific.** The two halves of a rollout are uncorrelated (r = +0.03). A Best-of-8 winner scores 0.525 on its own song and 0.400, chance, against any other song. A winner has no reusable property to reinforce.
- **Gap one: from the sampled rollouts to the rest of the same song.** PPO did move the right way on its own training songs, +0.007 of return in 6 of 6 runs. But every training batch already held a rollout +0.107 above the batch mean. PPO captured 6% of that, from about 20 rollouts per song and start. The trust region was not the limit: its KL budget would have allowed about +0.11. Track B's training F1 is flat, 0.388 to 0.388.
- **The control: give one song the whole budget.** Same PPO code, all 1,536 rollouts on one song and start instead of 76. It locks: beat F1 goes from 0.354 to 0.554 with the settings unchanged, +0.182 over the phase null, and to 0.944 without the KL anchor (0.502 on a second seed). Across four songs the unanchored version gains +0.085 to +0.621. So gap one is sample cost. But what PPO learns is one memorised dance. All 64 test draws come out identical, the same music delayed by 250 ms puts it back at chance (0.370), and held-out songs gain −0.004. It has learned the lucky rollout for one input, which Best-of-8 finds with 8 samples at test time. Eight songs sharing one run still gain +0.056 each and still transfer nothing (−0.002).
- **Gap two: from seen songs to unseen songs.** Forcing gap one closed with supervised targets from search recovers 22% of the teacher's gain on training songs and nothing on new ones (Figure 3).
- **Not a bug.** Search optimizes the same reward code to +0.215. The evaluation detects locking in humans, in SMC and in seen-song students. The gradient checks pass, and PPO's in-sample slope has the right sign in every run: the update is too weak, not wrong.

**2. Is SMC really deep RL? This is a DRL course.**
Yes, in the control-as-inference sense. SMC samples from the reward-tilted policy π*(x) ∝ π₀(x)·exp(ηR(x)), which is the optimal policy of a KL-regularized RL problem, the same objective our KL-anchored training methods optimize. Training amortizes that policy into weights; SMC computes it per song. And the project is mostly DRL in the standard sense: six trained families (actor-critic with GAE, PPO with a leave-one-out baseline, AWR, online DPO, musicality RL, Expert Iteration), plus the exact credit-assignment measurement they all share. Expert Iteration is literally search as the expert and a network as the apprentice.

**3. Why did the 3-draw RL gains vanish?**
Two reasons. The metric's chance level is about 0.405 and everything we measured sat within 0.02 of it. And three draws per prompt gave sampling noise of that same size: the same Frozen policy moved by 0.017 on FineDance between two panels. Under 16 draws with common random numbers, the "win" of 0.425 against 0.410 for DPO became +0.004 (p = 0.34), and the diversity "collapse" became 97–101% of Frozen.

**4. Isn't 0.63 F1 too robotic? Humans score 0.44.**
Possibly, and we say so. SMC-8 is more beat-locked than the dancers the model was trained on. The metrics show it is not degenerate: jerk is slightly lower than plain sampling (370 vs 379), there are no duplicate outputs, and an unseen detector agrees with 61% of the gain. Whether it *looks* musical is a perceptual question, which is why the human study exists. If people prefer less locking, η is a dial: lower it and SMC interpolates back toward the prior.

**5. Why didn't unfreezing `music_trans` solve AIST++?**
Because representation was not the bottleneck. A head-only student already locks to training songs, causally: +0.050 over the phase null, removed by a 250 ms music delay. Unfreezing `music_trans` and adding LoRA to the trunk gives +0.051 and the same zero on unseen songs. Both can read beat phase in music they have seen; neither generalizes it from 38 songs.

**6. How do you know the SMC gain is real and not verifier hacking?**
Three checks. Held-out metrics move: F1@50 by +0.147, and a different end-effector beat detector by +0.132, 61% of the optimized gain. Quality and diversity hold. And it is phase-locking, not just more motion events: on the 228-dance SMC-8 buffer, F1 beats the shifted-beat null by +0.230. We also report the strict zero-leakage variant, 0.567, which never scores a provisional frame and still beats Best-of-16.

**7. What exactly is the "lookahead twist", and does it leak the future?**
The decoder needs 220 frames before a motion event is final. A strictly causal potential therefore scores tokens generated about 27 tokens ago, so particles duplicated at the last resampling get identical weights and steering lags. The lookahead twist scores the provisional decode up to 40 frames from the frontier. It only uses tokens already generated, so nothing from the future leaks; it uses a not-yet-final decode of them. The final step scores the complete sequence exactly, so the intermediate potentials telescope and the target distribution is unchanged. It is worth +0.065 on AIST++.

**8. What is your evidence that the bottleneck is cross-song generalization?**
Elimination plus one positive observation. We ruled out the tokenizer (median event shift 17 ms), the prior (SMC finds beat-locked dances in it), and the representation (question 5). The optimizer is sample-hungry (question 1) but is not the whole story: given a whole run's rollouts on one song PPO locks to it and transfers nothing, and supervised distillation of a clean teacher also fails to transfer. The positive observation is that students do lock on seen songs and not on unseen ones. We did not run the experiment that would confirm it directly, scaling the number of training songs, and we list that as a limitation.

**9. What is accent coupling and why trust it?**
The correlation between the music's onset-flux envelope and body speed at a 50 ms timescale: dancers slow down or "hit" on accents. We trust it because it passed a test our first idea failed. On 12 held-out human dances it separates matched from swapped music with d = 1.25 (p = 0.002); a coarse loudness-to-energy signal flipped sign on the same test. Humans score 0.125 and every existing model about 0.00, a gap that beat F1 hides.

**10. Did anything trained actually help?**
Out of domain, yes, and only with human demonstrations. On zero-shot FineDance, behaviour cloning gains +0.015 F1 (p = 0.006, 11 of 12 tracks) and demonstrations through an unfrozen `music_trans` raise accent coupling by +0.022 (p = 0.005, the one test that survives Holm correction). Across ten endpoints the FineDance gain tracks how much the policy raised the likelihood of held-out human dances (Spearman ρ = −0.76). None of it is phase-locking, and none of it shows up on AIST++.

**11. What are the main limitations, and what would you do with more budget?**
Small test sets (8 and 12 songs), a verifier that is close to the reported metric, incomplete seeds for one Expert Iteration arm, and no perceptual results yet. Total compute was $49.26 on a T4 for the ten phases, plus $27.60 for the single-song PPO control. With more: (a) a song-scaling curve for Expert Iteration, the remaining direct test of our diagnosis; (b) a beat-relative input encoding so the policy cannot key on song identity; (c) accent-aware SMC potentials, guided by the human ratings.

### Short answers for likely follow-ups

- **"So is RL useless here?"** Spread over 76 training contexts it learns in the right direction at 6% of what selection gets from the same batch. Given one song and 1,536 rollouts it memorises that song. Out of sample only demonstrations helped.
- **"Why not just use Best-of-N?"** SMC-8 beats Best-of-8 by +0.114 at the same token budget and beats Best-of-16 at lower cost.
- **"Does RL help SMC?"** No. SMC-8 on the DPO policy matches SMC-8 on Frozen (−0.004).
- **"How expensive is it?"** 7.3 GPU-seconds per 20 s dance, about 11 times plain sampling, still under real time.
- **"Does it need the future music?"** It needs the beat track of the clip in advance, so it suits offline choreography, not live audio.
- **"Is the tokenizer too coarse for beats?"** No. VQ reconstruction of human dances costs 0.009 F1 and keeps their phase-locking.

### Background and technical depth

**12. What is Bailando++, and what exactly is the MDP?**
Bailando++ has two stages: a VQ-VAE turns 3D motion into pose tokens, and a GPT predicts the next tokens from the music and the tokens so far. For us the state is the music features plus the tokens generated so far; the action is the next pair of pose tokens, one for the upper body and one for the lower body; the policy is the GPT head, with the music encoder and trunk frozen by default; the reward is the beat verifier, which combines beat F1@100 and the beat alignment score inside a motion-quality gate. One episode is 150 actions, a dance of about 20 seconds, with deterministic transitions and no discount. The table at the top of panel 1 lists these.

**13. How does this relate to prior work?**
Three lines of work. RL fine-tuning of pretrained sequence models: Sequence Tutor and MusicRL for music, and Bailando's own actor-critic stage for dance. Control as inference: sampling the reward-tilted policy with sequential Monte Carlo, as in twisted SMC for language models. Expert Iteration and AlphaZero: a slow search teaches a fast network. Our delta is not a new RL algorithm. It is a head-to-head of amortized RL against test-time inference on one verifier, with a chance-level control that earlier RL-for-dance results lacked.

**14. How does causal SMC work, step by step?**
Start eight copies of the frozen policy on the same music. Every 5 tokens, decode what exists so far and score it with the verifier. Weight each particle by the exponential of η times its change in score. When the effective sample size falls below half the particles, resample: off-beat particles are dropped and on-beat ones are copied. At the end, score the complete dances exactly and return one. The lookahead twist lets the intermediate score use the not-yet-final decode of the newest frames, which is worth +0.065 on AIST++. On the objective: the sampler targets π₀(x)·exp(ηR(x)), the maximizer of expected reward minus (1/η)·KL(π‖π₀). The trained methods maximize expected reward minus β·KL(π₀‖π_θ). Both trade reward against distance from the pretrained policy, but the KL runs in opposite directions, so they are the same goal and not the identical objective.

**15. Why does credit assignment matter here?**
Because the reward for a token arrives late. The decoder looks 198 frames back and the beat detector adds 22, so a motion event is final 220 frames after the token that caused it. Rewarding a token for events that were already fixed before it gives a biased gradient. We measured the delay exactly and every trained method and the SMC potential use it.

**16. Why F1@100, and what is the phase null?**
F1@100 counts a motion beat within 100 ms of a music beat as a hit, and penalizes both missed music beats and extra motion beats, so moving more does not help by itself. The phase null scores the same dance against the beat track shifted in time. A dance that only has the right tempo scores the same against shifted beats; a dance that follows the music does not. That null is about 0.405, which is why a raw F1 of 0.41 means nothing.

**17. Would more training songs or longer training fix RL?**
We do not know yet. Longer training did not help: in the single-song control, 36 rounds instead of 24 changed nothing. More data per song produces memorization. Eight songs sharing one run gain +0.056 each on their own music and −0.002 on held-out songs. The direct test is a song-scaling curve, which we did not run, and we say so.

**18. What surprised you, and what would you do differently?**
That our early wins were noise. Our 3-draw evaluation said DPO was ahead; under 16 draws with shared noise the difference vanished. We would build the phase null and the 16-draw evaluation first, before training anything.

**19. Who did what?**
[To be filled in by the team: one sentence each.]

### Honest "we do not know yet" answers

Saying these plainly is better than guessing:

- **Do people prefer the steered dances?** Not measured yet; the human study is in progress.
- **Would more training songs make RL generalize?** Not run; it is our first next experiment.
- **Where between 20 and 192 rollouts per song does PPO start to lock?** We ran nothing in between.
- **Do the memorized single-song dances look good?** Nobody has rated them.

## 4. Backup figures

`qa_backup_figures.pdf` holds one figure per page for questions that need more than the poster shows. Keep it open on the laptop or print it letter-size.

| Page | Question it answers | Q&A item |
|---|---|---|
| B1 | How does the method work in detail? | 7, 12, 14, 15 |
| B2 | Why does best-of-N work when RL does not? | 1 |
| B3 | What happens if PPO gets one song for a whole run? | 1, 17 |
| B4 | Do distilled students generalize? | 5, 8 |
| B5 | Which explanations did you rule out? | 8 |
| B6 | Why did the early RL gains vanish? | 3, 16, 18 |
| B7 | Is the steering gain real, and what does it cost? | 4, 6 |
| B8 | Is it musical? Did anything trained help? | 9, 10 |
| B9 | What are the exact numbers? | any |
