# Poster session: 2-minute walkthrough, demo playback, and Q&A

Every number here is checked against `reports/` by `scripts/verify_final_numbers.py`. The walkthrough follows the rubric order: motivation → method → results → impact.

## 1. Two-minute walkthrough

About 290 words at a normal speaking pace. Point at the section in brackets as you speak.

**0:00–0:20 · Motivation** [section 1]

> Dance generators like Bailando++ produce motion that looks plausible but often ignores the beat. We asked a simple question: can deep RL fine-tune it to dance on the beat, without losing variety or motion quality, on songs it has never heard? We expected to end up with a ranking of RL methods. We ended up with a diagnosis instead.

**0:20–0:50 · Method** [sections 2 and 3, Figures 1 and 2]

> Everything uses one beat verifier. We first measured exactly when a reward becomes final: the decoder looks 198 frames back and the beat detector adds 22, so credit arrives 220 frames after a token. Then we used the verifier two ways. One: train the policy with six RL families and sample once. Two: freeze the policy and steer eight particles with sequential Monte Carlo at test time. And we evaluate carefully: sixteen draws with shared random numbers, and a phase null that asks what the same dance would score against shifted beats. That chance level is about 0.405.

**0:50–1:35 · Results** [sections 4, 5, 6, Figures 6, 3, 4]

> Result one: no trained policy phase-locks on new music. Every one is within 0.008 of its phase null; humans are 0.055 above. We ruled out the tokenizer, the prior, gradient noise, and the frozen encoder. The smoking gun is here: students distilled from a phase-locked teacher do lock to their training songs, plus 0.050, with or without an unfrozen music encoder, and to no unseen song. The bottleneck is generalizing across songs from 38 of them.
>
> Result two: steering works. With zero weight updates, SMC takes beat F1 from 0.417 to 0.632 on AIST++, every song, and from 0.408 to 0.649 zero-shot on FineDance. About 60% of that transfers to a detector it never saw, diversity holds, and it runs faster than real time.

**1:35–2:00 · Impact** [sections 7 and 8]

> Two takeaways. First, measure before you believe: our own early wins were sampling noise around a chance level. Second, if your verifier is cheap, steer the frozen model before you retrain it. The open question is perceptual: SMC is now more beat-locked than human dancers, 0.632 against 0.436, so is that musical or metronomic? That is what our human video study is testing. I can play you a clip.

**If you only get 30 seconds:** "RL fine-tuning never made Bailando++ follow unseen music; it memorizes training songs. Steering the frozen model with causal SMC at test time does it on every test song, 0.417 to 0.632, with no training."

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

**1. Is SMC really deep RL? This is a DRL course.**
Yes, in the control-as-inference sense. SMC samples from the reward-tilted policy π*(x) ∝ π₀(x)·exp(ηR(x)), which is the optimal policy of a KL-regularized RL problem, the same objective our KL-anchored training methods optimize. Training amortizes that policy into weights; SMC computes it per song. And the project is mostly DRL in the standard sense: six trained families (actor-critic with GAE, PPO with a leave-one-out baseline, AWR, online DPO, musicality RL, Expert Iteration), plus the exact credit-assignment measurement they all share. Expert Iteration is literally search as the expert and a network as the apprentice.

**2. Why did the 3-draw RL gains vanish?**
Two reasons. The metric's chance level is about 0.405 and everything we measured sat within 0.02 of it. And three draws per prompt gave sampling noise of that same size: the same Frozen policy moved by 0.017 on FineDance between two panels. Under 16 draws with common random numbers, the "win" of 0.425 against 0.410 for DPO became +0.004 (p = 0.34), and the diversity "collapse" became 97–101% of Frozen.

**3. Isn't 0.63 F1 too robotic? Humans score 0.44.**
Possibly, and we say so. SMC-8 is more beat-locked than the dancers the model was trained on. The metrics show it is not degenerate: jerk is slightly lower than plain sampling (370 vs 379), there are no duplicate outputs, and an unseen detector agrees with 61% of the gain. Whether it *looks* musical is a perceptual question, which is why the human study exists. If people prefer less locking, η is a dial: lower it and SMC interpolates back toward the prior.

**4. Why didn't unfreezing `music_trans` solve AIST++?**
Because representation was not the bottleneck. A head-only student already locks to training songs, causally: +0.050 over the phase null, removed by a 250 ms music delay. Unfreezing `music_trans` and adding LoRA to the trunk gives +0.051 and the same zero on unseen songs. Both can read beat phase in music they have seen; neither generalizes it from 38 songs.

**5. How do you know the SMC gain is real and not verifier hacking?**
Three checks. Held-out metrics move: F1@50 by +0.147, and a different end-effector beat detector by +0.132, 61% of the optimized gain. Quality and diversity hold. And it is phase-locking, not just more motion events: on the 228-dance SMC-8 buffer, F1 beats the shifted-beat null by +0.230. We also report the strict zero-leakage variant, 0.567, which never scores a provisional frame and still beats Best-of-16.

**6. What exactly is the "lookahead twist", and does it leak the future?**
The decoder needs 220 frames before a motion event is final. A strictly causal potential therefore scores tokens generated about 27 tokens ago, so particles duplicated at the last resampling get identical weights and steering lags. The lookahead twist scores the provisional decode up to 40 frames from the frontier. It only uses tokens already generated, so nothing from the future leaks; it uses a not-yet-final decode of them. The final step scores the complete sequence exactly, so the intermediate potentials telescope and the target distribution is unchanged. It is worth +0.065 on AIST++.

**7. What is your evidence that the bottleneck is cross-song generalization?**
Elimination plus one positive observation. We ruled out the tokenizer (median event shift 17 ms), the prior (SMC finds beat-locked dances in it), the optimizer (supervised distillation of a clean teacher also fails), and the representation (question 4). The positive observation is that students do lock on seen songs and not on unseen ones. We did not run the experiment that would confirm it directly, scaling the number of training songs, and we list that as a limitation.

**8. What is accent coupling and why trust it?**
The correlation between the music's onset-flux envelope and body speed at a 50 ms timescale: dancers slow down or "hit" on accents. We trust it because it passed a test our first idea failed. On 12 held-out human dances it separates matched from swapped music with d = 1.25 (p = 0.002); a coarse loudness-to-energy signal flipped sign on the same test. Humans score 0.125 and every existing model about 0.00, a gap that beat F1 hides.

**9. Did anything trained actually help?**
Out of domain, yes, and only with human demonstrations. On zero-shot FineDance, behaviour cloning gains +0.015 F1 (p = 0.006, 11 of 12 tracks) and demonstrations through an unfrozen `music_trans` raise accent coupling by +0.022 (p = 0.005, the one test that survives Holm correction). Across ten endpoints the FineDance gain tracks how much the policy raised the likelihood of held-out human dances (Spearman ρ = −0.76). None of it is phase-locking, and none of it shows up on AIST++.

**10. What are the main limitations, and what would you do with more budget?**
Small test sets (8 and 12 songs), a verifier that is close to the reported metric, incomplete seeds for one Expert Iteration arm, and no perceptual results yet. Total compute was $49.26 on a T4. With more: (a) a song-scaling curve for Expert Iteration, the direct test of our diagnosis; (b) a beat-relative input encoding so the policy cannot key on song identity; (c) accent-aware SMC potentials, guided by the human ratings.

### Short answers for likely follow-ups

- **"Why not just use Best-of-N?"** SMC-8 beats Best-of-8 by +0.114 at the same token budget and beats Best-of-16 at lower cost.
- **"Does RL help SMC?"** No. SMC-8 on the DPO policy matches SMC-8 on Frozen (−0.004).
- **"How expensive is it?"** 7.3 GPU-seconds per 20 s dance, about 11 times plain sampling, still under real time.
- **"Does it need the future music?"** It needs the beat track of the clip in advance, so it suits offline choreography, not live audio.
- **"Is the tokenizer too coarse for beats?"** No. VQ reconstruction of human dances costs 0.009 F1 and keeps their phase-locking.
