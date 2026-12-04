# 3-minute video script

For `video_deck.pdf` (8 slides). **[Slide N]** means move to slide N. **[CLIP]** marks an optional 8-second dance clip, played over slide 6. (The earlier one-slide version, `video_slide.pdf`, follows the same script.) Every number in the script is copied from poster v4.

About 470 spoken words: about 3:10 at 150 words a minute, or 2:55 at 160. Dropping the two sentences in *italics* (about 30 words) brings it to about 3:00.

---

**[Slide 1 → Slide 2 after the first sentence · 0:00–0:30] Motivation**

A dance that ignores the beat isn't really a dance. Our goal is beat alignment: 3D dance whose accents land on the music's beats. We start from Bailando++, a GPT that writes dance as tokens from a learned VQ-VAE pose dictionary. We score it with beat F1: how well the moments the dancer pauses match the music's beats, within 100 milliseconds. On held-out songs Bailando++ scores 0.407. Chance, the same dance scored against shifted beats, is 0.405. Our question: can RL fine-tuning make it dance on the beat of music it has never heard?

**[Slide 3 · 0:30–0:45] Method: the RL problem**

The state is the music and the dance so far, the action is the next pose token, and the reward is beat F1. We want more reward while staying close to the pretrained policy, which is a KL-regularized objective. We solve it in two ways.

**[Slide 4 · 0:45–1:05] Method: train or steer**

A: train. We fine-tuned the model with six methods, from PPO to Expert Iteration.

B: steer. The weights stay frozen. Eight particles generate in parallel, and every five tokens we reweight them by reward and resample. This is sequential Monte Carlo, and it targets the same optimum the RL objective has. Our addition is a lookahead twist: a beat is only final 220 frames after it's generated, so we score each new chunk right away. *That alone adds 0.065 F1.*

**[Slide 5 · 1:05–1:40] Results**

Each blue dot is a trained policy, and the best one gains 0.007, which is noise. Picking the best of eight samples gains 0.1. Steering gains 0.215 on AIST++, from 0.417 to 0.632, on all eight songs. On FineDance, a dataset the model never saw, it goes from 0.408 to 0.649, on all twelve tracks. There are no weight updates. *About 60% of the gain also holds under a beat detector the sampler never saw, so it isn't just gaming the verifier.*

**[Slide 6 + CLIP · 1:40–1:55] optional clip, about 8 s with sound**

Here's the same FineDance track generated three ways: frozen, RL fine-tuned and steered. Watch the feet on the beat.

**[Slide 7 · 1:55–2:40] Why RL falls short**

So why doesn't RL get there? In our runs each song excerpt got about twenty rollouts, which is too few to lock on. As a control, we gave PPO one excerpt for a whole run: 1,536 rollouts. It locks, at plus 0.182. But delay the same music by 250 milliseconds and the gain is gone, and on new songs there's no gain. It memorized one dance, not the beat. Students distilled from the steering teacher do the same. Search only has to find a good dance for the song in front of it. Training has to turn that into a rule that carries across songs, and from 38 songs, it memorizes instead.

**[Slide 8 · 2:40–3:00] Impact**

So: with a cheap verifier, steer the frozen model before you retrain it, and check every RL gain against chance. The open question is perceptual: steered dances score 0.632 against 0.436 for human dancers. Is that musical, or just metronomic? Thanks.

---

## Delivery notes

- **If two people present:** hand off at **[Slide 7]**, with a short "I'll explain why." Alex covers motivation through results, and Divya covers the "why" section and the takeaway.
- **Without the clip:** stay on slide 6 for about 8 seconds and read the counts (frozen 5 of 9, RL 3 of 9, steered 7 of 9), then use the spare time to slow down in Results.
- **Backup slide 9** (rollouts per excerpt) is for Q&A only, if someone asks whether RL was just undertrained. Stop the recording on slide 8.
- **Pointing:** in a screen recording, move the cursor to each bar as you name it (blue dots, then Best-of-8, then SMC-8; on slide 7, the "its excerpt", "250 ms late" and "new songs" bars).
- **Say "held-out" for AIST++ songs**, not "unseen": those songs are in Bailando++'s pretraining split. Call FineDance "a dataset the model never saw".
