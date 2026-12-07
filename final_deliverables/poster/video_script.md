# 3-minute video script

For `video_deck.pdf` (8 slides, plus backup slide 9). **[Slide N]** means move to slide N. **[CLIP]** marks an optional 8-second dance clip, played over slide 6. (The earlier one-slide version, `video_slide.pdf`, follows the same script.) Every number in the script is copied from poster v4 or the paper (`final_deliverables/paper/main.tex`).

About 540 spoken words: about 3:31 at 155 words a minute. Dropping the sentences in *italics* (about 60 words) brings it to about 3:07.

---

**[Slide 1 → Slide 2 after the first sentence · 0:00–0:40] Question / Motivation**

A dance that ignores the beat isn't really a dance. Our goal is beat alignment: 3D dance whose accents land on the music's beats. *AIST++ made this measurable with a beat-alignment score, and later models such as Bailando and EDGE report it; Bailando even fine-tuned with an actor-critic beat reward.* Our case study is Bailando++, published in TPAMI in 2023. At every 60 Hz frame it reads 55 music features: MFCCs from the mel spectrogram, chroma, onset strength, and a flag on each beat. Every 8 frames, a GPT picks an upper-body and a lower-body token from a learned VQ-VAE pose dictionary. We score it with beat F1: how well the moments the dancer pauses match the music's beats, within 100 milliseconds. On held-out songs Bailando++ scores 0.407; chance, the same dance against shifted beats, is 0.405. So even with the beats as input, it's at chance. Can RL fine-tuning make it dance on the beat of music it has never heard?

**[Slide 3 · 0:40–0:55] MDP / Objective**

The state is the music and the dance so far, the action is the next pose token, and the reward is beat F1. We want more reward while staying close to the pretrained policy: a KL-regularized objective. We solve it two ways.

**[Slide 4 · 0:55–1:20] Approach**

A: train. We fine-tuned with six methods. At their core is REINFORCE with a group baseline, the idea behind GRPO: sample a group of dances for a song and reinforce the ones above the group's average. B: steer, with the weights frozen. Eight dances grow in parallel; every five tokens we score them, copy the on-beat ones and drop the rest. This is sequential Monte Carlo, and it targets the optimum of the objective on the last slide.

**[Slide 5 · 1:20–1:50] Results**

We test on two sets. AIST++ was in Bailando++'s pretraining, yet it dances at chance on the beat. FineDance is a dataset it has never seen. Each blue dot is a trained policy; the best gains 0.007, which is noise. *Picking the best of eight samples gains about 0.1.* Steering goes from 0.417 to 0.632 on AIST++, and from 0.408 to 0.649 on FineDance, better on every song, with no weight updates.

**[Slide 6 + CLIP · 1:50–2:05] Results: optional clip, about 8 s with sound**

Here's the same FineDance track generated three ways: frozen, RL fine-tuned and steered. Watch the feet on the beat.

**[Slide 7 · 2:05–2:40] Analysis**

Why doesn't RL get there? First, is our RL correct? Given one excerpt and all 1,536 rollouts of a run, PPO locks on, at plus 0.182. So more training works. But delay the same music by 250 milliseconds and the gain is gone, and on new songs there's none. Distillation fails the same way: students trained on the steering sampler's dances gain 0.05 on their training songs and nothing on new ones. RL memorizes one dance per song; search solves each new song again.

**[Slide 8 · 2:40–3:05] Contribution / Takeaway**

So: RL memorizes its training songs; it doesn't learn a beat-alignment rule that generalizes. Steering the frozen model at test time aligns new songs, with no training. Our contribution is framing beat alignment as one KL-regularized objective, solved by training or by search. Steered dances score 0.632, above human dancers at 0.436, so they may be metronomic rather than musical. *Next, we'd reward a hierarchy of beats and musical accents, build dedicated beat-alignment experts, with or without RL, and collect datasets with better-aligned music and dance.* Thanks.

---

## Delivery notes

- **If two people present:** hand off at **[Slide 7]**, with a short "Why doesn't RL get there?" Alex covers motivation through results, and Divya covers the "why" section and the takeaway.
- **Without the clip:** stay on slide 6 for about 8 seconds and read the counts (frozen 4 of 9, RL 4 of 9, steered 7 of 9), then use the spare time to slow down in Results.
- **Backup slide 9** (rollouts per excerpt) is for Q&A only, if someone asks whether RL was just undertrained. Stop the recording on slide 8.
- **Pointing:** in a screen recording, move the cursor to each bar as you name it (blue dots, then Best-of-8, then SMC-8; on slide 7, the "its excerpt", "250 ms late" and "new songs" bars).
- **Say "held-out" for AIST++ songs**, not "unseen": those songs are in Bailando++'s pretraining split. Call FineDance "a dataset the model never saw".
