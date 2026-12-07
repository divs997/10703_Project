# 3-minute video script

For `video_deck.pdf` (8 slides, plus backup slide 9). **[Slide N]** means move to slide N. **[CLIP]** marks an optional 8-second dance clip, played over slide 6. (The earlier one-slide version, `video_slide.pdf`, follows the same script.) Every number in the script is copied from poster v4 or the paper (`final_deliverables/paper/main.tex`).

About 420 spoken words plus the 15-second clip: about 2:59 at 155 words a minute. Without the clip, about 2:44.

---

**[Slide 1 → Slide 2 after the first sentence · 0:00–0:46] Question / Motivation**

A dance that ignores the beat isn't really a dance. Our goal is beat alignment: dance whose accents land on the music's beats. Prior work such as AIST++ and Bailando measures and rewards this. Our case study is Bailando++, from TPAMI 2023. At every frame it reads music features, including a flag on each beat, and a GPT picks pose tokens from a learned VQ-VAE dictionary. We score it with beat F1: how well the moments the dancer pauses match the beats, within 100 milliseconds. On held-out songs Bailando++ scores 0.407; chance is 0.405. So even with the beats as input, it's at chance. Can RL fine-tuning make it dance on the beat of music it has never heard?

**[Slide 3 · 0:46–1:02] MDP / Objective**

The state is the music and the dance so far, the action is the next pose token, and the reward combines beat F1 and the beat alignment score. We want more reward while staying close to the pretrained policy: a KL-regularized objective.

**[Slide 4 · 1:02–1:38] Approach**

We solve it two ways. A: train. Our six methods fall into four families. Two are policy gradients built on REINFORCE: actor-critic, which learns a critic as a baseline, as Bailando did, and critic-free, which is GRPO-style: sample eight dances for a song and reinforce the ones above the group's average. The other two are preference-based and Expert Iteration, which imitates search. B: steer, with the weights frozen. Eight dances grow in parallel; every five tokens we score them, copy the on-beat ones and drop the rest. This is sequential Monte Carlo.

**[Slide 5 · 1:38–2:01] Results**

We test on AIST++, which Bailando++ was pretrained on yet stays at chance, and on FineDance, a dataset it has never seen. Each blue dot is a trained policy; the best gains 0.007, which is noise. Steering goes from 0.417 to 0.632 on AIST++ and from 0.408 to 0.649 on FineDance, better on every song, with no weight updates.

**[Slide 6 + CLIP · 2:01–2:16] Results: optional clip, about 8 s with sound**

Here's one FineDance excerpt, generated three ways: frozen, RL fine-tuned and steered. Watch the feet on the beat.

**[Slide 7 · 2:16–2:39] Analysis**

Why doesn't RL get there? First, is our RL correct? Given all 1,536 rollouts on one excerpt, PPO locks on, at plus 0.182. So more training works. But delay that music by 250 milliseconds, or switch to new songs, and the gain is gone. Distilled students do the same: plus 0.05 on their training songs, nothing on new ones.

**[Slide 8 · 2:39–2:59] Contribution / Takeaway**

So: RL memorizes its training songs; it doesn't learn a beat-alignment rule that generalizes. Steering the frozen model at test time aligns new songs, with no training. Our contribution is framing beat alignment as one KL-regularized objective, solved by training or by search. Next, we'd reward musical accents, not just beats. Thanks.

---

## Delivery notes

- **If two people present:** hand off at **[Slide 7]**, with a short "Why doesn't RL get there?" Alex covers motivation through results, and Divya covers the "why" section and the takeaway.
- **Without the clip:** stay on slide 6 for about 8 seconds and read the counts (frozen 4 of 9, RL 4 of 9, steered 7 of 9), then use the spare time to slow down in Results.
- **Backup slide 9** (rollouts per excerpt) is for Q&A only, if someone asks whether RL was just undertrained. Stop the recording on slide 8.
- **Pointing:** in a screen recording, move the cursor to each bar as you name it (blue dots, then Best-of-8, then SMC-8; on slide 7, the "its excerpt", "250 ms late" and "new songs" bars).
- **Say "held-out" for AIST++ songs**, not "unseen": those songs are in Bailando++'s pretraining split. Call FineDance "a dataset the model never saw".
