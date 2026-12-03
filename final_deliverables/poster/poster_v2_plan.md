# Poster v2 plan: one message, five visuals

Blueprint of the simplified poster, `poster_v2.tex` → `poster_v2.pdf` (40 × 30 in landscape). The earlier `poster.pdf` (48 × 36 in) is kept as the detailed version. Every number below is registered in `headline_numbers.json`.

## 1. What the rubric asks for, and what it means for the design

Source: `F26 10-703 Evaluation Criteria for the Poster Session.pdf`.

| Criterion | What it asks | Design consequence |
|---|---|---|
| A. Clarity of content | Problem, motivation and contributions are clear; talk runs motivation → method → results → impact | One message in the header. Panels sit in that order, left to right, so the talk is a walk across the poster. |
| B. Communication and delivery | Pacing, confidence, fits the allotted time, handles questions gracefully | A 5-minute script with 2-minute and 30-second versions; Q&A answers in a fixed shape (answer, one number, one figure); a short list of honest "we don't know yet" answers. |
| C. Poster quality | Clear, readable, visually balanced; figures or animations make ideas intuitive; text minimal and purposeful | Five single-idea visuals, no results table, about 150 words of body text plus a six-row MDP table (the earlier poster has 337 words in 22 bullets, 6 multi-panel figures and a table). Videos on a laptop are the animation. |
| D. Accuracy and depth | Accurate; knows background and related work; explains the main technical details | Depth moves from the poster into the talk, the Q&A sheet and a backup figure deck. Numbers stay tied to the verifier. |

Two things the rubric does not say, set by the team on 2 December 2026: the poster is **40 × 30 in landscape**, and the talk is **a 5-minute brief**.

## 2. The focus

**One message:** RL fine-tuning memorises songs; steering the frozen model at test time follows the beat on music it has never heard.

Three claims support it, one per panel:

1. **Steering works, training does not.** On unseen songs the best trained policy gains +0.007 (noise); causal SMC-8 gains +0.215 on AIST++ (8/8 songs) and +0.241 on FineDance-12 (12/12), with no weight updates.
2. **RL does learn the beat, but only for music it trained on.** PPO given one song locks to it (F1 0.354 → 0.554) and transfers nothing; distilled students gain +0.050 on training songs and about zero on new ones.
3. **That is why best-of-N works and RL does not.** Search finds a lucky rollout per song with 8 samples. PPO kept 6% of that gain at about 20 rollouts per song, and needs hundreds per song before it locks.

This is also the answer to the TA's question, so the poster and the hardest question tell the same story.

## 3. Layout

```
+-----------------------------------------------------------------------------------+
| Steer, Don't Retrain          one-sentence message                  names, course |
+---------------------------+---------------------------+---------------------------+
| QUESTION + METHOD         | RESULT                    | WHY RL FAILS              |
| Can RL make a dance model | Steering follows the beat | RL learns the beat only   |
| follow the beat of new    | on every unseen song;     | for songs it trained on   |
| music?                    | training does not         |                           |
|                           |                           | [V3 seen vs unseen bars]  |
| [V1 schematic:            | [V2 HERO: gain in beat F1 |                           |
|  one verifier, two ways   |  over the frozen model,   | [V4 share of best-of-8    |
|  to use it: train / steer]|  with 8/8 and 12/12]      |  kept vs rollouts / song] |
+---------------------------+---------------------------+---------------------------+
| [V5 keyframe strip: same music, three generators, beat hits marked] | CONTRIBUTIONS|
|                                                                     | + TAKEAWAYS  |
+-----------------------------------------------------------------------------------+
```

| # | Visual | Shows | Built from |
|---|---|---|---|
| V1 | RL formulation and method | Under the MDP table (state, action, transition, policy, episode, reward): the beat reward as a timeline, the goal (maximize R, stay close to π₀), then two solvers. A: policy gradient on E[R] − β·KL(π₀‖π_θ), six methods. B: causal SMC, 8 particles reweighted every 5 tokens and resampled when ESS < K/2, targeting π*(x) ∝ π₀(x) e^{ηR(x)}, with the lookahead twist (+0.065 F1) | Simplified from Figure 1; formulas as in paper Sections 3.1 and 4 |
| V2 | Hero chart | Gain in beat F1@100 over the frozen model on unseen music, both test sets: best trained RL, distilled student, Best-of-8, causal SMC-8. Large "8/8" and "12/12" | Master table values; replaces Figure 4 and the scoreboard |
| V3 | Seen vs unseen | Beat-lock on training music, the same music delayed 250 ms, and new songs, for single-song PPO and the distilled student | `reports/overfit_control`, Figure 3 panel A |
| V4 | Sample cost | Share of the best-of-8 gain PPO keeps as rollouts per song grow from about 20 to 1,536 | `reports/overfit_control` figure panel (c), restyled |
| V5 | Keyframe strip | Skeletons at nine music beats for Frozen, trained RL and SMC-8, with hit and miss markers | Lower half of Figure 6, enlarged |

**Text budget:** each panel title is the claim itself; at most one supporting line per visual; three contribution lines and two takeaway lines; panel 1 carries the technical framing (the MDP table and the two objectives), added on 2 December 2026 so that the RL formulation is on the poster itself; one line of small print (limits and protocol). No bullets longer than one line.

**Contributions and takeaways box** (bottom right; the rubric asks that contributions be clear, so they are stated as such):

1. Evaluation. Against chance, no RL method follows unseen music; early 3-draw wins were noise.
2. Algorithm. Causal SMC with a lookahead twist follows it on every test song, with no training.
3. Diagnosis. RL memorizes its training songs instead of generalizing.

- Use it: if the verifier is cheap, steer the frozen model before you retrain it.
- Open: steered dances (0.632) are more beat-locked than humans (0.436). Musical or metronomic? Next: test RL on more training songs.

## 4. What leaves the poster

These stay in the paper and move to a backup figure deck (one figure per page, on the laptop or printed), indexed by Q&A question:

| Leaves the poster | Lives in | Brought up when |
|---|---|---|
| 3-draw evaluation illusion (Figure 2) | backup deck | "Why did the early RL gains vanish?" |
| Five-hypothesis table (Figure 6, top) | backup deck | "How do you know it is generalization?" |
| SMC compute scaling and guardrails (Figure 4) | backup deck | "Is it verifier hacking?", "How expensive?" |
| Accent coupling and FineDance transfer (Figure 5) | backup deck | "Did anything trained help?", "Is it musical?" |
| Scoreboard table | backup deck | Any request for exact numbers |
| Motion diversity | one phrase in the small print | Only if asked |
| 220-frame credit delay, lookahead twist | talk and Q&A | "What are the technical details?" |

## 5. Script and Q&A

Both live in `presentation_pitch_and_qa.md`: the 5-minute talk with its 2-minute and 30-second versions (section 1), the demo clip order (section 2), 19 questions with answers (section 3) and the index of the backup figure deck `qa_backup_figures.pdf` (section 4).

Every answer has the same shape: one sentence, one number, one figure to point at. Questions 1, 2, 4, 6 and 11 are the ones to rehearse aloud. Questions 12 to 19 cover what criterion D asks for and the first sheet lacked: the MDP, related work, how SMC works step by step, credit assignment, the metric, whether more data would fix RL, a reflection, and who did what (the team fills that one in).

## 6. Tool: LaTeX

Decision: LaTeX (`beamerposter`), not PowerPoint.

- The poster will be mostly figures. Those are made in matplotlib either way, so the container matters little for the design.
- The number verifier reads `poster.tex`. Text boxes in PowerPoint would sit outside that check.
- The LaTeX build already works here and each iteration can be compiled and inspected. This machine has PowerPoint but no headless renderer for `.pptx`, so layout could not be checked as reliably.
- PowerPoint would win only if a teammate without TeX has to rearrange things by hand at the last minute. If that is likely, the same figures can be dropped into a `.pptx` at the end, or the `poster/` folder can be uploaded to Overleaf.

## 7. Rebuild

```sh
python scripts/final_poster_figures.py                       # the five visuals, pv1 to pv5 (pv5 needs runs/, like Figure 6)
(cd final_deliverables/poster && pdflatex poster_v2.tex)
(cd final_deliverables/poster && pdflatex qa_backup_figures.tex)
python scripts/verify_final_numbers.py                       # poster_v2.tex is registered; must print PASSED
```

The visuals are drawn at their printed size, so the font sizes in `scripts/final_poster_figures.py` are the printed sizes: nothing is below 22 pt. Before printing, replace `[Team member names]` in `poster_v2.tex`.
