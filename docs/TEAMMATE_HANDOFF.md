# Teammate handoff (poster phase, 2026-12-02)

This replaces the handoffs of 2026-11-17 and 2026-12-01, which are still in git history.

## Message to teammate

All ten experimental phases are done ($49.26 of the original $50 Modal budget).
One follow-up control ran on 2 December after the TA asked why RL fails when
best-of-N works (`reports/rl_vs_search/`, then `reports/overfit_control/`,
$27.60). Everything left is CPU-only: the poster session, writing and the human
study.

Headline: no RL fine-tuning method we tried made Bailando++ phase-lock to unseen
music once we evaluated with 16 draws, common random numbers and a shifted-beat
phase null. Our earlier 3-draw wins were noise. Expert Iteration students lock
to their training songs only, so the bottleneck is cross-song generalization.
Test-time causal SMC on the frozen model does work: beat F1@100 goes from 0.417
to 0.632 on AIST++ (8/8 songs) and from 0.408 to 0.649 on FineDance-12 (12/12),
with zero training. The follow-up shows PPO does lock when one song gets a whole
run's 1,536 rollouts, but as one memorised dance that does not transfer, so
generalization is still the limit.

For the poster session, everything is in `final_deliverables/poster/`:

- `poster_v2.pdf` (source `poster_v2.tex`): **the poster to print**, 40 x 30 in
  landscape. `poster_v2_plan.md` explains its design against the course rubric.
- `presentation_pitch_and_qa.md`: the five-minute talk with time stamps, the
  two-minute and thirty-second versions, the demo clip order and 19 Q&A items.
- `qa_backup_figures.pdf`: nine backup figures (B1 to B9) to keep open on the
  laptop, indexed by question in the Q&A sheet.
- `poster.pdf`: the earlier, detailed 48 x 36 in poster, kept for reference.

A 14-page paper draft is at `final_deliverables/paper/main.pdf`. Every number in
the posters, the talk and the paper is checked against `reports/` by
`scripts/verify_final_numbers.py`.

Still open:

1. Author names: `[Team member names]` in `poster_v2.tex`, `poster.tex` and
   `main.tex`. Rebuild the poster after editing (commands in `AGENTS.md`).
2. Q&A item 19 ("Who did what?") in `presentation_pitch_and_qa.md`.
3. Rehearsing the talk aloud with a timer, and deciding who speaks which block.
4. The human audiovisual study: paper Section 5.5 has a placeholder for it.
5. Checking the bibliography.
6. Relating your work to this: see "Adding a teammate's track" in `AGENTS.md`.
   Put your results in `reports/<your_track>/` and compare on the same test
   songs and protocol so the numbers are comparable.

## Demo videos

The side-by-side comparison videos (`*.mp4`, 45 files, 63 MB) are not in git.
They are attached as `demo_videos.zip` to a release on the repository's GitHub
Releases page. Unzip it at the repository root; the files land at the paths the
reports reference (`reports/test_time_search/*_tts_comparison.mp4`, and so on).
If the release is missing, ask the author.

## Agent pickup prompt

Copy this into your coding agent:

> You are joining a finished 10-703 Deep RL course project on beat-synchronized
> dance generation with Bailando++. Read `AGENTS.md` at the repository root
> first, then `final_deliverables/paper/main.tex`,
> `reports/SYNTHESIS_AND_NEXT_STEPS.md`, and the authoritative reports it
> lists (diagnostics, test_time_search, expert_iteration, musicality_rl,
> rl_vs_search, overfit_control). For the poster session, read
> `final_deliverables/poster/poster_v2_plan.md` and
> `final_deliverables/poster/presentation_pitch_and_qa.md`.
> Resolve all paths from the repository root; ignore absolute paths in older docs.
>
> Rules: do not launch Modal GPU jobs without the team's agreement (see section 4
> of `AGENTS.md`); do not edit existing
> files under `reports/`, `runs/` or `configs/`; do not hand-type numbers into the
> poster or paper. Route every new statistic through `scripts/final_data.py`,
> then rebuild and run `python scripts/verify_final_numbers.py` until it prints
> PASSED. Treat the 3-draw results in `reports/track_b/` and
> `reports/track_a/study2/` as superseded.
>
> My task for you: [describe it, e.g. "add our names to poster_v2.tex and
> rebuild it", "tighten the five-minute talk to 4:45", "fill in the human-evaluation results in
> Section 5.5 from ratings.csv", or "add my track's results under
> reports/<track>/ and relate them to the SMC and Expert Iteration findings"].

## What is and is not in git

- In git: source scripts, infrastructure, configs and split manifests, plans,
  all text/CSV/JSON reports, compact figures, and the final deliverables.
- Not in git: datasets (`data/`), checkpoints (`assets/`), run arrays (`runs/`),
  the upstream Bailando checkout (`third_party/`), videos, credentials, and raw
  billing snapshots. Run artifacts live on the Modal volume `bailandopp-batch01`;
  see `docs/MODAL.md` for access. Do not exchange tokens.
