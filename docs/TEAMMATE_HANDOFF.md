# Teammate handoff (final phase, 2026-12-01)

This replaces the midpoint handoff of 2026-11-17, which is still in git history.

## Message to teammate

All ten experimental phases are done and the Modal budget is spent ($49.26 of
$50), so everything left is CPU-only writing and evaluation.

Headline: no RL fine-tuning method we tried made Bailando++ phase-lock to unseen
music once we evaluated with 16 draws, common random numbers and a shifted-beat
phase null. Our earlier 3-draw wins were noise. Expert Iteration students lock
to their training songs only, so the bottleneck is cross-song generalization.
Test-time causal SMC on the frozen model does work: beat F1@100 goes from 0.417
to 0.632 on AIST++ (8/8 songs) and from 0.408 to 0.649 on FineDance-12 (12/12),
with zero training.

The poster (`final_deliverables/poster/poster.pdf`) and a 13-page paper draft
(`final_deliverables/paper/main.pdf`) are built. Every number in them is checked
against `reports/` by `scripts/verify_final_numbers.py`.

Still open:

1. The human audiovisual study: paper Section 5.5 and poster section 8 have
   placeholders for its results.
2. Author names in `main.tex` and `poster.tex`.
3. Checking the bibliography.
4. Relating your work to this: see "Adding a teammate's track" in `AGENTS.md`.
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
> `reports/SYNTHESIS_AND_NEXT_STEPS.md`, and the four authoritative reports it
> lists (diagnostics, test_time_search, expert_iteration, musicality_rl).
> Resolve all paths from the repository root; ignore absolute paths in older docs.
>
> Rules: do not launch Modal GPU jobs (the budget is spent); do not edit existing
> files under `reports/`, `runs/` or `configs/`; do not hand-type numbers into the
> poster or paper. Route every new statistic through `scripts/final_data.py`,
> then rebuild and run `python scripts/verify_final_numbers.py` until it prints
> PASSED. Treat the 3-draw results in `reports/track_b/` and
> `reports/track_a/study2/` as superseded.
>
> My task for you: [describe it, e.g. "fill in the human-evaluation results in
> Section 5.5 from ratings.csv", or "add my track's results under
> reports/<track>/ and relate them to the SMC and Expert Iteration findings"].

## What is and is not in git

- In git: source scripts, infrastructure, configs and split manifests, plans,
  all text/CSV/JSON reports, compact figures, and the final deliverables.
- Not in git: datasets (`data/`), checkpoints (`assets/`), run arrays (`runs/`),
  the upstream Bailando checkout (`third_party/`), videos, credentials, and raw
  billing snapshots. Run artifacts live on the Modal volume `bailandopp-batch01`;
  see `docs/MODAL.md` for access. Do not exchange tokens.
