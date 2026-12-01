# Agent guide: Bailando++ beat-synchronization project (10-703, Fall 2026)

Read this first. It tells a coding agent (or a teammate) what this repository has
established, which files are authoritative, how the final poster and paper are
built, and the rules for adding new work without breaking the evidence chain.

## 1. Status in one paragraph

All ten experimental phases are finished and the GPU budget is spent
($49.26 of $50 on Modal). The project asked whether deep RL can fine-tune
Bailando++ to dance on the beat of unseen music. Under a 16-draw
common-random-numbers (CRN) evaluation with a shifted-beat phase null, **no
trained policy phase-locks to unseen music**. Early 3-draw "wins" were sampling
noise around a chance level of about 0.405 F1@100. Expert Iteration students do
lock to their *training* songs, so the bottleneck is cross-song generalization
from 38 songs. In contrast, **test-time causal SMC on the frozen model**
(K = 8 particles) raises beat F1@100 from 0.417 to 0.632 on AIST++ (8/8 songs)
and from 0.408 to 0.649 zero-shot on FineDance-12 (12/12), with no weight
updates. The poster and a 13-page paper draft are built; the human audiovisual
study and author names are the open items.

## 2. Where things are

| Path | What it is |
|---|---|
| `final_deliverables/` | Poster, paper draft, six figures, tables, number verification. Start here for the story. |
| `final_deliverables/paper/main.pdf` (`main.tex`, `references.bib`) | Paper draft. Section 5.5 holds the human-evaluation TBD. |
| `final_deliverables/poster/poster.pdf` (`poster.tex`) | 48 x 36 in poster. `poster_layout_and_content.md` is its blueprint. |
| `final_deliverables/poster/presentation_pitch_and_qa.md` | Two-minute script, demo clip order, Q&A. |
| `final_deliverables/headline_numbers.json` | Every named statistic the documents cite, with its value. |
| `reports/SYNTHESIS_AND_NEXT_STEPS.md` | Cross-phase synthesis and compute ledger. |
| `reports/<phase>/REPORT.md` + CSV/JSON | Per-phase write-ups and the raw evaluation tables everything is computed from. |
| `scripts/final_*.py`, `scripts/verify_final_numbers.py` | The pipeline that turns `reports/` into the deliverables. |
| `configs/` | Locked experiment configs (e.g. `configs/tts_locked.json` for SMC). |
| `docs/` | Plans, Modal setup (`docs/MODAL.md`), teammate handoff (`docs/TEAMMATE_HANDOFF.md`). |

### Which reports are authoritative

Use these for any claim (most recent and highest-powered first):

1. `reports/diagnostics/REPORT.md`: 16-draw CRN evaluation, phase nulls, causal music interventions.
2. `reports/test_time_search/REPORT.md`: Best-of-N and causal SMC.
3. `reports/expert_iteration/REPORT.md`: SMC-8 distillation, seen vs unseen songs.
4. `reports/musicality_rl/REPORT.md`: accent-coupling metric and the FineDance OOD gain.
5. `reports/SYNTHESIS_AND_NEXT_STEPS.md`: the summary across all of the above.

**Superseded:** the 3-draw "locked" results in `reports/track_b/` and
`reports/track_a/study2/` (for example DPO 0.425 vs Frozen 0.410, and the
"diversity collapse" to 74-92% of Frozen). They are kept for the record, but must
not be presented as wins; under 16-draw CRN they are null. The verifier enforces
this for the poster and paper.

## 3. Rebuilding the deliverables (CPU only, no GPU)

Environment: the conda env `10703` from `environment.yml` (Python 3.11, numpy,
scipy, matplotlib; no pandas). Run every command from the repository root.

```sh
conda env create -f environment.yml          # once
conda activate 10703
python scripts/final_data.py                  # writes final_deliverables/headline_numbers.json
python scripts/final_figures.py fig1 fig2 fig3 fig4 fig5   # fig6 needs local data, see below
python scripts/final_tables.py
(cd final_deliverables/paper && latexmk -pdf main.tex)
(cd final_deliverables/poster && pdflatex poster.tex)
python scripts/verify_final_numbers.py        # must print PASSED
python scripts/verify_final_numbers.py --selftest
```

Figures 1-5 rebuild from tracked files in `reports/` alone. **Figure 6**'s
keyframe strip also needs rollout arrays under `runs/test_time_search/` and the
FineDance beat track under `data/track_b/finedance_test/`. Those are not in git
(size and dataset licensing); the committed `fig6_*` files are the reference.
LaTeX needs a TeX distribution with `beamerposter`, `tcolorbox`, `newtx` and `natbib`.

## 4. Rules

- **No new Modal GPU jobs** unless the team explicitly agrees on a new budget.
  The ledger is in `reports/SYNTHESIS_AND_NEXT_STEPS.md` section 4.
- **Do not hand-type numbers into the poster or paper.** Add the source to
  `scripts/final_data.py` (`SOURCES`, then a named key in `headline()`), cite that
  value, and rerun `scripts/verify_final_numbers.py`. If the verifier flags a
  number as untraced, fix the source, not the verifier.
- **Do not edit existing `reports/`, `runs/` or `configs/` files.** They are the
  evidence. Add new results in new folders.
- **Evaluation standard for any new policy claim:** 16 draws with CRN against
  Frozen on the same seeds, plus the shifted-beat phase null
  (`scripts/tts_phase_null.py`). A gain that does not clear the phase null is not
  beat-locking.
- Large files stay out of git: `data/`, `runs/`, `assets/` (checkpoints),
  `third_party/`, and `*.mp4`. Demo videos are distributed separately (see
  `docs/TEAMMATE_HANDOFF.md`).
- Resolve paths relative to the repository root. Some older docs contain the
  original author's absolute paths; do not depend on them.

## 5. Adding a teammate's track or new results

1. Put the write-up and machine-readable results in a new folder,
   `reports/<track_name>/` (`REPORT.md` plus CSV/JSON tables). Record the
   evaluation protocol (number of draws, songs, seeds) in the report.
2. Register the new files in `SOURCES` in `scripts/final_data.py` and add named
   keys to `headline()` for each statistic you will cite.
3. Cite those values in `final_deliverables/paper/main.tex` and, if space allows,
   the poster; add them to `CITED` (and `REQUIRED` for headline claims) in
   `scripts/verify_final_numbers.py`.
4. Rebuild (section 3) and confirm the verifier passes.
5. To relate a result to this work, compare on the shared protocol: the AIST++
   reserved test songs and the FineDance-12 panel, F1@100 against the phase null,
   with Frozen Bailando++ evaluated under the same draws.

## 6. Open items

- **Human audiovisual evaluation:** paper Section 5.5 and its table template are
  marked `[TBD: Insert Human Evaluation Results]`; poster section 8 has an "Open"
  bullet to replace. The clips to rate are listed in
  `reports/SYNTHESIS_AND_NEXT_STEPS.md` section 5.
- **Author names:** `[Team member names]` in `main.tex` and `poster.tex`.
- **Bibliography:** entries in `references.bib` should be checked against the
  published versions before submission.
