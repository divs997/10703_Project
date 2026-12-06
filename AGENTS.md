# Agent guide: Bailando++ beat-synchronization project (10-703, Fall 2026)

Read this first. It tells a coding agent (or a teammate) what this repository has
established, which files are authoritative, how the final poster and paper are
built, and the rules for adding new work without breaking the evidence chain.

## 1. Status in one paragraph

All ten experimental phases are finished; they used $49.26 of the original $50
Modal budget. One follow-up control ran on 2 December 2026 after the cap was
lifted (section 4): `reports/overfit_control/`, cost $27.60. The project asked whether deep RL can fine-tune
Bailando++ to dance on the beat of unseen music. Under a 16-draw
common-random-numbers (CRN) evaluation with a shifted-beat phase null, **no
trained policy phase-locks to unseen music**. Early 3-draw "wins" were sampling
noise around a chance level of about 0.405 F1@100. Expert Iteration students do
lock to their *training* songs, so the bottleneck is cross-song generalization
from 38 songs. In contrast, **test-time causal SMC on the frozen model**
(K = 8 particles) raises beat F1@100 from 0.417 to 0.632 on AIST++ (8/8 songs)
and from 0.408 to 0.649 zero-shot on FineDance-12 (12/12), with no weight
updates. The follow-up control shows that PPO does lock when one (song, start)
gets a whole run's 1,536 rollouts, but as one memorised dance that does not
transfer to the same music shifted by 250 ms, to another excerpt of the song or
to held-out songs: the policy-gradient gap is sample cost, and generalization is
still the binding limit. The poster and a 14-page paper draft are built; the human audiovisual
study and author names are the open items.

## 2. Where things are

| Path | What it is |
|---|---|
| `final_deliverables/` | Poster, paper draft, six figures, tables, number verification. Start here for the story. |
| `final_deliverables/report/main.pdf` (`main.tex`) | **The final report to submit:** NeurIPS 2024 style, 9-page main text, appendix after the references. Reuses `../figures`, `../tables` and two figures from `reports/overfit_control` and `reports/rl_vs_search`. No human study; AIST++ test songs are described as held out from fine-tuning only. |
| `final_deliverables/paper/main.pdf` (`main.tex`, `references.bib`) | Long (14-page) paper draft. Section 5.5 holds the human-evaluation TBD. |
| `final_deliverables/poster/poster_v2.pdf` (`poster_v2.tex`) | **The poster to present:** 40 x 30 in, one message, five single-idea visuals. `poster_v2_plan.md` is its blueprint. |
| `final_deliverables/poster/poster.pdf` (`poster.tex`) | Earlier, detailed 48 x 36 in poster. `poster_layout_and_content.md` is its blueprint. |
| `final_deliverables/poster/presentation_pitch_and_qa.md` | Five-minute talk (with 2-minute and 30-second versions), demo clip order, 19 Q&A items. |
| `final_deliverables/poster/qa_backup_figures.pdf` | Backup figures for Q&A, one per page (pages B1 to B9, indexed in the Q&A sheet). |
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
5. `reports/rl_vs_search/REPORT.md`: why Best-of-N works and RL does not (zero-training checks on existing
   logs: Best-of-N as selection on noise, PPO in-sample learning curve, the two generalization gaps).
6. `reports/overfit_control/REPORT.md`: the single-context PPO overfit control that item 5 proposed
   (18 Modal T4 runs: two settings, four songs, a second seed, a dose series and a 36-round extension). It
   answers item 5's open confound: sample thinness, not within-song credit assignment.
7. `reports/SYNTHESIS_AND_NEXT_STEPS.md`: the summary across all of the above. Its hypothesis 3 ("noisy RL
   gradients: ruled out") is qualified by `reports/rl_vs_search/REPORT.md` section 6 and by
   `reports/overfit_control/REPORT.md` section 6; Figure 6 and the paper say "partly true". Its compute
   ledger covers the ten phases only; the control's cost is in `reports/overfit_control/billing.json`.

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
(cd final_deliverables/report && latexmk -pdf main.tex)   # final report; main text must end on page 9
(cd final_deliverables/poster && pdflatex poster.tex)
python scripts/final_poster_figures.py        # pv1-pv5 for poster_v2; pv5 needs local data, like fig6
(cd final_deliverables/poster && pdflatex poster_v2.tex && pdflatex qa_backup_figures.tex)
python scripts/verify_final_numbers.py        # must print PASSED
python scripts/verify_final_numbers.py --selftest
```

Figures 1-5 rebuild from tracked files in `reports/` alone. **Figure 6**'s
keyframe strip also needs rollout arrays under `runs/test_time_search/` and the
FineDance beat track under `data/track_b/finedance_test/`. Those are not in git
(size and dataset licensing); the committed `fig6_*` files are the reference.
LaTeX needs a TeX distribution with `beamerposter`, `tcolorbox`, `newtx` and `natbib`.

`reports/rl_vs_search/` is rebuilt by `python scripts/rl_vs_search_analysis.py` (CPU, about a minute). Like
Figure 6 it reads logs under `runs/` that are not in git; the committed `summary.json` is what the pipeline reads.

`reports/overfit_control/` is rebuilt by `python scripts/overfit_control_analysis.py` (CPU, about a minute) from
`runs/overfit_control/<run>/{training.json, eval_final.json}`, which are not in git. The pipeline reads only
`reports/overfit_control/headline.json` (keys with the `oc.` prefix). Rerunning the experiment itself needs Modal:
see `infra/modal_overfit_control.py` and section 8 of that report. Figure 6 now cites two `oc.` keys.

## 4. Rules

- **No new Modal GPU jobs** unless the team explicitly agrees on a new budget.
  The ledger is in `reports/SYNTHESIS_AND_NEXT_STEPS.md` section 4. On 2 December 2026 the account
  owner lifted the $50 cap for well-motivated runs (the overfit control was the first). The working rule
  since then: state the expected cost before launching, give every launch an explicit cap
  (`--cap-usd` has no default in `infra/modal_overfit_control.py`), and record billed cost from
  `modal billing report`, filtered by app name because the workspace also hosts unrelated apps. Modal
  runs at most 10 GPU containers at once on this workspace; larger launches queue.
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
- **Author names:** `[Team member names]` in `main.tex`, `poster_v2.tex` and `poster.tex`.
- **Q&A item 19 ("Who did what?")** in `presentation_pitch_and_qa.md` is a placeholder for the team.
- **Song-scaling experiment:** the remaining direct test of the generalization diagnosis (vary the
  number of training songs for Expert Iteration or PPO). Not run. The single-song PPO overfit control
  that used to be listed here is done: `reports/overfit_control/REPORT.md`.
- **Bibliography:** entries in `references.bib` should be checked against the
  published versions before submission.
