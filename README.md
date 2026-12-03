# 10703_Project

Bailando++ policy/reward exploration and RL replication for 10-703.

**Start here:** [AGENTS.md](AGENTS.md) (status, file map, rules for agents and teammates),
[final deliverables](final_deliverables/) ([poster](final_deliverables/poster/poster_v2.pdf),
[talk and Q&A](final_deliverables/poster/presentation_pitch_and_qa.md),
[paper draft](final_deliverables/paper/main.pdf)), and the
[teammate handoff](docs/TEAMMATE_HANDOFF.md) with a copyable agent prompt.

- [Project synthesis and final report roadmap](reports/SYNTHESIS_AND_NEXT_STEPS.md): authoritative 16-draw CRN comparison across all 10 phases (`$49.26/$50`), systematic hypothesis elimination, and final write-up roadmap.
- [Test-Time Verifier-Guided Search (Best-of-N & Causal SMC)](reports/test_time_search/REPORT.md): zero-training Causal SMC-8 raises F1@100 from `0.417 -> 0.632` (AIST++, 8/8) and `0.408 -> 0.649` (FineDance-12, 12/12), preserving diversity, faster than real time.
- [Causal & Mechanistic Diagnostics (16-draw CRN)](reports/diagnostics/REPORT.md): human/VQ ceiling, phase nulls, causal music interventions, FineDance feature-shift decomposition, diversity paradox resolution, and KL anatomy.
- [Expert Iteration (`SMC-8` Distillation & Representation Ablation)](reports/expert_iteration/REPORT.md): `gpt_head` vs. unfrozen `music_trans` + `gpt_base` LoRA distillation proving seen-song causal phase-locking (`+0.050/+0.051`) vs. null unseen transfer.
- [Musicality RL (Accent Coupling & Unfrozen `music_trans`)](reports/musicality_rl/REPORT.md): validated short-timescale onset-accent coupling (`d=1.25` held-out humans) and Holm-corrected FineDance OOD gain (`+0.022`, `p=0.005`) with demo-only attribution.
- [Track B: Calibrated Temporal Actor-Critic, AWR, and Quality-Gated Online DPO](reports/track_b/REPORT.md): 198-frame causal reward proof and initial 3-draw locked study.
- [Track A: Critic-Free RLOO/PPO Studies (`study1` & `study2`)](reports/track_a/REPORT.md) and [Study2 detailed report](reports/track_a/study2/REPORT.md).
- [Four-way behavior-cloning pilot](reports/bc_pilot/REPORT.md) with fixed-endpoint timing, movement diversity, validation imitation loss, and synchronized clips.
- [Behavior-cloning exploration](reports/bc_exploration/REPORT.md) with AIST++ and FineDance reconstruction clips, a G1 replay, and the proposed pilot split.
- [Longer-training follow-up (100 rounds)](reports/longer_beats/REPORT.md): extended bin vs. Gaussian BAS comparison.
- [Current midpoint execution plan](docs/MIDPOINT_BEAT_OBJECTIVE_PLAN.md): bounded bin-versus-BAS RL comparison, evaluation, and report.
- [New-agent kickoff prompt](docs/MIDPOINT_BEAT_AGENT_PROMPT.md): copyable implementation handoff.

- [Beat-alignment RL research plan](docs/BEAT_ALIGNMENT_RL_PLAN.md): the next phase, with objective comparisons, expanded evaluation, actor–critic ablations, and later downbeat/subdivision extensions.
- [Project plan](docs/PROJECT_PLAN.md): modules, dependencies, evidence, evaluation, and Modal budget.
- [First batch](docs/FIRST_BATCH.md): the initial setup and small diagnostic experiments.
- [Setup status](reports/batch01/assets_and_environment.md): completed checks and remaining prerequisites.
- [Checkpoint inventory](reports/batch01/checkpoint_inventory.md): verified weights, hashes, and the filename/epoch discrepancy.
- [Data validation](reports/batch01/data_validation.md): two prepared development pairs, native features, and timeline plots.
- [Smoke test](reports/batch01/smoke_test.md): the completed T4 rollout, clip, timing, and cost.
- [Batch summary](reports/batch01/summary.md): completed gates, limitations, spending, and next checks.
- [Rollout trace](reports/batch01/rollout_trace.md): two training windows, action/frame alignment, rewards, masks, and bootstrap values.
- [Reward audit](reports/batch01/reward_audit.md) and [music sensitivity](reports/batch01/music_sensitivity.md): diagnostic experiments.
- [Training-cycle benchmark](reports/batch02/training_cycle.md): shared Adam behavior, checkpoint reload, and T4 timings.
- [Pilot split and readiness](reports/batch02/pilot_readiness.md): validated songs, batch-size 64 benchmark, and five-epoch budget.
- [Five-epoch RL pilot](reports/batch03/rl_pilot.md): checkpoint verification, paired results, and synchronized clips.
- [Modal setup](docs/MODAL.md): how a teammate authenticates, reuses the volume, and launches a run.

Project root: `/Users/zhengfeili/2026_Fall/10703/10703_Project`.
All subsequent project code, configuration, and reports belong here. Large datasets,
weights, and remote run artifacts will use persistent storage and stay out of Git.

The five-epoch RL pilot and matched evaluation are complete. The epoch-5
checkpoint reloaded successfully. Mean reward fell slightly on adaptation songs
and was nearly flat on songs held out from RL. The paired clips are ready for
human audiovisual review.

Target: **Bailando++ (TPAMI 2023)**, using the `tpami_bailandopp` implementation
inside the official Bailando repository. Preserve original-Bailando components
where the ++ configuration explicitly depends on them.

## Local environment

Use the dedicated Conda environment `10703`, defined by [environment.yml](environment.yml),
for project tooling. It uses Python 3.11 with Modal, PyYAML, requests, gdown,
NumPy, SciPy, Matplotlib, and SoundFile.
This is the local orchestration environment; Modal uses the legacy runtime
specified under `infra/runtime/` (Python 3.8, PyTorch 1.6.0+cu101).
Installed pip dependency versions are recorded in
[requirements-local.lock.txt](requirements-local.lock.txt).

```sh
source /Users/zhengfeili/opt/anaconda3/etc/profile.d/conda.sh
conda activate 10703
cd /Users/zhengfeili/2026_Fall/10703/10703_Project
```

For noninteractive execution:

```sh
/Users/zhengfeili/opt/anaconda3/bin/conda run -n 10703 python --version
```

The preliminary `.venv` is unused and ignored by Git. Do not use `/usr/bin/python3`.

The paired review clips and timing caveats are in the pilot report.
