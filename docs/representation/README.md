# Representation exploration (Divya)

This folder holds the write-up and saved results from the representation study of the frozen Bailando position VQ-VAE (`SepVQVAER`, epoch 500). The study ran on CPU on Nov 6, 2026. That checkpoint's codebook and 3D decoder are bitwise identical to the ones inside the released Bailando++ checkpoint, so the results apply to the model this repo fine-tunes.

Nothing here trains a model or changes any training runner.

## Contents

| path | what it is |
|---|---|
| `DEEP_REPLICATION_GUIDE.md` | full write-up: data and units, three experiments, the rotmat probe, and a line-by-line trace of one released actor-critic update |
| `results/metrics.json` | per-dance and per-substitution summaries for experiments 1–3, plus codebook usage and geometry |
| `results/rotmat_probe.json` | SO(3) residuals of the Bailando++ rotmat head, plus one rotmat code swap |
| `results/rl_update_check.json` | tensor shapes, `allclose` flags and gradient norms from the actor-critic update trace |
| `figures/exp1_reconstruction_metrics.png` | reconstruction error by genre, root drift, foot skate, hand speed |
| `figures/exp2_temporal_splash_and_coupling.png` | how far one code edit spreads in time, and upper/lower coupling |
| `figures/exp3_distance_vs_smoothness.png` | codebook L2 and cosine distance vs decoded pose change and jerk |

The paths in the guide's "Files produced" section point to where the study first ran. The MP4 clips are not in git (`*.mp4` is ignored). The original experiment scripts (`repr_experiments.py`, `render_videos.py`, `rotmat_probe.py`, `rl_update_check.py`) were not kept with these outputs, so they are not in this folder.

## Main findings

- **Reconstruction (10 test dances, one per genre):** root-relative MPJPE is 64.0 ± 17.8 mm. Most of the world-space error is root drift, because the root is predicted as a velocity and then integrated.
- **Upper and lower codes are separate:** editing an upper code leaves the root-relative lower body and the world root exactly unchanged. Editing a lower code also moves the root, and that shift lasts for the rest of the clip.
- **A code is not an 8-frame block:** a single edit changes the decoded motion over a half-maximum width of about 15–20 frames, and tiny changes reach about 300 frames, both before and after the edited window.
- **Codebook distance mostly predicts decoded change:** across 20,440 single-code substitutions, L2 distance against decoded window MPJPE gives Pearson r = 0.781 for upper codes and 0.831 for lower codes. About 1% of substitutions are "cliffs": a small distance but a large jerk.
- **Codebook usage:** 40 test dances use 237 of 512 upper codes and 246 of 512 lower codes. 100 upper and 106 lower codes have a near-duplicate neighbor (L2 < 0.1) that decodes to essentially the same motion.

## How this relates to the repo's diversity metrics

`speed_distance`, built from `beat_metrics.quality()['speed_signature']`, is computed on root-relative joint speeds. It is the mean and standard deviation of each joint's speed over the clip, so it ignores where the dancer travels and in what order moves happen. Token entropy (`track_b_rewards.token_diversity_metrics`, `track_a_study2_results.token_stats`) counts code indices, so it treats near-duplicate codes as different. Each one can make the code-level and decoded diversity numbers disagree.
