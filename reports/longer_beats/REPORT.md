# Bailando++ longer-training follow-up

Extending the original protocol to round 100 weakened the bin reward's average
lead on the four previously examined test songs. Both seeds favored bin at round
25. At round 100, seed 42 favored Gaussian BAS reward on both alignment metrics
and seed 43 favored bin on both. The seed-average bin lead shrank from 0.0087 to
0.0027 BAS and from 0.0173 to 0.0082 matched F1 at 100 ms. With two seeds and
four revisited songs, the experiment leaves the broader ranking uncertain.
[Paired arm results](results/FOLLOW_UP_REPORT.md) · [Song-level deltas](results/paired_song_deltas.csv)

| Panel | Reward | BAS at 25 | BAS at 100 | F1 at 25 | F1 at 100 |
|---|---|---:|---:|---:|---:|
| Validation | Bin | 0.2310 | 0.2359 | 0.3890 | 0.3906 |
| Validation | Gaussian BAS | 0.2344 | 0.2392 | 0.3953 | 0.3972 |
| Test follow-up | Bin | 0.2115 | 0.2011 | 0.3613 | 0.3492 |
| Test follow-up | Gaussian BAS | 0.2028 | 0.1985 | 0.3439 | 0.3410 |

The rows average draws and starts within song, then give equal weight to
songs and seeds. Both objectives gained slightly on average in validation and
declined on both metrics in the test follow-up. Bin-43 and BAS-43 improved both
metrics in validation and lost both on the reused songs. BAS-42 went in the
opposite direction. The observed validation gains therefore showed limited
transfer. The fixed endpoint was round 100. Supervised training membership
remains unknown. [Panel metrics](results/panel_metrics.csv) · [Learning curves](results/learning_curves.png)

## Diversity and learning

- Within-condition speed-signature distance fell from round 25 to 100 in three
  of four arms on the eight-draw validation panel. It rose in three of four
  arms on the three-draw test follow-up. On validation, the seed-average
  distance went from 1.781 to 1.549 for bin and from 1.586 to 1.519 for BAS.
  The frozen policy averaged 1.569 on that panel.
- The fraction of repeated four-action windows fell in all four validation
  arms. Across the fixed baseline and checkpoint panels there were zero exact
  duplicate sequences among 2,856 within-condition draw pairs. There were also
  zero among 96 such pairs at the test follow-up endpoint. Upper/lower policy
  entropy moved in both directions across arms. Round-100 validation event
  density stayed between 1.78 and 1.83 events/s, and the largest mean
  stationary fraction across the four arms was 0.024%. These observations
  support a conditional reduction in speed diversity on validation. Evidence
  for generalized diversity loss or mode collapse is insufficient.
- Mean training returns at rounds 96–100 remained close to rounds 21–25.
  Critic MSE fell in each run. Late mean advantage was approximately −0.03
  for bin and −0.31 to −0.33 for BAS. A contribution of critic fit to the
  reward ranking remains a hypothesis. Reference KL averaged 0.0022–0.0027
  nats per paired action in the last five rounds, and the logged
  behavior/update likelihood difference was zero.

[Condition-level repetition and code counts](results/conditions.json) ·
[Alignment, coverage, entropy, and motion metrics](results/panel_metrics.csv) ·
[Training diagnostics by round](results/training_rounds.csv) ·
[Five-round windows](results/training_windows.csv)

## Execution and evidence

The study completed 300 new training rounds with 4,800 training trajectories
and one Adam update per head per round. The comparison used 816 validation
and 96 test follow-up trajectories. The execution ledger also records 144
extra validation trajectories from two interrupted panels and six short CUDA
reload-check trajectories with three disposable updates per head. That gives
5,862 recorded trajectories, 878,472 sampled action pairs, and 7,027,200 scored
frames. Interrupted batches can contain work outside the recorded completed
counts.

Measured training time totaled 14,269.61 seconds. Modal metered
**$3.69230972** in app compute, equivalent to about 4 h 56 min of billed T4
time at the quoted T4 rate. The cost includes the stopped reference app, the
BAS-42 validation timeout, and the setup-only recovery failure. Volume
storage and egress are billed separately. BAS-42 recovered from its verified
round-100 checkpoint, added zero updates, and exactly reproduced its 32
previously committed validation draws. The independent CUDA reload check
also matched sampled actions, likelihoods, weights, and both Adam states.
[Compute ledger](results/accounting.json) · [Protocol](../../configs/longer_beats_frozen.json) ·
[Execution and recovery history](PREFLIGHT.md)

Each synchronized clip contains the frozen baseline and rounds 25, 50, 75,
and 100 for both objectives at one matched song/start/draw, with a common
soundtrack and camera scale. All four clips were verified at 1,200 frames and
60 Hz with 20-second audio. Blinded perceptual ratings remain open.

| Condition | Seed 42 | Seed 43 |
|---|---|---|
| mBR0, start 0, draw 0 | [Clip](../../runs/longer_beats/longbeats-20261118T035837477538Z/clips/mBR0-start0-draw0-seed42.mp4) | [Clip](../../runs/longer_beats/longbeats-20261118T035837477538Z/clips/mBR0-start0-draw0-seed43.mp4) |
| mJS3, start 1, draw 0 | [Clip](../../runs/longer_beats/longbeats-20261118T035837477538Z/clips/mJS3-start1-draw0-seed42.mp4) | [Clip](../../runs/longer_beats/longbeats-20261118T035837477538Z/clips/mJS3-start1-draw0-seed43.mp4) |
