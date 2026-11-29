# Bailando++ longer-training preflight

Local checks and read-only Modal metadata checks passed before launch. The
approved first reference attempt was stopped after correcting its runtime
calculation. The replacement uses the same experimental design.

## Frozen comparison

| Item | Prespecified choice |
|---|---|
| Parent run | `midbeats-20261117T213957703365Z`, round 25 |
| Arms | Bin and Gaussian BAS, each with seeds 42 and 43 |
| Primary endpoint | Round 100 |
| Intermediate endpoints | Rounds 50 and 75 |
| Development panels | Frozen supervised policy and each arm at rounds 25, 50, 75 and 100 |
| Development conditions | mBR0, mJS3 and mKR2 with both original start-code pairs and eight stochastic draws each |
| Test follow-up | mLH4, mLO2, mMH3 and mWA0 with both original starts and three stochastic draws at round 100 |
| Clip selection | Draw 0 for mBR0/start 0 and mJS3/start 1, rendered as a grid for each training seed |

All ten music IDs in the verified split are already assigned. The comparison
uses development data throughout and the four previously inspected test songs
once the fixed endpoints are complete. The round-25 test data are reused from
the midpoint archives. Supervised training membership remains unknown. The
reported results use stochastic sampling throughout.

The follow-up pins the original configuration, split, trainer, scorer, upstream
revision, and the four parent checkpoint hashes. It calls the same collector,
reward evaluator, and actor–critic update. Each round consumes 16 fresh
continuations and performs one Adam update per head. The per-round sampler is
recreated from the arm seed and the absolute zero-based round index. Round 26
starts at slot 400, with seeds 4200025 and 4300025. There is no persistent
sampler position or learning-rate scheduler. The saved RNG state consists of
the Torch CPU and CUDA streams used by the protocol.

The validation metrics use the native 60 Hz timeline and the original event
detector. Reported summaries weight songs equally after averaging draws and
starts. Speed-signature distances and exact sequence duplicates compare draws
within the same music and start condition. Subsequence recurrence is the
fraction of overlapping joint upper/lower windows beyond the first occurrence,
using widths of 2, 4 and 8 action pairs. The analysis also reports adjacent
repeats, categorical policy entropy by action branch, empirical token entropy,
and code frequencies. Alignment and motion statistics retain the midpoint
definitions. The training log supports return spread, advantage, critic MSE,
implied value, gradient norms, and reference KL diagnostics. Mode-collapse
claims require converging evidence across motion, repetition, and clip review.

## Verified locally

- The original evaluator passed 14 released-source comparisons and exactly
  reproduced seven cached position exports.
- The absolute schedule reproduced the song, start, and slot of all 1,600
  logged training trajectories, including the transition from round 25 to 26.
- A reduced CPU actor–critic fixture ran through the existing optimizer update
  and checkpoint implementation. The resumed next step reproduced sampled
  codes, selected-action likelihoods, diagnostics, actor and critic weights,
  and both Adam states exactly. A modified checkpoint failed its hash check.
- The full readout, accounting, learning-curve figure, and synchronized nine-panel
  clip encoder passed a local fixture. The fixture uses cached motion and
  manufactured continuation records for verification, with no new scientific
  results.
- Modal lists all four parent checkpoint objects, each about 775 MB. The first
  bounded T4 stage hashes every parent before loading, verifies optimizer step
  counts, and runs a disposable uninterrupted-versus-restored CUDA check from
  the bin-42 parent. That check uses fixed synthetic returns and short rollouts.
  Only completed preflight permits training stages to begin.

The local checkout is at midpoint commit `1a98d20` before this follow-up.
The implementation uses separate files from the critic calibration track.

## Planned counts and runtime

These counts assume a successful first attempt at each stage.

| Phase | Trajectories | Sampled action pairs | Scored frames |
|---|---:|---:|---:|
| Training rounds 26–100 | 4,800 | 720,000 | 5,760,000 |
| Development evaluation | 816 | 122,400 | 979,200 |
| Test follow-up | 96 | 14,400 | 115,200 |
| Disposable CUDA reload check | 6 | 72 | 0 |
| Total | 5,718 | 856,872 | 6,854,400 |

Continuation training adds 300 actor and 300 critic updates. The disposable
check adds three of each. Each arm reaches 100 updates per head and 1,600
cumulative training trajectories. Learning curves show both units.

The midpoint logs averaged 48.77 seconds per training round, which projects
to 4.06 T4 worker-hours for 300 training rounds. The observed evaluation rate
of about 1.4 seconds per 20-second trajectory adds roughly 21 minutes.
Including loads, checkpoint verification, and volume commits, the estimate is
**4.6–5.0 worker-hours and $3.45–$3.75 for compute**. GPU availability, volume
throughput, and scheduling can affect elapsed time.

Read-only rate verification returned $0.7486 per T4/2-CPU/8-GiB worker-hour.
The launcher checks current rates against the **$4.90 compute cap** before
opening the app. The 14 serial stages reserve 20,580 execution
seconds. Up to one explicitly requested recovery and per-call startup and idle
limits increase the reservation to 23,150 seconds, or about $4.81 at the
verified rate. There are zero automatic retries and an eight-hour controller
window. The earlier $1.90 midpoint comparison cap applied to that experiment.

The first attempt, `longbeats-20261118T034904653708Z`, reserved 280 seconds
for 240 reference trajectories. The observed evaluation rate gives about 336
seconds of generation and scoring alone. The stopped app `ap-ZCACHFgOekjkcCLZ9aqufX`
committed 112 evaluated trajectories and reached no training updates. Modal
metered $0.03978830 for this attempt. The replacement reserves 540
seconds for the reference stage and runs the CUDA check before evaluating the
four round-25 panels.

Twelve retained checkpoints and evaluation arrays are projected to add about
9 GiB to the existing volume, or **about $0.81 for 30 days of storage** at the
current rate. A preserved failed attempt can increase retention to roughly
$0.95 per 30 days. Storage is recurring while retained. Compact evidence
retrieval is projected below $0.01 in egress at $0.04/GiB. The compute cap
covers the staged worker reservation. Modal meters storage and egress separately.

## Launch and recovery

After explicit spending approval, run this from the project root.

```sh
/Users/zhengfeili/opt/anaconda3/bin/conda run --no-capture-output -n 10703 python -m infra.modal_longer_beats --approved-cap-usd 4.90
```

`--plan` displays the frozen reservations locally. A paid launch records the new
run ID, app and call IDs, and attempt status in `runs/longer_beats/<run-id>/launch.json`.
The workers use `/opt/legacy/bin/python` on one T4 at a time. The launcher
waits for all validation endpoints before the test follow-up.

Each stage commits a complete round log before starting the next round. Every
fifth round it commits a checkpoint with its hash and the corresponding log
hashes. It removes the superseded recovery file after the volume acknowledges
the replacement. Successful stages retain their endpoints. An interruption
can leave work from a partial batch that is absent from the completed counts.

Run the same approved command with `--run-id <run-id>` to reattach to a known
pending call. For a confirmed failed stage, add `--recover` to consume the
single manual recovery reservation. The recovery restores the latest committed
checkpoint and its verified logs, or starts from the previously completed
boundary. Old attempt files remain separate from the new attempt. Ambiguous
submissions require reconciling the recorded app before any retry. To collect
durable artifacts without a worker, use `--run-id <run-id> --retrieve`.

## Readout

With the project environment active, export app-level usage after Modal has
posted billing rows. The examples use a range covering an overnight run in
the current billing month.

```sh
RUN=runs/longer_beats/<run-id>
modal billing report --for 'this month' --show-resources --json > "$RUN/billing.json"
python -m scripts.summarize_longer_beats --run "$RUN" --usage "$RUN/billing.json" \
  --stopped-reference runs/longer_beats/longbeats-20261118T034904653708Z --output reports/longer_beats/results
python -m scripts.render_longer_beats_clips --run "$RUN" --output "$RUN/clips"
```

The readout uses the fixed endpoint, matched song/start/draw slots, and a
separate arm for each seed. It accounts for completed replay and disposable
work, flags interruptions, and uses the recorded app IDs for metered compute.
The paired deltas and objective gaps address ranking changes and transfer.
Conditional diagnostics and matched audiovisual clips address whether lower
diversity accompanies repetition or degenerate motion.

## Round-100 validation timeout

The replacement finished all four round-50 and round-75 panels and both bin
round-100 panels. BAS-42 saved its round-100 checkpoint and all 25 segment
logs, then hit the 1,640-second timeout after committing 32 of its 48 validation
trajectories. The local log hashes and link to its round-75 checkpoint verified.
BAS-43 remains at round 75. The initial and replacement apps together metered
$3.33626481 in compute as of the pause. The replacement has 275 completed
training rounds with 4,400 trajectories and 752 committed validation
trajectories, including 32 from the interrupted BAS-42 panel. The disposable probe added six short
trajectories and three optimizer steps per head. The initial app's 112
validation trajectories are also preserved. Round-100 test follow-up is pending.

The prepared recovery uses the same run and scientific configuration. It
verifies the BAS-42 round-100 checkpoint, reruns its fixed validation panel with
a 240-second limit, and runs the remaining BAS-43 stage with a 1,950-second
limit. The original validation follow-up gate remains in force. The two
overrides fit within the original replacement compute cap. The controller
verifies its original source snapshot and confirms the Modal worker definition
before accepting the timeout change.

```sh
/Users/zhengfeili/opt/anaconda3/bin/conda run --no-capture-output -n 10703 python -m infra.modal_longer_beats \
  --run-id longbeats-20261118T035837477538Z --approved-cap-usd 4.90 --recover \
  --attempt-timeout bas-42-r100/2=240 --attempt-timeout bas-43-r100/1=1950 --recovery-window-minutes 50
```

The first recovery stopped before loading models because the existing legacy
import overlay contained a Python cache directory. Its logs are preserved.
The fix gives each attempt a private temporary import workspace. A source
comparison verified the training and evaluation definitions before the retry.
The retry restored BAS-42 at round 100, performed zero optimizer updates, and
completed all 48 validation draws. Its two overlapping batches matched the
32 previously committed trajectories exactly.

BAS-43 then completed round 100 and the fixed validation panel. The 96-draw
test follow-up finished after all four validation endpoints passed. The
[completed report](REPORT.md) and [compute ledger](results/accounting.json)
include the interruption and recovery.
