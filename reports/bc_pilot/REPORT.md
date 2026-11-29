# Does behavior cloning preserve dance variety during beat-reward training?

**The imitation loss worked on the validation demonstrations. Adding it to RL left reserved-test beat timing nearly unchanged and reduced movement diversity.** Across the two training seeds, the joint arm assigned higher probability than RL to the demonstrated next move on every validation song. On eight reserved songs, its average beat F1 changed by −0.0007 and its same-song, same-start movement diversity fell by 10.5%. BC alone had the highest beat F1. The frozen policy produced the most varied draws.

| Policy | Test beat F1 at 100 ms ↑ | Test BAS ↑ | Test movement diversity | Test root travel | Validation imitation loss ↓ |
|---|---:|---:|---:|---:|---:|
| Frozen Bailando++ | 0.4096 | 0.2292 | 2.101 | 8.395 | 8.259 |
| BC only | 0.4238 | 0.2335 | 1.646 | 8.391 | 7.785 |
| RL only | 0.4148 | 0.2300 | 1.842 | 8.411 | 8.258 |
| RL + BC | 0.4140 | 0.2286 | 1.648 | 7.979 | 8.163 |

BC alone raised test beat F1 over frozen on six of eight songs, averaging +0.0142. Its root travel stayed close to frozen while its diversity fell 21.7%. The joint-versus-RL timing difference changed sign between seeds (−0.0076 and +0.0062). Diversity fell at both seeds (−0.197 and −0.191), with the largest decrease on mJB3. The joint arm also traveled 5.1% less than RL. These estimates come from eight songs and two training seeds. They support keeping BC only as an imitation baseline and give little reason to scale the joint configuration as a diversity-preserving method. [Song-level results](by_song.csv) · [Results by seed](by_endpoint.csv) · [Paired differences](paired_differences.csv)

![Each row shows one reserved song. The two points show the change from adding BC to RL for each training seed.](paired_song_effects.png)

On validation rollouts, beat F1 was 0.4005 for frozen, 0.4120 for BC, 0.4086 for RL, and 0.3977 for RL + BC. On the separate teacher-forced check, the joint arm improved validation imitation loss over RL on all four songs at both seeds. The weighted BC gradient averaged 26% of the RL gradient norm in joint training at each seed. The supervised term measurably changed learning even though the joint arm showed little average test timing change. [All 1,015 validation targets, summarized by song](validation_imitation.json) · [Gradient and rollout audit](summary.json)

## Synchronized review

The two songs, seed 42, first start and first draw were fixed before evaluation. Both videos show four anonymous views sharing the same soundtrack and pelvis-centered camera scale. On mHO2, the poses look similar across all four panels at 4.5 s, then panel D takes a wider stance at 8.5 s. On mJB0, panel B already differs in its leg position at 0.5 s. These observations come from sampled frames. Human audiovisual preference ratings remain open. [House review](mHO2_review.mp4) · [Ballet Jazz review](mJB0_review.mp4) · [Panel identities](review_key.json)

The similar panels are consistent with the paired sampling design. RL and RL + BC generated exactly the same full token sequence on 47 of 96 matched test draws across the two seeds. Within a given policy and starting condition, different draws produced zero duplicate pairs in 336 test comparisons. The diversity decline concerns the speeds of distinct dances. [Sequence audit](summary.json)

## Experiment

We transferred the HW6 imitation idea to the dance generator. Given the music and a dancer’s preceding motion tokens, the actor predicts the next upper- and lower-body token. A reference performance supplies both targets. The BC-only arm minimizes their summed categorical cross-entropy. The joint arm adds 0.01 times this mean loss to the on-policy actor objective. All arms use the released Bailando++ weights, frozen music encoder, frozen policy base and frozen positional decoder. The robot replay and the human motion conversions are documented in the [exploration report](../bc_exploration/REPORT.md).

The adaptation panel contains two performances for each of eight AIST++ songs. Each supervised update samples 256 targets, choosing a song and then a performance uniformly. Each RL update samples one continuation for every combination of eight songs and two initial token pairs. Each continuation has 150 sampled actions and receives the normalized eight-frame-bin reward. The 25-update endpoint, learning rate of 0.00001, seeds 42 and 43, and BC coefficient were fixed before evaluation. The two BC arms share their sampled targets at each step. The two RL arms share their starting conditions and sampling seeds. Their trajectories can diverge as soon as their actor weights differ. [Protocol](../../configs/bc_pilot.json) · [Implementation](../../scripts/run_bc_pilot.py)

The frozen policy and six trained actors each generate six 20-second continuations on each evaluation song, from two fixed starting token pairs and three stochastic draws. Every policy receives the same music, prefixes and random seeds. Each endpoint contributes equally within its arm and each song contributes equally within its panel. Validation uses four songs and the reserved test uses eight. All six endpoints had to pass checkpoint verification before either rollout panel opened. The songs are held out from project adaptation. Membership in the released policy’s original supervised training data is unknown. [Split and overlap checks](../bc_exploration/split_checks.json)

## Reading the measures

- **Beat F1 at 100 ms** uses one-to-one matches between music beats and motion-speed minima within six frames. An unmatched extra motion event reduces precision. BAS measures how close each music beat is to its nearest motion event.
- **Movement diversity** is the mean Euclidean distance between 48-component joint-speed signatures for two different draws with the same song and starting token. Higher values indicate more variation in average speeds and their variability across joints. Exact duplicates compare the full sequence of 150 generated upper/lower pairs.
- **Root travel** sums the decoded root displacement lengths during the scored interval, in decoder units. It can rise even when draws become more similar.
- **Validation imitation loss** scores every demonstrated next-token pair in the four validation performances, then weights songs equally. Lower loss means the actor assigns higher probability to the demonstrated continuation. Multiple different dances can accompany one song. This secondary diagnostic was specified during training, before evaluation results were available. [Scoring code](../../scripts/bc_validation_likelihood.py)

## Execution and cost

The six trained actors completed 150 updates in total. The four RL endpoints used 1,600 on-policy trajectories and 100 critic updates. The supervised arms consumed 25,600 sampled target pairs across arms and seeds, counting repeated training exposures. The seven policies produced 168 validation and 336 reserved-test rollouts. The audit verified checkpoint hashes, matched BC labels across arms, identical first-round RL trajectories within seed, and all expected evaluation cases. Both review files contain 1,200 frames at 60 Hz and 20 seconds of audio.

Modal reported **$1.3691 in app compute** for T4, CPU and memory. The launch reserved up to $3.38 in worker compute, within the $50 round budget. Storage and egress are outside the app compute figure. [Itemized billing](../../runs/bc_pilot/bc-pilot-20261128T204458712468Z/billing.json) · [Launch and timings](../../runs/bc_pilot/bc-pilot-20261128T204458712468Z/launch.json)

## Reproduction

The Modal run directory contains the six endpoint actor checkpoints, training records, evaluation cases, and launch timings. Run from the project root in the `10703` Conda environment. The first command launches a new paid study. The last two read the existing local endpoints and evaluation output.

```sh
modal run --detach -m infra.modal_bc_pilot
run=runs/bc_pilot/bc-pilot-20261128T204458712468Z
MPLCONFIGDIR=.cache/mpl python -m scripts.summarize_bc_pilot "$run" --render
PYTHONPATH=.cache/pydeps python -m scripts.bc_validation_likelihood "$run"
```
