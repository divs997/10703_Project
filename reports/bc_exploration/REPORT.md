# Human demonstrations for Bailando++

November 28, 2026

**Use AIST++ for the first behavior-cloning experiment and FineDance for the first external transfer check.** The existing Bailando++ checkpoints can encode both demonstrations and score the dancer’s next upper/lower token pair. On these two clips the decoder preserved the body pose much better than it preserved travel across the floor. This gives the project a concrete question for RL fine-tuning: does adding a demonstration loss preserve movement variety while improving musical timing on new songs?

## What the tokenizer preserves

| Demonstration | Video | Complete next-token targets | Mean pelvis-relative joint error | Wrists / ankles¹ | Final root drift |
|---|---:|---:|---:|---:|---:|
| [AIST++ mHO5](../../runs/bc_exploration/mHO5.mp4) | 7.10 s | 52 | 5.7 cm | 10.0 / 7.4 cm | 42.6 cm |
| [FineDance 001, first slice](../../runs/bc_exploration/FineDance_001.mp4) | 11.98 s | 88 | 6.0 cm | 12.0 / 5.2 cm | 32.7 cm |

¹ Each value averages the left and right joints over time after subtracting the pelvis. Both clips use synchronized audio, a common scale, and a camera centered on each pelvis. The plot shows the travel error that camera choice hides. Global mean joint errors, aligned only at the initial pelvis, were 29.3 and 18.4 cm. These are errors for reconstructing a specified performance. A newly generated choreography can legitimately depart from it. [Numerical results](reconstruction.json)

![Root displacement and pelvis-relative reconstruction errors over the two excerpts](reconstruction_error.png)

**AIST++ alignment.** The original camera recording has 426 video frames. I matched four 1.5-second windows from its soundtrack against the entire 32-second mHO5 WAV. All four peaked at zero offset at 8 kHz, with correlations above 0.9996. This directly supports pairing motion frames 0–425 with the first 7.10 seconds of that song. Re-encoding reproduced every upper and lower token in the archived GPU run. [Camera source and input hashes](../../configs/bc_exploration_inputs.json)

**FineDance conversion.** The matched audio and MotionHub motion slice each span 12 seconds. I used the shared 22 body rotations, fixed SMPL-24 bone lengths, and wrist-attached hand endpoints. Frame interpolation from 30 to 60 Hz preserves all 360 observed poses and stops at the final observed timestamp, giving 719 frames. The comparison measures additional loss from tokenizing this mapped skeleton. The hand endpoints and body proportions are approximations. Timing follows the released paired slice and lacks the independent camera check available for AIST++. [Sample and split release](https://huggingface.co/datasets/ZeyuLing/MotionHub/tree/c3f6c8eb8a4ba9e5ca521cdc0af9264756b66726/finedance) · [Skeleton definition](https://github.com/Stanford-TML/EDGE/blob/main/vis.py)

**Behavior-cloning target.** Starting from demonstrated pair 0, teacher-force the observed prefix and predict pair 1, then advance both indices by one. For mHO5 the first prefix was (436, 289) and the first target was (195, 62). Only complete eight-frame motion blocks receive labels. I checked the summed branch cross-entropy against the released supervised forward at the start, after the context window rolled, and at the end. The frozen model’s per-branch top-1 accuracy was 3.8% / 3.8% on mHO5 and 4.5% / 9.1% on FineDance. Exact token agreement measures imitation of this particular dance. Multiple choreographies can fit the same soundtrack. [Checks and code](../../scripts/explore_bc.py)

## Dataset ranking

| Rank | Candidate and accessible evidence | Use in the project |
|---|---|---|
| 1 | **Broader AIST++.** The processed training archive indexes 952 performances across 50 music IDs, disjoint from the ten IDs in the full-track test export. One fresh adaptation record, mHO0, contains 2,093 aligned frames of native music features and 24-joint motion, enough for 34.88 s and 260 next-token labels. | Lowest conversion cost. Use native features for primary BC and RL. The 50 IDs establish availability in the index. One fresh record has passed a numeric payload check. Official training-archive membership makes supervised checkpoint exposure plausible. [Archive counts](inventory.json) · [Fresh record](adaptation_record.json) · [Access and terms](https://google.github.io/aistplusplus_dataset/download.html) |
| 2 | **FineDance.** Its authors provide a 7.7-hour public subset. The inspected MotionHub release has 3,953 training slices from 184 performance IDs and 284 test slices from 19 other IDs. Overlapping slices share source performances. Distinct recordings still need verification against song titles or audio fingerprints. | Use an external audio panel after validating preprocessing. The modern extractor recovered all 49 native beat frames on mHO5 and added one, but MFCC mean absolute error was 3.58 and mean chroma error was 0.005. Matching dimensions or beat counts alone does not establish feature parity. Keep the same extractor for all arms on this panel. The source terms cover noncommercial research and education and restrict redistribution. [Feature control](audio_features.json) · [Official release](https://github.com/li-ronghui/FineDance) · [Terms](https://github.com/li-ronghui/FineDance/blob/main/LICENSE) |
| 3 | **AIOZ-GDance.** The official ZIP directory contains 1,624 matched audio/motion performance names. Byte-range reads retrieved one three-person, 960-frame record. The first dancer’s first 100 frames had finite pose and translation, with a largest one-frame root step of 0.0091 source units. | Single-dancer extraction is feasible. Identity through occlusions and unique-song counts remain unverified. Group by source recording and music before splitting. SMPL conversion and identity review add work beyond the solo datasets. The authors provide noncommercial research terms. [Sample check](gdance.json) · [Format and terms](https://github.com/aioz-ai/AIOZ-GDANCE) |

**HW6 feasibility.** I replayed all 125 frames of the supplied dance on the 29-joint G1 model at 50 Hz in vanilla MuJoCo. Forward kinematics reproduced the 30 reference body positions to within 0.00000035 m. This verifies file order, coordinates and replay. Generated human dances would still need Y-up to Z-up conversion, a 60-to-50-Hz timeline, a pelvis pose, and inverse kinematics respecting G1 joint limits and foot contact. Dynamic tracking would be a separate controller experiment. [G1 replay](../../runs/bc_exploration/G1_reference.mp4) · [Verification](g1.json)

## First disposable RL-plus-BC update

The paired local check passed on one mHO0 performance. The bin-RL and joint arms started from identical actor and critic weights and fresh Adam states. Both used the same 16 sampled continuations of 150 actions and the same terminal returns. The joint arm additionally used 256 distinct demonstrated next-token pairs from the 260 available. No pilot checkpoint was selected or saved. [Probe results](bc_update_probe.json)

| Measurement | Bin RL | Bin RL plus BC |
|---|---:|---:|
| RL actor gradient norm | 0.8393 | 0.8393 |
| Weighted BC gradient norm | — | 0.2087 |
| Combined actor gradient norm | 0.8393 | 0.8515 |
| Update time, four local CPU threads | 143.6 s | 156.0 s |

At weight 0.01 the BC gradient was 24.9% as large as the RL gradient. Their cosine similarity was −0.065, so the BC term mostly changed the update direction. Checksums confirmed different final actors, identical final critics, and intact music encoder, policy base, decoder, and reference actor. The maximum rollout-versus-update log-probability error was zero. An independent test compared every gradient entry to direct autograd on unequal microbatches and checked demonstrated targets across the rolling context boundary. [Gradient test](../../scripts/check_bc_gradient.py)

Collection, decoding, and reward scoring took 138.3 seconds once for both arms. The measured joint update added 12.5 seconds, or 8.7% of update-only time and 4.4% of the corresponding collection-plus-update cycle. These are single ordered CPU measurements with gradient diagnostics enabled. GPU timing and effects on dance quality or generalization remain open. The observed gradient scale supports retaining the proposed 0.01 weight for the initial controlled comparison.

## Adaptation data ready for the pilot

All 16 reserved demonstrations across eight songs have synchronized music features and upper/lower motion codes on disk. They contain **4,214 complete next-token targets** across clips lasting 29.52–42.63 seconds. Each record exceeds the 20-second rollout requirement plus its initial token. Four waveform windows per recording matched the soundtrack at the expected origin, with zero-offset correlation above 0.9996 throughout. Camera and motion durations differed by at most 7.5 ms. The last window of mJB1 matched two places in a repeated passage 32 seconds apart. The other three windows independently selected zero offset for each performance. [Camera checks and record hashes](adaptation_staging.json) · [Token inventory](adaptation_tokens.json)

The original Bailando download temporarily exceeded its Google Drive quota. All 16 prepared adaptation files therefore use the same pinned Danceba release, stored separately from the original source. Only the selected RAR members were transferred. Their byte offsets come from the archive’s quick-open directory, and extraction checks the member name, byte count, and CRC. For the one performance available from both releases, all 261 token pairs and every beat frame matched. The largest absolute differences were 0.0000611 in the music features and 0.000000239 m in joint coordinates. The other 15 have release-specific checksums and alignment checks; direct comparison to the original archive remains limited to mHO0. The four validation and eight reserved test songs remain outside this adaptation cache. [Pinned source ranges](../../configs/bc_adaptation_mirror.json) · [Danceba dataset](https://huggingface.co/datasets/fancongyi/danceba)

## Validation and reserved test data

All 12 held-out performances passed staging using the same pinned Danceba release as adaptation. The frozen tokenizer encoded the demonstrated motion. Policy training, generation, and evaluation on these songs have yet to run. [Validation files](validation_tokens.json) · [Reserved test files](reserved_test_tokens.json)

| Panel | Songs | Performances | Complete next-token targets | Clip duration |
|---|---:|---:|---:|---:|
| Adaptation | 8 | 16 | 4,214 | 29.52–42.63 s |
| Validation | 4 | 4 | 1,015 | 29.52–38.37 s |
| Reserved test | 8 | 8 | 2,290 | 29.52–47.97 s |

The offline audit reloaded the prepared arrays, checked the source and artifact hashes, and verified that every performance covers the 20-second scoring interval and initial token. Pairwise intersections were empty for music IDs, exact WAV hashes, record IDs, genre/situation/choreography keys, and token file paths. All 20 music IDs are disjoint from the ten previously examined in this project. These checks establish separation for the fine-tuning comparison. The model may have encountered these songs during supervised pretraining. [Split audit](split_checks.json)

Every held-out full soundtrack matched its camera recording at zero lag on the 8 kHz comparison grid. The lowest full-track correlation was 0.99933. Camera and motion durations agreed within 5.1 ms. On mHO2, repeated eight-second passages produced ambiguous matches for short windows. Whole-track matching resolved their origin. On mLO0, the initial window matcher reported a mathematically impossible correlation above one in the silent tail. Excluding windows whose signal energy falls below the numerical precision of the running sums corrected this error. All three panels were rechecked. [Validation timing](validation_staging.json) · [Test timing](reserved_test_staging.json)

## Recommended pilot

The completed [four-way experiment](../bc_pilot/REPORT.md) reports the outcomes of this protocol.

The [reserved split](../../configs/bc_exploration_split.json) covers House, Ballet Jazz, Lock and Pop in every panel. It assigns **8 adaptation songs** with two demonstrations each, **4 validation songs**, and **8 test songs** with one selected performance per song. It excludes the ten previously examined project music IDs and uses advanced dances with disjoint genre/situation/choreography identifiers across panels. Dancers can recur. These are songs held out from this project’s adaptation; the supervised checkpoint’s exact training membership is unknown. [Official split conventions](https://google.github.io/aistplusplus_dataset/factsfigures.html)

1. **Use the verified split.** All three panels passed staging. Use the prepared adaptation token files for demonstration sampling and the separate validation and test inventories for endpoint evaluation.
2. **Use four conditions.** Evaluate the frozen supervised policy, BC only, bin-reward RL, and bin-reward RL plus BC. Start all from the same checkpoint. Freeze the encoder, base and decoder. For BC average the summed upper/lower cross-entropy over 256 demonstrated target pairs per update, sampling songs uniformly and then performances within song. For the combined arm add 0.01 times that mean to the existing actor loss. The coefficient is a proposed pilot setting. Log BC and RL gradient norms separately.
3. **Match the training comparison.** Use seeds 42 and 43, 25 actor updates per trained arm, and the existing learning rate of 1e-5. Each RL arm collects 16 fresh 150-action continuations per round and takes the existing critic update. Across both seeds this gives 1,600 training rollouts. BC-only and joint training each consume 6,400 labeled pairs per seed. Keep the final endpoint fixed. The disposable adaptation-only update above verified the gradient and frozen modules and measured local wall time.
4. **Evaluate timing and variety together.** At the fixed endpoint use the same two starts and three stochastic draws per song across all policies. Count the frozen policy once. This yields 168 validation and 336 test continuations. Report song-weighted matched-event F1 at 100 ms, BAS, same-song/same-start movement distances, duplicate sequences, and root travel. Review synchronized clips with method labels hidden. A timing gain accompanied by visibly reduced movement or diversity is a tradeoff. The FineDance probe remains a development example. Reserve separate performance IDs and check duplicate recordings before any external transfer claim.
5. **Budget.** The midpoint experiment’s equivalent 1,600 RL training rollouts took 4,877 worker-seconds, about $1.01 in historical training-phase compute. Allow roughly **$1.50–$2.50** for the proposed pilot including evaluation and added BC work, conditional on the disposable timing check. This is a planning estimate using historical metering and excludes storage and egress. The exploration ran locally and launched zero paid jobs. [Measured costs](../midpoint_beats/comparison_costs.json)

## Reproduction

Run from the project root in Conda environment `10703`. This checkout has the two released checkpoints, the original AIST++ development assets, the shared HW6 directory, and FFmpeg. The exploration uses the project’s cached CPU PyTorch and EasyDict. Librosa 0.11.0 and MuJoCo 3.5.0 are installed in separate project caches. The input manifest records exact URLs and SHA-256 hashes. The source check runs offline with existing files; add `--fetch` to restore missing sample inputs. Local clips and arrays are under `runs/bc_exploration`.

```sh
python -m scripts.bc_sources
PYTHONPATH=.cache/bc_audio NUMBA_CACHE_DIR=.cache/bc_numba python -m scripts.bc_audio_features
MPLBACKEND=Agg MPLCONFIGDIR=.cache/mpl PYTHONPATH=.cache/pydeps python -m scripts.explore_bc
PYTHONPATH=.cache/bc_mujoco python -m scripts.bc_g1_replay
python -m scripts.bc_stage_demo
PYTHONPATH=.cache/pydeps python -m scripts.bc_stage_adaptation
PYTHONPATH=.cache/pydeps python -m scripts.bc_prepare_adaptation
for panel in validation reserved_test; do
  PYTHONPATH=.cache/pydeps python -m scripts.bc_stage_adaptation --panel "$panel"
  PYTHONPATH=.cache/pydeps python -m scripts.bc_prepare_adaptation --panel "$panel"
done
python -m scripts.check_bc_split
PYTHONPATH=.cache/pydeps python -m scripts.check_bc_gradient
PYTHONPATH=.cache/pydeps python -m scripts.bc_update_probe
python -m scripts.bc_gdance_screen
```

The G1 renderer requires an offscreen graphics context. The GDance screen reads a remote ZIP directory and one motion member. The AIST++ staging script reuses its local record after verifying the archive length and CRC.
