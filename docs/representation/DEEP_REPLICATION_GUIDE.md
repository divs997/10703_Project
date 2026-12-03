# Bailando and Bailando++: code-verified replication and representation experiments

This is the note for Divya Gupta's 10-703 project ("Preserving Dance Diversity During RL Fine-Tuning") and for the 5:00 PM meeting with Zhengfei Li (Alex). Alex told the TA on Nov 5, 2026 that the pair is replicating **Bailando++** before locking the method. Bailando++ is not a different codebook. It is the CVPR 2022 model plus a rotmat decoder and a music Transformer, in `tpami_bailandopp/`. The position encoder, the codebook, and the 3D decoder weights in the released Bailando++ checkpoint are bitwise identical to CVPR `SepVQVAER` epoch 500 (max absolute difference **0** on all 228 shared tensors). Everything measured below on the 3D decoder applies to the model Alex is reading.

All numbers below were computed in this run on CPU (PyTorch 2.15, `torch.load(..., weights_only=False)`). Bailando's `.cuda()` calls were redirected to CPU. The EMA codebook did not move: max absolute change in either codebook after the full eval was **0**.

## 1. What the two codebases actually share

| | CVPR 2022 Bailando (repo root) | TPAMI 2023 Bailando++ (`tpami_bailandopp/`) |
|---|---|---|
| VQ-VAE class | `SepVQVAER` in `models/sep_vqvae_root.py` | `SepVQVAERmix` in `tpami_bailandopp/models/sep_vqvae_root_mix.py` |
| Released VQ checkpoint | `experiments/sep_vqvae_root/ckpt/epoch_500.pt` (262 MB, 228 tensors) | `sep_vqvae_root_mix_w_vel_acc/ckpt/epoch_500.pt` (371 MB, 320 tensors) |
| Codebook | two books, upper and lower, each `k` shaped `(512, 512)` | **same `k` tensors, max abs diff 0** |
| 3D decoder | `decoders` + `decoders_root` (root velocity) | same weights, still present: upper position head is 45-D (15 joints × 3), lower is 27-D (9 × 3) |
| Extra decoder | none | `decoders_rot`, 92 new tensors. `decode()` returns root velocity (3) concatenated with 24 raw 3×3 matrices (216) = **219 channels** |
| 6D rotations | no | config `use_6d_rotation: false` (`configs/sep_vqvae_root_mix_full_again.yaml`). Matrices are unconstrained 9-D |
| GPT | `CrossCondGPT2` / `CrossCondGPT2AC` | `CrossCondGPT2MW` / `CrossCondGPT2MWAC` |
| Music | one 438-D vector per code step, from `data/aistpp_music_feat_7.5fps` | 55-D per **60 fps** frame, then a 3-layer music Transformer (`window_size: 11`, `downsample_rate: 8`) |
| RL reward class | `UpDownReward`, `rate: 0` | same class, same `rate: 0` |
| RL schedule | `gamma: 1`, `critic_iter: 5`, `actor_iter: 5`, `actor_loss_decay: 1`, `entropy_alpha: 0`, lr `1e-5` | identical |
| Released RL ckpt | `experiments/actor_critic/ckpt/epoch_10.pt`. The file loads cleanly into `CrossCondGPT2AC` (0 missing, 0 unexpected tensors). The pickled `epoch` field inside that file is **5**, not 10 | `actor_critic/ckpt/epoch_10.pt` under the ++ zip (540 MB) |
| What the reward sees | positions from `SepVQVAER` | **still positions.** `configs/actor_critic_music_trans_400.yaml` sets `structure.name: SepVQVAER` and `vqvae_weight` to the CVPR root checkpoint. The rotmat model is selected only by the eval config `actor_critic_music_trans_400_mix_rotmat.yaml` |

Joint split, identical in both files (`models/sep_vqvae_root.py` lines 14–15 and `tpami_bailandopp/models/sep_vqvae_root_mix.py` lines 20–21):

```text
smpl_down = [0, 1, 2, 4, 5, 7, 8, 10, 11]   # pelvis, hips, knees, ankles, feet
smpl_up   = [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
```

The root joint is in the **lower** half. That is why a lower-body code owns global translation.

### Data, verified against the paper

`_prepro_aistpp.py` lines 122–132 run the male SMPL model and keep `joints[:, 0:24]`, with translation `smpl_trans / smpl_scaling`. Those joints are meters, Y-up. On `gBR_sBM_cAll_d04_mBR0_ch01` the pelvis sits at y ≈ 1.61 m and the thigh bone is ≈ 0.39 m.

The author zip `data.zip` (file id `1EGJeBE1fE59ByjxR_-ipwV6Dz-Cx-stT`) contains:

- `data/aistpp_train_wav`: **952** sequences
- `data/aistpp_test_full_wav`: **40** sequences
- `data/aistpp_music_feat_7.5fps`: 60 songs (the full AIST++ song list, not only the test songs)

952 + 40 = 992, which is the count in Bailando §4. The 40 test sequences are 10 held-out songs × 4 dances (two choreographies × two characters):

| song | genre | sequences |
|---|---|---|
| mBR0 | break | 4 |
| mPO1 | pop | 4 |
| mLO2 | lock | 4 |
| mMH3 | middle hip-hop | 4 |
| mLH4 | LA hip-hop | 4 |
| mHO5 | house | 4 |
| mWA0 | waack | 4 |
| mKR2 | krump | 4 |
| mJS3 | street jazz | 4 |
| mJB5 | ballet jazz | 4 |

`utils/functional.py` lines 564–567 then subtract the per-frame root from all 24 joints and write the absolute root back into channels 0:3. With `global_vel: true`, `motion_vqvae.py` lines 78–83 replace that root with a finite difference (last frame copies the previous one) **before** the network sees it. At eval, lines 228–233 set the reconstructed root at frame 0 to 0 and integrate the predicted velocity. The metrics below do the same, and they zero the ground-truth root at frame 0, so the reported root error is drift, not a shared offset.

The test json stores the **full song** as `music_array` (438-D at 60 Hz: 20 MFCC + 20 delta + 12 chroma + onset + beat + 384-bin tempogram; librosa hop 512 at 30720 Hz is exactly 60 fps). The dance is shorter (this break clip is 720 frames, 12 s). RL does not use that array. It reads `external_wav: data/aistpp_music_feat_7.5fps`, one 438-D vector per code. `mBR0.json` there is shaped `(405, 438)`, i.e. the full song at 7.5 Hz.

The official Google storage URLs from 2021 (`storage.googleapis.com/aist_plusplus_public/20210308/...`) returned HTTP 403 on Nov 6, 2026. The current public keypoints archive is the GitHub release `google/aistplusplus_dataset` v1.0 (`keypoints3d.zip`, 876 MB). Those keypoints are not the 24 SMPL joints this checkpoint was trained on, so the experiments use the author-preprocessed `dance_array`s, which are the output of `_prepro_aistpp.py`.

## 2. Experiment 1 — reconstruct 10 real test dances

Protocol: `model.eval()`, encode, quantize, decode. Ten sequences, one per genre, character `ch01`, basic motion. Full length, cropped to a multiple of 8. MPJPE is in millimeters after the velocity integration above.

| genre | frames | RR-MPJPE | upper | lower | world MPJPE | root err @ 4 s | root err at end | skate GT → recon | wrist speed ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| break | 720 | 65.0 | 79.5 | 45.9 | 304 | 200 | 620 | 2.8% → 28.3% | 0.97 |
| pop | 640 | 47.8 | 60.4 | 30.2 | 118 | 124 | 153 | 0.3% → 0.0% | 1.19 |
| lock | 576 | 74.5 | 104.6 | 27.2 | 96 | 45 | 79 | 1.3% → 1.0% | 1.44 |
| middle hip-hop | 520 | 109.3 | 125.8 | 92.0 | 1113 | 1079 | 2112 | 47.8% → 59.9% | 0.84 |
| house | 424 | 56.3 | 59.6 | 57.1 | 298 | 322 | 439 | 34.7% → 66.6% | 0.92 |
| waack | 720 | 60.0 | 76.4 | 36.7 | 110 | 108 | 124 | 9.6% → 11.8% | 0.91 |
| krump | 576 | 64.1 | 75.4 | 51.0 | 123 | 93 | 132 | 6.3% → 6.0% | 0.93 |
| street jazz | 520 | 39.3 | 51.9 | 20.6 | 68 | 38 | 76 | 0.0% → 0.0% | 1.20 |
| ballet jazz | 440 | 66.0 | 77.7 | 52.4 | 297 | 295 | 412 | 31.9% → 57.3% | 1.01 |
| LA hip-hop | 480 | 58.1 | 67.6 | 47.5 | 387 | 496 | 667 | 8.0% → 30.4% | 0.83 |

Means over the ten dances:

- Root-relative MPJPE **64.0 ± 17.8 mm** (upper body **77.9 mm**, lower body **46.1 mm**). First 240 frames (4 s): **61.2 mm**.
- World MPJPE **292 ± 294 mm**. The variance is the root. Mean root error is **280 mm at 4 s** and **481 mm at the last frame**. Middle hip-hop reaches **2.11 m**.
- Velocity error **9.0 mm/frame** (540 mm/s). Acceleration error **4.0 mm/frame²**. Jerk error **4.9 mm/frame³**.
- Foot contact: height under the 5th percentile of the foot plus 4 cm, and vertical speed under 1.5 cm/frame. A contact frame skates when horizontal foot speed exceeds **1 cm/frame** (0.6 m/s at 60 fps). Mean skate ratio **14.3% → 26.1%**. The increase is large on break, house, ballet jazz, and LA hip-hop, and absent on pop, lock, street jazz, and krump. On the break clip, world-space skate goes 3.6% → 24.9% in the first 4 s while the root-relative skate only goes 11.8% → 19.3%. Most of the new skate is the integrated root sliding the stance foot across the floor.
- Wrist and hand speed (joints 20–23) is **not** systematically attenuated. The ratio of reconstructed to ground-truth mean speed is **1.02 ± 0.18**. The reconstruction error is positional. Lock is the outlier in the other direction (ratio 1.44) because the ground-truth hands are almost still.
- Code-boundary jerk is not worse than mid-window jerk. Mean edge/mid ratio **0.76**. The decoder does not add a measurable quantization tick at the 8-frame boundary. The artifacts that survive inspection are root drift and the foot slide that drift causes.
- Per dance the model uses very few codes. Street jazz uses **10 upper and 2 lower** codes for the whole clip. Means: 25 upper and 27 lower unique codes, perplexity 18 and 21. Across all **40** test dances the books use **237 / 512** upper and **246 / 512** lower codes (perplexity 144 and 134). Median count per code is 0.

## 3. Experiment 2 — edit one code, hold the others fixed

On each of the ten dances, at `t0 = L/2`, every code except `t0` stays at the ground-truth index. The replacement is the farthest codebook vector (L2) among codes that actually occur on the 40-dance test set. A 3-token burst writes that same index at `t0-1, t0, t0+1`. A nearest-code control is in `metrics.json`.

`||Δx_f||` is the mean, over joints, of the per-joint L2, in meters. The threshold in the brief is `1e-5` m, which is 0.01 mm.

**Cross-partition coupling, measured, not assumed.** On all ten dances:

- Editing the upper code changes the root-relative lower-body joints by **max abs 0** and the world root by **max abs 0**.
- Editing the lower code changes the root-relative upper-body joints by **max abs 0**.
- The same lower-code edit changes root velocity. After integration the whole skeleton is translated for every later frame. World-space support runs through the last frame on every dance. Final root offset:

| genre | final root shift from one lower code |
|---|---:|
| street jazz | 67 mm |
| break | 69 mm |
| waack | 77 mm |
| pop | 116 mm |
| lock | 135 mm |
| krump | 153 mm |
| house | 223 mm |
| ballet jazz | 402 mm |
| LA hip-hop | 489 mm |
| middle hip-hop | 499 mm |

This is `VQVAER._decode` (`models/vqvae_root.py` lines 143–152): the lower quantized vector is decoded twice, once by `decoders` (leg joints) and once by `decoders_root` (3-D velocity), and the velocity overwrites channels `0:3`. `VQVAER.encode` line 177 zeros those channels before the encoder, so the codebook never sees the root. The root is a function of the lower code only, and it is a velocity, so an error integrates.

**Temporal splash.** The decoder is a non-causal dilated conv (`dilation_growth_rate: 3`, `depth: 3`, `downs_t: [3]`, `strides_t: [2]`, `vqvae_reverse_decoder_dilation: true`). One code is not an 8-frame brick.

Break, `t0 = 45`, nominal window **[360, 368)**:

| edit | frames with mean joint change > 1e-5 m | FWHM |
|---|---|---|
| upper, single token | **[195, 527]** (333 frames, about −165 / +160 around the window) | **21 frames**, centered at 361 (window center is 364) |
| lower, single token, root-relative pose | **[201, 518]** | **13 frames** |
| lower, single token, world space | **[190, 719]** (does not return) | root offset still 69 mm at frame 719 |
| lower, 3-token burst, root-relative | wider tail | **FWHM 27** vs 13 |

Mean FWHM over the ten dances: upper single **18.7** frames (range 15–23), lower single **14.7** (10–22), upper burst **28.4**, lower burst **24.7**. Half-maximum energy sits in roughly two code bins, centered on the nominal window, and it extends **before** `8 t0` because the decoder looks both ways. The `1e-5` m tails are ~300 frames wide even for the nearest-code control (mean upper-nearest support 318 frames). A reward attached to one frame is therefore a function of several neighboring codes, including future codes.

## 4. Experiment 3 — all 512 substitutions

Five dances (break, pop, house, krump, waack) × four interior timestamps = **20 contexts**. Each context is a 30-code (240-frame) window with the edit at the center code. For every `k ∈ {0,…,511}` except the original index, separately for the upper book and the lower book: **10,220 substitutions per partition, 20,440 total**.

Latent distance is `||e_k − e_{k_orig}||_2` and cosine distance in the 512-D rows of `bottleneck.level_blocks[0].k`. Pose deviation is root-relative MPJPE of joints 1–23 inside the nominal 8 frames, against the unperturbed decode (so the number is the effect of the swap, not the reconstruction error). Boundary velocity and jerk spikes are the max mean-joint difference of first and third differences on the steps into and out of that window.

| slice | n | Pearson r, L2 vs MPJPE | Spearman ρ | r, L2 vs jerk | r, L2 vs root-velocity spike |
|---|---:|---:|---:|---:|---:|
| upper | 10220 | **0.781** | 0.788 | 0.613 | **−0.001** (p = 0.90) |
| lower | 10220 | **0.831** | 0.827 | 0.656 | **0.430** |
| pooled | 20440 | 0.656 | 0.683 | 0.539 | 0.110 |

Scipy's Pearson p-values underflow to 0 for the MPJPE and jerk correlations. Upper-code distance does not predict root velocity at all. Lower-code distance does. That is the same split as Experiment 2, seen across the whole book.

Cliffs and synonyms, defined on each slice's own quartiles (L2 ≤ P25 and jerk ≥ P75; L2 ≥ P75 and MPJPE ≤ P25):

| slice | cliffs | cliff rate | synonyms | synonym rate |
|---|---:|---:|---:|---:|
| upper | 74 | 0.72% | 3 | 0.03% |
| lower | 46 | 0.45% | 9 | 0.09% |
| pooled | 264 | 1.29% | 67 | 0.33% |

Independence would put about 6.25% of pairs in each quadrant. The observed cliff rate is several times smaller, which is the correlation talking. The residual is still real, and it matters exactly where a policy treats "nearby in the book" as "nearby in the body":

- On waack, upper code 281 at `t0 = 22`: the nearest code is **97** (L2 **15.9**, window MPJPE **28 mm**). Code **54** is only L2 **22.3** away but produces **66 mm**. Code **49** at L2 **68.4** produces **192 mm**. The video is this comparison.
- Globally, 68 substitutions have L2 > 60 and window MPJPE < 40 mm (distant but smooth), and 28 have L2 > 55 and MPJPE < 30 mm.
- Near-duplicate embeddings: 100 upper codes and 106 lower codes have a neighbor closer than L2 0.1 (median neighbor is 16.4 upper, 13.2 lower; nothing is exactly zero). The closest fired pair in the sweep is lower codes **509 and 437**, L2 **0.014**, decoded window MPJPE **0.004 mm**. Those two indices are the same movement.

No codebook row is a zero vector (upper norms 20.9–75.6, lower 16.8–60.4), so "unused on the test split" is not the same as "never trained." It does mean that half the book is outside the motions these 40 dances quantize to. A family built on all 512 indices will contain codes the test distribution never visits, and a family that keeps both sides of an L2-0.014 pair will double-count one movement.

### What this says about movement families

Define families **separately** on the upper book and the lower book, then take the product. Do not cluster the raw 512-D rows alone and stop.

1. Drop or merge test-unused codes (275 upper, 266 lower) if the family is supposed to describe AIST++ test choreography. They still decode — the decoder has a value for every index — but they are not the vocabulary these dances use.
2. Merge near-duplicate rows (neighbor L2 under ~0.1) before any clustering. They decode to the same motion.
3. Embedding L2 is a usable **initialization** (r ≈ 0.8 against decoded MPJPE) and a bad **boundary**. About 1% of substitutions are cliffs: small L2, large jerk. Check a proposed family cut by decoding it.
4. A lower-body family has to store the root velocity it emits, not just the leg shape. One lower index translates the whole body for the rest of the clip. An upper index cannot.
5. The action at one step is not local. FWHM is ~15–20 frames and the conv tail is hundreds of frames, in both directions. A family distance that ignores that overlap will call two codes "different movements" when the decoder blends them, and the RL credit for a reward at frame `f` leaks into codes other than `f // 8`.

The product space is `512 × 512 = 262,144` composed tokens. The test dances occupy roughly `237 × 246` of that grid, and a single dance occupies something like `25 × 27`, sometimes `10 × 2`.

## 5. The rotmat branch, on the same codes

`SepVQVAERmix.decode` (`tpami_bailandopp/models/sep_vqvae_root_mix.py` lines 148–169) runs the upper rot decoder and the lower rot decoder plus the lower velocity head, scatters the 3×3s into the 24-joint SMPL order, and returns `cat([velocity, rotmat])`.

On the waack test clip (720 frames, 90 codes):

- Output shape `(1, 720, 219)`.
- Mean `||RᵀR − I||_F` = **0.027**. Median 0.014. **95.3%** of matrices have that residual under 0.1. **94.4%** have `|det − 1| < 0.05`. The 9-D head is close to SO(3) on real codes even though nothing orthogonalizes it. The failures are a few percent of joints, not a collapsed head.
- Swapping one upper code (index 28 → 45 at code 45) moves the rotations by mean Frobenius **0.27** inside the 8-frame window, and 317 frames stay above `1e-4`. The rotmat head has the same long splash as the position head, because it is another decoder on the same quantized stream.
- There is no rotmat ground truth in `data.zip` (the ++ README points at a separate rotmat dump and the link in the README is empty). Geodesic error against SMPL rotations was not invented. The position MPJPE above **is** the 3D reconstruction of this checkpoint, because those weights match.

`_prepro_aistpp_rotmat.py` lines 137–151 build the training target as `smpl_trans / smpl_scaling` concatenated with `Rotation.from_rotvec(smpl_poses).as_dcm()`, shape `(T, 3 + 24·9)`. That is local SMPL rotations, not the global orientation of each bone. Driving an avatar from `decode()` still needs the SMPL kinematic tree; the network does not output joints from the rotmat head.

## 6. One RL rollout, tensor by tensor

CVPR path, `actor_critic.py` `train()`, one test batch. `block_size` is 29 (`configs/actor_critic.yaml`). Dance is 60 fps, `ds_rate` is 8, so codes and the 7.5 Hz music features run at 7.5 per second. A 240-frame crop is 30 codes.

1. **Load.** Line 56: `vqvae = self.model.eval()`. Line 74: `load_state_dict` of `vqvae_weight` (`sep_vqvae_root` epoch 500) with `strict=False`. Line 615: the Adam optimizer is built on `self.model2` only, the GPT. The VQ-VAE is not in the optimizer and is in eval, so `Bottleneck.forward` (`models/bottleneck.py` line 206) calls `update_k=self.training` and the EMA does not run.
2. **Music.** Lines 113–117. `external_wav_rate` is 1, so `music_ds_rate` is 1 (the `ds_rate` branch is only taken when there is no `external_wav`). `music_seq` is sliced to `n_music // 1 = 438` channels and viewed as `(B, T_code, 438)`. For a full test song this `T_code` is the 7.5 Hz length (405 for mBR0), not the dance length.
3. **Start token.** Lines 126–129. The dance is encoded. The rollout starts from the **first ground-truth code**, not from a sample: `x = (z_up[:, :1], z_down[:, :1])`, each `(1, 1)` long. The demo config is the exception: lines 104 and 273 hardcode upper code **423** and lower code **12**.
4. **Autoregressive sample.** Line 135: `music_seq = music_seq_ori[:, 1:]` so music frame 1 lines up with pose code 0, matching the paper's "music `m_{1:T'}`, pose `p_{0:T'-1}`". Line 138 calls `CrossCondGPT2AC.sample` (`models/cross_cond_gpt2_ac.py` lines 56–89).
   - `block_size` inside `sample` is `get_block_size() - 1` = **28**. The module's real block size is 29 (`forward` asserts `t <= 29`).
   - At step `k` the context is the last ≤ 28 codes and the aligned music slice. The base concatenates music, upper, and lower embeddings along time, so the transformer sequence length is `3t` (`cross_cond_gpt2_ac.py` lines 303–315). The causal mask is a 3×3 tiling of a lower-triangular `t × t` block (lines 177–179). That is the cross-conditional mask in paper Figure 5.
   - Logits at the last position are `(1, 512)` per half. **Lines 82–83 are `torch.topk(probs, k=1)`, not `multinomial`.** The multinomial branch in `actor_critic.py` lines 314–317 is commented out, and the same comment sits in the ++ sampler at `tpami_bailandopp/models/cross_cond_gpt2_music_window_ac.py` lines 230–231.
   - Checked on the released `epoch_10.pt` weights: the first token `sample` appends is exactly `argmax` of the logits (upper 505, lower 438 for the random seed used in `src/rl_update_check.py`).
5. **Decode.** The rollout codes are cropped into length-30 windows by `MoDaSeqAC` (`dataset/md_seq_ac.py`). For the reward, line 187 decodes `rewards_input`, which is codes `1 .. 28` (length 28). 28 codes × 8 = **224 pose frames**. `UpDownReward` then forces `ds_rate = 8` (`models/up_down_half_reward.py` line 54), ignoring the argument.
6. **Reward, what the code does.** `ba_reward` (lines 31–40):
   - Dance beats: mean joint speed, Gaussian smooth σ = 5, local minima, then max-pool across each 8-frame bin (`calc_db`, lines 13–28). `calc_db` ends in `.cuda()`, so this reward does not run on CPU without a patch.
   - Music beats: `music_array[:, 53]` (the onset-beat channel; `get_beat`, `actor_critic.py` lines 34–47), max-pooled the same way.
   - Return `(music_beat * dance_beat − 0.5) * 10`.
   - Lines 37–39, which the comment says to uncomment "to keep same as paper," are **commented out**.
   - Half-body consistency (lines 57–79) computes the xz normals of shoulders and hips, takes the min dot product over the 8-frame bin, clamps nonnegative values to 1, then **multiplies by `self.mrate`**. The yaml sets `reward.rate: 0`, so this term is identically zero. The scalar that reaches the TD target is the beat term only.

++ sampling is the same `topk(1)`, but the music path differs. `MusicTrans.forward` (`cross_cond_gpt2_music_window_ac.py` lines 135–156) embeds a 55-D 60 fps sequence, runs a local-attention transformer whose window is `window_size // 2` frames at the **code** rate times `downsample_rate` (5 × 8 = 40 frames of context on each side), crops that padding off, and applies `Linear(768 * 8 → 768)` to land on one 768-D vector per code. `sample` (lines 212–216) steps `k` over `cond.size(1) // 8 − padding`. The code block is still 29.

## 7. One RL update, checked against a hand calculation

The check loaded `experiments/actor_critic/ckpt/epoch_10.pt` into a fresh `CrossCondGPT2AC`. Zero tensors missing, zero unexpected. Batch 2, codes length 30, music `(2, 30, 438)`, γ = 1. Shapes the training loop actually builds (`actor_critic.py` lines 167–177, 201–230):

| tensor | shape | meaning |
|---|---|---|
| `quants_input` | `(2, 29)` × upper, lower | codes 0..28, critic state |
| `music_seq` after `[:, 1:]` | `(2, 29, 438)` | music aligned to those states |
| `values` | `(2, 29)` | `critic` sums the two vocab-1 heads (`[:, :, 0]`) |
| `rewards` | `(2, 28)` | one scalar per action |
| `td_error` | `(2, 28)` | `r + γ V_{t+1} − V_t` |
| `quants_actor_input` | `(2, 28)` | codes 0..27 |
| `quants_actor_output` | `(2, 28)` | codes 1..28, the CE target |
| `logits_up` | `(2, 28, 512)` | policy head |
| `nll` | `(56,)` | CE_up + CE_down, `reduction='none'` |
| `entropy` | `(56,)` | computed, then multiplied by `entropy_alpha = 0` |

Hand-computed `r + γ V_{t+1}.detach() − V_t` matched the code's TD tensor (`allclose`). Hand-computed sum of two `cross_entropy(..., reduction='none')` matched `nll` (`allclose`).

The loss that is differentiated, actor branch (`actor_critic.py` lines 221–224):

```text
L_actor = sum( NLL(a_t) * stopgrad(ε_t) * mask_t ) / sum(mask) * actor_loss_decay
ε_t     = r_t + γ V(s_{t+1}) − V(s_t)          with γ = 1
NLL     = CE(logits_up, code_up) + CE(logits_down, code_down)
```

`actor_loss_decay` is 1. The advantage is `.detach()`'d, so this step does not train the critic. NLL is already `−log π` of the **stored rollout token**. Minimizing `NLL * ε` raises the probability of that token when `ε > 0` and lowers it when `ε < 0`. That is the sign in paper Eq. (9).

Critic branch (line 230): `L_v = mean(ε²)`. That is paper Eq. (11), an MSE, not Smooth L1. The bootstrap `V(s_{t+1})` is detached; `V(s_t)` is not.

Gradients measured on this checkpoint:

| step | `gpt_base` grad L2 | `gpt_head` grad L2 | `critic_net` grad L2 |
|---|---:|---:|---:|
| actor | **0** | 57.0 | **0** |
| critic | **0** | **0** | 36.9 |

`critic()` and `actor()` both run `gpt_base` under `torch.no_grad()` (`cross_cond_gpt2_ac.py` lines 110–113 and 127–130). The base, which is the paper's "state network" `f_s` (first 6 layers), gets no gradient. The policy head (6 layers + the two 512-way linear maps) is the only actor update. The critic head (3 layers, vocab 1 + vocab 1) is the only critic update. This matches the paper's "fix `f_s`, alternate `f_a` and `f_v`."

`freeze_drop` (lines 47–51) sets every `Dropout` to eval. `critic` and `actor` then call `gpt_base.train()` **on the way out**, which turns the base dropouts back on after the forward. The forward itself is under `eval()`. The head dropouts stay in eval until the next `gpt.train()` at the top of the batch, which is immediately undone by `freeze_drop`. So the RL forward does not drop units. There are 46 dropout modules.

Alternation is by batch index, not by epoch (`actor_critic.py` line 221): `batch_i % (5+5) < 5` is an actor step, otherwise a critic step. `pretrain_critic_epoch` is 0, so there is no critic warmup.

The mask (`dataset/md_seq_ac.py` lines 52–56) is length `interval − 2` = 28. The first crop of a rollout is all ones. Every later overlapping crop is zeros except the last step. **The actor loss uses the mask. The critic MSE does not.** The paper averages every `t` uniformly.

## 8. Paper equations versus the released code

Paper: CVPR 2022, arXiv:2203.13055. Equation numbers from that pdf.

| paper | code | verdict |
|---|---|---|
| Eq. (6) supervised CE on the next code | `CrossCondGPTHead.forward` lines 420–421, `reduction='none'` | same loss, used in pretraining |
| Eq. (7) `v = v_u + v_l` from a 3-layer value head | `critic` lines 114–116, yaml `critic_net.n_layer: 3`, vocab size 1 | matches |
| Eq. (8) undiscounted sum of rewards | `gamma: 1.0` | matches |
| Eq. (9) `L_AC = CE(a_t, p̂_{t+1}) · stopgrad(ε_t)`, `p̂ = argmax` | actor loss above. The target is the token `sample` wrote, and `sample` is `topk(k=1)`, so at rollout time the target is the argmax. Within an epoch the policy moves and the target is **not** re-argmaxed | matches at rollout time; stale within the epoch |
| Eq. (10) `ε = r + stopgrad(V_{t+1}) − V_t`, no γ written | code multiplies by `gamma`, which is 1, and detaches `(r + γ V_{t+1})` | numerically the same |
| Eq. (11) `L_v = mean(ε²)` | line 230, `torch.mean(td_error ** 2)` | MSE, matches. Not Smooth L1 |
| Eq. (12) `R_b = −1` only when a music beat has no dance beat, else `+1` | active formula `(beat_m · beat_d − 0.5) · 10`, so a dance beat with no music beat scores **−5**, and so does a silent bin. The paper's "otherwise" is `+1`. The two commented lines would turn this into `±5`, i.e. `γ_b = 5` times Eq. (12) | **does not match** unless those lines are uncommented |
| Eq. (13)–(14) half-body consistency, `γ_c = 1` | implemented, then multiplied by `rate: 0` | **disabled** |
| §4, finetune **10** epochs, lr `1e-5` | yaml `epoch: 500` but `testing.ckpt_epoch: 10` and the release file is named epoch 10. Internal `epoch` field is 5 | the weights people download are not a 500-epoch run |
| §4, VQ commit coefficient β = 0.1, 400 epochs, Adam `(0.9, 0.99)` | yaml `commit: 0.02`, `epoch: 500`, betas `(0.9, 0.999)` on the root model | **does not match** the text; the checkpoint is epoch 500 |
| §4, GPT Adam `(0.5, 0.99)` | RL optimizer betas `(0.5, 0.999)` | close, β₂ differs |
| §4, "start code manually indicated or randomly sampled" | eval uses the first **ground-truth** code (lines 281–284). Random is only the demo hardcode 423 / 12 | **does not match** the sentence |
| Table 1, Bailando `FID_k 28.16`, `FID_g 9.62`, `Div_k 7.83`, `Div_g 6.34`, beat-align `0.2332`. GT diversity `8.19 / 7.45` | not re-estimated here. The table is cross-song diversity of greedy generations | see §9 |
| `train_dir` for RL | yaml points `train_dir` **and** `test_dir` at `aistpp_test_full_wav`, with the comment "There's no problem here" | RL finetunes on the 10 test songs |

`utils/metrics_new.py` lines 182–183 hardcode `gt_root = 'data/aist_features_zero_start'` and `pred_root = 'experiments/actor_critic/eval/pkl/ep000010'`. The FID the README promises is that script, not a library call.

## 9. Why the RL run loses diversity or wobbles

Three mechanisms, each tied to a line and to a measurement.

**Sampling collapse.** `sample` is `argmax`. Given a start code and a song there is one dance. The paper's `Div_k 7.83` vs GT `8.19` is diversity **across the 40 songs**, which survives because the music embedding changes which index wins. It says nothing about how many dances one song can produce. `entropy_alpha` is 0, so the entropy that `CrossCondGPTHead` already computes (lines 424–428) is thrown away. Street jazz quantizes to 2 lower codes; a greedy policy has no trouble emitting 1.

**Objective collapse.** The live reward is beat coincidence only, and the active formula also punishes dance beats that are not on a music beat. Nothing in `R` scores coverage of the codebook, distance from the behavior policy, or distance between samples. Half-body consistency, which is the paper's other term, is multiplied by zero. Finetuning on the test songs (`train_dir` = the test folder) further concentrates the policy on those 10 tracks.

**Instability when the TD error goes negative.** Eq. (9) decreases the probability of the current argmax. The next `sample` jumps to whatever is now argmax. Experiment 3 says that jump is not a small motion: on waack, moving from L2 15.9 to L2 22.3 (code 97 → code 54) more than doubles the window MPJPE, 28 mm → 66 mm. There is no trust region and no KL penalty in the loss. Combined with the non-causal decoder, that new index also rewrites ~15–20 frames of half-maximum motion and a long low-amplitude tail, and if it is a **lower** index it adds a permanent root offset (67–499 mm in the ten single-code edits). The README's own warning is the same fact from the outside: "reinforcement learning is not stable" (`README.md` lines 99–100), and the in-the-wild demo is "scan the epoch folders and pick one."

The representation is not the thing that collapsed. On the 40 test dances, 237 upper and 246 lower codes are alive, and L2 in that book really does track decoded motion (r = 0.78 / 0.83). The policy never visits them, because the sampler is a delta and the reward does not ask it to.

## 10. What to say at the meeting

**(i) Auxiliary imitation vs off-policy importance weights vs GFlowNet vs a critic-evaluated replay.**

The released update is on-policy self-imitation of the greedy token. The target of the cross-entropy is the code `sample` already chose (`quants_actor_output`), weighted by the TD error. It is not a log-prob of a stochastic action, so there is no importance ratio to write down: `π` at rollout time is a one-hot. An auxiliary imitation term (behavior cloning toward the VQ codes of real dances, or toward a diverse set of codes the codebook still decodes well) is the change that matches the code, because the loss is already a weighted CE. Keep it on the **head only**; the base is intentionally frozen and a gradient into `gpt_base` would be a new algorithm.

An off-policy replay with importance weights needs a stochastic `sample` first. Replace `topk(k=1)` at `cross_cond_gpt2_ac.py` lines 82–83 (and the ++ copy at lines 230–231) with `multinomial`, store `log π_old`, and only then is a ratio defined. Until that exists, "importance-weighted replay" has nothing to weight.

A critic-evaluated replay (rerank a buffer by `V` or by `ε`) fits the code with less surgery: `critic` is already a separate 3-layer head that reads frozen base features, and the buffer of `(music, up codes, down codes, reward)` is what `prepare_dataloader` builds every epoch. The missing piece is that the buffer contains **one** greedy trajectory per song per epoch. Fill it with several stochastic samples, or with real quantized dances, before asking the critic to pick.

GFlowNet-style training wants the loss to match a flow toward a terminal reward, with a stochastic policy whose log-prob is trained, and usually a diverse set of terminal states. The current loss trains a delta to increase its own probability when the beat reward was good. Those are different objectives. The beat reward can stay as the terminal score; it cannot be the only training signal if the goal is coverage of movement families.

**(ii) Objective collapse vs sampling collapse.**

They are separate, and both are on in this repo.

- Sampling collapse: `argmax` plus `entropy_alpha = 0`. Fixing the reward will not create a second dance for the same song.
- Objective collapse: `R = ba_reward` only, consistency coefficient 0, no coverage term, finetune on the test songs. Fixing the sampler will not make two different on-beat dances equally acceptable; the TD error will still sharpen whichever one won.

A clean experiment, given the measurements: turn on `multinomial` with the reward left as-is, and separately add an imitation or entropy term with `argmax` left as-is. If diversity across samples of one song appears only in the first, the bottleneck was the sampler. If the codebook histogram of a long training run still collapses onto a handful of indices in the second, the bottleneck was the objective. Street jazz already shows a dance that only needs 2 lower codes; watch the lower-code histogram, not a single FID.

**(iii) Families, from the representation results.**

Build two vocabularies, not one.

- Upper family: cluster the **decoded** upper-body pose of each live code (237 codes on the test split), initialized by L2 in the 512-D book, then split any cluster that contains a cliff (the waack 281 → 54 case is the prototype: L2 22 looks like a neighbor and moves the arms by 66 mm).
- Lower family: the same, but the feature must include the root velocity the code emits. Otherwise two codes with the same leg shape and different travel get merged, and a single substitution will slide the body by centimeters to half a meter for the rest of the clip.
- Merge exact aliases first. Codes 509 and 437 differ by L2 0.014 and by 0.004 mm of motion.
- Do not put the 275 + 266 test-unused indices into a family that is supposed to describe these dances, unless the point of the family is "anything the decoder can emit," which includes motions no test dance uses.
- Because the decoder mixes neighboring codes over ~15–20 frames of half-maximum (and looks backward as well as forward), a family distance between indices is not yet a distance between frames. The frame distance is the decoded result of the whole local code string.

The practical recommendation for the project: freeze the VQ-VAE (the code already does), define families on decoded kinematics of the live codes with the upper/lower split respected, and make the RL loss pay for staying inside a family **or** for covering families. The codebook geometry is smooth enough (r ≈ 0.8) that a family built only on embedding L2 is a reasonable start and an unsafe end.

## 11. Files produced

Experiments: `src/repr_experiments.py`, `src/render_videos.py`, `src/rotmat_probe.py`, `src/rl_update_check.py`.

| artifact | what it is |
|---|---|
| `/opt/cursor/artifacts/exp1_reconstruct_gallery.mp4` | break, pop, waack, ground truth overlaid on the decode, 30 fps, 4 s, 1280×720 |
| `/opt/cursor/artifacts/exp1_artifacts_closeup.mp4` | break, side by side, floor grid, root trail, root-error and foot-speed traces |
| `/opt/cursor/artifacts/exp1_reconstruction_metrics.png` | MPJPE by genre, root drift, skate, hand speed |
| `/opt/cursor/artifacts/exp2_single_code_upper_vs_lower.mp4` | original vs upper swap vs lower swap, with the splash curve |
| `/opt/cursor/artifacts/exp2_splash_and_root_shift.mp4` | lower-code edit, root trails, the offset that does not decay |
| `/opt/cursor/artifacts/exp2_temporal_splash_and_coupling.png` | splash, root offset, coupling bars, support widths |
| `/opt/cursor/artifacts/exp3_nearby_vs_distant_codes.mp4` | waack, codes 281 / 97 / 54 / 49 |
| `/opt/cursor/artifacts/exp3_distance_vs_smoothness.png` | L2 and cosine vs MPJPE and jerk, usage histogram |
| `/opt/cursor/artifacts/metrics.json` | every per-dance and per-substitution summary |
| `/opt/cursor/artifacts/rotmat_probe.json` | SO(3) residuals and one rotmat code swap |
| `/opt/cursor/artifacts/rl_update_check.json` | shapes, `allclose` flags, gradient norms, argmax check |
| `/opt/cursor/artifacts/DEEP_REPLICATION_GUIDE.md` | this note |

The same files are under `results/` in the repo, and this note is also `DEEP_REPLICATION_GUIDE.md` at the repo root.
