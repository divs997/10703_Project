# Track A protocol and reproduction

The actor starts from the released supervised Bailando++ checkpoint. Only its upper/lower token prediction head receives gradients. Every group has four independent categorical draws with the same song, initial token pair and audio offset. Four groups form an update. A shuffled, balanced schedule visits all eight adaptation songs and both starts once every four updates. Reference and current actors use the same stored rollout states and temperature 1.

The return is 0.45 × F1 at 100 ms + 0.30 × F1 at 50 ms + 0.25 × BAS, minus 0.15 × max(0, RMS jerk / 550 − 1) and 0.80 × max(0, stationary fraction − 0.03). The guard thresholds use the scale of frozen validation rollouts. F1 uses maximum-cardinality, one-to-one event matching on the native 60 Hz grid. The fast training counter was checked against the evaluation dynamic program. Jerk and stationary fraction use root-relative positions. BAS and beat matches use exported global positions.

Each trajectory's detached advantage is its return minus the mean of the *other three* returns. The normalized arm additionally divides by the population standard deviation of the four returns, floored at 0.000001. The single on-policy actor update averages the advantage-weighted joint upper/lower log probability over trajectories and generated steps. The optional penalties are exact forward KL from the frozen reference to the actor and a bonus for current-policy entropy. Each sums over all 512 codes on each of the two heads, then adds the head results. Adam uses learning rate 0.000025 and betas (0.5, 0.999). Each batch is used once.

| Long-horizon arm | Group std normalization | Forward KL weight | Entropy weight |
|---|---|---:|---:|
| raw | Off | 0 | 0 |
| norm | On | 0 | 0 |
| anchor | On | 0.12 | 0 |
| spread | On | 0.12 | 0.025 |

The historical pilot used 25 updates with bin rewards and a learned critic. Its comparisons to Track A combine changes in estimator, reward, data grouping and learning rate. The four long-horizon Track A arms isolate normalization, KL and entropy through consecutive contrasts. The long-horizon arms use 24 updates of 150 actions per draw. All arms share seed-specific schedules and sampling seeds. The conditional extension uses 100 updates of 36 actions per draw. Both curricula generate 57,600 sampled upper/lower pairs per endpoint. The short arms share the regularizers of spread. One uses the track origin, and the other uniformly samples a token-aligned music offset with at least two scored music beats. Start tokens stay fixed in both arms. Short training changes horizon and update count together. The short-arm pair isolates the effect of moving the training window.

## Selection and interpretation

The initial screen uses seed 42 and the four validation songs. On the larger budget, before inspecting any training endpoint, we specified a second screen if no long-horizon arm reaches frozen movement diversity and clears absolute improvements of 0.010 F1 at 100 ms, 0.005 F1 at 50 ms and 0.005 BAS while passing the quality gates. All trained candidates use the same final selection rule. Eligibility requires at least 95% of frozen speed distance, at most 110% of frozen RMS jerk, stationary fraction within 0.02 above frozen, and zero exact duplicate pairs. Eligible candidates rank ahead of others. Within each set we maximize the weighted alignment score, subtracting proportional diversity/jerk violations and excess stationary fraction. This 5% validation tolerance is a selection rule. The report gives the actual diversity change on test. Seed 43 replicates every arm independently and does not enter selection. [Initial configuration](../../configs/track_a_study.json) · [Conditional extension](../../configs/track_a_short.json)

After the lock, every evaluated policy uses the pilot's two starting token pairs, three categorical draws each, evaluation seed 10703 and fixed batches of 16. All timings and physical metrics use frames [8,1208), or 20 seconds. AIST++ contributes eight equally weighted songs. FineDance contributes the first 20 scored seconds of each of four prespecified test performances. Three 12-second source slices per performance gave a continuous 24-second excerpt after removing exact six-second PCM overlaps. The audio feature extractor is shared across all external arms. It supplies estimated music beats. [External source hashes](external_sources.json) · [Waveform screen](external_waveform_check.json)

Speed distance averages the six within-start pairwise distances per song across 48-dimensional decoded joint-speed signatures. Duplicate counts compare the entire 150-pair continuation and retain the number of pairs as denominator. Empirical token entropy is the mean of the upper and lower stream frequency entropies within one draw, in nats. The unique 4-gram ratio counts distinct consecutive four-pair windows divided by 147. Training logs separately record the conditional joint policy entropy on rollout states.

The primary test contrast is Track A minus frozen on AIST++ F1 at 100 ms. Descriptive intervals resample paired songs after averaging the two training-seed differences within song, with 20,000 bootstrap draws. Two-sided exact sign-flip tests enumerate all song-level sign assignments under sign symmetry. These estimates condition on two training seeds. Secondary metrics and comparisons are unadjusted. Visual review covers two prespecified clips. Human preference was unmeasured.

## Commands and outputs

From the project directory, these commands use the local 10703 environment and the existing project caches. The phase entries launch paid Modal T4 workers. Each launch records its app ID, call IDs, per-worker timeout, quoted rates and reservation. For a fresh reproduction set a distinct TRACK_A_RUN_ID before launching. The original run uses study1. Independent reproductions can reuse the verified CPU smoke artifact. The two validation phases can execute concurrently. The short phase runs only when the scale decision requests it. The selected actor weights are stored in the bailandopp-batch01 Modal volume under runs/track_a/<run>/<arm>-<seed>/actor.pt.

```sh
cd /Users/zhengfeili/2026_Fall/10703/10703_Project
C=/Users/zhengfeili/opt/anaconda3/bin/conda
py() { "$C" run --no-capture-output -n 10703 python "$@"; }
"$C" run --no-capture-output -n 10703 env PYTHONPATH=.cache/pydeps python -m scripts.track_a_check
py -m modal run -m infra.modal_track_a --phase smoke
"$C" run --no-capture-output -n 10703 env PYTHONPATH=.cache/bc_audio NUMBA_CACHE_DIR=.cache/bc_numba python -m scripts.track_a_external
py -m modal run -m infra.modal_track_a --phase validation
py -m modal run -m infra.modal_track_a --phase replicate
if [ ! -f runs/track_a/cpu/short-smoke/complete.json ]; then
  "$C" run --no-capture-output -n 10703 env PYTHONPATH=.cache/pydeps python -m scripts.track_a_run runs/track_a/cpu short-smoke --cpu
fi
py -m scripts.track_a_results screen
if py -c "from scripts.track_a_results import RUN,read; raise SystemExit(0 if read(RUN/'scale_decision.json')['scale'] else 1)"; then
  py -m modal run -m infra.modal_track_a --phase short
fi
py -m scripts.track_a_results select
py -m modal run -m infra.modal_track_a --phase locked
py -m scripts.track_a_audit training
py -m scripts.track_a_results summarize --render
py -m scripts.track_a_audit billing
```

The worker uses /opt/legacy/bin/python with Torch 1.6.0+cu101. All reported training budgets count upper/lower token pairs as one sampled action. Local source staging, checks, rendering and analysis use CPU. The historical BC pilot has its own previously reported $1.36910759 and is excluded from Track A spending.
