# Bailando++ DRL Project Synthesis and Final Report Roadmap

**Across ten experimental phases (`$49.26` Modal T4 compute), we systematically investigated why amortized `N=1` reinforcement learning fails to generalize beat phase-locking on Bailando++, while demonstrating two statistically robust positive results: (1) Test-Time Causal Sequential Monte Carlo (SMC) steering achieves massive, genuinely phase-locked, zero-shot OOD alignment (`0.417 → 0.632` AIST++ and `0.408 → 0.649` FineDance-12 at `K=8`, `8/8` and `12/12` songs, faster than real time, preserving diversity), and (2) demonstration-anchored fine-tuning (`BC`, `AWR`, and unfrozen `music_trans` Musicality DPO) achieves statistically significant zero-shot FineDance-12 gains on beat timing and a newly validated short-timescale onset-accent coupling metric.**

---

## 1. Master Comparison — High-Draw CRN Evaluation (`N=1` Policies)

After discovering that 3-draw evaluations suffer from `±0.025` sampling noise and that chance-level `F1@100` sits at `~0.405` (random phase at `~1.76` motion events/s), all `N=1` policies were evaluated under **Gumbel-max Common Random Numbers (CRN)** with **`16` draws/song (`2 starts × 8 draws`)**, shifted-beat phase nulls, and causal music interventions (`+250 ms` delay and swapped songs).

| Policy (Single-Pass `N=1`) | AIST++ F1@100 ↑ | AIST++ F1 − null ↑ | AIST++ Δ_+250ms | AIST++ Accent ↑ | FineDance-12 F1@100 ↑ | FineDance-12 Δ vs Frozen | Δ Human NLL ↓ |
|---|---:|---:|---:|---:|---:|---|---:|
| **Human (raw mocap)** | **0.4356** | **+0.038** *(+0.055 VQ, 105 clips, p=6e-5)* | — | **0.116** | — | — | — |
| **Human (VQ recon)** | 0.4139 | +0.014 *(+0.055, 105 clips)* | — | **0.125** | — | — | — |
| **Frozen Bailando++** | 0.4072 | +0.002 | +0.001 | −0.001 | 0.3781 | — | 0.000 |
| `bc_pilot`: BC only (16 clips) | 0.4104 | +0.005 | +0.016 (n.s.) | 0.001 | **0.3934** | **+0.015 (p=0.006, 11/12)** | −0.454 |
| Track A `study2`: `ppo_causal_kl3` | 0.4141 | +0.008 | +0.005 (n.s.) | — | 0.382 | +0.004 (p=0.59) | −0.063 |
| Track B: `dpo_gated` | 0.4109 | +0.004 | +0.015 (n.s.) | **+0.016** *(p=0.008)* | 0.3838 | +0.006 (p=0.47) | −0.018 |
| Track B: `dpo_curated_demos` | 0.4083 | +0.004 | +0.010 (n.s.) | — | 0.3888 | +0.011 (p=0.13; BAS +0.008, p=0.045) | −0.349 |
| Track B: `awr_expanded` | 0.4046 | +0.000 | −0.017 (n.s.) | −0.001 | **0.3919** | **+0.014 (p=0.056; BAS +0.014, p=0.023)** | **−0.900** |
| Musicality RL: `mt_mus_demo` *(unfrozen `music_trans`)* | Δ +0.004 | — | — | Δ +0.002 | Δ +0.005 | **ΔAccent +0.022 (p=0.005, 10/12, Holm ✔)** | — |
| ExIt-SFT+KL (`gpt_head`, s42) | 0.3986 | −0.008 *(**+0.050** seen)* | −0.016 *(**+0.057** seen)* | — | 0.4005 *(s43: 0.3741)* | s42 +0.022 / s43 −0.004 | −0.30 |
| ExIt-SFT+KL (`music_trans + LoRA`, s42) | 0.4001 | −0.003 *(**+0.051** seen)* | +0.010 *(**+0.063** seen)* | — | 0.3818 | +0.004 (n.s.) | −0.23 |

*Sources: [diagnostics/REPORT.md](diagnostics/REPORT.md), [musicality_rl/REPORT.md](musicality_rl/REPORT.md), and [expert_iteration/REPORT.md](expert_iteration/REPORT.md). Earlier 3-draw tables in `track_b/REPORT.md` and `track_a/REPORT.md` are archived as historical records showing why high-draw CRN evaluation is essential.*

---

## 2. Master Comparison — Test-Time Verifier-Guided Search (Control-as-Inference)

With **zero weight updates**, steering Frozen Bailando++ via **Causal SMC** (`K=8`, lookahead margin `40`, `H=5`, `η=60`, ESS-gated) using the frozen VQ-VAE decoder and Track B's exact causal verifier (`0.7·F1@100 + 0.3·BAS` under `passes_quality_gate`) completely bypasses the cross-song generalization limit:

| Method (Frozen Policy, Zero Training) | T4 GPU s / 20s dance | AIST++ F1@100 ↑ | AIST++ F1@50* ↑ | AIST++ Alt-Detector F1* ↑ | FineDance-12 F1@100 ↑ | FineDance-12 Alt-F1* ↑ | AIST++ Speed Div ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen `N=1` | 0.67 s | 0.4166 | 0.2166 | 0.4830 | 0.4080 | 0.4652 | 1.571 |
| Frozen `Best-of-8` | 5.37 s | 0.5180 (+0.101) | 0.2989 | 0.5424 | 0.5181 (+0.110) | 0.5147 | 1.331 |
| Frozen `Best-of-16` | 10.74 s | 0.5477 (+0.131) | 0.3254 | 0.5500 | 0.5616 (+0.154) | 0.5427 | 1.659 |
| Frozen `SMC-8` (strict causal, `H=25`) | 6.25 s | 0.5667 (+0.150) | 0.3114 | 0.5758 | 0.5605 (+0.153) | 0.5590 | 2.074 |
| **Frozen `SMC-8` (lookahead-40, `H=5`)** | **7.34 s** | **0.6320 (+0.215, 8/8)** | **0.3639** | **0.6150** | **0.6486 (+0.241, 12/12)** | **0.6022** | **2.182** |
| **Frozen `SMC-16` (lookahead-40, `H=5`)** | 14.96 s | **0.6859 (+0.269, 8/8)** | **0.4137** | **0.6412** | **0.7507 (+0.343, 12/12)** | **0.6485** | 1.466 |

*\*Held out from the verifier. `SMC-8` transfers 61% (AIST++) / 57% (FineDance) of its gain to an unseen end-effector beat detector, genuinely phase-locks (`+0.20` to `+0.40` over shifted-beat nulls), lowers RMS jerk (`370` vs `379`), preserves pose and across-run speed diversity (`0` duplicates), and runs faster than real time (`7.3 s` for a `20 s` dance). Stacking `dpo_gated` under `SMC-8` adds nothing (`−0.004`/`+0.004`, n.s.). Source: [test_time_search/REPORT.md](test_time_search/REPORT.md).*

---

## 3. Systematic Hypothesis Elimination (Unified Scientific Story)

Every major hypothesis for why Bailando++ RL failed to phase-lock was directly tested and resolved:

| Hypothesis | Test & Report | Verdict |
|---|---|---|
| **1. VQ-VAE 133 ms tokenizer destroys beat timing** | [Diagnostics §1](diagnostics/REPORT.md) | **Ruled out.** Median event shift is 1 frame (`17 ms`); VQ recon costs only `−0.009` F1 across 105 clips and retains `+0.055` human phase-locking and `0.125` accent coupling. |
| **2. Frozen Bailando++ prior lacks phase-locked dances** | [Test-Time Search](test_time_search/REPORT.md) | **Ruled out.** Causal `SMC-8` on Frozen hits `0.632` AIST++ / `0.649` FineDance (`8/8` & `12/12`, genuinely phase-locked) without changing a single weight. |
| **3. Noisy online RL gradients / un-warmed critic / terminal rewards** | [Track A study2](track_a/study2/REPORT.md), [Track B](track_b/REPORT.md), [Expert Iteration](expert_iteration/REPORT.md) | **Ruled out.** Fixing critic warm-up, exact 198-frame causal credit, PPO-clip, DPO, and even clean supervised distillation of a `0.632` `SMC-8` teacher (`ExIt-SFT`) still fails to transfer phase-locking to unseen songs. |
| **4. Frozen `music_trans` & `gpt_base` prevent reading beat phase** | [Expert Iteration](expert_iteration/REPORT.md) & [Musicality RL](musicality_rl/REPORT.md) | **Ruled out for beat phase.** `gpt_head` alone and `music_trans + gpt_base LoRA` achieve identical causal phase-locking on seen training songs (`+0.050` vs `+0.051`, removed by `+250 ms` shift) and identical null transfer on unseen songs. |
| **5. Training-time RL causes severe diversity collapse** | [Diagnostics §4](diagnostics/REPORT.md) | **Refuted at high draws.** At 8 draws/start, all RL policies sit at `97–102%` of Frozen `speed_distance` and `97–100%` pose L2 (`0` duplicates). Only `BC only` narrows between-draw energy spread (`~90%`) while preserving choreographic shape (`102%`). |

### What Actually Holds Up
1. **The Binding Bottleneck for `N=1` Policy Learning Is Cross-Song Generalization from 38 Songs:**
   `ExIt-SFT` fits the 228-dance `SMC-8` buffer to `99%` accuracy and causally phase-locks on seen training songs (`+0.050` F1 over null, `Δ_+250ms = +0.057–0.063`), yet drops to `0.00` on unseen songs with temporally uniform off-beat KL (`near/off ≈ 0.90`). Learning a song-invariant beat-phase policy requires substantially more distinct songs and/or an explicit beat-relative inductive bias.
2. **Evaluation Methodology & New Musicality Signal:**
   Standard Beat `F1@100` sits near a `~0.405` chance floor and hides that models do not hit musical accents (`0.00` vs. human `0.125`, $d = 1.25, p = 0.002$). High-draw CRN evaluation + phase nulls + causal music shifts/swaps + **Accent Coupling** ($\sigma = 50\text{ ms}$, lag `0`) are essential for trustworthy conclusions.
3. **Zero-Shot FineDance Transfer Tracks Held-Out Human Likelihood & Demo Anchoring:**
   Across 10 evaluated endpoints, FineDance ΔF1 correlates with held-out human NLL reduction (**Spearman $\rho = -0.76, p = 0.011$**), not KL magnitude ($\rho = -0.03$). Demo-anchored policies (`BC only` `+0.015, p=0.006`; `awr_expanded` `+0.014, BAS +0.014, p=0.023`; `mt_mus_demo` Holm-corrected ΔAccent `+0.022, p=0.005, 10/12`) produce the only reliable OOD `N=1` improvements.
4. **Song-Local Control-as-Inference (Causal SMC) Solves Alignment Today:**
   Because SMC optimizes the causal verifier directly on the target song, it bypasses cross-song generalization completely (`+0.215` / `+0.241` F1@100 at `K=8`). The open perceptual question—whether `0.63` F1 reads as crisp musicality or hyper-metronomic relative to human `0.44`—is the focus of human video evaluation.

---

## 4. Complete Compute Ledger (Stop GPU Runs — At `$50` Budget)

| Phase | Modal Compute (USD) | Report |
|---|---:|---|
| Midpoint beat-objective comparison | $1.24 | [midpoint_beats/MIDPOINT_REPORT.md](midpoint_beats/MIDPOINT_REPORT.md) |
| Longer-training follow-up (100 rounds) | $3.69 | [longer_beats/REPORT.md](longer_beats/REPORT.md) |
| Four-way BC pilot | $1.37 | [bc_pilot/REPORT.md](bc_pilot/REPORT.md) |
| Track A `study1` (archived) | $2.74 | [track_a/REPORT.md](track_a/REPORT.md) |
| Track A `study2` (PPO + causal RLOO) | $12.17 | [track_a/study2/REPORT.md](track_a/study2/REPORT.md) |
| Track B (causal-GAE AC, AWR, quality-gated DPO) | $9.04 | [track_b/REPORT.md](track_b/REPORT.md) |
| Causal & mechanistic diagnostics (16-draw CRN) | $1.77 | [diagnostics/REPORT.md](diagnostics/REPORT.md) |
| Test-time verifier-guided search (BoN & Causal SMC) | $3.34 | [test_time_search/REPORT.md](test_time_search/REPORT.md) |
| Musicality RL (accent coupling + `music_trans` + demo ablation) | $8.71 | [musicality_rl/REPORT.md](musicality_rl/REPORT.md) |
| Expert Iteration (`SMC-8` distillation + `music_trans`/LoRA ablation) | $5.19 | [expert_iteration/REPORT.md](expert_iteration/REPORT.md) |
| **Grand Total** | **$49.26** | *(within `$50.00` project budget, excl. storage/egress)* |

---

## 5. Final Report & Teammate Action Items (Zero GPU Cost)

1. **Human audiovisual evaluation (in progress):**
   Review and score the synchronized comparison clips (shared externally since `.mp4` files are excluded from Git):
   - Test-time search: `reports/test_time_search/{mHO2,mJB0,mJB3,fd_012}_tts_comparison.mp4` (`Frozen N=1` | `dpo_gated` | `BoN-8` | `SMC-8`)
   - Musicality RL: `reports/musicality_rl/{mHO2,mJB0,mJB3,fd_012}_musicality_comparison.mp4` (`Frozen` | `dpo_gated` | `head_beat_dpo` | `mt_mus_demo`)
   - Expert Iteration: `reports/expert_iteration/{mHO2,mJB0,mJB3,fd_012}_exit_comparison.mp4` (`Frozen` | `ExIt-SFT head` | `ExIt-SFT music+LoRA` | `SMC-8`)
2. **Incorporate instructor Piazza feedback** on final report emphasis and rubric weighting.
3. **Final write-up structure:**
   - **Section 1–2:** Bailando++ formulation, exact 198-frame causal receptive-field proof, and reward/metric audits (including Beat F1 chance floor vs. validated Accent Coupling).
   - **Section 3:** Amortized DRL comparisons (`AC/GAE`, `PPO/RLOO`, `AWR`, `Online DPO`, `Musicality RL`, `Expert Iteration`) and 16-draw CRN causal diagnostics proving the cross-song generalization bottleneck (and OOD FineDance human-likelihood mechanism).
   - **Section 4:** Test-time Causal SMC steering breakthrough (`0.417 → 0.632` AIST++, `0.408 → 0.649` FineDance-12, compute scaling, unseen-detector transfer, diversity analysis).
   - **Section 5:** Human audiovisual preference ratings (evaluating whether hyper-synchronized `SMC-8` is perceptually preferred), limitations, and future work (scaling distinct songs / beat-relative inductive bias / multi-objective musicality SMC).
