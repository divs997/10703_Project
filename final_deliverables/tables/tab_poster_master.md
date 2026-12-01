| Method | Weights | AIST++ F1@100 | vs Frozen | FineDance-12 F1@100 | vs Frozen |
|---|---|---:|---:|---:|---:|
| Human dancers (raw mocap) | -- | 0.436 | -- | -- | -- |
| Frozen Bailando++ | frozen | 0.407 | -- | 0.378 | -- |
| Best trained RL (PPO / RLOO) | trained | 0.414 | +0.007 (n.s.) | 0.382 | +0.004 (n.s.) |
| BC only (human demos) | trained | 0.410 | +0.003 (n.s.) | 0.393 | +0.015 (p = 0.006) |
| ExIt-SFT (SMC-8 distilled) | trained | 0.399 | -0.009 (n.s.) | 0.400 | seed-dependent |
| Best-of-8 search | frozen | 0.518 | +0.101 | 0.518 | +0.110 |
| Causal SMC-8 (ours) | frozen | 0.632 | +0.215 (8/8) | 0.649 | +0.241 (12/12) |
| Causal SMC-16 | frozen | 0.686 | +0.269 | 0.751 | +0.343 |
