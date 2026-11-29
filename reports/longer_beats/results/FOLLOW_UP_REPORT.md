# Bailando++ longer-training follow-up

The fixed endpoint was round 100. The continuation used 4,800 training trajectories, 816 development trajectories, and 96 follow-up trajectories on songs already examined at midpoint. The disposable reload probe is accounted for separately.

## Matched round-25 to round-100 changes

| Panel | Arm | Δ BAS | Δ F1 at 100 ms | Δ speed-signature distance |
|---|---|---:|---:|---:|
| validation | bin-42 | +0.0038 | -0.0059 | -0.3062 |
| validation | bin-43 | +0.0059 | +0.0091 | -0.1570 |
| validation | bas-42 | -0.0017 | -0.0103 | -0.1840 |
| validation | bas-43 | +0.0114 | +0.0140 | +0.0508 |
| test follow-up | bin-42 | -0.0146 | -0.0150 | +0.1323 |
| test follow-up | bin-43 | -0.0062 | -0.0091 | +0.2241 |
| test follow-up | bas-42 | +0.0057 | +0.0113 | -0.1130 |
| test follow-up | bas-43 | -0.0144 | -0.0172 | +0.2032 |

## Objective comparison

Each value is BAS-reward arm minus bin-reward arm within a matched seed.

| Panel | Seed | BAS gap at 25 | BAS gap at 100 | F1 gap at 25 | F1 gap at 100 |
|---|---|---:|---:|---:|---:|
| validation | 42 | +0.0041 | -0.0014 | +0.0063 | +0.0019 |
| validation | 43 | +0.0026 | +0.0081 | +0.0064 | +0.0113 |
| test follow-up | 42 | -0.0140 | +0.0062 | -0.0239 | +0.0023 |
| test follow-up | 43 | -0.0034 | -0.0116 | -0.0107 | -0.0188 |

Values average draws and starts within song, then weight songs equally. The transfer comparison uses three development songs and four previously inspected test songs. Supervised training membership is unknown. With two seeds, seed agreement is descriptive.

The speed-signature metric compares draws under the same conditioning. Code duplicates compare complete draws. Repeated windows measure recurrence within a draw. Event density, speed, jerk, and stationary fraction describe motion quality. These diagnostics require joint interpretation and synchronized clip review.

See [panel metrics](panel_metrics.csv), [song-level deltas](paired_song_deltas.csv), [condition diagnostics](conditions.json), [learning curves](learning_curves.png), and [compute accounting](accounting.json).
