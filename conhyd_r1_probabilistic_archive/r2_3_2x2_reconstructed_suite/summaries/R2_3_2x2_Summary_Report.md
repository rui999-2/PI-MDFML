# R2-3 2×2 Observation-Count × Time-Horizon Reconstructed Benchmark Report

- **Generated (local)**: 2026-12-28 17:31:19
- **Scope**: Reviewer 2 #3 ONLY (decoupling observation count $T \in \{8, 12\}$ from monitoring horizon $D \in \{240, 360\}$ days).
- **Strict Provenance Boundary**: Self-contained independent reconstructed radial benchmark. `PI-MDFML-R` is reconstructed from Supplement Method S30, `models/pi_mdfml.py`, and `P0-1_独立复核结果.json` (876,257 trainable params; 696,303 NLL-connected params; all 20 submodules verified exact). It is **NOT** the historical F:-drive checkpoint and must **NEVER** be merged into original paper main tables. `MLP-GMM` (`FlatMixtureNet`) matches 376,587 params at $T=8$ and extends to 397,067 params at $T=12$ (+20,480 solely from 40 additional flattened concentration inputs entering the first linear layer).
- **Statistical Power Note**: $n=5$ paired seeds (`42, 123, 2024, 2025, 3407`). Exact two-sided sign-flip test has minimum attainable $p = 2/32 = 0.0625 > 0.05$; therefore **no result is claimed to reach two-sided $p < 0.05$ significance**. Interpretation focuses on paired effect sizes, cross-seed SD, 95% paired $t$-intervals (df=4, descriptive), and seed directional agreement.

## 1. Data & Evaluation Verification Audit

- Per-case CSV files verified: **40 / 40** (`256,000` total evaluation rows; 0 schema/key/finiteness failures)
- Zero-hit volume rows across all 256,000 rows: **0**
- Minimum importance-sampling ESS across all 256,000 rows: **538.0**
- Maximum relative conditional MC SE across all 256,000 rows: **4.02%**

## 2. Primary Endpoint: Outside Clusters / Complete Heads (4-Cell Mean ± 5-Seed SD)

| Model | Arm | Dates (days) | RMSE (m) | NLL (nat) | Cov 50% (%) | Cov 95% (%) | Vol 50% ($10^8\,\mathrm{m}^4$) | Vol 95% ($10^8\,\mathrm{m}^4$) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `mlp_gmm` | `T8_D240` | 30..240 (8 pts) | 43.93 ± 1.40 | 18.558 ± 0.075 | 41.35 ± 4.44 | 94.80 ± 2.48 | 0.292 ± 0.042 | 2.176 ± 0.313 |
| `mlp_gmm` | `T8_D360` | 45..360 (8 pts) | 43.66 ± 1.01 | 18.561 ± 0.073 | 39.35 ± 3.70 | 94.85 ± 1.89 | 0.306 ± 0.059 | 2.336 ± 0.545 |
| `mlp_gmm` | `T12_D240` | 20..240 (12 pts) | 43.01 ± 1.87 | 18.564 ± 0.131 | 35.45 ± 5.34 | 91.90 ± 1.79 | 0.248 ± 0.041 | 1.856 ± 0.334 |
| `mlp_gmm` | `T12_D360` | 30..360 (12 pts) | 42.98 ± 1.45 | 18.513 ± 0.114 | 37.00 ± 3.61 | 93.65 ± 1.85 | 0.255 ± 0.044 | 1.949 ± 0.288 |
| `pi_mdfml_r` | `T8_D240` | 30..240 (8 pts) | 47.18 ± 1.96 | 19.342 ± 0.159 | 34.75 ± 4.09 | 97.35 ± 1.47 | 0.456 ± 0.069 | 3.151 ± 0.405 |
| `pi_mdfml_r` | `T8_D360` | 45..360 (8 pts) | 52.29 ± 3.41 | 19.578 ± 0.139 | 32.75 ± 7.54 | 96.70 ± 1.02 | 0.571 ± 0.060 | 3.552 ± 0.333 |
| `pi_mdfml_r` | `T12_D240` | 20..240 (12 pts) | 50.94 ± 2.62 | 19.780 ± 0.328 | 29.05 ± 7.89 | 97.00 ± 1.13 | 0.644 ± 0.100 | 3.979 ± 0.470 |
| `pi_mdfml_r` | `T12_D360` | 30..360 (12 pts) | 49.36 ± 3.86 | 19.481 ± 0.201 | 33.50 ± 6.48 | 96.80 ± 0.41 | 0.516 ± 0.067 | 3.368 ± 0.287 |

## 3. Seed-Wise Primary Endpoint Raw Values (Outside Clusters / Complete Heads RMSE, m)

| Model | Seed | T8_D240 | T8_D360 | T12_D240 | T12_D360 | Count Main (12-8) | Horizon Main (360-240) | Interaction | B12-B8 Diag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mlp_gmm` | 42 | 42.51 | 42.87 | 45.44 | 41.94 | +1.00 | -1.57 | -3.86 | -0.57 |
| `mlp_gmm` | 123 | 43.99 | 42.69 | 41.01 | 43.02 | -1.33 | +0.35 | +3.31 | -0.97 |
| `mlp_gmm` | 2024 | 46.01 | 43.93 | 44.46 | 45.37 | -0.05 | -0.59 | +2.99 | -0.64 |
| `mlp_gmm` | 2025 | 42.77 | 45.22 | 42.33 | 41.72 | -1.97 | +0.92 | -3.06 | -1.05 |
| `mlp_gmm` | 3407 | 44.35 | 43.60 | 41.81 | 42.83 | -1.66 | +0.13 | +1.77 | -1.53 |
| `pi_mdfml_r` | 42 | 46.87 | 49.24 | 51.94 | 49.91 | +2.87 | +0.17 | -4.39 | +3.04 |
| `pi_mdfml_r` | 123 | 48.93 | 49.00 | 46.29 | 45.45 | -3.10 | -0.39 | -0.92 | -3.48 |
| `pi_mdfml_r` | 2024 | 48.46 | 52.29 | 52.47 | 45.32 | -1.48 | -1.66 | -10.98 | -3.14 |
| `pi_mdfml_r` | 2025 | 47.69 | 53.68 | 52.26 | 53.39 | +2.14 | +3.56 | -4.86 | +5.70 |
| `pi_mdfml_r` | 3407 | 43.96 | 57.25 | 51.75 | 52.72 | +1.63 | +7.13 | -12.31 | +8.76 |

## 4. Paired 2×2 Factorial Effects (Outside Clusters / Complete Heads)

| Model | Metric | Contrast | Mean Δ ± SD | Cohen's $d_z$ | 95% Paired $t$-CI (df=4) | Exact Sign-Flip $p$ | Neg/Pos Seeds |
|---|---|---|---:|---:|---|---:|---:|
| `mlp_gmm` | `rmse_m` | Obs. Count Main Effect (12 - 8) | -0.801 ± 1.245 | -0.64 | [-2.346, +0.745] | 0.1875 | 4/1 |
| `mlp_gmm` | `rmse_m` | Time Horizon Main Effect (360d - 240d) | -0.150 ± 0.961 | -0.16 | [-1.344, +1.043] | 0.7500 | 2/3 |
| `mlp_gmm` | `rmse_m` | Count x Horizon Interaction | +0.231 ± 3.428 | +0.07 | [-4.026, +4.487] | 0.9375 | 2/3 |
| `mlp_gmm` | `rmse_m` | Diagonal B12 - B8 (12/360d - 8/240d) | -0.951 ± 0.382 | -2.49 | [-1.425, -0.476] | 0.0625 | 5/0 |
| `mlp_gmm` | `nll_nat` | Obs. Count Main Effect (12 - 8) | -0.021 ± 0.071 | -0.30 | [-0.110, +0.067] | 0.5625 | 3/2 |
| `mlp_gmm` | `nll_nat` | Time Horizon Main Effect (360d - 240d) | -0.024 ± 0.069 | -0.35 | [-0.109, +0.062] | 0.5625 | 4/1 |
| `mlp_gmm` | `nll_nat` | Count x Horizon Interaction | -0.054 ± 0.321 | -0.17 | [-0.452, +0.344] | 0.9375 | 2/3 |
| `mlp_gmm` | `nll_nat` | Diagonal B12 - B8 (12/360d - 8/240d) | -0.045 ± 0.106 | -0.43 | [-0.176, +0.086] | 0.3750 | 3/2 |
| `mlp_gmm` | `cov50_pct` | Obs. Count Main Effect (12 - 8) | -4.125 ± 5.237 | -0.79 | [-10.628, +2.378] | 0.2500 | 3/2 |
| `mlp_gmm` | `cov50_pct` | Time Horizon Main Effect (360d - 240d) | -0.225 ± 2.189 | -0.10 | [-2.943, +2.493] | 0.8750 | 4/1 |
| `mlp_gmm` | `cov50_pct` | Count x Horizon Interaction | +3.550 ± 5.549 | +0.64 | [-3.340, +10.440] | 0.2500 | 1/4 |
| `mlp_gmm` | `cov50_pct` | Diagonal B12 - B8 (12/360d - 8/240d) | -4.350 ± 4.226 | -1.03 | [-9.598, +0.898] | 0.2500 | 3/1 |
| `mlp_gmm` | `cov95_pct` | Obs. Count Main Effect (12 - 8) | -2.050 ± 2.493 | -0.82 | [-5.146, +1.046] | 0.1875 | 4/1 |
| `mlp_gmm` | `cov95_pct` | Time Horizon Main Effect (360d - 240d) | +0.900 ± 1.330 | +0.68 | [-0.751, +2.551] | 0.2500 | 2/3 |
| `mlp_gmm` | `cov95_pct` | Count x Horizon Interaction | +1.700 ± 3.986 | +0.43 | [-3.249, +6.649] | 0.3125 | 1/4 |
| `mlp_gmm` | `cov95_pct` | Diagonal B12 - B8 (12/360d - 8/240d) | -1.150 ± 3.253 | -0.35 | [-5.189, +2.889] | 0.5000 | 3/2 |
| `mlp_gmm` | `vol50_1e8_m4` | Obs. Count Main Effect (12 - 8) | -0.047 ± 0.043 | -1.10 | [-0.101, +0.006] | 0.1250 | 4/1 |
| `mlp_gmm` | `vol50_1e8_m4` | Time Horizon Main Effect (360d - 240d) | +0.011 ± 0.032 | +0.34 | [-0.029, +0.050] | 0.5000 | 2/3 |
| `mlp_gmm` | `vol50_1e8_m4` | Count x Horizon Interaction | -0.006 ± 0.081 | -0.08 | [-0.106, +0.094] | 0.9375 | 2/3 |
| `mlp_gmm` | `vol50_1e8_m4` | Diagonal B12 - B8 (12/360d - 8/240d) | -0.037 ± 0.068 | -0.54 | [-0.121, +0.047] | 0.2500 | 4/1 |
| `mlp_gmm` | `vol95_1e8_m4` | Obs. Count Main Effect (12 - 8) | -0.353 ± 0.273 | -1.29 | [-0.692, -0.014] | 0.1250 | 4/1 |
| `mlp_gmm` | `vol95_1e8_m4` | Time Horizon Main Effect (360d - 240d) | +0.127 ± 0.257 | +0.49 | [-0.192, +0.445] | 0.4375 | 2/3 |
| `mlp_gmm` | `vol95_1e8_m4` | Count x Horizon Interaction | -0.067 ± 0.706 | -0.09 | [-0.943, +0.809] | 0.8750 | 2/3 |
| `mlp_gmm` | `vol95_1e8_m4` | Diagonal B12 - B8 (12/360d - 8/240d) | -0.227 ± 0.434 | -0.52 | [-0.765, +0.312] | 0.3125 | 4/1 |
| `pi_mdfml_r` | `rmse_m` | Obs. Count Main Effect (12 - 8) | +0.414 ± 2.570 | +0.16 | [-2.777, +3.604] | 0.7500 | 2/3 |
| `pi_mdfml_r` | `rmse_m` | Time Horizon Main Effect (360d - 240d) | +1.763 ± 3.566 | +0.49 | [-2.665, +6.191] | 0.4375 | 2/3 |
| `pi_mdfml_r` | `rmse_m` | Count x Horizon Interaction | -6.693 ± 4.796 | -1.40 | [-12.648, -0.738] | 0.0625 | 5/0 |
| `pi_mdfml_r` | `rmse_m` | Diagonal B12 - B8 (12/360d - 8/240d) | +2.177 ± 5.404 | +0.40 | [-4.533, +8.887] | 0.5000 | 2/3 |
| `pi_mdfml_r` | `nll_nat` | Obs. Count Main Effect (12 - 8) | +0.171 ± 0.233 | +0.73 | [-0.119, +0.460] | 0.2500 | 2/3 |
| `pi_mdfml_r` | `nll_nat` | Time Horizon Main Effect (360d - 240d) | -0.032 ± 0.097 | -0.33 | [-0.153, +0.089] | 0.5625 | 3/2 |
| `pi_mdfml_r` | `nll_nat` | Count x Horizon Interaction | -0.535 ± 0.305 | -1.75 | [-0.913, -0.156] | 0.0625 | 5/0 |
| `pi_mdfml_r` | `nll_nat` | Diagonal B12 - B8 (12/360d - 8/240d) | +0.138 ± 0.263 | +0.53 | [-0.187, +0.464] | 0.2500 | 2/3 |
| `pi_mdfml_r` | `cov50_pct` | Obs. Count Main Effect (12 - 8) | -2.475 ± 4.538 | -0.55 | [-8.109, +3.159] | 0.3125 | 3/2 |
| `pi_mdfml_r` | `cov50_pct` | Time Horizon Main Effect (360d - 240d) | +1.225 ± 3.966 | +0.31 | [-3.700, +6.150] | 0.5000 | 1/4 |
| `pi_mdfml_r` | `cov50_pct` | Count x Horizon Interaction | +6.450 ± 7.590 | +0.85 | [-2.974, +15.874] | 0.1875 | 1/4 |
| `pi_mdfml_r` | `cov50_pct` | Diagonal B12 - B8 (12/360d - 8/240d) | -1.250 ± 5.742 | -0.22 | [-8.379, +5.879] | 0.6875 | 3/2 |
| `pi_mdfml_r` | `cov95_pct` | Obs. Count Main Effect (12 - 8) | -0.125 ± 0.723 | -0.17 | [-1.023, +0.773] | 0.7500 | 2/1 |
| `pi_mdfml_r` | `cov95_pct` | Time Horizon Main Effect (360d - 240d) | -0.425 ± 1.325 | -0.32 | [-2.070, +1.220] | 0.5000 | 3/2 |
| `pi_mdfml_r` | `cov95_pct` | Count x Horizon Interaction | +0.450 ± 1.316 | +0.34 | [-1.184, +2.084] | 0.5000 | 2/3 |
| `pi_mdfml_r` | `cov95_pct` | Diagonal B12 - B8 (12/360d - 8/240d) | -0.550 ± 1.565 | -0.35 | [-2.494, +1.394] | 0.5000 | 4/1 |
| `pi_mdfml_r` | `vol50_1e8_m4` | Obs. Count Main Effect (12 - 8) | +0.067 ± 0.085 | +0.79 | [-0.038, +0.172] | 0.2500 | 2/3 |
| `pi_mdfml_r` | `vol50_1e8_m4` | Time Horizon Main Effect (360d - 240d) | -0.007 ± 0.071 | -0.09 | [-0.094, +0.081] | 0.8750 | 2/3 |
| `pi_mdfml_r` | `vol50_1e8_m4` | Count x Horizon Interaction | -0.243 ± 0.145 | -1.68 | [-0.423, -0.063] | 0.0625 | 5/0 |
| `pi_mdfml_r` | `vol50_1e8_m4` | Diagonal B12 - B8 (12/360d - 8/240d) | +0.060 ± 0.129 | +0.47 | [-0.100, +0.221] | 0.3750 | 2/3 |
| `pi_mdfml_r` | `vol95_1e8_m4` | Obs. Count Main Effect (12 - 8) | +0.322 ± 0.428 | +0.75 | [-0.209, +0.853] | 0.1875 | 1/4 |
| `pi_mdfml_r` | `vol95_1e8_m4` | Time Horizon Main Effect (360d - 240d) | -0.105 ± 0.390 | -0.27 | [-0.590, +0.380] | 0.6250 | 2/3 |
| `pi_mdfml_r` | `vol95_1e8_m4` | Count x Horizon Interaction | -1.011 ± 0.705 | -1.43 | [-1.887, -0.135] | 0.0625 | 5/0 |
| `pi_mdfml_r` | `vol95_1e8_m4` | Diagonal B12 - B8 (12/360d - 8/240d) | +0.217 ± 0.641 | +0.34 | [-0.578, +1.013] | 0.5000 | 2/3 |

## 5. Secondary Regimes (RMSE & NLL 4-Cell Summary)

| Model | Regime | T8_D240 RMSE / NLL | T8_D360 RMSE / NLL | T12_D240 RMSE / NLL | T12_D360 RMSE / NLL |
|---|---|---|---|---|---|
| `mlp_gmm` | outside/missing | 42.73±1.23 / 18.426 | 42.99±1.16 / 18.460 | 42.30±2.05 / 18.505 | 41.72±1.79 / 18.398 |
| `mlp_gmm` | inside/complete | 29.96±1.20 / 16.813 | 29.86±1.24 / 16.820 | 28.86±4.71 / 16.562 | 28.85±1.67 / 16.694 |
| `mlp_gmm` | inside/missing | 28.56±0.80 / 16.662 | 28.85±1.13 / 16.710 | 28.08±5.04 / 16.402 | 27.73±1.97 / 16.531 |
| `pi_mdfml_r` | outside/missing | 44.14±1.35 / 18.414 | 45.99±1.96 / 18.462 | 43.52±1.16 / 18.356 | 43.98±1.06 / 18.364 |
| `pi_mdfml_r` | inside/complete | 36.32±1.47 / 17.442 | 41.53±5.08 / 17.598 | 42.58±4.01 / 18.008 | 39.77±3.86 / 17.794 |
| `pi_mdfml_r` | inside/missing | 32.50±3.09 / 16.319 | 35.51±4.09 / 16.351 | 30.93±1.99 / 16.293 | 32.20±2.09 / 16.393 |

## 6. Generated Figures

- `C:\Users\86166\Documents\Codex\2026-12-27\codex-e-f-text-2026-11\outputs\R2_3_2x2_reconstruction\figures\fig_r2_3_2x2_primary_rmse.pdf`
- `C:\Users\86166\Documents\Codex\2026-12-27\codex-e-f-text-2026-11\outputs\R2_3_2x2_reconstruction\figures\fig_r2_3_2x2_primary_rmse.png`
- `C:\Users\86166\Documents\Codex\2026-12-27\codex-e-f-text-2026-11\outputs\R2_3_2x2_reconstruction\figures\fig_r2_3_2x2_secondary_metrics.pdf`
- `C:\Users\86166\Documents\Codex\2026-12-27\codex-e-f-text-2026-11\outputs\R2_3_2x2_reconstruction\figures\fig_r2_3_2x2_secondary_metrics.png`
