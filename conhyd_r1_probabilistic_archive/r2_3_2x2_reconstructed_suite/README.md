# Self-Contained Reconstructed 2×2 Observation-Schedule Sensitivity Suite (Supplementary Section S7)

This directory contains the complete, **end-to-end runnable** codebase, frozen protocol metadata, summary CSVs, and journal-style figure (`Fig. S14`) for the independent reconstructed 2×2 observation-count × monitoring-horizon sensitivity analysis in Supplementary Section S7 (Tables S51–S53, Fig. S14) of CONHYD-D-26-01604 (R1).

## Provenance & Distinction from Historical Primary Checkpoints
- Models evaluated: compact `MLP-GMM` (376,587 parameters at $T=8$; 397,067 at $T=12$) and reconstructed `PI-MDFML-R` (876,257 parameters invariant across $T=8,12$, rebuilt from Supplementary Method S30 and verified submodule parameter counts).
- `PI-MDFML-R` is an independent reconstruction trained from scratch with matched 0.30 concentration-well and whole-head masking and 0.30 fusion dropout; it is **not** a recovered historical F:-drive checkpoint and is never pooled with historical primary B8/B12 tables.

## Reproduction Commands (CPU, Python 3.x, PyTorch 2.4.1, NumPy 1.24.4)
```bash
# 1. Preflight parameter/noise/shape checks + 1-seed smoke test
python scripts/run_r2_3_preflight_and_smoke.py --out-dir ./repro_out

# 2. Full 5-seed × 4-schedule × 2-model run (40 training runs, 256,000 per-case evaluations)
python scripts/run_r2_3_full.py --out-dir ./repro_out

# 3. Read-only statistical summaries (all 8 paired contrasts + 4-level regimes) and Fig. S14
python scripts/expand_r2_3_stats_and_journal_fig.py --root ./repro_out
```

Note: The 40 raw per-case CSV files (256,000 rows, ~64 MB total) and 40 trained `.pt` checkpoints are archived locally and available upon reasonable request or via the full Zenodo upload bundle; all aggregated seed-level and contrast-level CSVs are included directly in `summaries/`.
