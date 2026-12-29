# Self-Contained Reconstructed 2×2 Observation-Schedule Sensitivity Suite (Supplementary Section S7)

This directory contains the standalone Python implementation, frozen protocol metadata, archived seed-level and contrast-level summary CSVs, and journal-style figure (`Fig. S14`) for the independent reconstructed 2×2 observation-count × monitoring-horizon sensitivity analysis in Supplementary Section S7 (Tables S51–S53, Fig. S14) of CONHYD-D-26-01604 (R1).

## Provenance & Distinction from Historical Primary Checkpoints
- **Models evaluated:** compact `MLP-GMM` (376,587 parameters at $T=8$; 397,067 at $T=12$) and reconstructed `PI-MDFML-R` (876,257 parameters invariant across $T=8,12$, rebuilt from Supplementary Method S30 and verified across all 20 submodules).
- `PI-MDFML-R` is an independent reconstruction trained from scratch with matched 0.30 concentration-well and whole-head masking and 0.30 fusion dropout; it is **not** a recovered historical external-drive checkpoint and is never pooled with historical primary B8/B12 tables.
- **Standalone execution vs. author-side historical alignment:** By default, `run_r2_3_preflight_and_smoke.py` runs completely standalone without any author-local paths or external drives; historical file-hash and `generate_synthetic.py` cross-checks are explicitly separated and recorded as `NOT_RUN` unless `--check-historical-refs` / `--historical-repo-dir` are supplied. Frozen author-side audit records are preserved in `metadata/preflight_and_smoke_report.json` and `metadata/input_hashes.json`.

## Reproduction Commands (CPU, Python 3.x, PyTorch 2.4.1, NumPy 1.24.4)

### 1. Fast Verification of Archived Statistics & Fig. S14 (~2 seconds, read-only on `summaries/per_seed_summary.csv`)
```bash
python scripts/expand_r2_3_stats_and_journal_fig.py --root . --out-dir ./repro_from_archived_csv
```

### 2. Standalone Preflight Verification + Isolated Mini Smoke Test (~1–2 minutes; zero external paths)
```bash
# Parameter counts, fast-density equivalence, empirical noise/shared-date pairing, and 2-epoch smoke check
python scripts/run_r2_3_preflight_and_smoke.py --out-dir ./repro_smoke --seed 42 --smoke-epochs 2 --smoke-eval-cases 6

# Mini end-to-end training + probability evaluation (1 seed x 4 schedules x 2 models = 8 mini runs; --workers 1 for low-RAM single-process execution)
python scripts/run_r2_3_full.py --out-dir ./repro_smoke_full --seeds 42 --epochs 2 --eval-cases 6 --workers 1

# Recompute statistics and plot Fig. S14 strictly from ./repro_smoke_full/per_case/*.csv
python scripts/expand_r2_3_stats_and_journal_fig.py --root ./repro_smoke_full
```
*(Note: `--epochs 2 --eval-cases 6 --seeds 42` verifies the full software pipeline end-to-end and is tagged `"run_mode": "smoke_subset"` in `run_manifest.json`; it does not replace the full 40-run 200-epoch benchmark.)*

### 3. Full 40-Run Protocol Reproduction (5 seeds × 4 schedules × 2 models × 200 epochs, 256,000 per-case evaluations)
```bash
python scripts/run_r2_3_full.py --out-dir ./repro_full --workers 6
python scripts/expand_r2_3_stats_and_journal_fig.py --root ./repro_full
```

Note: The 40 raw per-case CSV files (256,000 rows, ~64 MB total) and 40 trained `.pt` checkpoints are archived locally and available upon reasonable request; all aggregated seed-level, four-cell, and eight-contrast CSVs are included directly in `summaries/`.
