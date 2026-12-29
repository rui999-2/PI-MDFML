# PI-MDFML Dual-Source Probabilistic Inversion — Companion Benchmark, Diagnostics, and Data Archive (CONHYD-D-26-01604 R1)

This archive accompanies the revised manuscript:

> **Assessing uncertainty in locating two groundwater contaminant sources under sparse monitoring**  
> Rui Dai\*, Weifu Ding  
> *School of Mathematics and Information Science, North Minzu University, Yinchuan 750021, China*  
> Submitted to *Journal of Contaminant Hydrology* (Manuscript No. CONHYD-D-26-01604, R1)

---

## 1. Scope & Honest Archive-Boundary Disclosure

This companion release provides open access to all **locally preserved** probabilistic evaluation scripts, model hyperparameter specifications, calibration and convergence verification scripts, figure LaTeX/TikZ sources, and retained numerical summary/case-level records supporting the R1 manuscript.

To maintain strict scientific transparency regarding reproducibility boundaries:

1. **Earlier deterministic implementation (`commit f42f881`):** The earlier deterministic version of PI-MDFML remains publicly visible in this repository (`https://github.com/rui999-2/PI-MDFML`, commit `f42f881`). That earlier commit does **not** include the probabilistic MDN head, `mixed_balanced`/`outside_hotspots` split interface, or MODFLOW 6 GWF+GWT benchmark pipeline.
2. **Upstream probabilistic training modules & frozen `.pt` weights (historical disk failure on 2026-11-03):** The upstream probabilistic project root previously stored on external volumes (`F:\backup_20261027\boundary_unknown`, containing `experiments/d4_data.py`, updated `data/generate_synthetic.py`, `models/pi_mdfml_mdn_d4.py`, and frozen `.pt` checkpoints) and `E:\` calibration intermediates are no longer accessible following a hardware/volume failure. Consequently, the preserved probabilistic evaluation scripts in `scripts/` document the exact algorithms, seed schedules, data-alignment logic, and mathematical equations used in the study, but **cannot be executed end-to-end as-is** without reconstructing or recovering those upstream modules and checkpoints.
3. **Unretained historical records explicitly disclosed in the manuscript:**
   - Raw case-level records for historical exploratory conditional-temperature calibration (Supplementary Table S39) are absent.
   - Checkpoint weights and full case-level predictions for the four exploratory single-factor ablation variants (Supplementary Table S46) are absent; only five-seed summary metrics are retained.
   - Conditional integration standard errors for full-test ordered-MDN finite-box volumes were not retained.

No experimental runs, checkpoints, or missing raw records have been fabricated or substituted in this archive.

---

## 2. Repository Structure

| Path | Description | Manuscript / Supplement Link |
|---|---|---|
| `configs/benchmark_hyperparameters.json` | Machine-readable hyperparameters, random seeds (`42, 123, 2024, 2025, 3407`), well coordinates `W1–W10`, cluster centres, Monte Carlo budgets, and Jacobian constants | Sections 2–3; Table 1–2; Method S30, S33 |
| `scripts/probabilistic_baselines/` | Fair probabilistic-baseline training/evaluation (`MLP-GMM`, `MLP-Student-t`, `PI-MDFML`), CPU forward-time benchmarking, alignment checks, and table/plot builders | Section 4.2, 5.2; Fig. 3; Tables S19–S21, S23, S45, S49 |
| `scripts/density_temperature/` | Independent density-temperature scaling (`800` calibration / `800` test cases per seed) and verification scripts | Section 4.4.2, 5.3; Table 3; Fig. 5; Tables S25–S26 |
| `scripts/physical_transfer_and_s2/` | Coupled MODFLOW 6 GWF+GWT perturbation evaluation, S2 95% threshold-calibration extension, and sensitivity table scripts | Section 4.4.1, 4.5; Fig. 6; Tables S18, S28–S29, S47 |
| `scripts/diagnostics_and_convergence/` | Frozen-weight head-pathway interventions (`P0-2`), 4D volume importance/uniform-box convergence cross-checks (`P0-1` & `P0-4`) | Section 2.6.3, 3.3, 4.2; Tables S37–S38 |
| `scripts/figure_sources_tikz/` | Standalone LaTeX/TikZ/pgfplots vector sources for manuscript Figs. 1–5 and the Graphical Abstract (`graphical_abstract.tex`) | Figs. 1–5; Graphical Abstract |
| `data_and_summaries/s2_threshold_calibration/` | Retained S2 4-level coverage JSON and seed-wise CSV summaries | Section 4.4.1; Table S18; Fig. S8 |
| `data_and_summaries/p0_1_volume_convergence/` | Stratified & high-error 4D volume convergence metrics, MC standard errors, and input hashes | Section 2.6.3; Table S38 |
| `data_and_summaries/p0_2_head_pathway_diagnostics/` | Eight-condition frozen-weight head/mask/fallback pathway diagnostic CSVs (case-level, seed-level, and cross-seed) | Section 3.3, 4.2; Table S37 |
| `data_and_summaries/p0_4_volume_convergence_audit/` | Importance-sampling replay, uniform finite-box cross-check, and threshold-repeatability CSVs | Section 2.6.3; Table S38 |
| `data_and_summaries/p0_3n_split_conformal_v1_2/` | Complete split-conformal freeze manifests, 40 frozen thresholds (`Table S43`), independence audits, calibration scores, and 800-case blind-test summary CSVs for reconstructed `PI-MDFML-R-C1` checkpoints | Section 3.1, 4.4.2; Section S6; Tables S41–S43; Figs. S9–S10 |
| `data_and_summaries/audit_manifests/` | Historical cryptographic SHA-256 verification manifests and numerical check records | Supplement Section S34 |
| `MANIFEST_SHA256.csv` | LF-normalised SHA-256 checksums and file sizes for every registered file in this release (excluding `MANIFEST_SHA256.csv` itself; enforced cross-platform via `.gitattributes`) | Archive integrity verification |

---

## 3. Software Environment

The reconstructed 2×2 suite was verified on CPU using the environment recorded in `r2_3_2x2_reconstructed_suite/metadata/environment_info.json`:
- **Python:** 3.8.10
- **PyTorch:** `2.4.1`
- **NumPy:** `1.24.4`
- **Vector figure compilation:** TeX Live 2024 (`xelatex` / `pdflatex`)

Install dependencies from the archive directory with `python -m pip install -r requirements.txt`. The archived environment also records SciPy 1.10.1, Matplotlib 3.7.5 and pandas 2.0.0.

---

## 4. Licences

- **Source code (`scripts/`, `configs/`):** Released under the **MIT License** (see `LICENSE-CODE`).
- **Data summaries, audit manifests, and documentation (`data_and_summaries/`, `README.md`, `MANIFEST_SHA256.csv`):** Released under the **Creative Commons Attribution 4.0 International License (CC-BY-4.0)** (see `LICENSE-DATA`).

---

## 5. Citation

If you use these scripts, configurations, or numerical summaries, please cite the accompanying manuscript and archived release (see `CITATION.cff`).

---

## 6. Standalone Reconstructed 2×2 Sensitivity Suite (`r2_3_2x2_reconstructed_suite/`)

The directory `r2_3_2x2_reconstructed_suite/` provides the standalone Python codebase, frozen protocol metadata, all seed-level and eight-contrast summary CSVs, and vector `Fig. S14` for the independent reconstructed 2×2 observation-count × monitoring-horizon sensitivity analysis (main Sections 3.3, 4.3, 5.4; Supplementary Section S7, Tables S51–S53, Fig. S14). Unlike the historical external-drive evaluation scripts in `scripts/`, this suite requires no external directories or author-local paths. From this archive directory, run `cd r2_3_2x2_reconstructed_suite` before using these commands:

- **Re-verify archived Tables S51–S53 & Fig. S14:** `python scripts/expand_r2_3_stats_and_journal_fig.py --root . --out-dir ./repro_archived`
- **Standalone preflight & mini pipeline smoke test:** `python scripts/run_r2_3_preflight_and_smoke.py --out-dir ./repro_smoke` (historical author-local file checks are separated and recorded as `NOT_RUN` unless explicitly supplied)
- **Full 40-run protocol reproduction (5 seeds × 4 schedules × 2 models × 200 epochs):** `python scripts/run_r2_3_full.py --out-dir ./repro_full --workers 6` followed by `python scripts/expand_r2_3_stats_and_journal_fig.py --root ./repro_full`. See `r2_3_2x2_reconstructed_suite/README.md` for exact CLI options.
