# -*- coding: utf-8 -*-
"""Independent verification, 2x2 factorial aggregation, report generation, and plotting for R2-3."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import r2_3_common as C

METRICS = [
    ("rmse_m", "RMSE (m)", True),
    ("nll_nat", "Symmetric NLL (nat)", True),
    ("cov50_pct", "50% HPD Coverage (%)", False),
    ("cov80_pct", "80% HPD Coverage (%)", False),
    ("cov90_pct", "90% HPD Coverage (%)", False),
    ("cov95_pct", "95% HPD Coverage (%)", False),
    ("vol50_1e8_m4", "50% Full-Space Volume (10^8 m^4)", False),
    ("vol95_1e8_m4", "95% Full-Space Volume (10^8 m^4)", False),
]

CONTRASTS = [
    ("count_main_12_minus_8", "Obs. Count Main Effect (12 - 8)"),
    ("horizon_main_360_minus_240", "Time Horizon Main Effect (360d - 240d)"),
    ("interaction", "Count x Horizon Interaction"),
    ("b12_minus_b8_diagonal", "Diagonal B12 - B8 (12/360d - 8/240d)"),
]


def load_and_verify_per_case() -> Tuple[List[dict], dict]:
    """Read all 40 per-case CSVs, verify key completeness & finiteness, and aggregate per seed."""
    per_case_dir = OUTPUT_ROOT / "per_case"
    seed_rows: List[dict] = []
    audit = {
        "files_checked": 0,
        "total_rows_checked": 0,
        "zero_hit_rows_total": 0,
        "min_ess_overall": float("inf"),
        "max_rel_se_overall": 0.0,
        "failures": [],
    }

    expected_rows_per_file = (C.N_TEST_OUTSIDE + C.N_TEST_INSIDE) * 2 * len(C.ALPHAS)  # 6400

    for model in C.MODEL_ORDER:
        for arm in C.ARM_ORDER:
            for seed in C.SEEDS:
                csv_path = per_case_dir / f"{model}_{arm}_seed_{seed}_per_case.csv"
                if not csv_path.is_file():
                    audit["failures"].append(f"Missing per-case CSV: {csv_path}")
                    continue

                groups = defaultdict(list)
                keys = set()
                row_count = 0
                with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        row_count += 1
                        stratum = row["spatial_stratum"]
                        head = row["head_mode"]
                        sid = int(row["sample_id"])
                        alpha = float(row["alpha"])
                        key = (stratum, head, sid, round(alpha, 2))
                        keys.add(key)

                        rmse_sq = float(row["point_rmse_squared_m2"])
                        nll = float(row["nll_m_nat"])
                        vol = float(row["volume_m4"])
                        ess = float(row["importance_ess"])
                        zero_hit = row["zero_hits_not_zero_volume"] == "True"
                        covered = row["target_covered"] == "True"
                        rel_se = float(row["volume_relative_se"]) if row["volume_relative_se"] not in ("", "None") else None

                        if not (math.isfinite(rmse_sq) and math.isfinite(nll) and math.isfinite(vol) and rmse_sq >= 0 and vol >= 0):
                            audit["failures"].append(f"Non-finite or negative value in {csv_path.name} key={key}")

                        if zero_hit:
                            audit["zero_hit_rows_total"] += 1
                        if ess < audit["min_ess_overall"]:
                            audit["min_ess_overall"] = ess
                        if rel_se is not None and rel_se > audit["max_rel_se_overall"]:
                            audit["max_rel_se_overall"] = rel_se

                        groups[(stratum, head, round(alpha, 2))].append(
                            {
                                "rmse_sq": rmse_sq,
                                "nll": nll,
                                "covered": covered,
                                "vol": vol,
                                "ess": ess,
                                "rel_se": rel_se,
                                "zero_hit": zero_hit,
                            }
                        )

                if row_count != expected_rows_per_file or len(keys) != expected_rows_per_file:
                    audit["failures"].append(
                        f"Row/key count mismatch in {csv_path.name}: rows={row_count}, keys={len(keys)}, exp={expected_rows_per_file}"
                    )
                audit["files_checked"] += 1
                audit["total_rows_checked"] += row_count

                for stratum in ("outside", "inside"):
                    for head in ("complete", "missing"):
                        g50 = groups[(stratum, head, 0.50)]
                        g80 = groups[(stratum, head, 0.80)]
                        g90 = groups[(stratum, head, 0.90)]
                        g95 = groups[(stratum, head, 0.95)]

                        seed_rows.append(
                            {
                                "model": model,
                                "arm": arm,
                                "n_obs": int(C.ARMS[arm]["n_obs"]),
                                "horizon_days": int(C.ARMS[arm]["horizon_days"]),
                                "seed": int(seed),
                                "spatial_stratum": stratum,
                                "head_mode": head,
                                "n_cases": len(g50),
                                "rmse_m": float(math.sqrt(np.mean([r["rmse_sq"] for r in g50]))),
                                "nll_nat": float(np.mean([r["nll"] for r in g50])),
                                "cov50_pct": float(np.mean([r["covered"] for r in g50])) * 100.0,
                                "cov80_pct": float(np.mean([r["covered"] for r in g80])) * 100.0,
                                "cov90_pct": float(np.mean([r["covered"] for r in g90])) * 100.0,
                                "cov95_pct": float(np.mean([r["covered"] for r in g95])) * 100.0,
                                "vol50_1e8_m4": float(np.mean([r["vol"] for r in g50])) / 1e8,
                                "vol80_1e8_m4": float(np.mean([r["vol"] for r in g80])) / 1e8,
                                "vol90_1e8_m4": float(np.mean([r["vol"] for r in g90])) / 1e8,
                                "vol95_1e8_m4": float(np.mean([r["vol"] for r in g95])) / 1e8,
                                "mean_ess_95": float(np.mean([r["ess"] for r in g95])),
                                "min_ess_95": float(np.min([r["ess"] for r in g95])),
                                "zero_hits_95": int(sum(1 for r in g95 if r["zero_hit"])),
                                "zero_hits_50": int(sum(1 for r in g50 if r["zero_hit"])),
                            }
                        )

    if audit["failures"]:
        raise RuntimeError(f"Per-case verification failed: {audit['failures'][:5]}")
    return seed_rows, audit


def compute_summaries(seed_rows: List[dict]) -> Tuple[List[dict], List[dict], List[dict]]:
    """Compute 4-cell summary, per-seed factorial contrasts, and 5-seed factorial effect statistics."""
    # Index: (model, stratum, head, arm, seed) -> row
    idx = {(r["model"], r["spatial_stratum"], r["head_mode"], r["arm"], r["seed"]): r for r in seed_rows}

    four_cell_rows: List[dict] = []
    contrast_by_seed_rows: List[dict] = []
    contrast_summary_rows: List[dict] = []

    t_crit = float(stats.t.ppf(0.975, df=len(C.SEEDS) - 1))  # 2.776445 for df=4

    for model in C.MODEL_ORDER:
        for stratum in ("outside", "inside"):
            for head in ("complete", "missing"):
                # 1. Four-cell means +/- SDs
                for arm in C.ARM_ORDER:
                    cell = {
                        "model": model,
                        "spatial_stratum": stratum,
                        "head_mode": head,
                        "arm": arm,
                        "n_obs": int(C.ARMS[arm]["n_obs"]),
                        "horizon_days": int(C.ARMS[arm]["horizon_days"]),
                        "n_seeds": len(C.SEEDS),
                    }
                    for mkey, _, _ in METRICS:
                        vals = np.array([idx[(model, stratum, head, arm, s)][mkey] for s in C.SEEDS], dtype=np.float64)
                        cell[f"{mkey}_mean"] = float(vals.mean())
                        cell[f"{mkey}_sd"] = float(vals.std(ddof=1))
                    four_cell_rows.append(cell)

                # 2. Seed-paired 2x2 factorial contrasts
                for mkey, mlabel, _ in METRICS:
                    per_seed_vals: Dict[str, List[float]] = {ck: [] for ck, _ in CONTRASTS}
                    for s in C.SEEDS:
                        y8_240 = idx[(model, stratum, head, "T8_D240", s)][mkey]
                        y8_360 = idx[(model, stratum, head, "T8_D360", s)][mkey]
                        y12_240 = idx[(model, stratum, head, "T12_D240", s)][mkey]
                        y12_360 = idx[(model, stratum, head, "T12_D360", s)][mkey]

                        c_count = 0.5 * ((y12_240 - y8_240) + (y12_360 - y8_360))
                        c_horiz = 0.5 * ((y8_360 - y8_240) + (y12_360 - y12_240))
                        c_inter = (y12_360 - y8_360) - (y12_240 - y8_240)
                        c_diag = y12_360 - y8_240

                        per_seed_vals["count_main_12_minus_8"].append(c_count)
                        per_seed_vals["horizon_main_360_minus_240"].append(c_horiz)
                        per_seed_vals["interaction"].append(c_inter)
                        per_seed_vals["b12_minus_b8_diagonal"].append(c_diag)

                        contrast_by_seed_rows.append(
                            {
                                "model": model,
                                "spatial_stratum": stratum,
                                "head_mode": head,
                                "metric": mkey,
                                "seed": s,
                                "T8_D240": y8_240,
                                "T8_D360": y8_360,
                                "T12_D240": y12_240,
                                "T12_D360": y12_360,
                                "count_main_12_minus_8": c_count,
                                "horizon_main_360_minus_240": c_horiz,
                                "interaction": c_inter,
                                "b12_minus_b8_diagonal": c_diag,
                            }
                        )

                    for ckey, clabel in CONTRASTS:
                        arr = np.asarray(per_seed_vals[ckey], dtype=np.float64)
                        mean_d = float(arr.mean())
                        sd_d = float(arr.std(ddof=1))
                        se_d = sd_d / math.sqrt(len(arr))
                        ci_lo = mean_d - t_crit * se_d
                        ci_hi = mean_d + t_crit * se_d
                        dz = (mean_d / sd_d) if sd_d > 0 else float("nan")
                        p_exact = C.exact_sign_flip_p_value(arr)
                        n_neg = int(np.sum(arr < 0))
                        n_pos = int(np.sum(arr > 0))
                        contrast_summary_rows.append(
                            {
                                "model": model,
                                "spatial_stratum": stratum,
                                "head_mode": head,
                                "metric": mkey,
                                "metric_label": mlabel,
                                "contrast": ckey,
                                "contrast_label": clabel,
                                "n_seeds": len(arr),
                                "mean_diff": mean_d,
                                "sd_diff": sd_d,
                                "cohens_dz": dz,
                                "ci95_low_t": ci_lo,
                                "ci95_high_t": ci_hi,
                                "exact_sign_flip_p": p_exact,
                                "neg_pos_seeds": f"{n_neg}/{n_pos}",
                                "seed_42": float(arr[0]),
                                "seed_123": float(arr[1]),
                                "seed_2024": float(arr[2]),
                                "seed_2025": float(arr[3]),
                                "seed_3407": float(arr[4]),
                                "five_seed_significance_note": "n=5 min exact two-sided p=0.0625 (>0.05); descriptive effect size & interval only",
                            }
                        )
    return four_cell_rows, contrast_by_seed_rows, contrast_summary_rows


def make_figures(seed_rows: List[dict], four_cell_rows: List[dict], contrast_summary_rows: List[dict]) -> List[str]:
    """Generate publication-quality vector PDF + 300-DPI PNG figures."""
    fig_dir = OUTPUT_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    cell_idx = {(r["model"], r["spatial_stratum"], r["head_mode"], r["arm"]): r for r in four_cell_rows}
    seed_idx = {(r["model"], r["spatial_stratum"], r["head_mode"], r["arm"], r["seed"]): r for r in seed_rows}
    con_idx = {(r["model"], r["spatial_stratum"], r["head_mode"], r["metric"], r["contrast"]): r for r in contrast_summary_rows}

    saved_files: List[str] = []

    # -------------------------------------------------------------------------
    # Figure 1: Primary Endpoint (Outside clusters / Complete heads RMSE)
    # 2x2 interaction plots + paired factorial effect forest plot
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), dpi=300)
    model_titles = {
        "mlp_gmm": "(a) MLP-GMM (FlatMixtureNet)\nT=8: 376,587 params; T=12: 397,067 params",
        "pi_mdfml_r": "(b) PI-MDFML-R (Reconstructed Method S30)\nT=8 & T=12: 876,257 params",
    }
    short_contrast_labels = {
        "count_main_12_minus_8": "Count main\n(12 − 8 obs)",
        "horizon_main_360_minus_240": "Horizon main\n(360d − 240d)",
        "interaction": "Count × Horizon\ninteraction",
        "b12_minus_b8_diagonal": "Diagonal\n(B12 − B8)",
    }
    colors = {"240d": "#1f77b4", "360d": "#d95f02"}

    for col_i, model in enumerate(C.MODEL_ORDER):
        # Top row: 2x2 interaction plot
        ax = axes[0, col_i]
        for h_days, col, marker, arm8, arm12 in [
            (240, colors["240d"], "o", "T8_D240", "T12_D240"),
            (360, colors["360d"], "s", "T8_D360", "T12_D360"),
        ]:
            x_pts = [0, 1]
            for s in C.SEEDS:
                y8 = seed_idx[(model, "outside", "complete", arm8, s)]["rmse_m"]
                y12 = seed_idx[(model, "outside", "complete", arm12, s)]["rmse_m"]
                ax.plot(x_pts, [y8, y12], color=col, alpha=0.25, lw=1.0, zorder=1)
                ax.scatter(x_pts, [y8, y12], color=col, alpha=0.35, s=16, zorder=2)

            m8 = cell_idx[(model, "outside", "complete", arm8)]["rmse_m_mean"]
            sd8 = cell_idx[(model, "outside", "complete", arm8)]["rmse_m_sd"]
            m12 = cell_idx[(model, "outside", "complete", arm12)]["rmse_m_mean"]
            sd12 = cell_idx[(model, "outside", "complete", arm12)]["rmse_m_sd"]
            offset = -0.035 if h_days == 240 else 0.035
            ax.errorbar(
                [0 + offset, 1 + offset],
                [m8, m12],
                yerr=[sd8, sd12],
                color=col,
                marker=marker,
                markersize=6.5,
                lw=2.2,
                capsize=4,
                label=f"Horizon = {h_days} d (mean ± SD)",
                zorder=4,
            )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["8 observations (T = 8)", "12 observations (T = 12)"])
        ax.set_xlim(-0.35, 1.35)
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin - 0.05 * (ymax - ymin), ymax + 0.16 * (ymax - ymin))
        ax.set_ylabel("Outside / Complete RMSE (m)")
        ax.set_title(model_titles[model], fontweight="bold", fontsize=9.8, pad=8)
        ax.grid(axis="y", ls="--", alpha=0.35)
        ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="#cccccc", loc="upper right", fontsize=8.2)

        # Bottom row: paired factorial effects (mean + 95% paired t-CI + individual seeds)
        ax2 = axes[1, col_i]
        y_pos = np.arange(len(CONTRASTS))
        ax2.axvline(0.0, color="#444444", ls="--", lw=1.1, zorder=1)
        all_x_vals = [0.0]
        row_items = []
        for yi, (ckey, _) in enumerate(CONTRASTS):
            row = con_idx[(model, "outside", "complete", "rmse_m", ckey)]
            svals = [row[f"seed_{s}"] for s in C.SEEDS]
            all_x_vals.extend(svals + [row["ci95_low_t"], row["ci95_high_t"]])
            row_items.append((yi, ckey, row, svals))

        xmin_data, xmax_data = min(all_x_vals), max(all_x_vals)
        span = max(xmax_data - xmin_data, 3.0)
        text_x = xmax_data + 0.06 * span

        for yi, ckey, row, svals in row_items:
            ax2.scatter(svals, [yi] * len(svals), color="#4c72b0", alpha=0.60, s=24, zorder=3)
            mean_d = row["mean_diff"]
            ci_lo = row["ci95_low_t"]
            ci_hi = row["ci95_high_t"]
            ax2.errorbar(
                mean_d,
                yi,
                xerr=[[mean_d - ci_lo], [ci_hi - mean_d]],
                fmt="D",
                color="#b22222",
                ecolor="#b22222",
                elinewidth=2.0,
                capsize=4,
                markersize=5.8,
                zorder=4,
            )
            ax2.text(
                text_x,
                yi,
                f"{mean_d:+.2f} m (dz={row['cohens_dz']:+.2f}, p={row['exact_sign_flip_p']:.4f})",
                va="center",
                ha="left",
                fontsize=8.0,
                color="#222222",
            )

        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([short_contrast_labels[ck] for ck, _ in CONTRASTS], fontsize=8.5)
        ax2.invert_yaxis()
        ax2.set_xlim(xmin_data - 0.08 * span, xmax_data + 0.92 * span)
        ax2.set_xlabel("Paired ΔRMSE (m)  [negative = lower error; 95% paired t-CI, df=4]")
        ax2.set_title(
            f"({chr(99 + col_i)}) Seed-paired 2×2 contrasts ({'MLP-GMM' if model == 'mlp_gmm' else 'PI-MDFML-R'})",
            fontweight="bold",
            fontsize=9.8,
            pad=8,
        )
        ax2.grid(axis="x", ls="--", alpha=0.35)

    fig.suptitle(
        "R2-3 Independent Reconstructed 2×2 Factorial Benchmark\nPrimary Endpoint: Outside Clusters / Complete Heads RMSE (n = 5 paired seeds)",
        fontsize=11.0,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.010,
        "Reconstructed radial benchmark (seeds 42, 123, 2024, 2025, 3407; 400 outside-cluster cases/seed; distinct from original F:-drive checkpoints).\n"
        "Blue points = individual seeds; red diamonds/bars = 5-seed mean & descriptive 95% paired t-CI. Exact two-sided sign-flip min p = 0.0625 (> 0.05).",
        ha="center",
        fontsize=8.0,
        color="#444444",
    )
    fig.tight_layout(rect=[0.01, 0.05, 0.99, 0.925], w_pad=2.2, h_pad=2.0)
    for ext in ("pdf", "png"):
        out_p = fig_dir / f"fig_r2_3_2x2_primary_rmse.{ext}"
        fig.savefig(out_p, dpi=300)
        saved_files.append(str(out_p))
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: Secondary Metrics (Outside / Complete: NLL, Cov50, Cov95, Vol95)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6), dpi=300)
    sec_specs = [
        ("nll_nat", "Symmetric Metric NLL (nat)", None, (17.5, 20.6)),
        ("cov50_pct", "50% Joint HPD Coverage (%)", 50.0, (0.0, 58.0)),
        ("cov95_pct", "95% Joint HPD Coverage (%)", 95.0, (75.0, 104.0)),
        ("vol95_1e8_m4", "95% Full-Space 4D Volume (10⁸ m⁴)", None, (0.0, 4.9)),
    ]
    arm_labels = ["T8 / 240d\n(B8 dates)", "T8 / 360d\n(Sparse-360)", "T12 / 240d\n(Dense-240)", "T12 / 360d\n(B12 dates)"]
    x = np.arange(len(C.ARM_ORDER))
    width = 0.34

    legend_handles = []
    legend_labels = []
    for idx_p, (mkey, ylabel, nominal_line, ylim_rng) in enumerate(sec_specs):
        ax = axes[idx_p // 2, idx_p % 2]
        for mi, (model, label, col) in enumerate(
            [("mlp_gmm", "MLP-GMM", "#2b8cbe"), ("pi_mdfml_r", "PI-MDFML-R (reconstructed)", "#e34a33")]
        ):
            means = [cell_idx[(model, "outside", "complete", a)][f"{mkey}_mean"] for a in C.ARM_ORDER]
            sds = [cell_idx[(model, "outside", "complete", a)][f"{mkey}_sd"] for a in C.ARM_ORDER]
            pos = x + (mi - 0.5) * width
            bars = ax.bar(pos, means, width=width, yerr=sds, capsize=3.5, color=col, alpha=0.88, label=label, edgecolor="#222222", lw=0.6)
            if idx_p == 0:
                legend_handles.append(bars)
                legend_labels.append(label)
        if nominal_line is not None:
            hline = ax.axhline(nominal_line, color="#222222", ls="--", lw=1.2)
            label_y = nominal_line + 0.02 * (ylim_rng[1] - ylim_rng[0]) if nominal_line < 60.0 else ylim_rng[1] - 0.08 * (ylim_rng[1] - ylim_rng[0])
            ax.text(
                3.48,
                label_y,
                f"Dashed line: Nominal {nominal_line:.0f}%",
                ha="right",
                va="bottom",
                fontsize=8.0,
                color="#222222",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
            )
        ax.set_xticks(x)
        ax.set_xticklabels(arm_labels)
        ax.set_ylim(*ylim_rng)
        ax.set_ylabel(ylabel)
        ax.set_title(f"({chr(97 + idx_p)}) {ylabel}", fontweight="bold", fontsize=10.0, pad=7)
        ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle(
        "R2-3 Reconstructed 2×2 Benchmark: Secondary Probabilistic Metrics\n(Outside Clusters / Complete Heads; 5-Seed Mean ± Sample SD)",
        fontsize=11.0,
        fontweight="bold",
        y=0.975,
    )
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.912),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=9.0,
    )
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.875], w_pad=2.0, h_pad=1.8)
    for ext in ("pdf", "png"):
        out_p = fig_dir / f"fig_r2_3_2x2_secondary_metrics.{ext}"
        fig.savefig(out_p, dpi=300)
        saved_files.append(str(out_p))
    plt.close(fig)

    return saved_files


def write_markdown_report(
    seed_rows: List[dict],
    four_cell_rows: List[dict],
    contrast_summary_rows: List[dict],
    audit: dict,
    fig_files: List[str],
) -> Path:
    cell_idx = {(r["model"], r["spatial_stratum"], r["head_mode"], r["arm"]): r for r in four_cell_rows}
    seed_idx = {(r["model"], r["spatial_stratum"], r["head_mode"], r["arm"], r["seed"]): r for r in seed_rows}
    con_idx = {(r["model"], r["spatial_stratum"], r["head_mode"], r["metric"], r["contrast"]): r for r in contrast_summary_rows}

    lines: List[str] = []
    lines.append("# R2-3 2×2 Observation-Count × Time-Horizon Reconstructed Benchmark Report")
    lines.append("")
    lines.append(f"- **Generated (local)**: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("- **Scope**: Reviewer 2 #3 ONLY (decoupling observation count $T \\in \\{8, 12\\}$ from monitoring horizon $D \\in \\{240, 360\\}$ days).")
    lines.append("- **Strict Provenance Boundary**: Self-contained independent reconstructed radial benchmark. `PI-MDFML-R` is reconstructed from Supplement Method S30, `models/pi_mdfml.py`, and `P0-1_独立复核结果.json` (876,257 trainable params; 696,303 NLL-connected params; all 20 submodules verified exact). It is **NOT** the historical F:-drive checkpoint and must **NEVER** be merged into original paper main tables. `MLP-GMM` (`FlatMixtureNet`) matches 376,587 params at $T=8$ and extends to 397,067 params at $T=12$ (+20,480 solely from 40 additional flattened concentration inputs entering the first linear layer).")
    lines.append("- **Statistical Power Note**: $n=5$ paired seeds (`42, 123, 2024, 2025, 3407`). Exact two-sided sign-flip test has minimum attainable $p = 2/32 = 0.0625 > 0.05$; therefore **no result is claimed to reach two-sided $p < 0.05$ significance**. Interpretation focuses on paired effect sizes, cross-seed SD, 95% paired $t$-intervals (df=4, descriptive), and seed directional agreement.")
    lines.append("")
    lines.append("## 1. Data & Evaluation Verification Audit")
    lines.append("")
    lines.append(f"- Per-case CSV files verified: **{audit['files_checked']} / 40** (`{audit['total_rows_checked']:,}` total evaluation rows; 0 schema/key/finiteness failures)")
    lines.append(f"- Zero-hit volume rows across all 256,000 rows: **{audit['zero_hit_rows_total']}**")
    lines.append(f"- Minimum importance-sampling ESS across all 256,000 rows: **{audit['min_ess_overall']:.1f}**")
    lines.append(f"- Maximum relative conditional MC SE across all 256,000 rows: **{audit['max_rel_se_overall']*100:.2f}%**")
    lines.append("")

    lines.append("## 2. Primary Endpoint: Outside Clusters / Complete Heads (4-Cell Mean ± 5-Seed SD)")
    lines.append("")
    lines.append("| Model | Arm | Dates (days) | RMSE (m) | NLL (nat) | Cov 50% (%) | Cov 95% (%) | Vol 50% ($10^8\\,\\mathrm{m}^4$) | Vol 95% ($10^8\\,\\mathrm{m}^4$) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for model in C.MODEL_ORDER:
        for arm in C.ARM_ORDER:
            r = cell_idx[(model, "outside", "complete", arm)]
            d_str = f"{C.ARMS[arm]['dates_days'][0]}..{C.ARMS[arm]['dates_days'][-1]} ({C.ARMS[arm]['n_obs']} pts)"
            lines.append(
                f"| `{model}` | `{arm}` | {d_str} | "
                f"{r['rmse_m_mean']:.2f} ± {r['rmse_m_sd']:.2f} | "
                f"{r['nll_nat_mean']:.3f} ± {r['nll_nat_sd']:.3f} | "
                f"{r['cov50_pct_mean']:.2f} ± {r['cov50_pct_sd']:.2f} | "
                f"{r['cov95_pct_mean']:.2f} ± {r['cov95_pct_sd']:.2f} | "
                f"{r['vol50_1e8_m4_mean']:.3f} ± {r['vol50_1e8_m4_sd']:.3f} | "
                f"{r['vol95_1e8_m4_mean']:.3f} ± {r['vol95_1e8_m4_sd']:.3f} |"
            )
    lines.append("")

    lines.append("## 3. Seed-Wise Primary Endpoint Raw Values (Outside Clusters / Complete Heads RMSE, m)")
    lines.append("")
    lines.append("| Model | Seed | T8_D240 | T8_D360 | T12_D240 | T12_D360 | Count Main (12-8) | Horizon Main (360-240) | Interaction | B12-B8 Diag |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model in C.MODEL_ORDER:
        for s in C.SEEDS:
            y1 = seed_idx[(model, "outside", "complete", "T8_D240", s)]["rmse_m"]
            y2 = seed_idx[(model, "outside", "complete", "T8_D360", s)]["rmse_m"]
            y3 = seed_idx[(model, "outside", "complete", "T12_D240", s)]["rmse_m"]
            y4 = seed_idx[(model, "outside", "complete", "T12_D360", s)]["rmse_m"]
            c_cnt = 0.5 * ((y3 - y1) + (y4 - y2))
            c_hor = 0.5 * ((y2 - y1) + (y4 - y3))
            c_int = (y4 - y2) - (y3 - y1)
            c_dia = y4 - y1
            lines.append(
                f"| `{model}` | {s} | {y1:.2f} | {y2:.2f} | {y3:.2f} | {y4:.2f} | "
                f"{c_cnt:+.2f} | {c_hor:+.2f} | {c_int:+.2f} | {c_dia:+.2f} |"
            )
    lines.append("")

    lines.append("## 4. Paired 2×2 Factorial Effects (Outside Clusters / Complete Heads)")
    lines.append("")
    lines.append("| Model | Metric | Contrast | Mean Δ ± SD | Cohen's $d_z$ | 95% Paired $t$-CI (df=4) | Exact Sign-Flip $p$ | Neg/Pos Seeds |")
    lines.append("|---|---|---|---:|---:|---|---:|---:|")
    for model in C.MODEL_ORDER:
        for mkey in ("rmse_m", "nll_nat", "cov50_pct", "cov95_pct", "vol50_1e8_m4", "vol95_1e8_m4"):
            for ckey, clabel in CONTRASTS:
                r = con_idx[(model, "outside", "complete", mkey, ckey)]
                lines.append(
                    f"| `{model}` | `{mkey}` | {clabel} | "
                    f"{r['mean_diff']:+.3f} ± {r['sd_diff']:.3f} | {r['cohens_dz']:+.2f} | "
                    f"[{r['ci95_low_t']:+.3f}, {r['ci95_high_t']:+.3f}] | "
                    f"{r['exact_sign_flip_p']:.4f} | {r['neg_pos_seeds']} |"
                )
    lines.append("")

    lines.append("## 5. Secondary Regimes (RMSE & NLL 4-Cell Summary)")
    lines.append("")
    lines.append("| Model | Regime | T8_D240 RMSE / NLL | T8_D360 RMSE / NLL | T12_D240 RMSE / NLL | T12_D360 RMSE / NLL |")
    lines.append("|---|---|---|---|---|---|")
    for model in C.MODEL_ORDER:
        for stratum, head in (("outside", "missing"), ("inside", "complete"), ("inside", "missing")):
            cells = []
            for arm in C.ARM_ORDER:
                r = cell_idx[(model, stratum, head, arm)]
                cells.append(f"{r['rmse_m_mean']:.2f}±{r['rmse_m_sd']:.2f} / {r['nll_nat_mean']:.3f}")
            lines.append(f"| `{model}` | {stratum}/{head} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## 6. Generated Figures")
    lines.append("")
    for fp in fig_files:
        lines.append(f"- `{fp}`")

    report_path = OUTPUT_ROOT / "summaries" / "R2_3_2x2_Summary_Report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> int:
    global OUTPUT_ROOT
    parser = argparse.ArgumentParser(description="Verify all 40 per-case CSVs and generate summary report & plots")
    parser.add_argument("--root", "--out-dir", dest="root", type=Path, default=SCRIPT_DIR.parent, help="Experiment directory containing per_case/")
    args = parser.parse_args()
    OUTPUT_ROOT = args.root.resolve()
    print(f"=== [1/4] Reading & verifying all 40 per-case CSVs under {OUTPUT_ROOT} ===", flush=True)
    seed_rows, audit = load_and_verify_per_case()
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)

    print("\n=== [2/4] Computing 4-cell summaries & 2x2 factorial effects ===", flush=True)
    four_cell_rows, contrast_by_seed_rows, contrast_summary_rows = compute_summaries(seed_rows)

    sum_dir = OUTPUT_ROOT / "summaries"
    C.atomic_write_csv(sum_dir / "per_seed_summary.csv", seed_rows)
    C.atomic_write_csv(sum_dir / "four_cell_summary.csv", four_cell_rows)
    C.atomic_write_csv(sum_dir / "factorial_effects_by_seed.csv", contrast_by_seed_rows)
    C.atomic_write_csv(sum_dir / "factorial_effects_summary.csv", contrast_summary_rows)
    C.atomic_write_json(sum_dir / "verification_audit.json", audit)

    print("\n=== [3/4] Generating figures ===", flush=True)
    fig_files = make_figures(seed_rows, four_cell_rows, contrast_summary_rows)
    for fp in fig_files:
        print(f"  [FIG] {fp}", flush=True)

    print("\n=== [4/4] Writing Markdown Summary Report ===", flush=True)
    report_path = write_markdown_report(seed_rows, four_cell_rows, contrast_summary_rows, audit, fig_files)
    print(f"  [REPORT] {report_path}", flush=True)

    # Refresh input_hashes.json to include all scripts and datasets
    hashes_path = OUTPUT_ROOT / "input_hashes.json"
    hashes = json.loads(hashes_path.read_text(encoding="utf-8")) if hashes_path.is_file() else {}
    for py_file in sorted(SCRIPT_DIR.glob("*.py")):
        hashes[f"script:{py_file.name}"] = {
            "path": str(py_file),
            "size_bytes": py_file.stat().st_size,
            "sha256": C.sha256_file(py_file),
        }
    for pf in ("protocol_freeze.json", "preflight_and_smoke_report.json"):
        p = OUTPUT_ROOT / pf
        if p.is_file():
            hashes[f"config:{pf}"] = {"path": str(p), "size_bytes": p.stat().st_size, "sha256": C.sha256_file(p)}
    for dp in sorted((OUTPUT_ROOT / "data").glob("paired_2x2_seed_*.npz")):
        hashes[f"data:{dp.name}"] = {"path": str(dp), "size_bytes": dp.stat().st_size, "sha256": C.sha256_file(dp)}
    C.atomic_write_json(hashes_path, hashes)
    print("=== SUMMARIZATION & PLOTTING COMPLETE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
