# -*- coding: utf-8 -*-
"""Expanded 2x2 statistical tables (all 8 paired contrasts + 4-level inside/outside
complete/missing summaries) and journal-grade 4-panel Fig. S14.

Strictly read-only on per_case/*.csv (ZERO retraining, ZERO parameter changes).
Outputs written inside outputs/R2_3_2x2_reconstruction/summaries & figures.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import r2_3_common as C

ALL_EIGHT_CONTRASTS: List[Tuple[str, str]] = [
    ("simple_count_at_240d", "Fixed 240 d: 12 - 8 obs (T12_D240 - T8_D240)"),
    ("simple_count_at_360d", "Fixed 360 d: 12 - 8 obs (T12_D360 - T8_D360)"),
    ("simple_horizon_at_8obs", "Fixed 8 obs: 360 - 240 d (T8_D360 - T8_D240)"),
    ("simple_horizon_at_12obs", "Fixed 12 obs: 360 - 240 d (T12_D360 - T12_D240)"),
    ("count_main_12_minus_8", "Observation-count main effect (12 - 8)"),
    ("horizon_main_360_minus_240", "Monitoring-horizon main effect (360 - 240 d)"),
    ("interaction", "Count x Horizon interaction"),
    ("b12_minus_b8_diagonal", "Diagonal B12 - B8 (T12_D360 - T8_D240)"),
]

METRICS = [
    ("rmse_m", "RMSE (m)"),
    ("nll_nat", "Symmetric NLL (nat)"),
    ("cov50_pct", "50% HPD Coverage (%)"),
    ("cov80_pct", "80% HPD Coverage (%)"),
    ("cov90_pct", "90% HPD Coverage (%)"),
    ("cov95_pct", "95% HPD Coverage (%)"),
    ("vol50_1e8_m4", "50% Full-Space Volume (10^8 m^4)"),
    ("vol95_1e8_m4", "95% Full-Space Volume (10^8 m^4)"),
]


def load_per_seed_verified() -> List[dict]:
    """Recompute per-seed metrics directly from all 40 verified per-case CSVs."""
    from collections import defaultdict

    per_case_dir = OUTPUT_ROOT / "per_case"
    seed_rows: List[dict] = []
    for model in C.MODEL_ORDER:
        for arm in C.ARM_ORDER:
            for seed in C.SEEDS:
                p = per_case_dir / f"{model}_{arm}_seed_{seed}_per_case.csv"
                groups = defaultdict(list)
                with p.open("r", encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        key = (row["spatial_stratum"], row["head_mode"], round(float(row["alpha"]), 2))
                        groups[key].append(
                            (
                                float(row["point_rmse_squared_m2"]),
                                float(row["nll_m_nat"]),
                                row["target_covered"] == "True",
                                float(row["volume_m4"]),
                            )
                        )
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
                                "rmse_m": float(math.sqrt(np.mean([x[0] for x in g50]))),
                                "nll_nat": float(np.mean([x[1] for x in g50])),
                                "cov50_pct": float(np.mean([x[2] for x in g50])) * 100.0,
                                "cov80_pct": float(np.mean([x[2] for x in g80])) * 100.0,
                                "cov90_pct": float(np.mean([x[2] for x in g90])) * 100.0,
                                "cov95_pct": float(np.mean([x[2] for x in g95])) * 100.0,
                                "vol50_1e8_m4": float(np.mean([x[3] for x in g50])) / 1e8,
                                "vol80_1e8_m4": float(np.mean([x[3] for x in g80])) / 1e8,
                                "vol90_1e8_m4": float(np.mean([x[3] for x in g90])) / 1e8,
                                "vol95_1e8_m4": float(np.mean([x[3] for x in g95])) / 1e8,
                            }
                        )
    return seed_rows


def compute_expanded_contrasts(seed_rows: List[dict]) -> Tuple[List[dict], List[dict], List[dict]]:
    idx = {(r["model"], r["spatial_stratum"], r["head_mode"], r["arm"], r["seed"]): r for r in seed_rows}
    t_crit = float(stats.t.ppf(0.975, df=len(C.SEEDS) - 1))  # 2.776445

    cell_rows: List[dict] = []
    contrast_rows: List[dict] = []
    spatial_gap_rows: List[dict] = []

    for model in C.MODEL_ORDER:
        for stratum in ("outside", "inside"):
            for head in ("complete", "missing"):
                for arm in C.ARM_ORDER:
                    rec = {
                        "model": model,
                        "spatial_stratum": stratum,
                        "head_mode": head,
                        "arm": arm,
                        "n_obs": int(C.ARMS[arm]["n_obs"]),
                        "horizon_days": int(C.ARMS[arm]["horizon_days"]),
                        "n_seeds": len(C.SEEDS),
                    }
                    for mk, _ in METRICS:
                        vals = np.array([idx[(model, stratum, head, arm, s)][mk] for s in C.SEEDS], dtype=np.float64)
                        rec[f"{mk}_mean"] = float(vals.mean())
                        rec[f"{mk}_sd"] = float(vals.std(ddof=1))
                    cell_rows.append(rec)

                for mk, mlbl in METRICS:
                    by_c: Dict[str, List[float]] = {ck: [] for ck, _ in ALL_EIGHT_CONTRASTS}
                    for s in C.SEEDS:
                        y8_240 = idx[(model, stratum, head, "T8_D240", s)][mk]
                        y8_360 = idx[(model, stratum, head, "T8_D360", s)][mk]
                        y12_240 = idx[(model, stratum, head, "T12_D240", s)][mk]
                        y12_360 = idx[(model, stratum, head, "T12_D360", s)][mk]

                        by_c["simple_count_at_240d"].append(y12_240 - y8_240)
                        by_c["simple_count_at_360d"].append(y12_360 - y8_360)
                        by_c["simple_horizon_at_8obs"].append(y8_360 - y8_240)
                        by_c["simple_horizon_at_12obs"].append(y12_360 - y12_240)
                        by_c["count_main_12_minus_8"].append(0.5 * ((y12_240 - y8_240) + (y12_360 - y8_360)))
                        by_c["horizon_main_360_minus_240"].append(0.5 * ((y8_360 - y8_240) + (y12_360 - y12_240)))
                        by_c["interaction"].append((y12_360 - y8_360) - (y12_240 - y8_240))
                        by_c["b12_minus_b8_diagonal"].append(y12_360 - y8_240)

                    for ck, clbl in ALL_EIGHT_CONTRASTS:
                        arr = np.asarray(by_c[ck], dtype=np.float64)
                        mean_d = float(arr.mean())
                        sd_d = float(arr.std(ddof=1))
                        se_d = sd_d / math.sqrt(len(arr))
                        ci_lo = mean_d - t_crit * se_d
                        ci_hi = mean_d + t_crit * se_d
                        dz = (mean_d / sd_d) if sd_d > 0 else float("nan")
                        p_ex = C.exact_sign_flip_p_value(arr)
                        n_neg = int(np.sum(arr < 0))
                        n_pos = int(np.sum(arr > 0))
                        n_zero = int(np.sum(arr == 0))
                        contrast_rows.append(
                            {
                                "model": model,
                                "spatial_stratum": stratum,
                                "head_mode": head,
                                "metric": mk,
                                "metric_label": mlbl,
                                "contrast": ck,
                                "contrast_label": clbl,
                                "n_seeds": len(arr),
                                "mean_diff": mean_d,
                                "sd_diff": sd_d,
                                "cohens_dz": dz,
                                "ci95_low_t": ci_lo,
                                "ci95_high_t": ci_hi,
                                "exact_sign_flip_p": p_ex,
                                "neg_pos_zero_seeds": f"{n_neg}/{n_pos}" if n_zero == 0 else f"{n_neg}/{n_pos} (0:{n_zero})",
                                "seed_42": float(arr[0]),
                                "seed_123": float(arr[1]),
                                "seed_2024": float(arr[2]),
                                "seed_2025": float(arr[3]),
                                "seed_3407": float(arr[4]),
                            }
                        )

        # Exploratory inside-minus-outside 50% coverage contrast per arm & head mode
        for head in ("complete", "missing"):
            for arm in C.ARM_ORDER:
                out_vals = np.array([idx[(model, "outside", head, arm, s)]["cov50_pct"] for s in C.SEEDS], dtype=np.float64)
                in_vals = np.array([idx[(model, "inside", head, arm, s)]["cov50_pct"] for s in C.SEEDS], dtype=np.float64)
                gaps = in_vals - out_vals
                mean_g = float(gaps.mean())
                sd_g = float(gaps.std(ddof=1))
                se_g = sd_g / math.sqrt(len(gaps))
                spatial_gap_rows.append(
                    {
                        "model": model,
                        "head_mode": head,
                        "arm": arm,
                        "outside_cov50_mean": float(out_vals.mean()),
                        "outside_cov50_sd": float(out_vals.std(ddof=1)),
                        "outside_all_below_50": bool(np.all(out_vals < 50.0)),
                        "inside_cov50_mean": float(in_vals.mean()),
                        "inside_cov50_sd": float(in_vals.std(ddof=1)),
                        "inside_all_above_50": bool(np.all(in_vals > 50.0)),
                        "gap_in_minus_out_pp_mean": mean_g,
                        "gap_in_minus_out_pp_sd": sd_g,
                        "gap_ci95_low_t": mean_g - t_crit * se_g,
                        "gap_ci95_high_t": mean_g + t_crit * se_g,
                        "gap_cohens_dz": float(mean_g / sd_g) if sd_g > 0 else float("nan"),
                        "gap_exact_sign_flip_p": C.exact_sign_flip_p_value(gaps),
                        "seeds_in_gt_out": f"{int(np.sum(gaps > 0))}/{len(gaps)}",
                    }
                )
    return cell_rows, contrast_rows, spatial_gap_rows


def make_journal_fig_s14(seed_rows: List[dict], cell_rows: List[dict]) -> List[Path]:
    """Generate clean, journal-style 4-panel Fig. S14 (PDF, SVG, 300-DPI PNG).

    (a) MLP-GMM outside/complete RMSE interaction plot
    (b) PI-MDFML-R outside/complete RMSE interaction plot (shared y-axis with (a))
    (c) MLP-GMM outside vs. inside nominal 50% joint coverage (complete heads)
    (d) PI-MDFML-R outside vs. inside nominal 50% joint coverage (shared y-axis with (c))
    Zero internal working labels (no R2-3, no F:, no internal audit text).
    """
    fig_dir = OUTPUT_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.2,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    seed_idx = {(r["model"], r["spatial_stratum"], r["head_mode"], r["arm"], r["seed"]): r for r in seed_rows}
    cell_idx = {(r["model"], r["spatial_stratum"], r["head_mode"], r["arm"]): r for r in cell_rows}

    # Okabe-Ito colorblind-safe palette
    c_blue = "#0072B2"
    c_vermilion = "#D55E00"
    c_teal = "#009E73"
    c_purple = "#CC79A7"

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), dpi=300)

    # ------------------------------------------------------------------
    # Top row (a, b): Outside / Complete RMSE 2x2 interaction (shared y)
    # ------------------------------------------------------------------
    rmse_ylim = (39.5, 59.5)
    top_specs = [
        (0, "mlp_gmm", "(a) MLP-GMM: localisation RMSE"),
        (1, "pi_mdfml_r", "(b) PI-MDFML-R (reconstructed): localisation RMSE"),
    ]
    for col_i, model, title in top_specs:
        ax = axes[0, col_i]
        for h_days, col, marker, arm8, arm12 in [
            (240, c_blue, "o", "T8_D240", "T12_D240"),
            (360, c_vermilion, "s", "T8_D360", "T12_D360"),
        ]:
            offset = -0.04 if h_days == 240 else 0.04
            for s in C.SEEDS:
                y8 = seed_idx[(model, "outside", "complete", arm8, s)]["rmse_m"]
                y12 = seed_idx[(model, "outside", "complete", arm12, s)]["rmse_m"]
                ax.plot([0 + offset, 1 + offset], [y8, y12], color=col, alpha=0.25, lw=1.0, zorder=1)
                ax.scatter([0 + offset, 1 + offset], [y8, y12], color=col, alpha=0.45, s=18, zorder=2)

            m8 = cell_idx[(model, "outside", "complete", arm8)]["rmse_m_mean"]
            sd8 = cell_idx[(model, "outside", "complete", arm8)]["rmse_m_sd"]
            m12 = cell_idx[(model, "outside", "complete", arm12)]["rmse_m_mean"]
            sd12 = cell_idx[(model, "outside", "complete", arm12)]["rmse_m_sd"]
            ax.errorbar(
                [0 + offset, 1 + offset],
                [m8, m12],
                yerr=[sd8, sd12],
                color=col,
                marker=marker,
                markersize=6.5,
                lw=2.2,
                capsize=4,
                label=f"{h_days}-day horizon (mean ± SD)",
                zorder=4,
            )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["8 observations\n(T = 8)", "12 observations\n(T = 12)"])
        ax.set_xlim(-0.32, 1.32)
        ax.set_ylim(*rmse_ylim)
        if col_i == 0:
            ax.set_ylabel("Outside-cluster / complete-head RMSE (m)")
        ax.set_title(title, fontweight="bold", pad=8)
        ax.grid(axis="y", ls="--", alpha=0.35)
        ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cccccc", loc="upper right")

    # ------------------------------------------------------------------
    # Bottom row (c, d): Outside vs. Inside 50% joint coverage (shared y)
    # ------------------------------------------------------------------
    cov_ylim = (15.0, 102.0)
    arm_x = np.arange(len(C.ARM_ORDER))
    arm_xlabels = ["8 obs\n240 d", "8 obs\n360 d", "12 obs\n240 d", "12 obs\n360 d"]
    bot_specs = [
        (0, "mlp_gmm", "(c) MLP-GMM: nominal 50% joint coverage"),
        (1, "pi_mdfml_r", "(d) PI-MDFML-R (reconstructed): nominal 50% joint coverage"),
    ]
    for col_i, model, title in bot_specs:
        ax = axes[1, col_i]
        ax.axhline(50.0, color="#222222", ls="--", lw=1.25, zorder=1, label="Nominal 50%")

        for stratum, col, marker, off, lbl in [
            ("inside", c_teal, "^", -0.09, "Inside clusters (mean ± SD)"),
            ("outside", c_purple, "o", +0.09, "Outside clusters (mean ± SD)"),
        ]:
            # Individual seed markers connected across schedules
            for s in C.SEEDS:
                ys = [seed_idx[(model, stratum, "complete", arm, s)]["cov50_pct"] for arm in C.ARM_ORDER]
                ax.plot(arm_x + off, ys, color=col, alpha=0.22, lw=0.9, zorder=2)
                ax.scatter(arm_x + off, ys, color=col, alpha=0.45, s=16, zorder=3)

            means = [cell_idx[(model, stratum, "complete", arm)]["cov50_pct_mean"] for arm in C.ARM_ORDER]
            sds = [cell_idx[(model, stratum, "complete", arm)]["cov50_pct_sd"] for arm in C.ARM_ORDER]
            ax.errorbar(
                arm_x + off,
                means,
                yerr=sds,
                color=col,
                marker=marker,
                markersize=6.2,
                lw=2.1,
                capsize=3.8,
                label=lbl,
                zorder=5,
            )

        ax.set_xticks(arm_x)
        ax.set_xticklabels(arm_xlabels)
        ax.set_xlim(-0.45, 3.45)
        ax.set_ylim(*cov_ylim)
        if col_i == 0:
            ax.set_ylabel("Empirical 50% joint coverage (%)")
        ax.set_xlabel("Uniform observation schedule")
        ax.set_title(title, fontweight="bold", pad=8)
        ax.grid(axis="y", ls="--", alpha=0.35)
        ax.legend(
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            edgecolor="#cccccc",
            loc="upper right" if col_i == 0 else "center right",
            bbox_to_anchor=(0.99, 0.99) if col_i == 0 else (0.99, 0.56),
            fontsize=8.2,
        )

    fig.tight_layout(w_pad=2.2, h_pad=2.2)

    out_paths: List[Path] = []
    for ext in ("pdf", "svg", "png"):
        out_p = fig_dir / f"fig_S14_2x2_schedule_sensitivity.{ext}"
        fig.savefig(out_p, dpi=300)
        out_paths.append(out_p)
    plt.close(fig)
    return out_paths


def main() -> int:
    seed_rows = load_per_seed_verified()
    cell_rows, contrast_rows, spatial_gap_rows = compute_expanded_contrasts(seed_rows)

    sum_dir = OUTPUT_ROOT / "summaries"
    C.atomic_write_csv(sum_dir / "four_cell_all_regimes_4level.csv", cell_rows)
    C.atomic_write_csv(sum_dir / "paired_contrasts_all_8_summary.csv", contrast_rows)
    C.atomic_write_csv(sum_dir / "exploratory_spatial_cov50_gap.csv", spatial_gap_rows)

    figs = make_journal_fig_s14(seed_rows, cell_rows)

    # Print key verification numbers to stdout for exact audit
    print("=== PRIMARY ENDPOINT (OUTSIDE / COMPLETE RMSE): ALL 8 CONTRASTS ===")
    for r in contrast_rows:
        if r["spatial_stratum"] == "outside" and r["head_mode"] == "complete" and r["metric"] == "rmse_m":
            print(
                f"{r['model']:10s} | {r['contrast']:26s} | {r['mean_diff']:+7.3f} +/- {r['sd_diff']:.3f} m | "
                f"dz={r['cohens_dz']:+6.2f} | 95%CI=[{r['ci95_low_t']:+7.3f}, {r['ci95_high_t']:+7.3f}] | "
                f"p={r['exact_sign_flip_p']:.4f} | neg/pos={r['neg_pos_zero_seeds']}"
            )

    print("\n=== EXPLORATORY SPATIAL 50% COVERAGE GAP (COMPLETE HEADS) ===")
    for r in spatial_gap_rows:
        if r["head_mode"] == "complete":
            print(
                f"{r['model']:10s} | {r['arm']:8s} | Out={r['outside_cov50_mean']:5.2f}+/-{r['outside_cov50_sd']:.2f}% "
                f"(all<50={r['outside_all_below_50']}) | In={r['inside_cov50_mean']:5.2f}+/-{r['inside_cov50_sd']:.2f}% "
                f"(all>50={r['inside_all_above_50']}) | Gap={r['gap_in_minus_out_pp_mean']:+6.2f}+/-{r['gap_in_minus_out_pp_sd']:.2f} pp"
            )

    print("\n=== EXPLORATORY SPATIAL 50% COVERAGE GAP (MISSING HEADS) ===")
    for r in spatial_gap_rows:
        if r["head_mode"] == "missing":
            print(
                f"{r['model']:10s} | {r['arm']:8s} | Out={r['outside_cov50_mean']:5.2f}+/-{r['outside_cov50_sd']:.2f}% "
                f"| In={r['inside_cov50_mean']:5.2f}+/-{r['inside_cov50_sd']:.2f}% "
                f"| Gap={r['gap_in_minus_out_pp_mean']:+6.2f}+/-{r['gap_in_minus_out_pp_sd']:.2f} pp"
            )

    print("\n=== FULL 4-LEVEL SUMMARY (OUTSIDE & INSIDE, COMPLETE & MISSING) ===")
    for r in cell_rows:
        print(
            f"{r['model']:10s} | {r['spatial_stratum']:7s}/{r['head_mode']:8s} | {r['arm']:8s} | "
            f"RMSE={r['rmse_m_mean']:5.2f}+/-{r['rmse_m_sd']:.2f} | NLL={r['nll_nat_mean']:6.3f}+/-{r['nll_nat_sd']:.3f} | "
            f"C50/80/90/95={r['cov50_pct_mean']:5.2f}/{r['cov80_pct_mean']:5.2f}/{r['cov90_pct_mean']:5.2f}/{r['cov95_pct_mean']:5.2f} | "
            f"V50/95={r['vol50_1e8_m4_mean']:.3f}/{r['vol95_1e8_m4_mean']:.3f}"
        )

    print("\n=== SAVED FIGURES ===")
    for p in figs:
        print(f"  {p} ({p.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
