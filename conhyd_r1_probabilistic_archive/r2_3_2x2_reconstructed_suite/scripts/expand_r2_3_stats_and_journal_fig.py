# -*- coding: utf-8 -*-
"""Expanded 2x2 statistical tables (all 8 paired contrasts + 4-level inside/outside
complete/missing summaries) and journal-grade 4-panel Fig. S14.

Strictly read-only on input per_case/*.csv (or archived summaries/per_seed_summary.csv
when raw per-case CSVs are not present). Writes all outputs strictly under --out-dir
(defaulting to --root).
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
SUITE_ROOT = SCRIPT_DIR.parent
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


def load_per_seed_from_per_case(root: Path) -> Tuple[List[dict], List[int]]:
    """Recompute per-seed metrics directly from <root>/per_case/*.csv."""
    per_case_dir = root / "per_case"
    available_csvs = sorted(per_case_dir.glob("*_per_case.csv"))
    if not available_csvs:
        raise FileNotFoundError(f"No *_per_case.csv files found in {per_case_dir}")

    # Discover seeds present across ALL 2 models x 4 arms
    discovered_seeds = sorted(
        {
            int(p.stem.split("_seed_")[1].split("_per_case")[0])
            for p in available_csvs
            if "_seed_" in p.stem
        }
    )
    seed_rows: List[dict] = []
    for model in C.MODEL_ORDER:
        for arm in C.ARM_ORDER:
            for seed in discovered_seeds:
                p = per_case_dir / f"{model}_{arm}_seed_{seed}_per_case.csv"
                if not p.is_file():
                    raise FileNotFoundError(f"Incomplete per_case set; missing {p}")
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
    return seed_rows, discovered_seeds


def load_per_seed_from_csv(csv_path: Path) -> Tuple[List[dict], List[int]]:
    """Load archived per_seed_summary.csv directly for read-only verification of Tables S51-S53 and Fig. S14."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"per_seed_summary.csv not found: {csv_path}")
    seed_rows: List[dict] = []
    seeds_seen = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            s = int(row["seed"])
            seeds_seen.add(s)
            seed_rows.append(
                {
                    "model": row["model"],
                    "arm": row["arm"],
                    "n_obs": int(row["n_obs"]),
                    "horizon_days": int(row["horizon_days"]),
                    "seed": s,
                    "spatial_stratum": row["spatial_stratum"],
                    "head_mode": row["head_mode"],
                    "n_cases": int(row["n_cases"]),
                    "rmse_m": float(row["rmse_m"]),
                    "nll_nat": float(row["nll_nat"]),
                    "cov50_pct": float(row["cov50_pct"]),
                    "cov80_pct": float(row["cov80_pct"]),
                    "cov90_pct": float(row["cov90_pct"]),
                    "cov95_pct": float(row["cov95_pct"]),
                    "vol50_1e8_m4": float(row["vol50_1e8_m4"]),
                    "vol80_1e8_m4": float(row["vol80_1e8_m4"]),
                    "vol90_1e8_m4": float(row["vol90_1e8_m4"]),
                    "vol95_1e8_m4": float(row["vol95_1e8_m4"]),
                }
            )
    return seed_rows, sorted(seeds_seen)


def compute_expanded_contrasts(
    seed_rows: List[dict],
    seeds: Sequence[int],
) -> Tuple[List[dict], List[dict], List[dict]]:
    idx = {(r["model"], r["spatial_stratum"], r["head_mode"], r["arm"], r["seed"]): r for r in seed_rows}
    n_s = len(seeds)
    t_crit = float(stats.t.ppf(0.975, df=n_s - 1)) if n_s >= 2 else float("nan")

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
                        "n_seeds": n_s,
                    }
                    for mk, _ in METRICS:
                        vals = np.array([idx[(model, stratum, head, arm, s)][mk] for s in seeds], dtype=np.float64)
                        rec[f"{mk}_mean"] = float(vals.mean())
                        rec[f"{mk}_sd"] = float(vals.std(ddof=1)) if n_s >= 2 else 0.0
                    cell_rows.append(rec)

                for mk, mlbl in METRICS:
                    by_c: Dict[str, List[float]] = {ck: [] for ck, _ in ALL_EIGHT_CONTRASTS}
                    for s in seeds:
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
                        sd_d = float(arr.std(ddof=1)) if n_s >= 2 else float("nan")
                        se_d = (sd_d / math.sqrt(n_s)) if n_s >= 2 else float("nan")
                        ci_lo = (mean_d - t_crit * se_d) if n_s >= 2 else float("nan")
                        ci_hi = (mean_d + t_crit * se_d) if n_s >= 2 else float("nan")
                        dz = (mean_d / sd_d) if (n_s >= 2 and sd_d > 0) else float("nan")
                        p_ex = C.exact_sign_flip_p_value(arr)
                        n_neg = int(np.sum(arr < 0))
                        n_pos = int(np.sum(arr > 0))
                        n_zero = int(np.sum(arr == 0))
                        row_d = {
                            "model": model,
                            "spatial_stratum": stratum,
                            "head_mode": head,
                            "metric": mk,
                            "metric_label": mlbl,
                            "contrast": ck,
                            "contrast_label": clbl,
                            "n_seeds": n_s,
                            "mean_diff": mean_d,
                            "sd_diff": sd_d,
                            "cohens_dz": dz,
                            "ci95_low_t": ci_lo,
                            "ci95_high_t": ci_hi,
                            "exact_sign_flip_p": p_ex,
                            "neg_pos_zero_seeds": f"{n_neg}/{n_pos}" if n_zero == 0 else f"{n_neg}/{n_pos} (0:{n_zero})",
                        }
                        for si, sv in zip(seeds, arr):
                            row_d[f"seed_{si}"] = float(sv)
                        contrast_rows.append(row_d)

        for head in ("complete", "missing"):
            for arm in C.ARM_ORDER:
                out_vals = np.array([idx[(model, "outside", head, arm, s)]["cov50_pct"] for s in seeds], dtype=np.float64)
                in_vals = np.array([idx[(model, "inside", head, arm, s)]["cov50_pct"] for s in seeds], dtype=np.float64)
                gaps = in_vals - out_vals
                mean_g = float(gaps.mean())
                sd_g = float(gaps.std(ddof=1)) if n_s >= 2 else float("nan")
                se_g = (sd_g / math.sqrt(n_s)) if n_s >= 2 else float("nan")
                spatial_gap_rows.append(
                    {
                        "model": model,
                        "head_mode": head,
                        "arm": arm,
                        "n_seeds": n_s,
                        "outside_cov50_mean": float(out_vals.mean()),
                        "outside_cov50_sd": float(out_vals.std(ddof=1)) if n_s >= 2 else 0.0,
                        "outside_cov50_min": float(out_vals.min()),
                        "outside_cov50_max": float(out_vals.max()),
                        "outside_all_below_50": bool(np.all(out_vals < 50.0)),
                        "inside_cov50_mean": float(in_vals.mean()),
                        "inside_cov50_sd": float(in_vals.std(ddof=1)) if n_s >= 2 else 0.0,
                        "inside_cov50_min": float(in_vals.min()),
                        "inside_cov50_max": float(in_vals.max()),
                        "inside_all_above_50": bool(np.all(in_vals > 50.0)),
                        "gap_in_minus_out_pp_mean": mean_g,
                        "gap_in_minus_out_pp_sd": sd_g,
                        "gap_ci95_low_t": (mean_g - t_crit * se_g) if n_s >= 2 else float("nan"),
                        "gap_ci95_high_t": (mean_g + t_crit * se_g) if n_s >= 2 else float("nan"),
                        "gap_cohens_dz": float(mean_g / sd_g) if (n_s >= 2 and sd_g > 0) else float("nan"),
                        "gap_exact_sign_flip_p": C.exact_sign_flip_p_value(gaps),
                        "seeds_in_gt_out": f"{int(np.sum(gaps > 0))}/{len(gaps)}",
                    }
                )
    return cell_rows, contrast_rows, spatial_gap_rows


def make_journal_fig_s14(
    out_dir: Path,
    seed_rows: List[dict],
    cell_rows: List[dict],
    seeds: Sequence[int],
) -> List[Path]:
    """Generate clean, journal-style 4-panel Fig. S14 (PDF, SVG, 300-DPI PNG) inside out_dir/figures/."""
    fig_dir = out_dir / "figures"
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

    c_blue = "#0072B2"
    c_vermilion = "#D55E00"
    c_teal = "#009E73"
    c_purple = "#CC79A7"

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), dpi=300)

    all_rmses = [seed_idx[(m, "outside", "complete", a, s)]["rmse_m"] for m in C.MODEL_ORDER for a in C.ARM_ORDER for s in seeds]
    rmse_ylim = (39.5, 59.5) if (min(all_rmses) >= 39.5 and max(all_rmses) <= 59.5) else (min(all_rmses) - 3.0, max(all_rmses) + 5.0)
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
            for s in seeds:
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
                yerr=[sd8, sd12] if len(seeds) >= 2 else None,
                color=col,
                marker=marker,
                markersize=6.5,
                lw=2.2,
                capsize=4,
                label=f"{h_days}-day horizon (mean ± SD)" if len(seeds) >= 2 else f"{h_days}-day horizon",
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

    cov_ylim = (0.0, 105.0) if len(seeds) < 2 else (15.0, 102.0)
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
            ("inside", c_teal, "^", -0.09, "Inside clusters (mean ± SD)" if len(seeds) >= 2 else "Inside clusters"),
            ("outside", c_purple, "o", +0.09, "Outside clusters (mean ± SD)" if len(seeds) >= 2 else "Outside clusters"),
        ]:
            for s in seeds:
                ys = [seed_idx[(model, stratum, "complete", arm, s)]["cov50_pct"] for arm in C.ARM_ORDER]
                ax.plot(arm_x + off, ys, color=col, alpha=0.22, lw=0.9, zorder=2)
                ax.scatter(arm_x + off, ys, color=col, alpha=0.45, s=16, zorder=3)

            means = [cell_idx[(model, stratum, "complete", arm)]["cov50_pct_mean"] for arm in C.ARM_ORDER]
            sds = [cell_idx[(model, stratum, "complete", arm)]["cov50_pct_sd"] for arm in C.ARM_ORDER]
            ax.errorbar(
                arm_x + off,
                means,
                yerr=sds if len(seeds) >= 2 else None,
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
    parser = argparse.ArgumentParser(description="Compute expanded 2x2 statistics and generate 4-panel Fig. S14")
    parser.add_argument("--root", type=Path, default=SUITE_ROOT, help="Input experiment directory containing per_case/ or summaries/per_seed_summary.csv")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for summaries/ and figures/ (defaults to --root)")
    parser.add_argument("--from-per-seed-csv", type=Path, default=None, help="Optional explicit path to archived per_seed_summary.csv when raw per_case/*.csv files are absent")
    args = parser.parse_args()

    root = args.root.resolve()
    out_dir = (args.out_dir if args.out_dir is not None else root).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    per_case_dir = root / "per_case"
    archived_csv = args.from_per_seed_csv if args.from_per_seed_csv is not None else (root / "summaries" / "per_seed_summary.csv")

    if args.from_per_seed_csv is not None:
        print(f"[MODE] Loading explicit archived per-seed CSV: {archived_csv}", flush=True)
        seed_rows, seeds = load_per_seed_from_csv(archived_csv)
    elif per_case_dir.is_dir() and any(per_case_dir.glob("*_per_case.csv")):
        print(f"[MODE] Recomputing from raw per_case/*.csv under: {per_case_dir}", flush=True)
        seed_rows, seeds = load_per_seed_from_per_case(root)
    elif archived_csv.is_file():
        print(f"[MODE] Raw per_case/*.csv not present; recomputing Tables S51-S53 & Fig. S14 from archived: {archived_csv}", flush=True)
        seed_rows, seeds = load_per_seed_from_csv(archived_csv)
    else:
        raise FileNotFoundError(
            f"Neither {per_case_dir}/*_per_case.csv nor {archived_csv} found. "
            "Run run_r2_3_full.py --out-dir <root> first or pass --from-per-seed-csv."
        )

    cell_rows, contrast_rows, spatial_gap_rows = compute_expanded_contrasts(seed_rows, seeds)

    sum_dir = out_dir / "summaries"
    sum_dir.mkdir(parents=True, exist_ok=True)
    C.atomic_write_csv(sum_dir / "per_seed_summary.csv", seed_rows)
    C.atomic_write_csv(sum_dir / "four_cell_all_regimes_4level.csv", cell_rows)
    C.atomic_write_csv(sum_dir / "paired_contrasts_all_8_summary.csv", contrast_rows)
    C.atomic_write_csv(sum_dir / "exploratory_spatial_cov50_gap.csv", spatial_gap_rows)

    figs = make_journal_fig_s14(out_dir, seed_rows, cell_rows, seeds)

    print(f"=== COMPLETED (seeds={seeds}, n_seeds={len(seeds)}, out_dir={out_dir}) ===", flush=True)
    for r in contrast_rows:
        if r["spatial_stratum"] == "outside" and r["head_mode"] == "complete" and r["metric"] == "rmse_m":
            print(
                f"  {r['model']:10s} | {r['contrast']:26s} | mean={r['mean_diff']:+7.3f} m | "
                f"p={r['exact_sign_flip_p']:.4f} | neg/pos={r['neg_pos_zero_seeds']}",
                flush=True,
            )
    for p in figs:
        print(f"  [FIG] {p} ({p.stat().st_size:,} B)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
