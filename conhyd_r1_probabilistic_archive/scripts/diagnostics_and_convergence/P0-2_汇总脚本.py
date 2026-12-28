# -*- coding: utf-8 -*-
"""从冻结的逐案例输出生成与论文口径一致的 RMSE 汇总，并和旧 P0B 基准逐案例对账。"""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

PROJECT_ROOT = Path(r"F:\PI-MDFML_research_workstream_B")
RUN_DIR = PROJECT_ROOT / "P0_followup_20261030" / "P0_2_head_diagnostic" / "results" / "full"
OLD_METRIC_ROOT = PROJECT_ROOT / "P0B_density_temperature_20261029" / "metrics"
SEEDS = (42, 123, 2024, 2025, 3407)
CONDITIONS = (
    "true_head",
    "case_permuted_head",
    "constant_zero_observed",
    "independent_standard_normal",
    "missing_zero_fallback",
    "head_encoder_output_zero",
    "true_head_no_boundary_context",
    "missing_zero_no_fallback",
)


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"不写入空表：{path}")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def verify_legacy(rows):
    checks = []
    for seed in SEEDS:
        new = {
            int(row["sample_id"]): row
            for row in rows
            if int(row["seed"]) == seed and row["condition"] == "true_head"
        }
        old_path = OLD_METRIC_ROOT / f"pi_mdfml_seed_{seed}.csv"
        old_rows = read_csv(old_path)
        old = {}
        for row in old_rows:
            if (row["model"] == "pi_mdfml_b8_symmetric_raw"
                    and row["head"] == "known" and float(row["alpha"]) == 0.5):
                old[int(row["sample_id"])] = row
        if set(new) != set(old):
            raise ValueError(f"旧新案例编号不一致：seed={seed}, new={len(new)}, old={len(old)}")
        max_rmse_sq_diff = max(
            abs(float(new[key]["rmse_m"]) ** 2 - float(old[key]["point_rmse_squared_m2"]))
            for key in new
        )
        max_nll_diff = max(
            abs(float(new[key]["symmetric_nll_nat"]) - float(old[key]["nll_m_nat"]))
            for key in new
        )
        checks.append({
            "seed": seed,
            "matched_cases": len(new),
            "max_abs_rmse_squared_diff_m2": max_rmse_sq_diff,
            "max_abs_nll_diff_nat": max_nll_diff,
            "pass": max_rmse_sq_diff < 1e-7 and max_nll_diff < 1e-10,
        })
    return checks


def main():
    per_case_path = RUN_DIR / "per_case.csv"
    rows = read_csv(per_case_path)
    if len(rows) != len(SEEDS) * 800 * len(CONDITIONS):
        raise ValueError(f"逐案例行数异常：{len(rows)}")
    by_seed_condition = {}
    for row in rows:
        key = (int(row["seed"]), row["condition"])
        by_seed_condition.setdefault(key, []).append(row)

    per_seed = []
    for seed in SEEDS:
        baseline = {int(row["sample_id"]): row for row in by_seed_condition[(seed, "true_head")]}
        for condition in CONDITIONS:
            current_rows = by_seed_condition[(seed, condition)]
            current = {int(row["sample_id"]): row for row in current_rows}
            if set(current) != set(baseline):
                raise ValueError(f"配对案例不完整：seed={seed}, condition={condition}")
            case_rmse = [float(current[sample]["rmse_m"]) for sample in sorted(current)]
            case_nll = [float(current[sample]["symmetric_nll_nat"]) for sample in sorted(current)]
            true_rmse = [float(baseline[sample]["rmse_m"]) for sample in sorted(current)]
            true_nll = [float(baseline[sample]["symmetric_nll_nat"]) for sample in sorted(current)]
            rmse = math.sqrt(mean(value * value for value in case_rmse))
            true_rmse_metric = math.sqrt(mean(value * value for value in true_rmse))
            per_seed.append({
                "seed": seed,
                "condition": condition,
                "case_count": len(current),
                "rmse_m": rmse,
                "mean_case_rmse_m": mean(case_rmse),
                "symmetric_nll_nat": mean(case_nll),
                "paired_rmse_difference_vs_true_m": rmse - true_rmse_metric,
                "mean_case_rmse_difference_vs_true_m": mean(
                    case_rmse[i] - true_rmse[i] for i in range(len(case_rmse))
                ),
                "paired_nll_difference_vs_true_nat": mean(
                    case_nll[i] - true_nll[i] for i in range(len(case_nll))
                ),
                "fraction_cases_rmse_worse_than_true": mean(
                    case_rmse[i] > true_rmse[i] for i in range(len(case_rmse))
                ),
            })

    write_csv(RUN_DIR / "summary_by_seed_paper_rmse.csv", per_seed)
    across = []
    for condition in CONDITIONS:
        current = [row for row in per_seed if row["condition"] == condition]
        for field in (
            "rmse_m",
            "symmetric_nll_nat",
            "paired_rmse_difference_vs_true_m",
            "paired_nll_difference_vs_true_nat",
            "fraction_cases_rmse_worse_than_true",
        ):
            values = [float(row[field]) for row in current]
            across.append({
                "condition": condition,
                "metric": field,
                "mean_across_5_seeds": mean(values),
                "sd_across_5_seeds": stdev(values),
                "seed_count": len(values),
            })
    write_csv(RUN_DIR / "summary_mean_sd_across_seeds.csv", across)
    checks = verify_legacy(rows)
    manifest = {
        "status": "completed",
        "source_per_case_csv": str(per_case_path),
        "source_rows": len(rows),
        "rmse_aggregation": "sqrt(mean(per_case_rmse_m^2)); aligns with P0-C/P1-A point_rmse_m aggregation",
        "original_summary_note": "summary_by_seed.csv retained unchanged; its mean_rmse_m field was arithmetic mean of per-case roots and is not the manuscript RMSE aggregation",
        "legacy_baseline_checks": checks,
        "all_legacy_checks_pass": all(row["pass"] for row in checks),
        "new_outputs": [
            "summary_by_seed_paper_rmse.csv",
            "summary_mean_sd_across_seeds.csv",
            "reanalysis_manifest.json",
        ],
    }
    path = RUN_DIR / "reanalysis_manifest.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
