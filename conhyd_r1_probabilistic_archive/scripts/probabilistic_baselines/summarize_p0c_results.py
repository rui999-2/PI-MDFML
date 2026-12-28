"""汇总并核验 P0-C F 盘逐案例评价表。"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


EXPECTED_SEEDS = (42, 123, 2024, 2025, 3407)
EXPECTED_MODELS = ("mlp_gmm", "mlp_student_t", "pi_mdfml_b8_symmetric")
HEADS = ("known", "unknown")
ALPHAS = (0.50, 0.80, 0.90, 0.95)


def exact_sign_flip_p(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    observed = abs(sum(values) / len(values))
    count = 0
    total = 2 ** len(values)
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        statistic = abs(sum(v * s for v, s in zip(values, signs)) / len(values))
        if statistic >= observed - 1e-12:
            count += 1
    return count / total


def sample_sd(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) >= 2 else None


def load_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = 800 * 2 * len(ALPHAS)
    if len(rows) != expected:
        raise ValueError(f"{path.name}: {len(rows)} 行，预期 {expected}")
    identities = set()
    for row in rows:
        identity = (row["model"], int(row["seed"]), row["head"],
                    int(row["sample_id"]), float(row["nominal_coverage"]))
        if identity in identities:
            raise ValueError(f"{path.name}: 重复案例/水平记录 {identity}")
        identities.add(identity)
        if (identity[0] not in EXPECTED_MODELS or identity[1] not in EXPECTED_SEEDS
                or identity[2] not in HEADS or not 0 <= identity[3] < 800
                or identity[4] not in ALPHAS or float(row["alpha"]) != identity[4]):
            raise ValueError(f"{path.name}: 评价身份或名义水平非法 {identity}")
        if int(row["threshold_samples"]) != 65536 or int(row["importance_samples"]) != 4096:
            raise ValueError(f"{path.name}: 抽样预算与冻结协议不一致")
        for name in ("target_logp_unit", "nll_m_nat", "point_rmse_squared_m2",
                     "threshold_logp_unit", "volume_m4", "importance_ess"):
            value = float(row[name])
            if not math.isfinite(value):
                raise ValueError(f"{path.name}: {name} 出现非有限值")
        if row["target_covered"] not in {"True", "False"}:
            raise ValueError(f"{path.name}: target_covered 值非法")
        if int(row["importance_hits"]) < 0 or int(row["importance_hits"]) > 4096:
            raise ValueError(f"{path.name}: importance_hits 超出范围")
    return rows


def repair_nominal_labels(path: Path) -> None:
    """仅修正阈值水平列的标签；阈值、密度、覆盖判断与体积数值不变。"""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    if "alpha" not in fields or "nominal_coverage" not in fields:
        raise ValueError(f"{path.name}: 缺少覆盖率标签列")
    changed = False
    for row in rows:
        if row["nominal_coverage"] != row["alpha"]:
            row["nominal_coverage"] = row["alpha"]
            changed = True
    if changed:
        temp = path.with_name(path.name + ".tmp")
        with temp.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            import os
            os.fsync(stream.fileno())
        temp.replace(path)


def summarize_seed(rows: list[dict]) -> dict[tuple[str, int, str, float], dict]:
    grouped: dict[tuple[str, int, str, float], list[dict]] = defaultdict(list)
    for row in rows:
        key = (row["model"], int(row["seed"]), row["head"], float(row["nominal_coverage"]))
        grouped[key].append(row)
    result = {}
    for key, group in grouped.items():
        if len(group) != 800:
            raise ValueError(f"评价组 {key} 有 {len(group)} 样本，预期800")
        nlls = [float(row["nll_m_nat"]) for row in group]
        squared_errors = [float(row["point_rmse_squared_m2"]) for row in group]
        volumes = [float(row["volume_m4"]) for row in group]
        relative_se = [float(row["volume_relative_se"]) for row in group
                       if row["volume_relative_se"] not in ("", "None")]
        result[key] = {
            "n_cases": len(group),
            "coverage": sum(row["target_covered"] == "True" for row in group) / len(group),
            "nll_m_nat": statistics.mean(nlls),
            "rmse_m": math.sqrt(statistics.mean(squared_errors)),
            "volume_mean_m4": statistics.mean(volumes),
            "volume_relative_se_median": statistics.median(relative_se) if relative_se else None,
            "importance_ess_median": statistics.median(float(row["importance_ess"]) for row in group),
            "zero_hit_groups": sum(row["zero_hits_not_zero_volume"] == "True" for row in group),
        }
    expected_groups = len(EXPECTED_MODELS) * len(HEADS) * len(ALPHAS) * len(EXPECTED_SEEDS)
    if not result or len(result) > expected_groups or len(result) % (len(HEADS) * len(ALPHAS)):
        raise ValueError(f"模型评价组数量异常：{len(result)}")
    return result


def aggregate(seed_results: dict[tuple[str, int, str, float], dict]) -> dict:
    model_summary = {}
    for model in EXPECTED_MODELS:
        for head in HEADS:
            for nominal in ALPHAS:
                values = [seed_results[(model, seed, head, nominal)] for seed in EXPECTED_SEEDS
                          if (model, seed, head, nominal) in seed_results]
                if not values:
                    continue
                metric_names = ("coverage", "nll_m_nat", "rmse_m", "volume_mean_m4",
                                "volume_relative_se_median", "importance_ess_median", "zero_hit_groups")
                summary = {name: {"mean": statistics.mean(v[name] for v in values),
                                  "sample_sd": sample_sd([v[name] for v in values])}
                           for name in metric_names}
                summary["n_seeds"] = len(values)
                model_summary[f"{model}/{head}/{nominal:.2f}"] = summary

    paired = {}
    for baseline in ("mlp_gmm", "mlp_student_t"):
        for head in HEADS:
            for nominal in ALPHAS:
                pairs = [(seed, seed_results[(baseline, seed, head, nominal)],
                          seed_results[("pi_mdfml_b8_symmetric", seed, head, nominal)])
                         for seed in EXPECTED_SEEDS
                         if (baseline, seed, head, nominal) in seed_results
                         and ("pi_mdfml_b8_symmetric", seed, head, nominal) in seed_results]
                if not pairs:
                    continue
                record = {"n_paired_seeds": len(pairs), "seeds": [p[0] for p in pairs]}
                for metric in ("coverage", "nll_m_nat", "rmse_m", "volume_mean_m4"):
                    differences = [base[metric] - pi[metric] for _, base, pi in pairs]
                    record[metric + "_baseline_minus_PI"] = {
                        "per_seed": differences,
                        "mean": statistics.mean(differences),
                        "sample_sd": sample_sd(differences),
                        "exact_two_sided_sign_flip_p": exact_sign_flip_p(differences),
                    }
                paired[f"{baseline}/{head}/{nominal:.2f}"] = record
    return {"per_model": model_summary, "paired_vs_PI": paired}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--repair-nominal-labels", action="store_true")
    args = parser.parse_args()
    metrics_dir = args.root / "metrics"
    rows = []
    files = sorted(metrics_dir.glob("*_seed_*.csv"))
    expected_files = len(EXPECTED_MODELS) * len(EXPECTED_SEEDS)
    if not args.allow_partial and len(files) != expected_files:
        raise ValueError(f"发现 {len(files)} 个评价表，完整结果应为 {expected_files}")
    for path in files:
        if args.repair_nominal_labels:
            repair_nominal_labels(path)
        rows.extend(load_rows(path))
    seed_results = summarize_seed(rows)
    output = {
        "status": "completed" if len(files) == expected_files else "partial",
        "metric_files": [path.name for path in files],
        "n_metric_files": len(files),
        "expected_metric_files": expected_files,
        "n_rows": len(rows),
        "n_group_rows": len(seed_results),
        "sampling": {"threshold_samples": 65536, "importance_samples": 4096,
                     "nominal_coverages": list(ALPHAS)},
        "per_seed": {"|".join(map(str, key)): value for key, value in seed_results.items()},
        **aggregate(seed_results),
    }
    out_path = args.root / "summary_p0c.json"
    temp = out_path.with_name(out_path.name + ".tmp")
    temp.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(out_path)
    print(json.dumps({"status": output["status"], "n_metric_files": len(files),
                      "n_rows": len(rows), "summary_path": str(out_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
