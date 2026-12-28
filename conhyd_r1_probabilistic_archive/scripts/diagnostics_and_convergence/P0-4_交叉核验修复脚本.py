# -*- coding: utf-8 -*-
"""独立复核 P0-4 的 30 个高重要性误差案例；复用已完成的 300 分布收敛输出。"""
import csv
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"F:\PI-MDFML_research_workstream_B\P0_followup_20261030\P0_4_volume_convergence")
RUN_DIR = ROOT / "results" / "full"
MAIN_SCRIPT = ROOT / "run_p0_4_volume_convergence.py"
UNIFORM_COUNT = 1000000
THRESHOLD_REPEATS = 3


def read_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    if not rows:
        raise ValueError(f"拒绝写入空结果：{path}")
    if path.exists():
        raise FileExistsError(f"拒绝覆盖既有结果：{path}")
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_main():
    spec = importlib.util.spec_from_file_location("p0_4_main_repair", MAIN_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError("无法载入修正后的 P0-4 方案")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run():
    started = time.perf_counter()
    main = load_main()
    backend = main.load_backend()
    selected, hard_cases = main.choose_distributions()
    selected_keys = {
        (item["method"], int(item["seed"]), item["head"], int(item["sample_id"]))
        for item in selected
    }
    if len(selected) != 300 or len(hard_cases) != 30:
        raise ValueError(f"候选集数量错误：selected={len(selected)}, hard={len(hard_cases)}")
    hard_keys = {
        (item["method"], int(item["seed"]), item["head"], int(item["sample_id"]))
        for item in hard_cases
    }
    if len(hard_keys) != 30 or not hard_keys.issubset(selected_keys):
        raise ValueError("30 个交叉核验案例未能与 300 个收敛分布正确匹配")

    saved_volume = read_rows(RUN_DIR / "volume_convergence.csv")
    base = {}
    for row in saved_volume:
        if int(row["selected_volume_samples"]) == 32768 and int(row["threshold_replicate"]) == 0:
            key = (row["method"], int(row["seed"]), row["head"], int(row["sample_id"]), float(row["alpha"]))
            base[key] = row
    if len(base) != 300 * 4:
        raise ValueError(f"完整收敛表中的基准阈值行数异常：{len(base)}")

    uniform_rows = []
    threshold_rows = []
    reproducibility_checks = []
    for index, item in enumerate(hard_cases, start=1):
        key = (item["method"], int(item["seed"]), item["head"], int(item["sample_id"]))
        means, chol, logits = main.load_distribution(item)
        family = item["family"]
        volume_seed = main.deterministic_seed(
            "p0-4", item["method"], item["seed"], item["head"], item["sample_id"], "volume"
        )
        _, volume_logp = main.draw_log_density(
            backend, means, chol, logits, family, main.PREFIXES[-1], volume_seed
        )
        thresholds = main.threshold_values(
            backend, means, chol, logits, family, item, 0
        )
        for alpha in main.ALPHAS:
            saved = base[key + (float(alpha),)]
            recomputed = main.volume_summary(
                volume_logp, thresholds[alpha], main.PREFIXES[-1], backend.VOLUME_JACOBIAN_M4
            )
            volume_diff = abs(recomputed["volume_m4"] - float(saved["volume_m4"]))
            se_diff = abs(recomputed["mc_se_m4"] - float(saved["mc_se_m4"]))
            reproducibility_checks.append({
                "method": item["method"],
                "seed": item["seed"],
                "head": item["head"],
                "sample_id": item["sample_id"],
                "alpha": alpha,
                "abs_volume_difference_m4": volume_diff,
                "abs_se_difference_m4": se_diff,
                "pass": volume_diff < 1e-5 and se_diff < 1e-5,
            })

        uniform_seed = main.deterministic_seed(
            "p0-4", item["method"], item["seed"], item["head"], item["sample_id"], "uniform"
        )
        uniform = main.uniform_estimates(
            backend,
            means,
            chol,
            logits,
            family,
            thresholds,
            UNIFORM_COUNT,
            uniform_seed,
            backend.STUDENT_T_DF,
            backend.VOLUME_JACOBIAN_M4,
        )
        values_by_alpha = {alpha: [] for alpha in main.ALPHAS}
        for replicate in range(THRESHOLD_REPEATS):
            replicate_thresholds = (
                thresholds if replicate == 0
                else main.threshold_values(backend, means, chol, logits, family, item, replicate)
            )
            for alpha in main.ALPHAS:
                estimate = main.volume_summary(
                    volume_logp,
                    replicate_thresholds[alpha],
                    main.PREFIXES[-1],
                    backend.VOLUME_JACOBIAN_M4,
                )
                values_by_alpha[alpha].append(estimate["volume_m4"])
                threshold_rows.append({
                    "method": item["method"],
                    "family": family,
                    "seed": item["seed"],
                    "head": item["head"],
                    "sample_id": item["sample_id"],
                    "alpha": alpha,
                    "threshold_replicate": replicate,
                    "threshold_logp_unit": replicate_thresholds[alpha],
                    "volume_at_32768_m4": estimate["volume_m4"],
                    "importance_mc_se_m4": estimate["mc_se_m4"],
                    "importance_relative_se": estimate["relative_se"],
                    "importance_hits": estimate["hits"],
                })

        for alpha in main.ALPHAS:
            saved = base[key + (float(alpha),)]
            importance_volume = float(saved["volume_m4"])
            importance_se = float(saved["mc_se_m4"])
            other = uniform[alpha]
            combined_se = (importance_se ** 2 + other["uniform_mc_se_m4"] ** 2) ** 0.5
            difference = abs(importance_volume - other["uniform_volume_m4"])
            threshold_values = values_by_alpha[alpha]
            threshold_cv = (
                statistics.stdev(threshold_values) / statistics.mean(threshold_values)
                if len(threshold_values) > 1 and statistics.mean(threshold_values) > 0 else None
            )
            uniform_rows.append({
                "method": item["method"],
                "family": family,
                "seed": item["seed"],
                "head": item["head"],
                "sample_id": item["sample_id"],
                "alpha": alpha,
                "importance_volume_m4": importance_volume,
                "importance_mc_se_m4": importance_se,
                **other,
                "absolute_difference_m4": difference,
                "combined_mc_se_m4": combined_se,
                "difference_in_combined_se": difference / combined_se if combined_se > 0 else None,
                "threshold_repeat_volume_cv": threshold_cv,
            })
        if index % 5 == 0 or index == len(hard_cases):
            print(f"[完成] 独立交叉核验 {index}/{len(hard_cases)}", flush=True)

    uniform_path = RUN_DIR / "independent_uniform_crosscheck_repaired.csv"
    threshold_path = RUN_DIR / "threshold_repeatability_repaired.csv"
    reproducibility_path = RUN_DIR / "importance_reproduction_check.csv"
    write_rows(uniform_path, uniform_rows)
    write_rows(threshold_path, threshold_rows)
    write_rows(reproducibility_path, reproducibility_checks)
    full_manifest_path = RUN_DIR / "manifest.json"
    manifest = {
        "status": "completed",
        "stage": "crosscheck_repair",
        "note": "原始收敛运行完成 300 个分布，但候选案例 ID 的文本/整数类型不一致导致交叉核验未触发。此修复只补跑 30 个独立均匀积分和阈值重复，不重跑收敛估计。",
        "original_full_manifest_sha256": sha256_file(full_manifest_path),
        "repaired_main_script_sha256": sha256_file(MAIN_SCRIPT),
        "repair_script_sha256": sha256_file(Path(__file__)),
        "crosscheck_distribution_count": len(hard_cases),
        "uniform_samples_per_distribution": UNIFORM_COUNT,
        "independent_threshold_streams_per_distribution": THRESHOLD_REPEATS,
        "importance_reproduction_rows": len(reproducibility_checks),
        "importance_reproduction_all_pass": all(row["pass"] for row in reproducibility_checks),
        "uniform_rows": len(uniform_rows),
        "threshold_rows": len(threshold_rows),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "outputs": [uniform_path.name, threshold_path.name, reproducibility_path.name],
    }
    manifest_path = RUN_DIR / "crosscheck_repair_manifest.json"
    temp = manifest_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, manifest_path)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()

