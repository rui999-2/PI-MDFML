# -*- coding: utf-8 -*-
"""独立核验 P0-B 温度缩放评估结果。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

SEEDS = (42, 123, 2024, 2025, 3407)
METHODS = ("mlp_gmm", "mlp_student_t", "pi_mdfml")
MODEL_LABELS = {
    "mlp_gmm": "mlp_gmm",
    "mlp_student_t": "mlp_student_t",
    "pi_mdfml": "pi_mdfml_b8_symmetric",
}
HEADS = ("known", "unknown")
VERSIONS = ("raw", "temperature")
ALPHAS = (0.50, 0.80, 0.90, 0.95)
N_CASES = 800
N_COMPONENTS = 5
EXPECTED_ROWS_PER_FILE = N_CASES * len(HEADS) * len(VERSIONS) * len(ALPHAS)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(root: Path) -> dict:
    if not root.is_dir():
        raise FileNotFoundError(f"P0-B 结果目录不存在：{root}")

    data_records = []
    for seed in SEEDS:
        calibration_path = root / "data" / f"calibration_seed_{seed}.npz"
        test_path = root / "data" / f"test_seed_{seed}.npz"
        with np.load(calibration_path) as calibration, np.load(test_path) as test:
            calibration_sources = np.asarray(calibration["calibration_source_m"], dtype=np.float64)
            test_sources = np.asarray(test["test_source_m"], dtype=np.float64)
            if calibration_sources.shape != (N_CASES, 4) or test_sources.shape != (N_CASES, 4):
                raise ValueError(f"seed {seed} 源坐标形状异常")
            if not np.isfinite(calibration_sources).all() or not np.isfinite(test_sources).all():
                raise ValueError(f"seed {seed} 源坐标包含非有限值")
            calibration_pairs = {tuple(row) for row in calibration_sources.tolist()}
            test_pairs = {tuple(row) for row in test_sources.tolist()}
            if len(calibration_pairs) != N_CASES or len(test_pairs) != N_CASES:
                raise ValueError(f"seed {seed} 校准/测试源对存在重复")
            if calibration_pairs & test_pairs:
                raise ValueError(f"seed {seed} 校准与测试源对有重叠")
        data_records.append({
            "seed": seed,
            "calibration_cases": N_CASES,
            "test_cases": N_CASES,
            "source_pair_overlap": 0,
            "calibration_sha256": sha256(calibration_path),
            "test_sha256": sha256(test_path),
        })

    preflight = json.loads((root / "data_preflight.json").read_text(encoding="utf-8"))
    if preflight.get("status") != "passed" or len(preflight.get("seeds", [])) != len(SEEDS):
        raise ValueError("独立数据预检清单状态或种子数不正确")

    metric_files = sorted((root / "metrics").glob("*.csv"))
    prediction_files = sorted((root / "predictions").glob("*.npz"))
    if len(metric_files) != 15 or len(prediction_files) != 15:
        raise ValueError(f"指标/预测文件数量异常：{len(metric_files)}/{len(prediction_files)}")

    metric_rows_total = 0
    metric_file_records = []
    for seed in SEEDS:
        manifest_path = root / "manifests" / f"evaluate_seed_{seed}.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "completed" or manifest.get("temperature_fits") != 6:
            raise ValueError(f"seed {seed} 运行清单未完成或拟合数量错误")
        for data_name in ("calibration", "test"):
            data_path = root / "data" / f"{data_name}_seed_{seed}.npz"
            if manifest.get(f"{data_name}_sha256") != sha256(data_path):
                raise ValueError(f"seed {seed} {data_name} 数据哈希不匹配")

        expected_metric_hashes = manifest.get("metrics_files", [])
        if len(expected_metric_hashes) != len(METHODS):
            raise ValueError(f"seed {seed} 指标哈希清单数量错误")
        for method_index, method in enumerate(METHODS):
            metric_path = root / "metrics" / f"{method}_seed_{seed}.csv"
            rows = read_csv(metric_path)
            if len(rows) != EXPECTED_ROWS_PER_FILE:
                raise ValueError(f"{metric_path.name} 行数异常：{len(rows)}")
            if sha256(metric_path) != expected_metric_hashes[method_index]:
                raise ValueError(f"{metric_path.name} 与运行清单哈希不匹配")

            group_counts: dict[tuple[str, str, float], list[int]] = {}
            for row in rows:
                model_name = row["model"]
                if model_name.endswith("_temperature"):
                    version = "temperature"
                    base_model = model_name[:-12]
                elif model_name.endswith("_raw"):
                    version = "raw"
                    base_model = model_name[:-4]
                else:
                    raise ValueError(f"模型版本名无法识别：{model_name}")
                if base_model != MODEL_LABELS[method] or int(row["seed"]) != seed:
                    raise ValueError(f"{metric_path.name} 模型/种子标记错误")
                head = row["head"]
                alpha = float(row["alpha"])
                if head not in HEADS or alpha not in ALPHAS or version not in VERSIONS:
                    raise ValueError(f"{metric_path.name} 条件键不属于预设实验设计")
                sample_id = int(row["sample_id"])
                if not 0 <= sample_id < N_CASES:
                    raise ValueError(f"{metric_path.name} sample_id 超界")
                if row["target_covered"].strip().lower() not in {"true", "false"}:
                    raise ValueError(f"{metric_path.name} 覆盖标记异常")
                for field in ("nll_m_nat", "volume_m4", "volume_relative_se"):
                    value = float(row[field])
                    if not math.isfinite(value):
                        raise ValueError(f"{metric_path.name} {field} 包含非有限值")
                if int(row["threshold_samples"]) != 65536 or int(row["importance_samples"]) != 4096:
                    raise ValueError(f"{metric_path.name} 蒙特卡洛预算与协议不符")
                key = (head, version, alpha)
                ids = group_counts.setdefault(key, [])
                ids.append(sample_id)
            expected_groups = {(head, version, alpha) for head in HEADS for version in VERSIONS for alpha in ALPHAS}
            if set(group_counts) != expected_groups:
                raise ValueError(f"{metric_path.name} 评价条件组合不完整")
            if any(len(ids) != N_CASES or set(ids) != set(range(N_CASES)) for ids in group_counts.values()):
                raise ValueError(f"{metric_path.name} 有条件组样本缺失或重复")
            metric_rows_total += len(rows)
            metric_file_records.append({"file": metric_path.name, "rows": len(rows), "sha256": sha256(metric_path)})

            prediction_path = root / "predictions" / f"{method}_seed_{seed}.npz"
            with np.load(prediction_path) as predictions:
                for target_name in ("cal_target_m", "test_target_m"):
                    targets = np.asarray(predictions[target_name])
                    if targets.shape != (N_CASES, 4) or not np.isfinite(targets).all():
                        raise ValueError(f"{prediction_path.name} {target_name} 异常")
                label = MODEL_LABELS[method]
                for head in HEADS:
                    for split in ("cal", "test"):
                        means = np.asarray(predictions[f"{label}_{head}_{split}_means"])
                        cholesky = np.asarray(predictions[f"{label}_{head}_{split}_chol"])
                        logits = np.asarray(predictions[f"{label}_{head}_{split}_logits"])
                        if means.shape != (N_CASES, N_COMPONENTS, 4) or cholesky.shape != (N_CASES, N_COMPONENTS, 4, 4) or logits.shape != (N_CASES, N_COMPONENTS):
                            raise ValueError(f"{prediction_path.name} {head}/{split} 概率参数形状错误")
                        if not all(np.isfinite(value).all() for value in (means, cholesky, logits)):
                            raise ValueError(f"{prediction_path.name} 含非有限预测参数")

    fit_rows = read_csv(root / "temperature_fit.csv")
    expected_fit_keys = {(method, seed, head) for method in MODEL_LABELS.values() for seed in SEEDS for head in HEADS}
    fit_keys = set()
    boundary_hits = 0
    for row in fit_rows:
        key = (row["method"], int(row["seed"]), row["head"])
        if key in fit_keys:
            raise ValueError(f"温度拟合记录重复：{key}")
        fit_keys.add(key)
        temperature = float(row["temperature"])
        before = float(row["calibration_nll_before"])
        after = float(row["calibration_nll_after"])
        if not all(math.isfinite(value) for value in (temperature, before, after)) or temperature <= 0:
            raise ValueError(f"温度拟合记录包含非法值：{key}")
        if after > before + 1e-8:
            raise ValueError(f"校准集 NLL 优化未改善或保持：{key}")
        boundary_hits += int(row["grid_boundary_hit"].strip().lower() == "true")
    if fit_keys != expected_fit_keys or len(fit_rows) != 30:
        raise ValueError(f"温度拟合组合不完整：{len(fit_rows)} 行")

    summary_by_seed = read_csv(root / "summary_by_seed.csv")
    summary_mean_sd = read_csv(root / "summary_mean_sd.csv")
    if len(summary_by_seed) != 240 or len(summary_mean_sd) != 144:
        raise ValueError(f"汇总表行数异常：{len(summary_by_seed)}/{len(summary_mean_sd)}")
    for row in summary_by_seed + summary_mean_sd:
        for field in ("alpha", "coverage", "nll", "volume_m4", "mean", "sample_sd"):
            if field in row and row[field] != "" and not math.isfinite(float(row[field])):
                raise ValueError(f"汇总表 {field} 包含非有限值")

    result = {
        "status": "passed",
        "seeds": list(SEEDS),
        "calibration_cases_per_seed": N_CASES,
        "test_cases_per_seed": N_CASES,
        "models": list(MODEL_LABELS.values()),
        "head_conditions": list(HEADS),
        "versions": list(VERSIONS),
        "nominal_coverage_levels": list(ALPHAS),
        "metric_file_count": len(metric_files),
        "metric_rows_per_file": EXPECTED_ROWS_PER_FILE,
        "metric_rows_total": metric_rows_total,
        "temperature_fit_rows": len(fit_rows),
        "temperature_boundary_hits": boundary_hits,
        "summary_by_seed_rows": len(summary_by_seed),
        "summary_mean_sd_rows": len(summary_mean_sd),
        "data_hashes": data_records,
        "metric_file_hashes": metric_file_records,
        "summary_by_seed_sha256": sha256(root / "summary_by_seed.csv"),
        "summary_mean_sd_sha256": sha256(root / "summary_mean_sd.csv"),
    }
    output = root / "verification.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.run_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
