"""核验完整P0-C产物的身份、数值关系及哈希；不加载PyTorch或权重内部对象。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path(r"F:\PI-MDFML_research_workstream_B\P0C_公平概率基线_20261029_数据对齐修正")
DEFAULT_OUTPUT = WORKSPACE / "outputs" / "P0C_概率基线结果" / "final_verification.json"
DEFAULT_PREFLIGHT = DEFAULT_OUTPUT.with_name("data_alignment_preflight.json")
SEEDS = (42, 123, 2024, 2025, 3407)
METHODS = ("mlp_gmm", "mlp_student_t", "pi_mdfml")
HEADS = ("known", "unknown")
LEVELS = (0.50, 0.80, 0.90, 0.95)
MODEL_NAMES = {"mlp_gmm": "mlp_gmm", "mlp_student_t": "mlp_student_t",
               "pi_mdfml": "pi_mdfml_b8_symmetric"}
SOURCE_SCALE = np.array([200.0, 150.0, 200.0, 150.0], dtype=np.float64)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"缺少文件：{path}")
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as stream:
        value = json.load(stream)
    require(isinstance(value, dict), f"{path.name} 顶层必须是对象")
    return value


def finite_value(row: dict, name: str) -> float:
    value = float(row[name])
    require(math.isfinite(value), f"{name} 包含非有限数值")
    return value


def boolean_value(row: dict, name: str) -> bool:
    require(row[name] in {"True", "False"}, f"{name} 必须为True或False")
    return row[name] == "True"


def close(actual: float, expected: float, name: str) -> None:
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9),
            f"{name} 不一致：实际={actual!r}，预期={expected!r}")


def array_checked(data, name: str, shape: tuple[int, ...]) -> np.ndarray:
    array = np.asarray(data[name])
    require(array.shape == shape, f"{name} 形状为{array.shape}，预期{shape}")
    require(np.issubdtype(array.dtype, np.number), f"{name} 不是数值数组")
    require(bool(np.isfinite(array).all()), f"{name} 包含非有限值")
    return array


def inspect_data(path: Path, seed: int) -> tuple[dict, np.ndarray]:
    file_hash = digest(path)
    with np.load(path, allow_pickle=False) as data:
        for name, shape in (("train_conc", (2000, 8, 10)), ("train_head", (2000, 15, 20)),
                            ("train_source_m", (2000, 4)), ("validation_conc", (400, 8, 10)),
                            ("validation_head", (400, 15, 20)), ("validation_source_m", (400, 4)),
                            ("test_conc", (800, 8, 10)), ("test_head", (800, 15, 20))):
            array_checked(data, name, shape)
        target = array_checked(data, "test_source_m", (800, 4)).astype(np.float64)
        sample_ids = array_checked(data, "test_sample_id", (800,))
        require(np.array_equal(sample_ids, np.arange(800)), "数据sample_id不是0至799")
        generation_seed = array_checked(data, "test_generation_seed", (1,))
        require(int(generation_seed[0]) == 910000 + seed, "测试生成种子不符合冻结协议")
    return {"seed": seed, "path": str(path), "bytes": path.stat().st_size,
            "sha256": file_hash, "test_cases": 800}, target


def inspect_prediction(path: Path, target: np.ndarray) -> tuple[dict, dict]:
    file_hash = digest(path)
    parameters = {}
    with np.load(path, allow_pickle=False) as data:
        prediction_target = array_checked(data, "target_m", (800, 4))
        require(np.array_equal(prediction_target, target), "预测target_m与冻结数据test_source_m数值不逐位相同")
        require(np.array_equal(array_checked(data, "sample_id", (800,)), np.arange(800)),
                "预测sample_id不是0至799")
        for head in HEADS:
            means = array_checked(data, f"{head}_means", (800, 5, 4)).astype(np.float64)
            cholesky = array_checked(data, f"{head}_chol", (800, 5, 4, 4)).astype(np.float64)
            logits = array_checked(data, f"{head}_logits", (800, 5)).astype(np.float64)
            require(bool((np.diagonal(cholesky, axis1=-2, axis2=-1) > 0).all()),
                    f"{head}尺度Cholesky对角不是全部正数")
            require(np.array_equal(cholesky, np.tril(cholesky)), f"{head}尺度矩阵不是下三角")
            selected = means[np.arange(800), np.argmax(logits, axis=1)] * SOURCE_SCALE
            direct = np.square(selected - target).sum(axis=1)
            swapped = np.square(selected - target[:, [2, 3, 0, 1]]).sum(axis=1)
            parameters[head] = {"point_rmse_squared_m2": np.minimum(direct, swapped) / 2}
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": file_hash,
            "target_exact_match": True, "all_parameters_finite": True,
            "positive_cholesky_diagonal": True, "lower_triangular": True}, parameters


def inspect_csv(path: Path, method: str, seed: int, parameters: dict) -> dict:
    file_hash = digest(path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == 6400, f"CSV共有{len(rows)}行，预期6400")
    identities = set()
    grouped = defaultdict(list)
    relative_errors, effective_sizes = [], []
    zero_hits = 0
    for row_number, row in enumerate(rows, start=2):
        context = f"{path.name}:{row_number}"
        require(row["model"] == MODEL_NAMES[method] and int(row["seed"]) == seed,
                f"{context}模型或种子身份不符")
        head = row["head"]
        sample_id, nominal, alpha = int(row["sample_id"]), float(row["nominal_coverage"]), float(row["alpha"])
        require(head in HEADS and 0 <= sample_id < 800 and nominal in LEVELS,
                f"{context}水头、案例或名义水平身份非法")
        require(nominal == alpha, f"{context}nominal_coverage与alpha不相等")
        identity = (head, sample_id, nominal)
        require(identity not in identities, f"{context}存在重复案例—水头—名义水平行")
        identities.add(identity)
        require(int(row["threshold_samples"]) == 65536 and int(row["importance_samples"]) == 4096,
                f"{context}采样预算不符")
        expected_family = "student_t" if method == "mlp_student_t" else "gaussian"
        require(row["family"] == expected_family, f"{context}分布家族不符")
        if expected_family == "student_t":
            require(float(row["student_t_df"]) == 5.0, f"{context}Student-t自由度不为5")
        logp = finite_value(row, "target_logp_unit")
        nll = finite_value(row, "nll_m_nat")
        point_error = finite_value(row, "point_rmse_squared_m2")
        threshold = finite_value(row, "threshold_logp_unit")
        volume = finite_value(row, "volume_m4")
        ess = finite_value(row, "importance_ess")
        require(point_error >= 0 and volume >= 0 and 0 <= ess <= 4096 + 1e-8,
                f"{context}误差、体积或ESS超出范围")
        hits = int(row["importance_hits"])
        require(0 <= hits <= 4096, f"{context}命中数超出范围")
        is_zero = boolean_value(row, "zero_hits_not_zero_volume")
        require(is_zero == (hits == 0), f"{context}零命中标记不一致")
        covered = boolean_value(row, "target_covered")
        require(covered == (logp >= threshold), f"{context}覆盖布尔量与保存密度/阈值不一致")
        close(nll, -logp + math.log(900000000.0), context + "/米制NLL")
        close(point_error, float(parameters[head]["point_rmse_squared_m2"][sample_id]),
              context + "/由预测分量均值重建的点误差")
        if hits:
            require(volume > 0, f"{context}有命中但体积非正")
            standard_error = finite_value(row, "volume_mc_se_m4")
            relative_error = finite_value(row, "volume_relative_se")
            require(standard_error >= 0 and relative_error >= 0, f"{context}积分SE或相对SE为负")
            close(relative_error, standard_error / volume, context + "/体积相对SE")
            relative_errors.append(relative_error)
        else:
            zero_hits += 1
            require(volume == 0 and ess == 0, f"{context}零命中诊断值不一致")
            require(row["volume_mc_se_m4"] in {"", "None"}
                    and row["volume_relative_se"] in {"", "None"}, f"{context}零命中时SE应缺失")
        effective_sizes.append(ess)
        grouped[(head, sample_id)].append((nominal, covered, volume, nll, point_error, logp, threshold))
    expected = {(head, sample_id, level) for head in HEADS for sample_id in range(800) for level in LEVELS}
    require(identities == expected, "CSV未完整覆盖两水头、800案例、四档名义水平")
    for identity, records in grouped.items():
        records.sort()
        require(tuple(record[0] for record in records) == LEVELS, f"{identity}水平不完整")
        for previous, current in zip(records, records[1:]):
            require(int(previous[1]) <= int(current[1]), f"{identity}覆盖随名义水平不单调")
            require(previous[2] <= current[2] + max(1e-9, abs(current[2]) * 1e-12),
                    f"{identity}区域体积随名义水平不单调")
            require(previous[6] >= current[6] - 1e-12, f"{identity}密度阈值随名义水平不递减")
            for index, name in ((3, "NLL"), (4, "点误差"), (5, "真值log密度")):
                close(current[index], previous[index], f"{identity}/{name}跨水平")
    return {"method": method, "seed": seed, "path": str(path), "bytes": path.stat().st_size,
            "sha256": file_hash, "rows": len(rows), "unique_identities": len(identities),
            "zero_hit_level_rows": zero_hits,
            "minimum_importance_ess": min(effective_sizes),
            "maximum_conditional_volume_relative_se": max(relative_errors) if relative_errors else None,
            "monotone_coverage_and_volume": True, "same_case_nll_and_point_error_across_levels": True}


def verify(args, result: dict) -> None:
    def record_failure(context: str, error: Exception) -> None:
        result["errors"].append({"context": context, "exception_type": type(error).__name__,
                                 "message": str(error), "traceback": traceback.format_exc()})

    config = read_json(args.root / "protocol_runtime.json")
    require(config.get("seeds") == list(SEEDS), "协议种子不符")
    require(config.get("methods") == list(METHODS[:2]), "协议基线身份不符")
    require(config.get("train", {}).get("historical_generator_test_size") == 400,
            "不是2000+400+历史400生成规模的数据对齐修正版")
    require(config.get("evaluation", {}).get("threshold_samples") == 65536
            and config["evaluation"].get("importance_samples") == 4096
            and config["evaluation"].get("alphas") == list(LEVELS), "协议评价预算不符")
    preflight = read_json(args.preflight)
    require(preflight.get("status") == "passed" and preflight.get("n_datasets") == 5,
            "评价前数据身份预检未通过或数据集数量不符")
    datasets = preflight.get("datasets", [])
    require(len(datasets) == 5 and {record.get("seed") for record in datasets} == set(SEEDS),
            "预检数据种子缺失或重复")
    preflight_hashes = {record["seed"]: record["sha256"] for record in datasets}
    require(all(record.get("historical_generator_total") == 2800 for record in datasets),
            "预检未确认2800例历史生成规模")
    result["protocol_sha256"] = digest(args.root / "protocol_runtime.json")
    result["preflight_sha256"] = digest(args.preflight)
    result["preflight_script_sha256"] = preflight.get("script_sha256")
    reference_root = args.reference_root or Path(config["reference_checkpoints"])

    expected_names = {f"{method}_seed_{seed}" for method in METHODS for seed in SEEDS}
    require({path.stem for path in (args.root / "metrics").glob("*_seed_*.csv")} == expected_names,
            "逐案例CSV文件集合不是冻结的15组")
    require({path.stem for path in (args.root / "predictions").glob("*_seed_*.npz")} == expected_names,
            "预测NPZ文件集合不是冻结的15组")
    expected_data = {f"outside_seed_{seed}.npz" for seed in SEEDS}
    require({path.name for path in (args.root / "data").glob("outside_seed_*.npz")} == expected_data,
            "冻结数据文件集合不是五种子")

    identities = {(method, seed) for method in METHODS for seed in SEEDS}
    manifest_records = defaultdict(list)
    for path in sorted(args.root.glob("evaluation_manifest*.json")):
        if path.name != "evaluation_manifest.json" and not re.fullmatch(r"evaluation_manifest_seeds_\d+(?:_\d+)*\.json", path.name):
            continue
        try:
            manifest = read_json(path)
            require(manifest.get("status") == "completed", f"{path.name}未完成")
            records = manifest.get("records", [])
            require(isinstance(records, list) and bool(records), f"{path.name}没有记录")
            seen = set()
            for record in records:
                key = (record["method"], record["seed"])
                require(key in identities and key not in seen, f"{path.name}记录身份非法或重复：{key}")
                require(record.get("status") in {"completed", "reused_complete_evaluation"},
                        f"{path.name}/{key}状态不是完整评价")
                seen.add(key)
                manifest_records[key].append((path.name, record))
            result["manifests"].append({"path": str(path), "sha256": digest(path), "records": len(records)})
        except Exception as error:
            record_failure(f"评价清单 {path}", error)
    require(set(manifest_records) == identities, "评价清单不能覆盖全部15组")

    for seed in SEEDS:
        try:
            data_record, target = inspect_data(args.root / "data" / f"outside_seed_{seed}.npz", seed)
            require(data_record["sha256"] == preflight_hashes[seed], f"seed{seed}数据SHA与评价前预检不相同")
            data_record["unchanged_since_preflight"] = True
            result["datasets"].append(data_record)
        except Exception as error:
            record_failure(f"种子{seed}冻结数据", error)
            continue
        for method in METHODS:
            context = f"{method}/seed{seed}"
            try:
                checkpoint = ((reference_root / f"pi_mdfml_seed{seed}.pt") if method == "pi_mdfml"
                              else args.root / "checkpoints" / method / f"seed_{seed}.pt")
                checkpoint_hash = digest(checkpoint)
                prediction_record, parameters = inspect_prediction(
                    args.root / "predictions" / f"{method}_seed_{seed}.npz", target)
                csv_record = inspect_csv(args.root / "metrics" / f"{method}_seed_{seed}.csv", method, seed, parameters)
                expected_hashes = {"data_sha256": data_record["sha256"], "checkpoint_sha256": checkpoint_hash,
                                   "predictions_sha256": prediction_record["sha256"], "metrics_sha256": csv_record["sha256"]}
                complete_hash_record = False
                for manifest_name, record in manifest_records[(method, seed)]:
                    if all(key in record for key in expected_hashes):
                        complete_hash_record = True
                    for key, expected_hash in expected_hashes.items():
                        if key in record:
                            require(record[key] == expected_hash, f"{context}/{manifest_name}/{key}不匹配")
                require(complete_hash_record, f"{context}没有同时包含数据、权重、预测与CSV哈希的完整评价记录")
                result["groups"].append({"method": method, "seed": seed,
                    "checkpoint": {"path": str(checkpoint), "bytes": checkpoint.stat().st_size,
                                   "sha256": checkpoint_hash, "internal_objects_loaded": False},
                    "prediction": prediction_record, "csv": csv_record, "all_manifest_hashes_match": True})
            except Exception as error:
                record_failure(context, error)
    result["counts"] = {"datasets_verified": len(result["datasets"]), "groups_verified": len(result["groups"]),
                        "csv_rows_verified": sum(group["csv"]["rows"] for group in result["groups"]),
                        "baseline_checkpoint_files_verified": sum(group["method"] != "pi_mdfml" for group in result["groups"]),
                        "reference_checkpoint_files_verified": sum(group["method"] == "pi_mdfml" for group in result["groups"])}
    require(result["counts"]["datasets_verified"] == 5 and result["counts"]["groups_verified"] == 15
            and result["counts"]["csv_rows_verified"] == 96000
            and result["counts"]["baseline_checkpoint_files_verified"] == 10,
            "完整产物核验未达到5数据、15组、96,000行和10个新基线权重")


def main() -> None:
    parser = argparse.ArgumentParser(description="完整P0-C文件身份、数值关系与哈希核验，不加载torch")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--reference-root", type=Path, help="迁移后五份历史PI权重的目录；默认取运行协议")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = {"status": "failed", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
              "source": str(args.root.resolve()), "preflight": str(args.preflight.resolve()),
              "verifier_sha256": digest(Path(__file__)), "numpy": np.__version__,
              "scope": "文件存在/哈希、数组/CSV身份、概率记录内部一致性；不验证权重内部对象或重算概率积分",
              "datasets": [], "groups": [], "manifests": [], "errors": []}
    try:
        verify(args, result)
    except Exception as error:
        result["errors"].append({"context": "完整核验", "exception_type": type(error).__name__,
                                 "message": str(error), "traceback": traceback.format_exc()})
    if not result["errors"]:
        result["status"] = "passed"
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(args.output)
    except Exception:
        print("完整核验报告写入失败，以下保留原核验状态和全部异常：", file=sys.stderr)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), file=sys.stderr)
        traceback.print_exc()
        raise SystemExit(1)
    print(json.dumps({"status": result["status"], "counts": result.get("counts"),
                      "errors": len(result["errors"]), "output": str(args.output)}, ensure_ascii=False))
    if result["errors"]:
        for error in result["errors"]:
            print(f"[{error['context']}] {error['exception_type']}: {error['message']}\n{error['traceback']}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
