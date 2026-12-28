"""P0-1 新模型固定阈值体积诊断；不训练、不生成水文数据、不覆盖原始指标。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch


SEEDS = (42, 123, 2024, 2025, 3407)
HEADS = ("known", "unknown")
ALPHAS = (0.50, 0.80, 0.90, 0.95)
SAMPLE_COUNTS = (4096, 8192, 16384, 32768, 65536, 131072)
TOP_CASES_PER_GROUP = 3
DEFAULT_ROOT = Path(r"F:\PI-MDFML_research_workstream_B\P0_followup_20261030\P0_1_fair_nll_retrain")
DEFAULT_P0C = Path(r"F:\PI-MDFML_research_workstream_B\P0C_公平概率基线_20261029_数据对齐修正")
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "P0-1_new_volume_convergence"
JACOBIAN_M4 = 900000000.0
STREAM_NAMESPACE = "P0_1_new_volume_convergence_fixed_threshold_v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def finite_float(value: str, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 含 NaN/Inf")
    return number


def optional_float(value: str) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (ValueError, TypeError):
        return None


def input_methods(root: Path, p0c_root: Path) -> dict:
    return {
        "pi_mdfml_pure_nll": (root, "pi_mdfml"),
        "mlp_gmm": (p0c_root, "mlp_gmm"),
        "mlp_student_t": (p0c_root, "mlp_student_t"),
        "pi_mdfml_legacy": (p0c_root, "pi_mdfml"),
        "mlp_gmm_time_matched": (root / "time_matched_mlp_gmm", "mlp_gmm"),
    }


def required_inputs(methods: dict, p0c_root: Path) -> list[Path]:
    paths = [p0c_root / "run_p0c_fair_probabilistic_baselines.py"]
    for method, (source_root, file_method) in methods.items():
        for seed in SEEDS:
            paths.append(source_root / "metrics" / f"{file_method}_seed_{seed}.csv")
            if method in {"pi_mdfml_pure_nll", "mlp_gmm_time_matched"}:
                paths.append(source_root / "predictions" / f"{file_method}_seed_{seed}.npz")
    return paths


def wait_for_inputs(paths: list[Path], poll_seconds: float, maximum_wait: float, no_wait: bool) -> bool:
    started = time.monotonic()
    while True:
        missing = [str(path) for path in paths if not path.is_file()]
        if not missing:
            return True
        print(json.dumps({"status": "waiting_for_inputs", "missing_count": len(missing),
                          "missing_files": missing, "completed": False}, ensure_ascii=False), flush=True)
        if no_wait or (maximum_wait > 0 and time.monotonic() - started >= maximum_wait):
            return False
        time.sleep(poll_seconds)


def load_backend(path: Path):
    spec = importlib.util.spec_from_file_location("p0_1_new_volume_backend", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法装载概率评价后端：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_metrics_and_select(methods: dict) -> tuple[list[dict], list[dict], list[dict]]:
    mean_rows = []
    selected = []
    input_hashes = []
    select_methods = {"pi_mdfml_pure_nll", "mlp_gmm_time_matched"}
    for method, (source_root, file_method) in methods.items():
        for seed in SEEDS:
            path = source_root / "metrics" / f"{file_method}_seed_{seed}.csv"
            groups = defaultdict(list)
            cases = defaultdict(dict)
            keys = []
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    head = row["head"]
                    sample_id, alpha = int(row["sample_id"]), float(row["alpha"])
                    key = (int(row["seed"]), head, sample_id, alpha)
                    keys.append(key)
                    volume = finite_float(row["volume_m4"], "体积")
                    standard_error = finite_float(row["volume_mc_se_m4"], "体积条件标准误")
                    if volume < 0 or standard_error < 0:
                        raise ValueError(f"{path} 出现负体积或负标准误")
                    groups[(head, alpha)].append((volume, standard_error))
                    if method in select_methods:
                        if int(row["importance_samples"]) != 4096:
                            raise ValueError(f"原始体积预算不为 4096：{path}")
                        cases[(head, sample_id)][alpha] = {
                            "threshold_logp_unit": finite_float(row["threshold_logp_unit"], "固定阈值"),
                            "original_volume_m4": volume,
                            "original_mc_se_m4": standard_error,
                            "original_relative_se": optional_float(row["volume_relative_se"]),
                            "original_ess": optional_float(row["importance_ess"]),
                            "original_importance_samples": int(row["importance_samples"]),
                            "original_threshold_samples": int(row["threshold_samples"]),
                        }
            expected = {(seed, head, case, alpha) for head in HEADS
                        for case in range(800) for alpha in ALPHAS}
            if len(keys) != 6400 or len(set(keys)) != 6400 or set(keys) != expected:
                raise ValueError(f"指标文件键不完整或重复：{path}")
            input_hashes.append({"kind": "metrics", "method": method, "seed": seed,
                                 "path": str(path), "sha256": sha256_file(path)})
            for head in HEADS:
                for alpha in ALPHAS:
                    values = groups[(head, alpha)]
                    if len(values) != 800:
                        raise ValueError(f"均值体积组案例数不符：{method}/{seed}/{head}/{alpha}")
                    mean_volume = math.fsum(value[0] for value in values) / 800
                    mean_standard_error = math.sqrt(math.fsum(value[1] ** 2 for value in values)) / 800
                    mean_rows.append({
                        "method": method, "seed": seed, "head": head, "alpha": alpha,
                        "n_cases": 800, "mean_volume_m4": mean_volume,
                        "conditional_mc_se_of_mean_m4": mean_standard_error,
                        "relative_conditional_mc_se_of_mean": mean_standard_error / mean_volume if mean_volume > 0 else None,
                        "maximum_case_mc_se_m4": max(value[1] for value in values),
                        "source_metrics_sha256": input_hashes[-1]["sha256"],
                        "uncertainty_scope": "fixed_saved_thresholds; independent volume random streams across cases",
                    })
            if method not in select_methods:
                continue
            for head in HEADS:
                ranking = []
                for sample_id in range(800):
                    alpha_data = cases[(head, sample_id)]
                    if set(alpha_data) != set(ALPHAS):
                        raise ValueError(f"选择案例的四档阈值不完整：{method}/{seed}/{head}/{sample_id}")
                    values = [alpha_data[alpha]["original_relative_se"] for alpha in ALPHAS]
                    invalid = any(value is None for value in values)
                    score = max(value for value in values if value is not None) if not invalid else None
                    ranking.append((sample_id, invalid, score, alpha_data))
                ranking.sort(key=lambda value: (not value[1], -(value[2] if value[2] is not None else 0), value[0]))
                for rank, (sample_id, invalid, score, alpha_data) in enumerate(ranking[:TOP_CASES_PER_GROUP], 1):
                    selected.append({
                        "method": method, "seed": seed, "head": head, "sample_id": sample_id,
                        "rank_in_group": rank, "selection_score_max_relative_se": score,
                        "selection_contains_invalid_relative_se": invalid,
                        "selection_rule": "maximum original relative SE across four alpha levels; descending; tie by sample_id",
                        "alpha_data": {f"{alpha:.2f}": alpha_data[alpha] for alpha in ALPHAS},
                    })
    if len(selected) != 60 or len(mean_rows) != 200:
        raise ValueError(f"选中分布或均值诊断行数错误：{len(selected)}/{len(mean_rows)}")
    return selected, mean_rows, input_hashes


def load_selected_parameters(selected: list[dict], methods: dict, input_hashes: list[dict]) -> dict:
    parameter_map = {}
    grouped = defaultdict(list)
    for item in selected:
        grouped[(item["method"], item["seed"])].append(item)
    for (method, seed), items in grouped.items():
        source_root, file_method = methods[method]
        path = source_root / "predictions" / f"{file_method}_seed_{seed}.npz"
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["sample_id"], np.arange(800)):
                raise ValueError(f"预测文件案例身份错误：{path}")
            for item in items:
                head, sample_id = item["head"], item["sample_id"]
                means = torch.as_tensor(np.asarray(data[f"{head}_means"][sample_id], dtype=np.float64).copy())
                chol = torch.as_tensor(np.asarray(data[f"{head}_chol"][sample_id], dtype=np.float64).copy())
                logits = torch.as_tensor(np.asarray(data[f"{head}_logits"][sample_id], dtype=np.float64).copy())
                if means.shape != (5, 4) or chol.shape != (5, 4, 4) or logits.shape != (5,):
                    raise ValueError(f"预测参数形状错误：{path}/{head}/{sample_id}")
                if not all(torch.isfinite(value).all().item() for value in (means, chol, logits)):
                    raise FloatingPointError(f"预测参数非有限：{path}/{head}/{sample_id}")
                if not torch.equal(chol, torch.tril(chol)) or not torch.all(torch.diagonal(chol, dim1=-2, dim2=-1) > 0):
                    raise ValueError(f"预测 Cholesky 不是正对角下三角：{path}/{head}/{sample_id}")
                key = (method, seed, head, sample_id)
                parameter_map[key] = (means, chol, logits)
        input_hashes.append({"kind": "predictions", "method": method, "seed": seed,
                             "path": str(path), "sha256": sha256_file(path)})
    return parameter_map


def deterministic_seed(item: dict) -> int:
    message = "|".join(str(value) for value in (STREAM_NAMESPACE, item["method"], item["seed"], item["head"], item["sample_id"]))
    return int.from_bytes(hashlib.sha256(message.encode("utf-8")).digest()[:8], "big") % (2 ** 63 - 1)


def volume_estimate(logp: torch.Tensor, threshold: float) -> dict:
    count = int(logp.numel())
    included = logp >= threshold
    hits = int(included.sum())
    if hits == 0:
        return {"status": "zero_hits", "volume_m4": None, "volume_mc_se_m4": None,
                "relative_se": None, "ess": 0.0, "hit_count": 0}
    weights = torch.zeros_like(logp)
    weights[included] = torch.exp(-logp[included])
    if not torch.isfinite(weights).all():
        raise FloatingPointError("逆密度权重溢出或非有限")
    mean = float(weights.mean())
    standard_error = float(weights.std(unbiased=True)) / math.sqrt(count)
    scaled = weights / weights.max()
    ess = float(scaled.sum().square() / scaled.square().sum())
    if mean <= 0 or not all(math.isfinite(value) for value in (mean, standard_error, ess)):
        raise FloatingPointError("体积、标准误或 ESS 非有限/无正均值")
    return {"status": "ok", "volume_m4": mean * JACOBIAN_M4,
            "volume_mc_se_m4": standard_error * JACOBIAN_M4,
            "relative_se": standard_error / mean, "ess": ess, "hit_count": hits}


def distribution_rows(item: dict, parameters: tuple, backend) -> list[dict]:
    means, chol, logits = parameters
    random_seed = deterministic_seed(item)
    generator = torch.Generator(device="cpu").manual_seed(random_seed)
    draws = backend.mixture_sample(means, chol, logits, "gaussian", max(SAMPLE_COUNTS), generator)
    logp = backend.symmetric_log_prob(draws, means, chol, logits, "gaussian")
    if not torch.isfinite(logp).all():
        raise FloatingPointError("采样对称密度含 NaN/Inf")
    rows = []
    previous = {}
    for count in SAMPLE_COUNTS:
        for alpha in ALPHAS:
            original = item["alpha_data"][f"{alpha:.2f}"]
            estimate = volume_estimate(logp[:count], original["threshold_logp_unit"])
            old_volume = previous.get(alpha)
            current = estimate["volume_m4"]
            change = current / old_volume - 1 if current is not None and old_volume is not None and old_volume > 0 else None
            original_volume = original["original_volume_m4"]
            row = {
                "method": item["method"], "seed": item["seed"], "head": item["head"],
                "sample_id": item["sample_id"], "selection_rank": item["rank_in_group"],
                "alpha": alpha, "importance_samples": count,
                "fixed_threshold_logp_unit": original["threshold_logp_unit"],
                "original_threshold_samples": original["original_threshold_samples"],
                "original_4096_volume_m4": original_volume,
                "original_4096_relative_se": original["original_relative_se"],
                "original_4096_ess": original["original_ess"],
                **estimate,
                "adjacent_prefix_relative_change": change,
                "adjacent_prefix_absolute_relative_change": abs(change) if change is not None else None,
                "relative_change_from_original_4096": current / original_volume - 1 if current is not None and original_volume > 0 else None,
                "original_4096_relative_to_current": original_volume / current - 1 if current is not None and current > 0 else None,
                "new_random_stream_seed": random_seed,
                "uncertainty_scope": "conditional on fixed saved threshold; same importance estimator with independent random stream",
            }
            rows.append(row)
            previous[alpha] = current
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"禁止写出空结果：{path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def convergence_summary(rows: list[dict]) -> list[dict]:
    summary = []
    for method in ("pi_mdfml_pure_nll", "mlp_gmm_time_matched"):
        for count in SAMPLE_COUNTS:
            for alpha in ALPHAS:
                group = [row for row in rows if row["method"] == method
                         and row["importance_samples"] == count and row["alpha"] == alpha]
                valid = [row for row in group if row["status"] == "ok"]
                relative_errors = [row["relative_se"] for row in valid]
                changes = [row["adjacent_prefix_absolute_relative_change"] for row in valid
                           if row["adjacent_prefix_absolute_relative_change"] is not None]
                summary.append({
                    "method": method, "importance_samples": count, "alpha": alpha,
                    "selected_distribution_count": len(group), "valid_count": len(valid),
                    "failed_or_zero_hit_count": len(group) - len(valid),
                    "median_relative_se": float(np.median(relative_errors)) if relative_errors else None,
                    "p95_relative_se": float(np.quantile(relative_errors, 0.95)) if relative_errors else None,
                    "maximum_relative_se": max(relative_errors) if relative_errors else None,
                    "minimum_ess": min(row["ess"] for row in valid) if valid else None,
                    "median_adjacent_absolute_relative_change": float(np.median(changes)) if changes else None,
                    "p95_adjacent_absolute_relative_change": float(np.quantile(changes, 0.95)) if changes else None,
                    "maximum_adjacent_absolute_relative_change": max(changes) if changes else None,
                    "note": "selected worst original relative-SE cases; fixed thresholds; not an independent integration method",
                })
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--p0c-root", type=Path, default=DEFAULT_P0C)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--poll-seconds", type=float, default=15)
    parser.add_argument("--maximum-wait-seconds", type=float, default=0,
                        help="0 表示持续等待；到期只报告 pending，不能报告完成")
    parser.add_argument("--no-wait", action="store_true", help="缺文件时返回 pending/退出码2")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    try:
        if not 1 <= args.poll_seconds <= 60 or args.maximum_wait_seconds < 0:
            raise ValueError("轮询间隔须为 1–60 秒，最大等待须非负")
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(f"输出目录非空，禁止覆盖旧诊断：{output_dir}")
        methods = input_methods(args.root, args.p0c_root)
        if not wait_for_inputs(required_inputs(methods, args.p0c_root), args.poll_seconds,
                               args.maximum_wait_seconds, args.no_wait):
            print(json.dumps({"status": "pending_missing_inputs", "completed": False}, ensure_ascii=False))
            return 2
        torch.set_num_threads(1)
        output_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        selected, mean_rows, input_hashes = read_metrics_and_select(methods)
        parameters = load_selected_parameters(selected, methods, input_hashes)
        backend_path = args.p0c_root / "run_p0c_fair_probabilistic_baselines.py"
        backend = load_backend(backend_path)
        if float(backend.VOLUME_JACOBIAN_M4) != JACOBIAN_M4:
            raise ValueError("后端四维雅可比与诊断设置不同")
        metadata = {
            "status": "running", "training_performed": False, "hydrological_cases_generated": 0,
            "scope": "fixed saved thresholds, independent new random stream, same importance estimator",
            "threshold_error_included": False, "independent_integration_method": False,
            "selected_distributions": len(selected), "expected_output_rows": 1440,
            "mean_volume_mc_se_rows": len(mean_rows), "sample_counts": list(SAMPLE_COUNTS),
            "stream_namespace": STREAM_NAMESPACE, "volume_jacobian_m4": JACOBIAN_M4,
            "device": "cpu", "torch_threads": torch.get_num_threads(), "torch": torch.__version__,
            "backend_sha256": sha256_file(backend_path), "script_sha256": sha256_file(Path(__file__)),
            "completed_distributions": 0, "failures": [],
        }
        atomic_json(output_dir / "selected_distributions.json", {"selection": selected})
        atomic_json(output_dir / "input_hashes.json", {"inputs": input_hashes})
        write_csv(output_dir / "mean_volume_conditional_mc_se.csv", mean_rows)
        atomic_json(output_dir / "manifest.json", metadata)
        all_rows = []
        for index, item in enumerate(selected, 1):
            key = (item["method"], item["seed"], item["head"], item["sample_id"])
            try:
                rows = distribution_rows(item, parameters[key], backend)
                zero_hits = [row for row in rows if row["status"] != "ok"]
                if zero_hits:
                    metadata["failures"].append({"distribution": list(key), "reason": "zero_hits",
                                                 "affected_rows": len(zero_hits)})
            except Exception as error:
                metadata["failures"].append({"distribution": list(key), "reason": type(error).__name__, "error": str(error)})
                rows = [{"method": item["method"], "seed": item["seed"], "head": item["head"],
                         "sample_id": item["sample_id"], "alpha": alpha, "importance_samples": count,
                         "status": "failed", "error": f"{type(error).__name__}: {error}"}
                        for count in SAMPLE_COUNTS for alpha in ALPHAS]
            all_rows.extend(rows)
            # 每个分布保存一次，异常或中断时仍保留已完成分布；不重试计算以追求通过。
            fields = list(dict.fromkeys(name for row in all_rows for name in row))
            temp = output_dir / "convergence_metrics.csv.tmp"
            with temp.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(all_rows)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, output_dir / "convergence_metrics.csv")
            metadata["completed_distributions"] = index
            atomic_json(output_dir / "manifest.json", metadata)
            print(json.dumps({"status": "running", "completed_distributions": index,
                              "total": len(selected), "failure_count": len(metadata["failures"])}, ensure_ascii=False), flush=True)
        metadata["status"] = "completed_with_failures" if metadata["failures"] else "completed"
        metadata["output_rows"] = len(all_rows)
        write_csv(output_dir / "convergence_summary.csv", convergence_summary(all_rows))
        metadata["elapsed_seconds"] = time.perf_counter() - started
        metadata["result_files"] = {path.name: sha256_file(path) for path in (
            output_dir / "selected_distributions.json", output_dir / "input_hashes.json",
            output_dir / "mean_volume_conditional_mc_se.csv", output_dir / "convergence_metrics.csv",
            output_dir / "convergence_summary.csv")}
        atomic_json(output_dir / "manifest.json", metadata)
        print(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False))
        return 1 if metadata["failures"] else 0
    except Exception as error:
        failure = {"status": "failed", "completed": False, "training_performed": False,
                   "error_type": type(error).__name__, "error": str(error)}
        if output_dir.is_dir() and not (output_dir / "manifest.json").exists():
            atomic_json(output_dir / "input_failure.json", failure)
        print(json.dumps(failure, ensure_ascii=False, indent=2, allow_nan=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
