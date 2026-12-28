# -*- coding: utf-8 -*-
"""从已保存的混合分布参数复算联合区域体积收敛；不训练、不运行模型前向。"""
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
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(r"F:\PI-MDFML_research_workstream_B")
P0C_ROOT = PROJECT_ROOT / "P0C_公平概率基线_20261029_数据对齐修正"
BACKEND_PATH = P0C_ROOT / "run_p0c_fair_probabilistic_baselines.py"
OUTPUT_ROOT = PROJECT_ROOT / "P0_followup_20261030" / "P0_4_volume_convergence" / "results"
METHODS = ("mlp_gmm", "mlp_student_t", "pi_mdfml")
FAMILIES = {"mlp_gmm": "gaussian", "mlp_student_t": "student_t", "pi_mdfml": "gaussian"}
SEEDS = (42, 123, 2024, 2025, 3407)
HEADS = ("known", "unknown")
ALPHAS = (0.50, 0.80, 0.90, 0.95)
PREFIXES = (4096, 8192, 16384, 32768)
STRATUM_COUNT = 10
THRESHOLD_SAMPLES = 65536
UNIFORM_SAMPLES_FULL = 1000000
UNIFORM_SAMPLES_PILOT = 100000
CHUNK_SIZE = 16384


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def deterministic_seed(*parts):
    value = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big") % (2**63 - 1)


def load_backend():
    if not BACKEND_PATH.is_file():
        raise FileNotFoundError(f"缺少冻结 P0-C 评价后端：{BACKEND_PATH}")
    spec = importlib.util.spec_from_file_location("p0_4_p0c_backend", BACKEND_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("无法载入冻结 P0-C 评价后端")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def choose_distributions():
    selected = []
    hard_cases = []
    for method in METHODS:
        for seed in SEEDS:
            metric_path = P0C_ROOT / "metrics" / f"{method}_seed_{seed}.csv"
            prediction_path = P0C_ROOT / "predictions" / f"{method}_seed_{seed}.npz"
            if not metric_path.is_file() or not prediction_path.is_file():
                raise FileNotFoundError(f"缺少已保存的 P0-C 结果：{metric_path} 或 {prediction_path}")
            rows = read_rows(metric_path)
            for head in HEADS:
                eligible = [
                    row for row in rows
                    if row["head"] == head and float(row["alpha"]) == 0.95
                    and row.get("volume_relative_se") not in (None, "", "None")
                ]
                if len(eligible) != 800:
                    raise ValueError(f"95% 体积误差记录数应为 800：{method}, seed={seed}, head={head}, count={len(eligible)}")
                eligible.sort(key=lambda row: float(row["volume_relative_se"]))
                indices = np.linspace(0, len(eligible) - 1, STRATUM_COUNT).round().astype(int)
                stratum = [eligible[int(index)] for index in indices]
                for row in stratum:
                    selected.append({
                        "method": method,
                        "family": FAMILIES[method],
                        "seed": seed,
                        "head": head,
                        "sample_id": int(row["sample_id"]),
                        "old_rel_se_95": float(row["volume_relative_se"]),
                        "prediction_path": str(prediction_path),
                        "prediction_sha256": sha256_file(prediction_path),
                        "metrics_path": str(metric_path),
                        "metrics_sha256": sha256_file(metric_path),
                    })
                hard_case = dict(max(stratum, key=lambda row: float(row["volume_relative_se"])))
                hard_case.update({
                    "method": method,
                    "family": FAMILIES[method],
                    "seed": seed,
                    "head": head,
                    "sample_id": int(hard_case["sample_id"]),
                    "old_rel_se_95": float(hard_case["volume_relative_se"]),
                    "prediction_path": str(prediction_path),
                    "prediction_sha256": sha256_file(prediction_path),
                    "metrics_path": str(metric_path),
                    "metrics_sha256": sha256_file(metric_path),
                })
                hard_cases.append(hard_case)
    if len(selected) != 300 or len(hard_cases) != 30:
        raise RuntimeError(f"分层抽样数量错误：selected={len(selected)}, uniform={len(hard_cases)}")
    return selected, hard_cases


def load_distribution(item):
    path = Path(item["prediction_path"])
    with np.load(path, allow_pickle=False) as archive:
        key = item["head"]
        means = np.asarray(archive[f"{key}_means"][item["sample_id"]], dtype=np.float64)
        chol = np.asarray(archive[f"{key}_chol"][item["sample_id"]], dtype=np.float64)
        logits = np.asarray(archive[f"{key}_logits"][item["sample_id"]], dtype=np.float64)
        sample_id = int(archive["sample_id"][item["sample_id"]])
    if sample_id != item["sample_id"]:
        raise ValueError(f"概率参数案例编号不匹配：{item['method']}, {item['seed']}, {item['head']}, {sample_id}")
    if means.shape != (5, 4) or chol.shape != (5, 4, 4) or logits.shape != (5,):
        raise ValueError(f"概率参数形状不符：{item}")
    if not all(np.isfinite(value).all() for value in (means, chol, logits)):
        raise FloatingPointError(f"概率参数含非有限值：{item}")
    if not np.all(np.diagonal(chol, axis1=-2, axis2=-1) > 0):
        raise ValueError(f"Cholesky 对角元素非正：{item}")
    if not np.allclose(chol, np.tril(chol), rtol=0.0, atol=1e-12):
        raise ValueError(f"Cholesky 参数不是下三角矩阵：{item}")
    return (
        torch.as_tensor(means, dtype=torch.float64),
        torch.as_tensor(chol, dtype=torch.float64),
        torch.as_tensor(logits, dtype=torch.float64),
    )


def draw_log_density(backend, means, chol, logits, family, count, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    draws = backend.mixture_sample(means, chol, logits, family, count, generator)
    logp = backend.symmetric_log_prob(draws, means, chol, logits, family)
    if logp.shape != (count,) or not torch.isfinite(logp).all():
        raise FloatingPointError("抽样对数密度形状异常或包含非有限值")
    return draws, logp


def volume_summary(logp, log_threshold, count, jacobian):
    selected = logp[:count]
    included = selected >= log_threshold
    weights = torch.zeros_like(selected)
    if bool(included.any()):
        weights[included] = torch.exp(-selected[included])
    estimate_unit = float(weights.mean())
    se_unit = float(weights.std(unbiased=True) / math.sqrt(count))
    sum_w = float(weights.sum())
    sum_w2 = float(weights.square().sum())
    ess = sum_w * sum_w / sum_w2 if sum_w2 > 0 else 0.0
    estimate = estimate_unit * jacobian
    se = se_unit * jacobian
    return {
        "sample_count": count,
        "threshold_logp_unit": float(log_threshold),
        "volume_m4": estimate,
        "mc_se_m4": se,
        "relative_se": se / estimate if estimate > 0 else None,
        "ess": ess,
        "hits": int(included.sum()),
        "zero_hits": not bool(included.any()),
    }


def threshold_values(backend, means, chol, logits, family, item, replicate):
    seed = deterministic_seed("p0-4", item["method"], item["seed"], item["head"],
                              item["sample_id"], "threshold", replicate)
    _, logp = draw_log_density(backend, means, chol, logits, family, THRESHOLD_SAMPLES, seed)
    return {
        alpha: float(torch.quantile(logp, torch.tensor(1.0 - alpha, dtype=torch.float64)))
        for alpha in ALPHAS
    }


def bounding_box(means, chol, family, log_threshold, df):
    permutation = torch.tensor([2, 3, 0, 1], dtype=torch.long)
    candidates = []
    for candidate_means, candidate_chol in (
        (means, chol),
        (means[:, permutation], chol[:, permutation][:, :, permutation]),
    ):
        covariance = candidate_chol @ candidate_chol.transpose(-1, -2)
        sign, logdet = torch.linalg.slogdet(covariance)
        if not bool((sign > 0).all()):
            raise ValueError("协方差不是正定矩阵，无法构造均匀积分外包盒")
        for index in range(len(candidate_means)):
            if family == "gaussian":
                max_log_density = -2.0 * math.log(2.0 * math.pi) - 0.5 * float(logdet[index])
                radius_square = 2.0 * (max_log_density - log_threshold)
            elif family == "student_t":
                max_log_density = (
                    math.lgamma((df + 4.0) / 2.0) - math.lgamma(df / 2.0)
                    - 2.0 * math.log(df * math.pi) - 0.5 * float(logdet[index])
                )
                log_ratio = max_log_density - log_threshold
                if log_ratio < 0:
                    continue
                exponent = 2.0 * log_ratio / (df + 4.0)
                if exponent > 700:
                    raise OverflowError("Student-t 外包盒半径过大，有限均匀积分不稳定")
                radius_square = df * math.expm1(exponent)
            else:
                raise ValueError(f"未知分布族：{family}")
            if radius_square < 0:
                continue
            radius = math.sqrt(radius_square) * torch.sqrt(torch.diagonal(covariance[index]))
            candidates.append((candidate_means[index] - radius, candidate_means[index] + radius))
    if not candidates:
        raise ValueError("概率区域没有可构造的高斯/Student-t 分量外包盒")
    low = torch.stack([pair[0] for pair in candidates]).amin(dim=0)
    high = torch.stack([pair[1] for pair in candidates]).amax(dim=0)
    width = high - low
    if not torch.isfinite(width).all() or not bool((width > 0).all()):
        raise FloatingPointError("有限积分盒宽度无效")
    return low, high, float(width.prod())


def uniform_estimates(backend, means, chol, logits, family, thresholds, count, seed, df, jacobian):
    estimates = {}
    generator = torch.Generator(device="cpu").manual_seed(seed)
    boxes = {alpha: bounding_box(means, chol, family, thresholds[alpha], df) for alpha in ALPHAS}
    union_low = torch.stack([boxes[alpha][0] for alpha in ALPHAS]).amin(dim=0)
    union_high = torch.stack([boxes[alpha][1] for alpha in ALPHAS]).amax(dim=0)
    union_volume = float((union_high - union_low).prod())
    hits = {alpha: 0 for alpha in ALPHAS}
    processed = 0
    while processed < count:
        batch_count = min(CHUNK_SIZE, count - processed)
        unit = torch.rand((batch_count, 4), generator=generator, dtype=torch.float64)
        points = union_low + unit * (union_high - union_low)
        logp = backend.symmetric_log_prob(points, means, chol, logits, family)
        if not torch.isfinite(logp).all():
            raise FloatingPointError("均匀积分密度包含非有限值")
        for alpha in ALPHAS:
            hits[alpha] += int((logp >= thresholds[alpha]).sum())
        processed += batch_count

    for alpha in ALPHAS:
        box_volume = union_volume
        proportion = hits[alpha] / count
        volume_unit = box_volume * proportion
        se_unit = box_volume * math.sqrt(proportion * (1.0 - proportion) / count)
        estimates[alpha] = {
            "uniform_samples": count,
            "box_volume_unit4": box_volume,
            "box_hit_count": hits[alpha],
            "uniform_volume_m4": volume_unit * jacobian,
            "uniform_mc_se_m4": se_unit * jacobian,
            "uniform_relative_se": se_unit / volume_unit if volume_unit > 0 else None,
        }
    return estimates


def append_rows(path, rows):
    if not rows:
        return
    exists = path.exists()
    output_encoding = "utf-8" if exists else "utf-8-sig"
    with path.open("a", encoding=output_encoding, newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="raise")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def process_item(backend, item, full_uniform, uniform_count, threshold_repeats):
    means, chol, logits = load_distribution(item)
    family = item["family"]
    volume_seed = deterministic_seed("p0-4", item["method"], item["seed"], item["head"],
                                     item["sample_id"], "volume")
    _, volume_logp = draw_log_density(backend, means, chol, logits, family, PREFIXES[-1], volume_seed)
    thresholds = threshold_values(backend, means, chol, logits, family, item, 0)
    rows = []
    for alpha in ALPHAS:
        previous_volume = None
        for count in PREFIXES:
            result = volume_summary(volume_logp, thresholds[alpha], count, backend.VOLUME_JACOBIAN_M4)
            change = None if previous_volume is None else (
                abs(result["volume_m4"] - previous_volume) / previous_volume if previous_volume > 0 else None
            )
            row = {
                "method": item["method"],
                "family": family,
                "seed": item["seed"],
                "head": item["head"],
                "sample_id": item["sample_id"],
                "old_rel_se_95": item["old_rel_se_95"],
                "alpha": alpha,
                "threshold_replicate": 0,
                "independent_threshold_samples": THRESHOLD_SAMPLES,
                "selected_volume_samples": count,
                **{key: result[key] for key in ("volume_m4", "mc_se_m4", "relative_se", "ess", "hits", "zero_hits")},
                "change_from_previous_prefix": change,
            }
            rows.append(row)
            previous_volume = result["volume_m4"]

    cross_rows = []
    if full_uniform:
        uniform_seed = deterministic_seed("p0-4", item["method"], item["seed"], item["head"],
                                          item["sample_id"], "uniform")
        estimates = uniform_estimates(
            backend, means, chol, logits, family, thresholds, uniform_count,
            uniform_seed, backend.STUDENT_T_DF, backend.VOLUME_JACOBIAN_M4,
        )
        for alpha in ALPHAS:
            importance = volume_summary(volume_logp, thresholds[alpha], PREFIXES[-1], backend.VOLUME_JACOBIAN_M4)
            other = estimates[alpha]
            combined_se = math.sqrt(importance["mc_se_m4"] ** 2 + other["uniform_mc_se_m4"] ** 2)
            difference = abs(importance["volume_m4"] - other["uniform_volume_m4"])
            cross_rows.append({
                "method": item["method"],
                "family": family,
                "seed": item["seed"],
                "head": item["head"],
                "sample_id": item["sample_id"],
                "alpha": alpha,
                "importance_volume_m4": importance["volume_m4"],
                "importance_mc_se_m4": importance["mc_se_m4"],
                **other,
                "absolute_difference_m4": difference,
                "combined_mc_se_m4": combined_se,
                "difference_in_combined_se": difference / combined_se if combined_se > 0 else None,
            })

    threshold_rows = []
    if threshold_repeats > 1:
        replicate_volumes = {alpha: [] for alpha in ALPHAS}
        for replicate in range(1, threshold_repeats):
            repeated = threshold_values(backend, means, chol, logits, family, item, replicate)
            for alpha in ALPHAS:
                value = volume_summary(volume_logp, repeated[alpha], PREFIXES[-1], backend.VOLUME_JACOBIAN_M4)
                replicate_volumes[alpha].append(value["volume_m4"])
                threshold_rows.append({
                    "method": item["method"],
                    "family": family,
                    "seed": item["seed"],
                    "head": item["head"],
                    "sample_id": item["sample_id"],
                    "alpha": alpha,
                    "threshold_replicate": replicate,
                    "threshold_logp_unit": repeated[alpha],
                    "importance_volume_m4_at_32768": value["volume_m4"],
                    "importance_mc_se_m4": value["mc_se_m4"],
                    "relative_se": value["relative_se"],
                    "hits": value["hits"],
                })
        for alpha in ALPHAS:
            base = volume_summary(volume_logp, thresholds[alpha], PREFIXES[-1], backend.VOLUME_JACOBIAN_M4)
            values = [base["volume_m4"]] + replicate_volumes[alpha]
            threshold_rows.append({
                "method": item["method"],
                "family": family,
                "seed": item["seed"],
                "head": item["head"],
                "sample_id": item["sample_id"],
                "alpha": alpha,
                "threshold_replicate": "summary",
                "threshold_logp_unit": "",
                "importance_volume_m4_at_32768": float(np.mean(values)),
                "importance_mc_se_m4": "",
                "relative_se": float(np.std(values, ddof=1) / np.mean(values)) if len(values) > 1 else None,
                "hits": "",
            })
    return rows, cross_rows, threshold_rows


def run(mode, threads, uniform_count, threshold_repeats):
    if threads < 1 or threads > 64:
        raise ValueError("线程数必须在 1 到 64 之间")
    if uniform_count < 10000:
        raise ValueError("均匀积分样本至少为 10,000")
    if threshold_repeats < 1 or threshold_repeats > 5:
        raise ValueError("阈值独立重复数须在 1 到 5 之间")
    torch.set_num_threads(threads)
    backend = load_backend()
    selected, hard_cases = choose_distributions()
    if mode == "pilot":
        indices = np.linspace(0, len(selected) - 1, 10).round().astype(int)
        selected = [selected[int(index)] for index in indices]
        hard_cases = [item for item in hard_cases if item in selected]
        if not hard_cases:
            hard_cases = [selected[-1]]
        uniform_count = min(uniform_count, UNIFORM_SAMPLES_PILOT)
        threshold_repeats = min(threshold_repeats, 2)
    elif mode == "full":
        if len(selected) != 300 or len(hard_cases) != 30:
            raise RuntimeError("完整模式必须包含 300 个分层分布和 30 个独立积分案例")
    else:
        raise ValueError(f"未知运行模式：{mode}")

    run_dir = OUTPUT_ROOT / mode
    if run_dir.exists():
        raise FileExistsError(f"输出目录已存在，为保护旧结果拒绝覆盖：{run_dir}")
    run_dir.mkdir(parents=True)
    cross_keys = {(item["method"], item["seed"], item["head"], item["sample_id"]) for item in hard_cases}
    volume_path = run_dir / "volume_convergence.csv"
    cross_path = run_dir / "independent_uniform_crosscheck.csv"
    threshold_path = run_dir / "threshold_repeatability.csv"
    started = time.perf_counter()
    completed = 0
    for item in selected:
        key = (item["method"], item["seed"], item["head"], item["sample_id"])
        is_cross = key in cross_keys
        volume_rows, cross_rows, threshold_rows = process_item(
            backend, item, is_cross, uniform_count, threshold_repeats if is_cross else 1
        )
        append_rows(volume_path, volume_rows)
        append_rows(cross_path, cross_rows)
        append_rows(threshold_path, threshold_rows)
        completed += 1
        if completed % 10 == 0 or completed == len(selected):
            print(f"[完成] {completed}/{len(selected)} 分布；最新={item['method']}/{item['seed']}/{item['head']}/{item['sample_id']}", flush=True)
        progress = {
            "status": "in_progress",
            "mode": mode,
            "completed_distributions": completed,
            "expected_distributions": len(selected),
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }
        (run_dir / "progress.json").write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")

    manifest = {
        "status": "completed",
        "mode": mode,
        "device": "cpu",
        "torch_version": torch.__version__,
        "threads": threads,
        "distribution_count": len(selected),
        "uniform_crosscheck_count": len([key for key in cross_keys if key in {
            (item["method"], item["seed"], item["head"], item["sample_id"]) for item in selected
        }]),
        "families": FAMILIES,
        "seeds": list(SEEDS),
        "heads": list(HEADS),
        "alphas": list(ALPHAS),
        "volume_prefixes": list(PREFIXES),
        "threshold_samples": THRESHOLD_SAMPLES,
        "uniform_samples_per_crosscheck": uniform_count,
        "threshold_repeats_per_crosscheck": threshold_repeats,
        "selection_rule": "每个模型×种子×水头层内按既有95%区域相对标准误排序，等距抽取10个；独立均匀积分选各层十个中的最大旧相对标准误案例",
        "metric_source_hashes": sorted({item["metrics_sha256"] for item in selected}),
        "prediction_source_hashes": sorted({item["prediction_sha256"] for item in selected}),
        "backend_sha256": sha256_file(BACKEND_PATH),
        "script_sha256": sha256_file(Path(__file__)),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "outputs": [volume_path.name, cross_path.name, threshold_path.name],
        "region_box_note": "均匀积分盒由各混合分量密度超水平椭球的坐标外包盒并集构成，并包含交换后的椭球；不是对全空间体积作无界截断近似。",
    }
    manifest_path = run_dir / "manifest.json"
    temp = manifest_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, manifest_path)
    print(json.dumps({"run_dir": str(run_dir), "elapsed_seconds": manifest["elapsed_seconds"],
                      "distributions": len(selected), "uniform_crosschecks": manifest["uniform_crosscheck_count"]},
                     ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="P0-4 联合概率区域体积数值收敛与独立积分核验")
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--uniform-samples", type=int, default=UNIFORM_SAMPLES_FULL)
    parser.add_argument("--threshold-repeats", type=int, default=3)
    args = parser.parse_args()
    run(args.mode, args.threads, args.uniform_samples, args.threshold_repeats)


if __name__ == "__main__":
    main()


