"""流式汇总已完成的 P0-A 逐案例结果，不重新运行模型推理。"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import run_physical_probability_evaluation as protocol

RESULT_DIR = Path(r"F:\PI-MDFML_research_workstream_B\P0A物理概率评价_20261028_重试01")
PROGRESS_PATH = RESULT_DIR / "progress.json"
SUMMARY_JSON = RESULT_DIR / "summary.json"
SUMMARY_CSV = RESULT_DIR / "scenario_summary.csv"


def as_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in ("true", "1"):
        return True
    if normalized in ("false", "0"):
        return False
    raise ValueError(f"布尔字段格式错误：{value!r}")


def optional_float(value: str):
    if value is None or value.strip() == "":
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("结果表包含非有限数值")
    return number


def new_group():
    return {
        "sample_ids": set(),
        "nll_m": [],
        "sampling_seconds": [],
        "alpha": {
            str(alpha): {
                "sample_ids": set(), "covered": [], "volume_m4": [],
                "volume_mc_se_m4": [], "relative_se": [], "zero_hits": [],
                "importance_ess": [],
            }
            for alpha in protocol.ALPHAS
        },
    }


def read_one_seed(seed: int, np):
    groups = {
        arm: {
            distribution: {head: new_group() for head in protocol.HEAD_MODES}
            for distribution in protocol.DISTRIBUTIONS
        }
        for arm, _, _ in protocol.ARMS
    }
    path = RESULT_DIR / f"seed_{seed}_probability_metrics.csv"
    rows_read = 0
    required_fields = {
        "sample_id", "seed", "arm", "distribution", "head", "alpha",
        "target_logp_unit", "target_covered", "nll_m", "threshold_logp_unit",
        "volume_m4", "volume_mc_se_m4", "relative_se",
        "zero_hits_not_zero_volume", "importance_ess", "sampling_seconds_four_levels",
    }
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not required_fields.issubset(reader.fieldnames):
            raise ValueError(f"seed {seed} CSV 缺少必要字段")
        for row in reader:
            rows_read += 1
            if int(row["seed"]) != seed:
                raise ValueError(f"{path.name} 中混入其他种子编号")
            arm = row["arm"]
            distribution = row["distribution"]
            head = row["head"]
            if arm not in groups or distribution not in protocol.DISTRIBUTIONS or head not in protocol.HEAD_MODES:
                raise ValueError(f"发现未定义的模型臂或分层：{arm}/{distribution}/{head}")
            alpha = float(row["alpha"])
            if alpha not in protocol.ALPHAS:
                raise ValueError(f"发现未定义的名义覆盖水平：{alpha}")

            sample_id = int(row["sample_id"])
            group = groups[arm][distribution][head]
            alpha_data = group["alpha"][str(alpha)]
            if sample_id in alpha_data["sample_ids"]:
                raise ValueError(f"seed {seed} 出现重复案例记录：{sample_id}/{arm}/{distribution}/{head}/{alpha}")
            alpha_data["sample_ids"].add(sample_id)
            alpha_data["covered"].append(as_bool(row["target_covered"]))
            alpha_data["volume_m4"].append(float(row["volume_m4"]))
            volume_se = optional_float(row["volume_mc_se_m4"])
            relative_se = optional_float(row["relative_se"])
            if volume_se is not None:
                alpha_data["volume_mc_se_m4"].append(volume_se)
            if relative_se is not None:
                alpha_data["relative_se"].append(relative_se)
            alpha_data["zero_hits"].append(as_bool(row["zero_hits_not_zero_volume"]))
            alpha_data["importance_ess"].append(float(row["importance_ess"]))

            # 每个案例只在 alpha=0.5 行计入一次 NLL 和采样用时。
            if alpha == 0.5:
                if sample_id in group["sample_ids"]:
                    raise ValueError(f"seed {seed} 的基准水平案例重复：{sample_id}/{arm}/{distribution}/{head}")
                group["sample_ids"].add(sample_id)
                group["nll_m"].append(float(row["nll_m"]))
                group["sampling_seconds"].append(float(row["sampling_seconds_four_levels"]))

    if rows_read != 12800:
        raise ValueError(f"seed {seed} CSV 应有12800行，实际为{rows_read}")
    for arm in groups:
        for distribution in protocol.DISTRIBUTIONS:
            for head in protocol.HEAD_MODES:
                group = groups[arm][distribution][head]
                if len(group["sample_ids"]) != 400 or len(group["nll_m"]) != 400:
                    raise ValueError(f"seed {seed}/{arm}/{distribution}/{head} 基准案例数不为400")
                base_ids = group["sample_ids"]
                for alpha in protocol.ALPHAS:
                    alpha_data = group["alpha"][str(alpha)]
                    if len(alpha_data["sample_ids"]) != 400 or alpha_data["sample_ids"] != base_ids:
                        raise ValueError(f"seed {seed}/{arm}/{distribution}/{head}/{alpha} 案例集合不完整或不一致")
                    for name in ("volume_m4", "importance_ess"):
                        values = alpha_data[name]
                        if len(values) != 400 or not all(math.isfinite(value) for value in values):
                            raise ValueError(f"seed {seed} 的 {name} 存在缺失或非有限值")
                    if any(value < 0 for value in alpha_data["volume_m4"] + alpha_data["importance_ess"]):
                        raise ValueError(f"seed {seed} 出现负体积或负ESS")
                if not all(math.isfinite(value) for value in group["nll_m"] + group["sampling_seconds"]):
                    raise ValueError(f"seed {seed} 的 NLL 或采样用时非有限")
    return groups


def summarize_seed(seed: int, groups, rmse_report, np, scipy_stats):
    result = {}
    historical = next(row for row in rmse_report["per_seed_results"] if int(row["seed"]) == seed)
    for arm, _, _ in protocol.ARMS:
        result[arm] = {}
        for distribution in protocol.DISTRIBUTIONS:
            result[arm][distribution] = {}
            for head in protocol.HEAD_MODES:
                group = groups[arm][distribution][head]
                scenario_key = f"{distribution}/{head}"
                scenario_rmse = historical["scenarios"][scenario_key]
                summary = {
                    "n_test_cases": 400,
                    "rmse_m_historical_existing_report": float(scenario_rmse[f"{arm}_rmse_m"]),
                    "nll_m_mean": float(np.mean(group["nll_m"])),
                    "nll_m_case_sd": float(np.std(group["nll_m"], ddof=1)),
                    "alpha": {},
                }
                for alpha in protocol.ALPHAS:
                    data = group["alpha"][str(alpha)]
                    successes = sum(data["covered"])
                    volume_ses = data["volume_mc_se_m4"]
                    relative_ses = data["relative_se"]
                    summary["alpha"][str(alpha)] = {
                        "covered_count": successes,
                        "n_test_cases": 400,
                        "coverage": successes / 400,
                        "coverage_95ci_conditional_on_sampled_thresholds": protocol.exact_binomial_interval(
                            scipy_stats.beta, successes, 400,
                        ),
                        "volume_mean_m4": float(np.mean(data["volume_m4"])),
                        "volume_mean_mc_se_m4_conditional_on_thresholds": (
                            None if len(volume_ses) != 400 else float(math.sqrt(sum(value * value for value in volume_ses)) / 400)
                        ),
                        "volume_case_sd_m4": float(np.std(data["volume_m4"], ddof=1)),
                        "worst_volume_relative_se": None if len(relative_ses) != 400 else max(relative_ses),
                        "fraction_volume_relative_se_under_5pct": sum(value <= 0.05 for value in relative_ses) / 400,
                        "zero_hit_cases": sum(data["zero_hits"]),
                        "median_importance_ess": float(np.median(data["importance_ess"])),
                    }
                summary["sampling_seconds_total"] = float(sum(group["sampling_seconds"]))
                result[arm][distribution][head] = summary
    return result


def make_paired_summary(per_seed, np, scipy_stats):
    paired = {}
    overall = {}
    for distribution in protocol.DISTRIBUTIONS:
        for head in protocol.HEAD_MODES:
            scenario = f"{distribution}/{head}"
            overall[scenario] = {}
            paired[scenario] = {}
            for metric in ("rmse_m_historical_existing_report", "nll_m_mean"):
                values = {
                    arm: [per_seed[seed][arm][distribution][head][metric] for seed in protocol.SEEDS]
                    for arm, _, _ in protocol.ARMS
                }
                overall_key = "rmse_m_historical" if metric == "rmse_m_historical_existing_report" else metric
                overall[scenario][overall_key] = {
                    arm: {
                        "mean_across_seed_means": float(np.mean(seed_values)),
                        "sd_across_seed_means": float(np.std(seed_values, ddof=1)),
                        "seed_values": seed_values,
                    }
                    for arm, seed_values in values.items()
                }
                differences = [values["ordered"][index] - values["symmetric"][index] for index in range(len(protocol.SEEDS))]
                paired[scenario][overall_key] = protocol.confidence_interval_t(scipy_stats, differences)

            for alpha in protocol.ALPHAS:
                key = str(alpha)
                overall[scenario].setdefault("alpha", {})[key] = {}
                paired[scenario].setdefault("alpha", {})[key] = {}
                for metric in ("coverage", "volume_mean_m4"):
                    values = {
                        arm: [per_seed[seed][arm][distribution][head]["alpha"][key][metric] for seed in protocol.SEEDS]
                        for arm, _, _ in protocol.ARMS
                    }
                    overall[scenario]["alpha"][key][metric] = {
                        arm: {
                            "mean_across_seed_means": float(np.mean(seed_values)),
                            "sd_across_seed_means": float(np.std(seed_values, ddof=1)),
                            "seed_values": seed_values,
                        }
                        for arm, seed_values in values.items()
                    }
                    differences = [values["ordered"][index] - values["symmetric"][index] for index in range(len(protocol.SEEDS))]
                    paired[scenario]["alpha"][key][metric] = protocol.confidence_interval_t(scipy_stats, differences)
    return {"per_seed": per_seed, "overall_across_seeds": overall, "paired_differences_ordered_minus_symmetric": paired}


def summary_csv_rows(summary):
    rows = []
    for scenario, metrics in summary["overall_across_seeds"].items():
        for metric_name, by_arm in metrics.items():
            if metric_name == "alpha":
                continue
            for arm, values in by_arm.items():
                rows.append({
                    "scenario": scenario, "metric": metric_name, "alpha": "", "arm": arm,
                    "mean_across_seeds": values["mean_across_seed_means"],
                    "sd_across_seeds": values["sd_across_seed_means"],
                })
        for alpha, alpha_metrics in metrics.get("alpha", {}).items():
            for metric_name, by_arm in alpha_metrics.items():
                for arm, values in by_arm.items():
                    rows.append({
                        "scenario": scenario, "metric": metric_name, "alpha": alpha, "arm": arm,
                        "mean_across_seeds": values["mean_across_seed_means"],
                        "sd_across_seeds": values["sd_across_seed_means"],
                    })
    return rows


def main():
    if not RESULT_DIR.is_dir():
        raise FileNotFoundError(f"F盘结果目录不存在：{RESULT_DIR}")
    if SUMMARY_JSON.exists() or SUMMARY_CSV.exists():
        raise FileExistsError("最终汇总文件已存在；拒绝覆盖")
    progress = json.loads(PROGRESS_PATH.read_text(encoding="utf-8"))
    if progress.get("status") != "running" or progress.get("completed_seeds") != list(protocol.SEEDS):
        raise RuntimeError("运行进度未显示20个种子全部完成")
    if progress.get("completed_model_case_head_groups") != 64000 or progress.get("active_seed") is not None:
        raise RuntimeError("完成组合数或活动种子状态不正确")

    np, _, environment = protocol.runtime()
    import scipy
    from scipy import stats as scipy_stats

    rmse_report = protocol.read_json(protocol.RMSE_REPORT)
    per_seed = {}
    seed_hashes = {}
    finalization_started = time.perf_counter()
    for seed in protocol.SEEDS:
        path = RESULT_DIR / f"seed_{seed}_probability_metrics.csv"
        if not path.is_file():
            raise FileNotFoundError(f"缺少完整种子文件：{path.name}")
        seed_hashes[str(seed)] = protocol.sha256_file(path)
        groups = read_one_seed(seed, np)
        per_seed[seed] = summarize_seed(seed, groups, rmse_report, np, scipy_stats)
        del groups

    summary = make_paired_summary(per_seed, np, scipy_stats)
    training = protocol.read_json(protocol.TRAINING_REPORT)
    manifest = protocol.read_json(protocol.DATA_MANIFEST)
    evidence_hashes = {
        "dataset_sha256": protocol.sha256_file(protocol.DATA),
        "training_report_sha256": protocol.sha256_file(protocol.TRAINING_REPORT),
        "rmse_report_sha256": protocol.sha256_file(protocol.RMSE_REPORT),
        "data_manifest_sha256": protocol.sha256_file(protocol.DATA_MANIFEST),
        "protocol_sha256": protocol.sha256_file(protocol.PROTOCOL),
        "data_generator_sha256": protocol.sha256_file(protocol.DATA_GENERATOR),
        "source_sha256": {relative: protocol.sha256_file(protocol.PROJECT / relative) for relative in protocol.SOURCE_FILES},
        "checkpoint_sha256": {},
    }
    for seed in protocol.SEEDS:
        pair = next(item for item in training["pairs"] if int(item["seed"]) == seed)
        for arm, folder, variant in protocol.ARMS:
            checkpoint = protocol.RUN / folder / variant / f"pi_mdfml_seed{seed}.pt"
            digest = protocol.sha256_file(checkpoint)
            if digest != pair[arm]["checkpoint_sha256"]:
                raise RuntimeError(f"汇总时发现检查点哈希变化：{seed}/{arm}")
            evidence_hashes["checkpoint_sha256"][f"{seed}/{arm}"] = digest
    if evidence_hashes["dataset_sha256"] != training["dataset_sha256"]:
        raise RuntimeError("汇总时数据集哈希与训练报告不一致")

    # 将进度文件中的本地时间按系统本地时区解释，兼容缺少tzdata的Windows运行环境。
    started_local = datetime.fromisoformat(progress["started_utc_local"]).astimezone()
    evaluation_wall_seconds = (datetime.now().astimezone() - started_local).total_seconds()
    result = {
        "status": "completed",
        "scope": "既有GWF+GWT RMSE测试基准上的补充未校准概率评价；不是独立新测试",
        "training_performed": False,
        "test_set_previously_used_for_rmse": True,
        "test_set_used_for_new_probability_metrics": True,
        "probability_metrics_calibrated": False,
        "execution_attempt": "retry01_after_first_attempt_failed_before_any_complete_case_record; streamed_posthoc_finalization",
        "previous_failed_progress_sha256": protocol.sha256_file(protocol.PREVIOUS_FAILED_PROGRESS),
        "unique_test_cases": 800,
        "model_case_head_groups": 64000,
        "level_records": 256000,
        "distributions": list(protocol.DISTRIBUTIONS),
        "head_conditions": list(protocol.HEAD_MODES),
        "seeds": list(protocol.SEEDS),
        "threshold_samples": protocol.THRESHOLD_SAMPLES,
        "importance_samples": protocol.IMPORTANCE_SAMPLES,
        "alphas": list(protocol.ALPHAS),
        "volume_definition": "full labelled ordered R4 Lebesgue volume of symmetric joint HPD region; both source permutations included",
        "nll_definition": "exact symmetric joint log-density in physical m^-4, fixed coordinate Jacobian 9e8 m^4",
        "coverage_interval_scope": "95% exact binomial intervals conditional on fitted model and sampled thresholds",
        "volume_mc_error_scope": "importance-sampling SE conditional on sampled threshold; excludes threshold Monte Carlo and model uncertainty",
        "evaluation_wall_seconds_including_streamed_finalization": evaluation_wall_seconds,
        "streamed_finalization_seconds": time.perf_counter() - finalization_started,
        "environment": environment,
        "plan_sha256": protocol.PLAN_SHA256,
        "execution_script_sha256": protocol.sha256_file(protocol.ROOT / "run_physical_probability_evaluation.py"),
        "finalizer_script_sha256": protocol.sha256_file(Path(__file__)),
        "evidence_hashes": evidence_hashes,
        "seed_csv_sha256": seed_hashes,
        "summary": summary,
        "per_seed_csv_files": [f"seed_{seed}_probability_metrics.csv" for seed in protocol.SEEDS],
        "finalization_note": "原运行已完成并写出全部逐案例种子文件，但在进程内存汇总阶段未生成总汇总；本文件逐种子流式读取现有CSV完成统计，没有重跑模型推理。",
    }
    SUMMARY_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    rows = summary_csv_rows(summary)
    with SUMMARY_CSV.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["scenario", "metric", "alpha", "arm", "mean_across_seeds", "sd_across_seeds"])
        writer.writeheader()
        writer.writerows(rows)
    progress.update({
        "status": "completed", "active_seed": None,
        "completed_seeds": list(protocol.SEEDS),
        "completed_model_case_head_groups": 64000,
        "level_records": 256000,
        "finalizer_script_sha256": result["finalizer_script_sha256"],
        "summary_json_sha256": protocol.sha256_file(SUMMARY_JSON),
        "summary_csv_sha256": protocol.sha256_file(SUMMARY_CSV),
    })
    PROGRESS_PATH.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "completed", "groups": 64000, "level_records": 256000, "summary_json": str(SUMMARY_JSON)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
