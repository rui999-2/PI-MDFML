"""从冻结的 S2 NPZ 补算 95% 覆盖，不训练、不修改模型或原始结果。"""

from __future__ import annotations

import csv
from functools import lru_cache
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path

import numpy as np


SOURCE_JSON = Path(r"E:\CDrive\Documents\New project\s2_calibration_formal_corrected.json")
SOURCE_NPZ = Path(r"E:\CDrive\Documents\New project\s2_calibration_formal_corrected.npz")
EXPECTED_JSON_SHA256 = "0453b69e4b472d31c794ae375633f7ea0ae81549a330ea171fba58df34a900c1"
EXPECTED_NPZ_SHA256 = "391734b714e517c566376de56e589e3dda753a9409a2efb8971dfa8dd3dbd25d"
OUTPUT_JSON = Path(__file__).with_name("21_S2四档覆盖率补充结果.json")
OUTPUT_CSV = Path(__file__).with_name("22_S2逐种子覆盖率补充结果.csv")

MODELS = ("D4-C1_B8", "P2_B8_asym")
SEEDS = (42, 123, 2024, 2025, 3407)
HEAD_MODES = ("known", "unknown")
ALPHAS = (0.50, 0.80, 0.90, 0.95)
EXISTING_ALPHAS = (0.50, 0.80, 0.90)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def exact_sign_flip_p(differences: list[float]) -> float:
    if len(differences) != len(SEEDS) or not all(math.isfinite(v) for v in differences):
        raise ValueError("配对差必须是五个有限种子值")
    observed = abs(statistics.mean(differences))
    permuted = [
        abs(statistics.mean(value * sign for value, sign in zip(differences, signs)))
        for signs in itertools.product((-1.0, 1.0), repeat=len(differences))
    ]
    return sum(value >= observed - 1e-15 for value in permuted) / len(permuted)


@lru_cache(maxsize=None)
def clopper_pearson(successes: int, total: int = 800) -> tuple[float, float]:
    if total != 800 or not 0 <= successes <= total:
        raise ValueError("测试覆盖计数必须在 0 至 800 之间")
    tail = 0.025
    log_choose = np.asarray(
        [math.lgamma(total + 1) - math.lgamma(i + 1) - math.lgamma(total - i + 1)
         for i in range(total + 1)], dtype=np.float64,
    )
    def binomial_tail(probability: float, side: str) -> float:
        if side == "right":
            indices = np.arange(successes, total + 1)
        else:
            indices = np.arange(0, successes + 1)
        if probability <= 0.0:
            return float(successes == 0) if side == "right" else 1.0
        if probability >= 1.0:
            return 1.0 if side == "right" else float(successes == total)
        log_probability = (
            log_choose[indices]
            + indices * math.log(probability)
            + (total - indices) * math.log1p(-probability)
        )
        maximum = float(np.max(log_probability))
        return math.exp(maximum) * float(np.exp(log_probability - maximum).sum())

    lower = 0.0
    if successes > 0:
        low, high = 0.0, 1.0
        for _ in range(70):
            midpoint = (low + high) / 2.0
            if binomial_tail(midpoint, "right") < tail:
                low = midpoint
            else:
                high = midpoint
        lower = (low + high) / 2.0

    upper = 1.0
    if successes < total:
        low, high = 0.0, 1.0
        for _ in range(70):
            midpoint = (low + high) / 2.0
            if binomial_tail(midpoint, "left") > tail:
                low = midpoint
            else:
                high = midpoint
        upper = (low + high) / 2.0
    return lower, upper


def mean_sd(values: list[float]) -> tuple[float, float]:
    if len(values) != len(SEEDS) or not all(math.isfinite(v) for v in values):
        raise ValueError("种子汇总必须包含五个有限值")
    return statistics.mean(values), statistics.stdev(values)


def main() -> None:
    for path in (SOURCE_JSON, SOURCE_NPZ):
        if not path.is_file():
            raise FileNotFoundError(f"缺少冻结输入：{path}")
    if OUTPUT_JSON.exists() or OUTPUT_CSV.exists():
        raise FileExistsError("补充结果文件已存在；为保留历史记录，拒绝覆盖")

    json_hash = sha256_file(SOURCE_JSON)
    npz_hash = sha256_file(SOURCE_NPZ)
    if json_hash != EXPECTED_JSON_SHA256 or npz_hash != EXPECTED_NPZ_SHA256:
        raise RuntimeError("冻结 S2 输入哈希不匹配，停止计算")

    official = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    if official.get("status") != "completed" or official.get("analysis_revision", "").startswith("corrected") is False:
        raise RuntimeError("只接受完成的 corrected-v2 S2 结果")
    if official.get("training_performed") is not False or official.get("model_parameters_updated") is not False:
        raise RuntimeError("S2 记录显示模型曾训练或更新，停止计算")

    per_group: dict[str, dict[str, list]] = {}
    csv_rows: list[dict] = []
    with np.load(SOURCE_NPZ, allow_pickle=False) as data:
        for model in MODELS:
            for head in HEAD_MODES:
                group_key = f"{model}_{head}"
                per_group[group_key] = {}
                for alpha in ALPHAS:
                    alpha_key = f"{alpha:.2f}"
                    original_rates: list[float] = []
                    calibrated_rates: list[float] = []
                    nll_values: list[float] = []
                    seed_rows = []
                    for seed in SEEDS:
                        prefix = f"{model}_seed{seed}_{head}"
                        cal_scores = np.asarray(data[f"{prefix}_cal_scores_m4"], dtype=np.float64)
                        test_scores = np.asarray(data[f"{prefix}_test_scores_m4"], dtype=np.float64)
                        log_density_samples = np.asarray(
                            data[f"{prefix}_original_hpd_threshold_samples_log_density_m4"],
                            dtype=np.float64,
                        )
                        if cal_scores.shape != (800,) or test_scores.shape != (800,):
                            raise ValueError(f"{prefix} 校准或测试数组长度不为800")
                        if log_density_samples.shape != (800, 1024):
                            raise ValueError(f"{prefix} HPD阈值数组形状错误")
                        if not all(np.isfinite(array).all() for array in (cal_scores, test_scores, log_density_samples)):
                            raise FloatingPointError(f"{prefix} 含 NaN 或 Inf")

                        rank = int(math.ceil((len(cal_scores) + 1) * alpha))
                        if not 1 <= rank <= len(cal_scores):
                            raise ValueError(f"alpha={alpha} 对应校准次序统计量越界")
                        conformal_threshold = float(np.partition(cal_scores, rank - 1)[rank - 1])
                        calibrated_hits = test_scores <= conformal_threshold

                        hpd_log_threshold = np.quantile(log_density_samples, 1.0 - alpha, axis=1)
                        original_hits = -test_scores >= hpd_log_threshold

                        original_count = int(original_hits.sum())
                        calibrated_count = int(calibrated_hits.sum())
                        original_rate = original_count / len(test_scores)
                        calibrated_rate = calibrated_count / len(test_scores)
                        nll_mean = float(test_scores.mean())
                        original_rates.append(original_rate)
                        calibrated_rates.append(calibrated_rate)
                        nll_values.append(nll_mean)

                        seed_row = {
                            "model": model,
                            "seed": seed,
                            "head": head,
                            "alpha": alpha,
                            "calibration_rank_1_based": rank,
                            "calibration_threshold_nll_m4": conformal_threshold,
                            "original_hpd_covered": original_count,
                            "original_hpd_coverage": original_rate,
                            "original_hpd_cp95": list(clopper_pearson(original_count)),
                            "conformal_covered": calibrated_count,
                            "conformal_coverage": calibrated_rate,
                            "conformal_cp95": list(clopper_pearson(calibrated_count)),
                            "paired_difference": calibrated_rate - original_rate,
                            "test_nll_mean_m4": nll_mean,
                        }
                        seed_rows.append(seed_row)
                        csv_rows.append({
                            **seed_row,
                            "original_hpd_cp95_lower": seed_row["original_hpd_cp95"][0],
                            "original_hpd_cp95_upper": seed_row["original_hpd_cp95"][1],
                            "conformal_cp95_lower": seed_row["conformal_cp95"][0],
                            "conformal_cp95_upper": seed_row["conformal_cp95"][1],
                        })

                    original_mean, original_sd = mean_sd(original_rates)
                    calibrated_mean, calibrated_sd = mean_sd(calibrated_rates)
                    differences = [after - before for before, after in zip(original_rates, calibrated_rates)]
                    delta_mean, delta_sd = mean_sd(differences)
                    nll_mean, nll_sd = mean_sd(nll_values)
                    summary = {
                        "model": model,
                        "head": head,
                        "alpha": alpha,
                        "n_seeds": len(SEEDS),
                        "original_hpd_mean": original_mean,
                        "original_hpd_sample_sd": original_sd,
                        "conformal_mean": calibrated_mean,
                        "conformal_sample_sd": calibrated_sd,
                        "paired_difference_mean": delta_mean,
                        "paired_difference_sample_sd": delta_sd,
                        "exact_two_sided_sign_flip_p": exact_sign_flip_p(differences),
                        "test_nll_mean_m4": nll_mean,
                        "test_nll_sample_sd_across_seeds_m4": nll_sd,
                        "density_nll_changed_by_region_threshold_calibration": False,
                        "seed_rows": seed_rows,
                    }
                    per_group[group_key][alpha_key] = summary

                    if alpha in EXISTING_ALPHAS:
                        official_key = f"{model}_{head}_alpha{alpha_key}"
                        expected = official["five_seed_summaries"].get(official_key)
                        if expected is None:
                            raise KeyError(f"corrected-v2缺少已发表汇总：{official_key}")
                        comparisons = (
                            (original_mean, expected["original_hpd_mean"]),
                            (calibrated_mean, expected["calibrated_mean"]),
                            (delta_mean, expected["paired_difference_mean"]),
                            (summary["exact_two_sided_sign_flip_p"], expected["exact_two_sided_sign_flip_p"]),
                        )
                        if any(abs(left - right) >= 1e-10 for left, right in comparisons):
                            raise RuntimeError(f"既有水平未复现 corrected-v2 汇总：{official_key}")

    result = {
        "status": "completed",
        "analysis": "对既有S2独立split-conformal校准追加95%名义覆盖统计",
        "analysis_type": "事后补充；不改变冻结方法、不用于调参",
        "training_performed": False,
        "model_parameters_updated": False,
        "test_data_regenerated": False,
        "nll_changes": False,
        "volume_levels_available": [0.50, 0.80, 0.90],
        "alpha_095_volume": "未计算；冻结NPZ仅保存50/80/90有限盒积分命中，未对95%重新推理",
        "methods": {
            "conformal_rank": "k=ceil((800+1)*alpha)，第k个升序校准负对数密度",
            "original_hpd_threshold": "对每个测试点已存1024个log密度抽样取(1-alpha)经验分位数",
            "statistics_unit": "五个模型/数据种子块；样本级Clopper-Pearson区间单独给出",
        },
        "source_hashes": {"json": json_hash, "npz": npz_hash},
        "checkpoint_identity": "10/10对应checkpoint SHA-256已与F盘来源项目核对匹配",
        "groups": per_group,
    }

    with OUTPUT_CSV.open("x", encoding="utf-8-sig", newline="") as stream:
        fieldnames = [
            "model", "seed", "head", "alpha", "calibration_rank_1_based",
            "calibration_threshold_nll_m4", "original_hpd_covered", "original_hpd_coverage",
            "original_hpd_cp95_lower", "original_hpd_cp95_upper", "conformal_covered",
            "conformal_coverage", "conformal_cp95_lower", "conformal_cp95_upper",
            "paired_difference", "test_nll_mean_m4",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in csv_rows:
            writer.writerow({key: row[key] for key in fieldnames})

    OUTPUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": result["status"], "groups": 16, "seed_rows": len(csv_rows), "json": str(OUTPUT_JSON), "csv": str(OUTPUT_CSV)}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, FloatingPointError) as error:
        raise SystemExit(f"S2补充分析停止：{error}")
