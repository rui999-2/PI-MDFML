# -*- coding: utf-8 -*-
"""整理 P0-B 温度缩放的可追溯摘要，不重新计算模型指标。"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import shutil
import statistics
from pathlib import Path

SEEDS = (42, 123, 2024, 2025, 3407)
METHODS = ("mlp_gmm", "mlp_student_t", "pi_mdfml_b8_symmetric")
METHOD_NAMES = {
    "mlp_gmm": "MLP-GMM",
    "mlp_student_t": "MLP-Student-t",
    "pi_mdfml_b8_symmetric": "PI-MDFML",
}
HEADS = ("known", "unknown")
ALPHAS = (0.50, 0.80, 0.90, 0.95)


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values)


def exact_sign_flip_p(values: list[float]) -> float:
    observed = abs(statistics.mean(values))
    if all(abs(value) < 1e-14 for value in values):
        return 1.0
    extreme = 0
    total = 0
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        statistic = abs(statistics.mean(sign * value for sign, value in zip(signs, values)))
        extreme += statistic >= observed - 1e-12
        total += 1
    return extreme / total


def fmt(values: list[float], digits: int = 2) -> str:
    average, sd = mean_sd(values)
    return f"{average:.{digits}f} ± {sd:.{digits}f}"


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(run_root: Path, output_root: Path) -> dict:
    output_root.mkdir(parents=True, exist_ok=True)
    summary_rows = load_rows(run_root / "summary_by_seed.csv")
    fit_rows = load_rows(run_root / "temperature_fit.csv")
    values = {}
    for row in summary_rows:
        key = (row["model"], int(row["seed"]), row["head"], row["version"], float(row["alpha"]))
        for metric in ("coverage", "nll", "volume_m4"):
            values[(key, metric)] = float(row[metric])

    def get(model: str, seed: int, head: str, version: str, alpha: float, metric: str) -> float:
        return values[((model, seed, head, version, alpha), metric)]

    fit_index = {(row["method"], int(row["seed"]), row["head"]): row for row in fit_rows}
    table_rows = []
    detailed_rows = []
    curve_rows = []
    paired_rows = []
    report_lines = [
        "# P0-B 密度温度缩放结果（2026-10-29）",
        "",
        "## 协议与样本",
        "",
        "五种子（42、123、2024、2025、3407）；每个种子独立生成800例校准数据和800例测试数据。各模型、种子及水头条件分别拟合一个正标量温度；只改变混合分量的协方差/尺度矩阵，固定均值与权重。拟合目标为校准集对称米制NLL，测试集不参与参数选择。",
        "",
        "测试指标按种子计算后汇总为均值±样本SD；配对差定义为温度缩放减原始分布。精确符号翻转检验基于五个种子，未做多重比较校正，按探索性结果解读。覆盖率单位为%，体积单位在表中缩放为10^8 m^4。",
        "",
        "## 主结果摘要",
        "",
        "| 模型 | 水头 | T | 覆盖50 原始→缩放 | 覆盖95 原始→缩放 | 测试NLL 原始→缩放 | 95%体积 原始→缩放 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for model in METHODS:
        for head in HEADS:
            label = METHOD_NAMES[model]
            temps = [float(fit_index[(model, seed, head)]["temperature"]) for seed in SEEDS]
            raw50 = [get(model, seed, head, "raw", 0.50, "coverage") for seed in SEEDS]
            cal50 = [get(model, seed, head, "temperature", 0.50, "coverage") for seed in SEEDS]
            raw95 = [get(model, seed, head, "raw", 0.95, "coverage") for seed in SEEDS]
            cal95 = [get(model, seed, head, "temperature", 0.95, "coverage") for seed in SEEDS]
            raw_nll = [get(model, seed, head, "raw", 0.50, "nll") for seed in SEEDS]
            cal_nll = [get(model, seed, head, "temperature", 0.50, "nll") for seed in SEEDS]
            raw_v95 = [get(model, seed, head, "raw", 0.95, "volume_m4") / 1e8 for seed in SEEDS]
            cal_v95 = [get(model, seed, head, "temperature", 0.95, "volume_m4") / 1e8 for seed in SEEDS]
            fit_before = [float(fit_index[(model, seed, head)]["calibration_nll_before"]) for seed in SEEDS]
            fit_after = [float(fit_index[(model, seed, head)]["calibration_nll_after"]) for seed in SEEDS]
            report_lines.append(
                f"| {label} | {'完整' if head == 'known' else '缺失'} | {fmt(temps, 3)} | "
                f"{fmt(raw50)} → {fmt(cal50)} | {fmt(raw95)} → {fmt(cal95)} | "
                f"{fmt(raw_nll, 3)} → {fmt(cal_nll, 3)} | {fmt(raw_v95, 3)} → {fmt(cal_v95, 3)} |"
            )
            table_rows.append({
                "model": label,
                "head": "完整" if head == "known" else "缺失",
                "temperature_mean": mean_sd(temps)[0],
                "temperature_sd": mean_sd(temps)[1],
                "coverage50_raw_mean": mean_sd(raw50)[0], "coverage50_raw_sd": mean_sd(raw50)[1],
                "coverage50_temperature_mean": mean_sd(cal50)[0], "coverage50_temperature_sd": mean_sd(cal50)[1],
                "coverage95_raw_mean": mean_sd(raw95)[0], "coverage95_raw_sd": mean_sd(raw95)[1],
                "coverage95_temperature_mean": mean_sd(cal95)[0], "coverage95_temperature_sd": mean_sd(cal95)[1],
                "test_nll_raw_mean": mean_sd(raw_nll)[0], "test_nll_raw_sd": mean_sd(raw_nll)[1],
                "test_nll_temperature_mean": mean_sd(cal_nll)[0], "test_nll_temperature_sd": mean_sd(cal_nll)[1],
                "volume95_raw_1e8_mean": mean_sd(raw_v95)[0], "volume95_raw_1e8_sd": mean_sd(raw_v95)[1],
                "volume95_temperature_1e8_mean": mean_sd(cal_v95)[0], "volume95_temperature_1e8_sd": mean_sd(cal_v95)[1],
                "calibration_nll_before_mean": mean_sd(fit_before)[0], "calibration_nll_after_mean": mean_sd(fit_after)[0],
            })

            for alpha in ALPHAS:
                raw_coverage = [get(model, seed, head, "raw", alpha, "coverage") for seed in SEEDS]
                temperature_coverage = [get(model, seed, head, "temperature", alpha, "coverage") for seed in SEEDS]
                raw_mean, raw_sd = mean_sd(raw_coverage)
                temperature_mean, temperature_sd = mean_sd(temperature_coverage)
                curve_rows.append({
                    "model": label, "head": "完整" if head == "known" else "缺失", "alpha": alpha,
                    "raw_coverage_mean_pct": raw_mean, "raw_coverage_sd_pct": raw_sd,
                    "temperature_coverage_mean_pct": temperature_mean,
                    "temperature_coverage_sd_pct": temperature_sd,
                })
                for seed in SEEDS:
                    for version in ("raw", "temperature"):
                        detailed_rows.append({
                            "model": label, "head": "完整" if head == "known" else "缺失", "seed": seed,
                            "version": "原始" if version == "raw" else "温度缩放", "alpha": alpha,
                            "coverage_pct": get(model, seed, head, version, alpha, "coverage"),
                            "nll_m_nat": get(model, seed, head, version, alpha, "nll"),
                            "volume_1e8_m4": get(model, seed, head, version, alpha, "volume_m4") / 1e8,
                        })

            for alpha, metric, unit in [
                *((alpha, "coverage", "百分点") for alpha in ALPHAS),
                (0.50, "nll", "nat"),
                (0.95, "volume_m4", "10^8 m^4"),
            ]:
                differences = [get(model, seed, head, "temperature", alpha, metric) - get(model, seed, head, "raw", alpha, metric) for seed in SEEDS]
                if metric == "volume_m4":
                    differences = [value / 1e8 for value in differences]
                paired_rows.append({
                    "model": label, "head": "完整" if head == "known" else "缺失",
                    "alpha": alpha, "metric": metric, "unit": unit,
                    "temperature_minus_raw_mean": mean_sd(differences)[0],
                    "temperature_minus_raw_sd": mean_sd(differences)[1],
                    "exact_two_sided_sign_flip_p": exact_sign_flip_p(differences),
                    "n_seeds": len(differences),
                })

    curve_lines = [
        "",
        "## 四档独立测试集覆盖曲线",
        "",
        "| 模型 | 水头 | 50% 原始→缩放 | 80% 原始→缩放 | 90% 原始→缩放 | 95% 原始→缩放 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for model in METHOD_NAMES.values():
        for head_label in ("完整", "缺失"):
            cells = []
            for alpha in ALPHAS:
                row = next(item for item in curve_rows if item["model"] == model and item["head"] == head_label and item["alpha"] == alpha)
                cells.append(
                    f"{row['raw_coverage_mean_pct']:.2f} ± {row['raw_coverage_sd_pct']:.2f} "
                    f"→ {row['temperature_coverage_mean_pct']:.2f} ± {row['temperature_coverage_sd_pct']:.2f}"
                )
            curve_lines.append(f"| {model} | {head_label} | " + " | ".join(cells) + " |")

    report_lines.extend([
        *curve_lines,
        "",
        "",
        "## 校准集目标与测试集解释",
        "",
        "温度参数仅由校准集NLL拟合；上述测试NLL为独立测试集结果。覆盖变化不单独等于可靠性改善，需与NLL及区域体积共同解释。全四档逐种子结果见`P0B_完整逐种子指标.csv`，五种子均值±SD见`P0B_摘要表.csv`和`P0B_校准曲线数据.csv`，温度参数见`temperature_fit.csv`。",
        "",
        "## 解释边界",
        "",
        "这是径向合成生成器上的后验密度尺度校准，不证明物理生成器真实性、真实场地可迁移性或空间条件全面校准。拟合温度按每个模型、训练种子及水头条件单独选择；校准参数来自800例，测试评估来自另800例。五个种子的最小可达双侧精确检验p值为0.0625；不显著不代表等效。",
    ])

    write_csv(output_root / "P0B_摘要表.csv", table_rows, list(table_rows[0]))
    write_csv(output_root / "P0B_完整逐种子指标.csv", detailed_rows, list(detailed_rows[0]))
    write_csv(output_root / "P0B_校准曲线数据.csv", curve_rows, list(curve_rows[0]))
    write_csv(output_root / "P0B_配对变化.csv", paired_rows, list(paired_rows[0]))
    (output_root / "P0B_结果报告.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    for name in ("protocol.json", "data_preflight.json", "verification.json", "temperature_fit.csv", "summary_by_seed.csv", "summary_mean_sd.csv"):
        shutil.copy2(run_root / name, output_root / name)
    shutil.copytree(run_root / "manifests", output_root / "manifests", dirs_exist_ok=True)

    return {
        "status": "completed",
        "summary_rows": len(table_rows),
        "detailed_seed_rows": len(detailed_rows),
        "calibration_curve_rows": len(curve_rows),
        "paired_change_rows": len(paired_rows),
        "output_root": str(output_root),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run_root, args.output_root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
