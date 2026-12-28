"""只读既有官方汇总，生成定位敏感性 CSV 和补充表 S22；不加载模型。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_ROOT = Path(r"F:\PI-MDFML_research_workstream_B")
EXPECTED_SEEDS = [42, 123, 2024, 2025, 3407]
SCENARIOS = ("test_hotspot", "test_outside")
HEAD_MODES = ("known", "unknown")
SELECTED_CONDITIONS = (
    "baseline", "k_variance_x1_5", "reversed_gradient", "dispersion_x2",
    "noise_gaussian_3x", "noise_student_t3_3x", "noise_ar1_07_3x", "head_noise_3x",
)
CONDITION_NAMES = {
    "baseline": "原冻结观测",
    "k_variance_x1_5": "log(K)场内偏差×1.5",
    "reversed_gradient": "左右定水头交换",
    "dispersion_x2": "弥散度×2",
    "noise_gaussian_3x": "高斯浓度噪声3倍",
    "noise_student_t3_3x": "Student-t(3)浓度噪声3倍",
    "noise_ar1_07_3x": "AR(1,0.7)浓度噪声3倍",
    "head_noise_3x": "水头噪声3倍",
}
CSV_FIELDS = (
    "family", "condition", "condition_label_zh", "scenario", "head_mode",
    "n_seeds", "cases_per_spatial_group", "posterior_samples_per_case",
    "rmse_mean_m", "rmse_sample_sd_m", "same_family_baseline_mean_m",
    "delta_mean_rmse_m", "relative_change_of_means_percent", "source_json_sha256",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite_number(value: object, name: str, minimum: float | None = None) -> float:
    number = float(value)
    if not math.isfinite(number) or (minimum is not None and number < minimum):
        raise ValueError(f"{name} 不是允许范围内的有限数：{value}")
    return number


def load_result(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"缺少官方汇总：{path}")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if data.get("status") != "completed" or data.get("seeds") != EXPECTED_SEEDS:
        raise ValueError(f"{path}: 完成标记或五种子身份不符")
    if data.get("posterior_samples_per_case") != 256:
        raise ValueError(f"{path}: 后验样本预算不是256")
    if not isinstance(data.get("summary"), dict) or "baseline" not in data.get("conditions", []):
        raise ValueError(f"{path}: 缺少逐条件汇总或baseline")
    expected_groups = len(data["conditions"]) * len(SCENARIOS) * len(HEAD_MODES)
    if len(data["summary"]) != expected_groups:
        raise ValueError(f"{path}: 条件汇总组数不完整")
    return data


def metric_group(data: dict, condition: str, scenario: str, head: str) -> dict:
    key = f"{condition}|{scenario}|head_{head}"
    group = data["summary"][key]["by_arm"]["symmetric"]
    if group.get("n_seeds") != 5:
        raise ValueError(f"{key}: 不是5个种子的均值")
    finite_number(group["mean_rmse_m"], key, 0.0)
    finite_number(group["sd_across_seeds_m"], key, 0.0)
    return group


def build_rows(data: dict, family: str, source_hash: str) -> list[dict]:
    rows = []
    for condition in data["conditions"]:
        for scenario in SCENARIOS:
            for head in HEAD_MODES:
                group = metric_group(data, condition, scenario, head)
                baseline = metric_group(data, "baseline", scenario, head)
                mean = float(group["mean_rmse_m"])
                baseline_mean = float(baseline["mean_rmse_m"])
                if baseline_mean <= 0:
                    raise ValueError(f"{family}/{scenario}/{head}: baseline必须为正")
                delta = mean - baseline_mean
                if family == "observation" and condition != "baseline":
                    paired_key = f"{condition}|symmetric|{scenario}|{head}"
                    recorded_delta = data["paired_condition_vs_baseline"][paired_key]["mean_delta_rmse_m"]
                    if not math.isclose(delta, float(recorded_delta), abs_tol=1e-10, rel_tol=1e-10):
                        raise ValueError(f"{paired_key}: 均值差与官方配对差不一致")
                rows.append({
                    "family": family, "condition": condition,
                    "condition_label_zh": CONDITION_NAMES.get(condition, condition),
                    "scenario": scenario, "head_mode": head, "n_seeds": 5,
                    "cases_per_spatial_group": 400, "posterior_samples_per_case": 256,
                    "rmse_mean_m": mean, "rmse_sample_sd_m": float(group["sd_across_seeds_m"]),
                    "same_family_baseline_mean_m": baseline_mean,
                    "delta_mean_rmse_m": delta,
                    "relative_change_of_means_percent": 100.0 * delta / baseline_mean,
                    "source_json_sha256": source_hash,
                })
    return rows


def verify_shared_identity(physical: dict, observation: dict) -> str:
    data_hash = physical.get("base_test_dataset_sha256")
    if not data_hash or data_hash != observation.get("data_sha256"):
        raise ValueError("两批复评的公共物理数据哈希不一致")
    if physical.get("official_checkpoint_sha256") != observation.get("official_checkpoint_sha256"):
        raise ValueError("两批复评的模型检查点哈希不一致")
    if observation.get("cases_per_group") != 400 or observation.get("probability_metrics_included") is not False:
        raise ValueError("观测复评案例数或概率指标范围与预期不符")
    for scenario in SCENARIOS:
        for head in HEAD_MODES:
            first = metric_group(physical, "baseline", scenario, head)
            second = metric_group(observation, "baseline", scenario, head)
            for field in ("mean_rmse_m", "sd_across_seeds_m"):
                if not math.isclose(float(first[field]), float(second[field]), abs_tol=1e-10, rel_tol=1e-10):
                    raise ValueError(f"公共baseline不一致：{scenario}/{head}/{field}")
    return str(data_hash)


def write_csv(path: Path, rows: list[dict]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def table_text(rows: list[dict]) -> str:
    lines = [
        r"\subsection*{补充表S22：既有介质、边界与噪声定位敏感性}",
        r"\textbf{表S22 径向训练模型跨生成机制的零样本定位敏感性。} 使用径向解析生成器上训练的对称D4-C1 B8模型（种子42、123、2024、2025、3407），对GWF+GWT公共测试案例及其扰动进行零样本评价；与P0-A使用种子201--220在GWF+GWT数据上重新训练的实验分开。RMSE为每源二维置换不变定位误差（m），报告五个训练种子的均值$\pm$样本SD；$\Delta$为条件均值减同批次baseline均值，百分比为均值之比的变化，不是逐种子相对变化的平均。热点内、外各400个公共案例；两水头条件和各扰动复用这些案例，不能累计为独立样本。",
        r"\par",
        r"{\fontsize{9}{12}\selectfont\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.1}",
        r"\begin{longtable}{p{3.8cm}p{2.7cm}p{2.8cm}p{1.5cm}p{1.8cm}}",
        r"\toprule",
        r"\textbf{扰动} & \textbf{空间/水头} & \textbf{RMSE (m)} & \textbf{$\Delta$ (m)} & \textbf{变化(\%)} \\",
        r"\midrule\endfirsthead",
        r"\toprule",
        r"\textbf{扰动} & \textbf{空间/水头} & \textbf{RMSE (m)} & \textbf{$\Delta$ (m)} & \textbf{变化(\%)} \\",
        r"\midrule\endhead",
        r"\bottomrule\endfoot",
    ]
    for row in rows:
        label = CONDITION_NAMES[row["condition"]].replace("×", r"$\times$")
        spatial = "热点内" if row["scenario"] == "test_hotspot" else "热点外"
        head = "完整" if row["head_mode"] == "known" else "缺失"
        lines.append(
            f"{{{label}}} & {{{spatial}/{head}}} & "
            f"{{{row['rmse_mean_m']:.2f} $\\pm$ {row['rmse_sample_sd_m']:.2f}}} & "
            f"{{{row['delta_mean_rmse_m']:+.2f}}} & "
            f"{{{row['relative_change_of_means_percent']:+.2f}}} " + r"\\"
        )
    lines.extend([
        r"\end{longtable}}",
        r"\par",
        r"各案例用256个对称后验样本近似无序Fr\'{e}chet点估计；评价种子1234。该点估计不同于P0-C最高权重混合分量均值，故两批绝对RMSE不混排。种子间SD描述固定公共案例上的训练随机性，不是800例的独立重复实验误差。这里只汇总定位指标，不构成覆盖、NLL或区域体积鲁棒性证据，也不构成真实场地非均质输运验证。",
        r"\par",
        r"GWF+GWT原始浓度与水头仍沿用各模型径向训练集的标准化统计，未用物理测试集重拟合标准化，也未进行域适配。跨生成机制的浓度单位及数值标度匹配尚未核实；输入形状、井位、源坐标和观测时刻对齐不代表两种浓度机制量纲或数值分布等价。因此误差及其变化不能单因果归于所施加的物理机制，还受模型跨生成机制的输入分布与标度差异影响。",
        r"\par",
        r"条件名\texttt{k\_variance\_x1\_5}沿用旧产物标识；实际操作为每场$\log K$相对场均值的偏差乘1.5并保持几何均值，即场内$\log K$方差乘2.25，不能写成方差乘1.5。弥散度条件将纵向弥散度5增至10 m、横向/垂向弥散度1增至2 m；左右定水头交换保持原案例参数关联。三倍噪声条件在已有噪声上叠加标准差为基准$\sqrt{8}$倍的独立扰动；Student-t(3)先按有限方差归一化，AR(1)相关系数为0.7。",
        r"\par",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-json", type=Path,
                        default=EVIDENCE_ROOT / "official_ood_revalidation_20261023" / "result.json")
    parser.add_argument("--observation-json", type=Path,
                        default=EVIDENCE_ROOT / "official_observation_robustness_zero_shot_20261023" / "result.json")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "既有敏感性证据")
    args = parser.parse_args()
    physical = load_result(args.physical_json)
    observation = load_result(args.observation_json)
    data_hash = verify_shared_identity(physical, observation)
    source_files = [args.physical_json, args.observation_json]
    hashes = [sha256_file(path) for path in source_files]
    all_rows = build_rows(physical, "physical_source_ood", hashes[0])
    all_rows += build_rows(observation, "observation", hashes[1])
    selected = []
    for condition in SELECTED_CONDITIONS:
        family = "observation" if condition.startswith(("noise_", "head_noise_")) else "physical_source_ood"
        values = [row for row in all_rows if row["condition"] == condition and row["family"] == family]
        if len(values) != 4:
            raise ValueError(f"选定条件{condition}有{len(values)}行，预期4行")
        selected.extend(values)
    if len(all_rows) != 84 or len(selected) != 32:
        raise ValueError(f"输出行数异常：完整{len(all_rows)}、选定{len(selected)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "all_conditions_symmetric_rmse.csv", all_rows)
    write_csv(args.output_dir / "table_S22_selected_rmse.csv", selected)
    tex_path = args.output_dir / "table_S22_existing_sensitivity.tex"
    temporary = tex_path.with_name(tex_path.name + ".tmp")
    temporary.write_text(table_text(selected), encoding="utf-8")
    temporary.replace(tex_path)
    verification = {
        "status": "completed_summary_only_no_inference", "all_rows": len(all_rows),
        "selected_rows": len(selected), "unique_conditions_in_all_rows": len({r["condition"] for r in all_rows}),
        "baseline_duplicate_reason": "完整CSV保留两个来源各自的baseline；它们不是独立数据，已验证均值与SD一致。",
        "shared_data_sha256": data_hash, "checkpoint_hash_dictionaries_match": True,
        "n_common_physical_cases": 800, "n_training_seeds": 5,
        "posterior_samples_per_case": 256,
        "sources": [{"path": str(path), "sha256": digest} for path, digest in zip(source_files, hashes)],
        "metric_limits": "仅定位RMSE；近似无序Frechet点估计；不与P0C最高权重分量均值混排。",
        "training_generator": "径向解析生成器；正文D4-C1 B8对称模型，种子42、123、2024、2025、3407。",
        "test_generator": "MODFLOW 6 GWF+GWT公共800例及其物理参数/观测扰动；零样本跨生成机制评价。",
        "separate_from_p0a": "本表未使用P0-A种子201--220的GWF+GWT重新训练模型。",
        "input_scale_limits": "沿用各径向训练集的标准化统计；未用物理测试集重拟合或进行域适配；跨机制浓度单位与数值标度匹配尚未核实，不能将误差变化单因果归于物理机制。",
        "label_correction": "log(K)场内偏差乘1.5，方差乘2.25，而非方差乘1.5。",
        "output_files": [
            {"name": path.name, "sha256": sha256_file(path)}
            for path in (args.output_dir / "all_conditions_symmetric_rmse.csv",
                         args.output_dir / "table_S22_selected_rmse.csv", tex_path)
        ],
    }
    (args.output_dir / "verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": verification["status"], "all_rows": len(all_rows),
                      "selected_rows": len(selected), "output_dir": str(args.output_dir)}, ensure_ascii=False))
    for row in selected:
        print(f"{row['condition']} {row['scenario']} {row['head_mode']}: "
              f"{row['rmse_mean_m']:.3f} ± {row['rmse_sample_sd_m']:.3f} m; "
              f"delta {row['delta_mean_rmse_m']:+.3f} m ({row['relative_change_of_means_percent']:+.2f}%)")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"生成敏感性汇总失败：{error}", file=sys.stderr)
        raise SystemExit(1) from error
