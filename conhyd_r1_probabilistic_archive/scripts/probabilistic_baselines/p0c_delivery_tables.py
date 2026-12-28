"""从完整 P0-C 汇总生成可复核 CSV 和补充表；不运行训练或概率评价。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path


SEEDS = (42, 123, 2024, 2025, 3407)
MODELS = ("mlp_gmm", "mlp_student_t", "pi_mdfml_b8_symmetric")
HEADS = ("known", "unknown")
LEVELS = (0.50, 0.80, 0.90, 0.95)
MODEL_NAMES = {"mlp_gmm": "MLP-GMM", "mlp_student_t": "MLP-Student-t",
               "pi_mdfml_b8_symmetric": "PI-MDFML"}
HEAD_NAMES = {"known": "完整", "unknown": "缺失"}
METRICS = ("coverage", "nll_m_nat", "rmse_m", "volume_mean_m4",
           "volume_relative_se_median", "importance_ess_median", "zero_hit_groups")
PAIRED_METRICS = ("coverage", "nll_m_nat", "rmse_m", "volume_mean_m4")
DEFAULT_SUMMARY = Path(r"F:\PI-MDFML_research_workstream_B\P0C_公平概率基线_20261029_数据对齐修正\summary_p0c.json")
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "P0C_概率基线结果"


def finite_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} 必须是有限数值")
    return float(value)


def check_close(actual: object, expected: float, label: str) -> None:
    if not math.isclose(finite_number(actual, label), expected, rel_tol=1e-9, abs_tol=1e-10):
        raise ValueError(f"{label} 与逐种子数据不一致")


def seed_key(model: str, seed: int, head: str, level: float) -> str:
    return f"{model}|{seed}|{head}|{level}"


def validate_summary(summary: dict) -> None:
    if summary.get("status") != "completed":
        raise ValueError("只接受 status=completed 的正式完整汇总，拒绝部分结果")
    counts = {"n_metric_files": 15, "expected_metric_files": 15, "n_rows": 96000,
              "n_group_rows": 120}
    for key, expected in counts.items():
        if summary.get(key) != expected:
            raise ValueError(f"{key} 应为 {expected}，实际为 {summary.get(key)!r}")
    expected_files = {f"{model if model != 'pi_mdfml_b8_symmetric' else 'pi_mdfml'}_seed_{seed}.csv"
                      for model in MODELS for seed in SEEDS}
    files = summary.get("metric_files", [])
    if len(files) != 15 or set(files) != expected_files:
        raise ValueError("评价表身份与冻结的三模型、五种子不符")
    sampling = summary.get("sampling", {})
    if (sampling.get("threshold_samples") != 65536 or sampling.get("importance_samples") != 4096
            or sampling.get("nominal_coverages") != list(LEVELS)):
        raise ValueError("采样预算或名义水平与冻结协议不符")
    per_seed = summary.get("per_seed", {})
    expected_keys = {seed_key(model, seed, head, level) for model in MODELS
                     for seed in SEEDS for head in HEADS for level in LEVELS}
    if set(per_seed) != expected_keys:
        raise ValueError("逐种子结果缺失、重复或包含协议之外的模型/种子/水平")
    for key, row in per_seed.items():
        if row.get("n_cases") != 800:
            raise ValueError(f"{key} 的案例数不是 800")
        for metric in METRICS:
            value = finite_number(row.get(metric), f"{key}/{metric}")
            if metric != "nll_m_nat" and value < 0:
                raise ValueError(f"{key}/{metric} 不可为负")
            if metric == "coverage" and value > 1:
                raise ValueError(f"{key} 覆盖率超出 [0,1]")
    expected_model_keys = {f"{model}/{head}/{level:.2f}" for model in MODELS
                           for head in HEADS for level in LEVELS}
    per_model = summary.get("per_model", {})
    if set(per_model) != expected_model_keys:
        raise ValueError("模型汇总身份不完整")
    for model in MODELS:
        for head in HEADS:
            for level in LEVELS:
                key = f"{model}/{head}/{level:.2f}"
                row = per_model[key]
                if row.get("n_seeds") != 5:
                    raise ValueError(f"{key} 不包含全部五种子")
                for metric in METRICS:
                    values = [per_seed[seed_key(model, seed, head, level)][metric] for seed in SEEDS]
                    check_close(row[metric]["mean"], statistics.mean(values), f"{key}/{metric}/mean")
                    check_close(row[metric]["sample_sd"], statistics.stdev(values), f"{key}/{metric}/SD")
    paired = summary.get("paired_vs_PI", {})
    expected_paired_keys = {f"{model}/{head}/{level:.2f}" for model in MODELS[:2]
                            for head in HEADS for level in LEVELS}
    if set(paired) != expected_paired_keys:
        raise ValueError("配对结果身份不完整")
    for model in MODELS[:2]:
        for head in HEADS:
            for level in LEVELS:
                key = f"{model}/{head}/{level:.2f}"
                row = paired[key]
                if row.get("n_paired_seeds") != 5 or row.get("seeds") != list(SEEDS):
                    raise ValueError(f"{key} 的配对种子与冻结协议不符")
                for metric in PAIRED_METRICS:
                    record = row[metric + "_baseline_minus_PI"]
                    differences = [per_seed[seed_key(model, seed, head, level)][metric]
                                   - per_seed[seed_key(MODELS[2], seed, head, level)][metric]
                                   for seed in SEEDS]
                    if len(record.get("per_seed", [])) != 5:
                        raise ValueError(f"{key}/{metric} 的差值数不是 5")
                    for actual, expected in zip(record["per_seed"], differences):
                        check_close(actual, expected, f"{key}/{metric}/逐种子差值")
                    check_close(record["mean"], statistics.mean(differences), f"{key}/{metric}/mean")
                    check_close(record["sample_sd"], statistics.stdev(differences), f"{key}/{metric}/SD")
                    p_value = finite_number(record["exact_two_sided_sign_flip_p"], f"{key}/{metric}/p")
                    if not 0.0625 <= p_value <= 1:
                        raise ValueError(f"{key}/{metric} 的五种子双侧精确 p 值异常")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"{path.name} 没有可写记录")
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def mean_sd(record: dict, scale: float = 1, decimals: int = 2, signed: bool = False) -> str:
    prefix = "+" if signed else ""
    return f"{record['mean'] * scale:{prefix}.{decimals}f} $\\pm$ {record['sample_sd'] * scale:.{decimals}f}"


def latex_table(title: str, caption: str, widths: tuple[float, ...], headers: tuple[str, ...],
                rows: list[list[str]]) -> str:
    columns = "".join(r">{\raggedright\arraybackslash}p{"
                      + f"{width:.3f}" + r"\dimexpr\linewidth-"
                      + str(2 * len(widths)) + r"\tabcolsep\relax}" for width in widths)
    header = " & ".join(headers) + r" \\"
    return ("\\subsection*{" + title + "}\n\n" + caption + "\n\\par\n"
            + r"{\fontsize{8.5}{11.5}\selectfont\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.15}"
            + "\n\\begin{longtable}{" + columns + "}\n\\toprule\n" + header
            + "\n\\midrule\\endfirsthead\n\\toprule\n" + header
            + "\n\\midrule\\endhead\n\\bottomrule\\endfoot\n"
            + "\n".join(" & ".join(row) + r" \\" for row in rows)
            + "\n\\end{longtable}}\n\\par\n\n")


def generate_outputs(summary: dict, source: Path, output_dir: Path) -> None:
    model_rows, seed_rows, paired_rows = [], [], []
    for model in MODELS:
        for head in HEADS:
            for level in LEVELS:
                group = summary["per_model"][f"{model}/{head}/{level:.2f}"]
                row = {"model": model, "head": head, "nominal_coverage": level, "n_seeds": 5}
                for metric in METRICS:
                    row[metric + "_mean"] = group[metric]["mean"]
                    row[metric + "_sample_sd"] = group[metric]["sample_sd"]
                model_rows.append(row)
                for seed in SEEDS:
                    seed_rows.append({"model": model, "seed": seed, "head": head,
                                      "nominal_coverage": level,
                                      **summary["per_seed"][seed_key(model, seed, head, level)]})
    for model in MODELS[:2]:
        for head in HEADS:
            for level in LEVELS:
                group = summary["paired_vs_PI"][f"{model}/{head}/{level:.2f}"]
                for metric in PAIRED_METRICS:
                    record = group[metric + "_baseline_minus_PI"]
                    row = {"baseline": model, "reference": MODELS[2], "head": head,
                           "nominal_coverage": level, "metric": metric, "difference": "baseline_minus_PI",
                           "mean": record["mean"], "sample_sd": record["sample_sd"],
                           "exact_two_sided_sign_flip_p": record["exact_two_sided_sign_flip_p"],
                           "n_paired_seeds": 5}
                    row.update({f"difference_seed_{seed}": value for seed, value in zip(SEEDS, record["per_seed"])})
                    paired_rows.append(row)

    rows_s19 = []
    for model in MODELS:
        for head in HEADS:
            for seed in SEEDS:
                row = summary["per_seed"][seed_key(model, seed, head, 0.50)]
                rows_s19.append([MODEL_NAMES[model], HEAD_NAMES[head], str(seed),
                                 f"{row['rmse_m']:.2f}", f"{row['nll_m_nat']:.3f}"])
    text = "% Generated from summary_p0c.json; SHA-256: " + hashlib.sha256(source.read_bytes()).hexdigest() + "\n\n"
    text += latex_table("补充表S19：新热点外测试集的逐种子定位与密度评分",
        r"\textbf{表S19 P0-C逐种子结果。} 每个种子有800个独立新采样簇外（热点外）案例；完整/缺失水头共用物理案例。"
        r"点估计为最高权重混合分量的均值，RMSE为每源二维置换不变均方根误差，与历史近似无序Fr\'echet点估计表不直接比较。"
        r"NLL为归一化对称联合密度的米制自然对数评分（nat）。五个种子同时改变数据与训练，并非固定数据上的纯优化变异。"
        r"新基线仅优化源位置联合NLL，PI-MDFML另含辅助监督及启发式正则；同更新数的完整方法比较不能将差异单独归因于结构。",
        (.26, .12, .14, .23, .25), ("模型", "水头", "种子", "RMSE (m)", "NLL (nat)"), rows_s19)

    rows_s20 = []
    for model in MODELS:
        for head in HEADS:
            for level in LEVELS:
                row = summary["per_model"][f"{model}/{head}/{level:.2f}"]
                rows_s20.append([MODEL_NAMES[model], HEAD_NAMES[head], f"{level * 100:.0f}\\%",
                                 mean_sd(row["coverage"], 100), mean_sd(row["volume_mean_m4"], 1e-8, 3)])
    text += latex_table("补充表S20：四档未校准联合覆盖与全空间体积",
        r"\textbf{表S20 P0-C联合区域结果。} 数值为五种子均值$\pm$种子间样本SD；每种子、每种水头条件800例。"
        r"覆盖率以\%表示，体积按各种子内案例算术均值汇总，单位为$10^8\,\mathrm{m}^4$。"
        r"区域是全$\mathbb R^4$中对称密度的最高密度超水平集，采用带编号空间测度，包含两种源排列，不除以2；不与历史有限盒体积直接计算比值。"
        r"每案例用65,536个样本估计阈值，再用独立4,096个样本进行逆密度重要性积分。"
        r"积分标准误只条件于给定阈值，不包含阈值抽样、模型或测试案例不确定性；此处的SD也不是积分标准误。全部结果未经区域或密度校准。",
        (.26, .11, .12, .23, .28), ("模型", "水头", "名义", "覆盖率 (\\%)", "体积 ($10^8\\,\\mathrm{m}^4$)"), rows_s20)

    selections = (("rmse_m", .50, "RMSE (m)", 1, 2), ("nll_m_nat", .50, "NLL (nat)", 1, 3),
                  ("coverage", .50, "50\\%覆盖差 (百分点)", 100, 2),
                  ("coverage", .95, "95\\%覆盖差 (百分点)", 100, 2),
                  ("volume_mean_m4", .95, r"95\%体积差 ($10^8\,\mathrm{m}^4$)", 1e-8, 3))
    rows_s21 = []
    for model in MODELS[:2]:
        for head in HEADS:
            for metric, level, label, scale, decimals in selections:
                row = summary["paired_vs_PI"][f"{model}/{head}/{level:.2f}"][metric + "_baseline_minus_PI"]
                rows_s21.append([MODEL_NAMES[model], HEAD_NAMES[head], label,
                                 mean_sd(row, scale, decimals, signed=True), f"{row['exact_two_sided_sign_flip_p']:.4f}"])
    text += latex_table("补充表S21：新概率基线相对PI-MDFML的种子配对差",
        r"\textbf{表S21 配对差与精确检验。} 差值方向统一为“基线减PI-MDFML”，按共同种子和测试案例配对；"
        r"数值为五个种子差值的均值$\pm$样本SD。RMSE与NLL不依赖名义水平；覆盖差以百分点、体积差以$10^8\,\mathrm{m}^4$报告。"
        r"$p$为32种符号组合的精确双侧符号翻转检验，最小可达0.0625；不显著不等于等效。"
        r"多指标共享模型与案例，结果按探索性比较解释，不能将96,000条水平记录当作独立训练重复。"
        r"覆盖上升不自动表示改善，必须相对名义水平并结合NLL与区域体积判断；训练目标不同也限制架构归因。",
        (.22, .10, .29, .28, .11), ("基线", "水头", "指标", "配对差", "$p$"), rows_s21)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "模型摘要.csv", model_rows)
    write_csv(output_dir / "逐种子指标.csv", seed_rows)
    write_csv(output_dir / "配对差.csv", paired_rows)
    target = output_dir / "supp_p0c_tables.tex"
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(target)
    print(json.dumps({"status": "completed", "model_rows": len(model_rows), "seed_rows": len(seed_rows),
                      "paired_rows": len(paired_rows), "latex_rows": {"S19": len(rows_s19), "S20": len(rows_s20), "S21": len(rows_s21)},
                      "output_dir": str(output_dir)}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="从完整P0-C汇总生成CSV及补充表S19-S21，不运行实验")
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY, help="正式summary_p0c.json路径")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="生成文件的目录")
    args = parser.parse_args()
    if not args.summary.is_file():
        raise FileNotFoundError(f"尚无完整正式汇总：{args.summary}")
    summary = json.loads(args.summary.read_text(encoding="utf-8-sig"))
    if not isinstance(summary, dict):
        raise ValueError("汇总JSON顶层必须是对象")
    validate_summary(summary)
    generate_outputs(summary, args.summary, args.output_dir)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"P0-C制表停止：{type(error).__name__}: {error}", file=sys.stderr)
        raise SystemExit(1) from error
