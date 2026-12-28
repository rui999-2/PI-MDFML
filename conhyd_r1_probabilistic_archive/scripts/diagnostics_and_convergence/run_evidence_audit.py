"""只读审计：仅用标准库，不导入模型、不反序列化权重、不训练。"""
import csv
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
PROJECT = Path("F:/backup_20261027/boundary_unknown")
PHYSICAL = Path("E:/CDrive/Documents/New project")
RUN = PHYSICAL / ".equivalence_project/results/physical_d4_confirmatory_20261021"
CAL = Path("C:/Users/86166/Documents/Codex/2026-10-21/new-chat/research_workstream_B/stage2b_calibration_20261024")
PAPER = Path("C:/Users/86166/Desktop/PI-MDFML中文稿_20261028")


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as error:
        raise RuntimeError(f"无法读取证据文件 {path}：{error}") from error


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    selected = [PAPER / name for name in ["PI-MDFML_中文正文_v15.pdf", "PI-MDFML_补充材料_v15.pdf", "PI-MDFML_中文正文.md", "PI-MDFML_补充材料.md"]]
    selected += [PROJECT / "results" / name for name in ["p3_d4c1_b8_b12_5seed_eval_v2.json", "p3_d4_p2_asym_b8_5seed_eval.json", "p3_d4_a2_b8_b12_5seed_eval.json", "p3_d4c1_b8_b12_5seed.json", "p3_ablation_5seed.json", "p3_ablation_statistical_audit.json", "p0_classical_inversion_baselines_5seed_400sample.json", "p3_formal_pi_calibration_check.json", "p3_calibration_diagnostics.json"]]
    selected += [RUN / "training_report.json", RUN / "evaluation_results.json", PHYSICAL / "modflow_d4_gwfgwt_formal_dataset_20261021/manifest.json", PHYSICAL / "modflow_d4_gwfgwt_formal_dataset_20261021/matched_pilot_data.npz", CAL / "formal_dev_8192_20261024/final_audit_20261024.json", CAL / "formal_dev_8192_20261024/dev_calibration_results.json"]
    stage = Path("F:/calibration_work/stage2b")
    selected += [stage / name for name in ["2b_final_v2_nll_void_notice.md", "2b_final_v2_eval.py", "final_v2_acceptance_20261026/final_v2_unified_acceptance_report.md", "stageE_nll_mapping_fix_20261026/stageE_nll_minimal_reproduction_report.md", "rmse_development_v2_20261026/rmse_development_audit.md", "rmse_budget_tailcheck_20261026/tailcheck_report.md"]]
    corrected = Path("C:/Users/86166/Documents/Codex/2026-10-21/new-chat/stageE_p2_corrected_dev_reanalysis_20261027")
    selected += [corrected / name for name in ["stageE_corrected_summary.md", "stageE_corrected_summary.json", "stageE_corrected_manifest.json", "submission_go_no_go_20261027_v2.md"]]
    selected += [PROJECT / "paper_sci_zh/P2_exploratory" / name for name in ["P2_D4_geometry_results.json", "P2_D4_geometry_per_sample.npz", "p2d4_recompute.py"]]
    ood = Path("F:/PI-MDFML_research_workstream_B")
    selected += [ood / name for name in ["official_ood_revalidation_20261023/result.json", "official_observation_robustness_zero_shot_20261023/result.json", "official_cross_solver_zero_shot_20261023/result.json", "run_official_checkpoint_ood_revalidation_v1.py", "run_official_observation_robustness_zero_shot_v1.py"]]
    selected += [PROJECT / "experiments" / name for name in ["d4c1_training.py", "d4c1_evaluate.py", "d4_p2_training.py", "d4_p2_evaluate.py", "run_p3_ablation.py", "c1_r_evaluation.py"]]
    selected += list(RUN.rglob("*.pt"))
    for name in ["p3_d4c1_ckpt", "p3_d4_p2_ckpt", "p3_d4_a2_ckpt", "p3_ablation_ckpt"]:
        selected += list((PROJECT / "results" / name).rglob("*.pt"))
    inventory = []
    for path in dict.fromkeys(selected):
        try:
            exists = path.is_file()
            inventory.append({"文件路径": str(path), "状态": "存在" if exists else "待核实：未找到", "字节数": path.stat().st_size if exists else "", "SHA256": sha256(path) if exists else ""})
        except OSError as error:
            inventory.append({"文件路径": str(path), "状态": f"待核实：{error}", "字节数": "", "SHA256": ""})
    with (OUT / "02_证据文件与哈希.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(inventory[0]))
        writer.writeheader()
        writer.writerows(inventory)
    symmetric = read_json(PROJECT / "results/p3_d4c1_b8_b12_5seed_eval_v2.json")
    checked = {}
    for scene in ["outside_hotspots/known", "hotspot_radius_uniform/known"]:
        values = [row["arms"]["B8"]["results"][scene]["coverage_0.50"] * 100 for row in symmetric["per_seed"]]
        checked[scene] = {"种子数": len(values), "覆盖率百分比": statistics.mean(values), "种子样本标准差": statistics.stdev(values), "逐种子": values}
    training = read_json(RUN / "training_report.json")
    evaluation = read_json(RUN / "evaluation_results.json")
    weight_checks = []
    for pair in training["pairs"]:
        for arm, folder, variant in [("symmetric", "symmetric_checkpoints", "B8"), ("ordered", "ordered_checkpoints", "B8_asym")]:
            record = pair[arm]
            path = RUN / folder / variant / record["checkpoint"]
            weight_checks.append({"种子": pair["seed"], "训练臂": arm, "存在": path.is_file(), "哈希一致": path.is_file() and sha256(path) == record["checkpoint_sha256"]})
    data_path = PHYSICAL / "modflow_d4_gwfgwt_formal_dataset_20261021/matched_pilot_data.npz"
    timings = [row["wall_seconds"] for row in read_json(PROJECT / "results/p3_d4c1_b8_b12_5seed.json")["runs"] if row["arm"] == "B8"]
    findings = {"审计范围": "只读文件完整性与保存数值复算，未重新运行模型", "50%覆盖率复算": checked, "物理训练状态": training["status"], "物理种子": training["seeds"], "物理训练历史总小时": training["elapsed_seconds"] / 3600, "物理切分": training["split_counts"], "物理数据哈希一致": sha256(data_path) == training["dataset_sha256"], "物理报告哈希一致": sha256(RUN / "training_report.json") == evaluation["training_report_sha256"], "物理检查点核查": weight_checks, "物理同初始化哈希对数": sum(pair["symmetric"]["initial_state_sha256"] == pair["ordered"]["initial_state_sha256"] for pair in training["pairs"]), "物理四场景保存统计": evaluation["scenarios"], "径向B8历史单次秒": timings, "径向B8历史单次中位秒": statistics.median(timings), "消融保存组名": list(read_json(PROJECT / "results/p3_ablation_5seed.json")["summary"]), "证据清单文件数": len(inventory), "证据清单缺失数": sum(row["状态"] != "存在" for row in inventory)}
    (OUT / "03_本轮数值核查.json").write_text(json.dumps(findings, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in findings.items() if key not in ["物理检查点核查", "物理四场景保存统计"]}, ensure_ascii=False, indent=2))
    print("物理检查点哈希通过", sum(row["哈希一致"] for row in weight_checks), "/", len(weight_checks))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, KeyError, TypeError, statistics.StatisticsError) as error:
        raise SystemExit(f"审计未完成：{error}。保留原文件，先核对路径和文件结构。")
