"""P0-A：既有GWF+GWT测试基准补充概率评价；无训练入口。"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from run_development_pilot import DATA, OUT, PROJECT, RUN, digest, read_json, runtime

WORKSPACE = Path("E:/CDrive/Documents/New project")
TRAINING_REPORT = RUN / "training_report.json"
RMSE_REPORT = RUN / "evaluation_results.json"
DATA_MANIFEST = DATA.parent / "manifest.json"
PROTOCOL = WORKSPACE / "physical_forward_d4_experiment_protocol_20261021.md"
DATA_GENERATOR = WORKSPACE / "run_matched_modflow_d4_pilot_20261021.py"
PLAN = ROOT / "13_P0A_GWFGWT物理概率评价冻结方案.md"
PLAN_SHA256 = "6525CCFF9922F7458D793C6DAE9BFDDBDFBC4C24CB28FD7BDF10FBC1A320CB2B"
OUTPUT_DIR = ROOT / "物理概率评价_20261028_重试01"
PREVIOUS_FAILED_PROGRESS = ROOT / "物理概率评价_20261028" / "progress.json"
PROGRESS_JSON = OUTPUT_DIR / "progress.json"
SUMMARY_JSON = OUTPUT_DIR / "summary.json"
SUMMARY_CSV = OUTPUT_DIR / "scenario_summary.csv"
ALPHAS = (0.5, 0.8, 0.9, 0.95)
THRESHOLD_SAMPLES = 65536
IMPORTANCE_SAMPLES = 4096
SEEDS = tuple(range(201, 221))
ARMS = (
    ("symmetric", "symmetric_checkpoints", "B8"),
    ("ordered", "ordered_checkpoints", "B8_asym"),
)
DISTRIBUTIONS = ("test_outside", "test_hotspot")
HEAD_MODES = ("known", "unknown")
SOURCE_SCALE_M = (200.0, 150.0, 200.0, 150.0)
VOLUME_JACOBIAN_M4 = 9.0e8
MAX_RUNTIME_SECONDS = 12 * 60 * 60
SOURCE_FILES = (
    "models/pi_mdfml_mdn_d4.py",
    "models/pi_mdfml_mdn.py",
    "models/pi_mdfml.py",
    "models/c1_coordinate_space.py",
    "experiments/c1_r_evaluation.py",
)


def sha256_file(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def stable_seed(*parts) -> int:
    value = "/".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big")


def exact_binomial_interval(beta_distribution, successes: int, total: int, confidence: float = 0.95):
    error = 1.0 - confidence
    lower = 0.0 if successes == 0 else float(beta_distribution.ppf(error / 2, successes, total - successes + 1))
    upper = 1.0 if successes == total else float(beta_distribution.ppf(1 - error / 2, successes + 1, total - successes))
    return [lower, upper]


def mean_and_sd(values):
    if len(values) < 2 or not all(math.isfinite(float(value)) for value in values):
        raise ValueError("统计汇总至少需要两个有限值")
    return float(statistics.mean(values)), float(statistics.stdev(values))


def confidence_interval_t(stats, values, confidence: float = 0.95):
    mean_value, sd_value = mean_and_sd(values)
    half_width = float(stats.t.ppf((1 + confidence) / 2, len(values) - 1)) * sd_value / math.sqrt(len(values))
    return {"n_seed_pairs": len(values), "mean_difference": mean_value, "sample_sd": sd_value,
            "confidence": confidence, "ci": [mean_value - half_width, mean_value + half_width]}


def check_preflight(np, torch, base_cfg, build_model):
    if not PLAN.is_file() or sha256_file(PLAN).upper() != PLAN_SHA256:
        raise RuntimeError("P0-A冻结方案缺失或SHA256不匹配")
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"P0-A输出目录已存在，拒绝覆盖：{OUTPUT_DIR}")
    if not PREVIOUS_FAILED_PROGRESS.is_file():
        raise RuntimeError("未找到首轮失败记录；重试必须与原失败尝试关联")
    previous_attempt = json.loads(PREVIOUS_FAILED_PROGRESS.read_text(encoding="utf-8"))
    if previous_attempt.get("status") != "failed" or previous_attempt.get("completed_seeds"):
        raise RuntimeError("首轮尝试状态不是未完成失败；拒绝作为代码修复重试")
    for path in (DATA, DATA_MANIFEST, TRAINING_REPORT, RMSE_REPORT, PROTOCOL, DATA_GENERATOR):
        if not path.is_file():
            raise FileNotFoundError(f"缺少必要证据文件：{path}")

    training = read_json(TRAINING_REPORT)
    rmse_report = read_json(RMSE_REPORT)
    manifest = read_json(DATA_MANIFEST)
    if training.get("status") != "completed" or training.get("completed_pairs") != 20:
        raise RuntimeError("物理训练报告不是20对全部完成")
    if manifest.get("status") != "passed" or manifest.get("passed_samples") != 3200:
        raise RuntimeError("物理数据集manifest未通过3200例检查")
    expected_splits = {"train": 2000, "validation": 400, "test_hotspot": 400, "test_outside": 400}
    if manifest.get("requested_split_counts") != expected_splits:
        raise RuntimeError("物理数据集切分数与冻结方案不一致")
    if rmse_report.get("status") != "completed":
        raise RuntimeError("历史RMSE报告未完成")
    rmse_seeds = {int(row["seed"]) for row in rmse_report.get("per_seed_results", [])}
    if rmse_seeds != set(SEEDS):
        raise RuntimeError("历史RMSE报告缺少20个冻结训练种子")
    required_scenarios = {f"{distribution}/{head}" for distribution in DISTRIBUTIONS for head in HEAD_MODES}
    for row in rmse_report["per_seed_results"]:
        if set(row.get("scenarios", {})) != required_scenarios:
            raise RuntimeError(f"历史RMSE报告场景不完整：seed={row['seed']}")
    if training.get("dataset_sha256") != sha256_file(DATA):
        raise RuntimeError("数据集哈希与训练报告不一致")
    if training.get("protocol_sha256") != sha256_file(PROTOCOL):
        raise RuntimeError("协议哈希与训练报告不一致")
    if training.get("data_generator_script_sha256") != sha256_file(DATA_GENERATOR):
        raise RuntimeError("数据生成脚本哈希与训练报告不一致")
    if rmse_report.get("training_report_sha256") != sha256_file(TRAINING_REPORT):
        raise RuntimeError("历史RMSE评价没有关联当前训练报告")
    if rmse_report.get("dataset_sha256") != sha256_file(DATA):
        raise RuntimeError("历史RMSE评价没有关联当前数据集")

    audit = read_json(OUT / "预检.json")
    if not audit.get("passed"):
        raise RuntimeError("前序开发预检未通过")
    source_hashes = {}
    for relative in SOURCE_FILES:
        source_path = PROJECT / relative
        physical_path = WORKSPACE / ".equivalence_project" / relative
        if not source_path.is_file() or not physical_path.is_file():
            raise FileNotFoundError(f"模型源码缺失：{relative}")
        active_hash = sha256_file(source_path)
        if active_hash != sha256_file(physical_path) or active_hash != audit["source_hashes"].get(relative):
            raise RuntimeError(f"模型源码与已审计版本不一致：{relative}")
        source_hashes[relative] = active_hash

    training_pairs = {int(row["seed"]): row for row in training["pairs"]}
    if set(training_pairs) != set(SEEDS):
        raise RuntimeError("训练报告种子编号与冻结方案不一致")
    checkpoint_hashes = {}
    # 所有40个检查点先严格加载完，再访问测试数组，避免测试批次中途遇到装配失败。
    for seed in SEEDS:
        pair = training_pairs[seed]
        if pair.get("status") != "completed":
            raise RuntimeError(f"训练种子{seed}未完成")
        expected_init = pair.get("initial_state_sha256")
        for arm, folder, variant in ARMS:
            checkpoint = RUN / folder / variant / f"pi_mdfml_seed{seed}.pt"
            checkpoint_hash = sha256_file(checkpoint)
            if checkpoint_hash != pair[arm]["checkpoint_sha256"]:
                raise RuntimeError(f"{seed}/{arm}检查点SHA256不匹配")
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            cfg = dict(base_cfg)
            cfg.update(payload.get("config", {}))
            model = build_model(
                "B8", hidden_size=cfg["hidden_size"], num_layers=cfg["num_layers"],
                num_kl=cfg["num_kl"], n_components=cfg["n_components"],
                mdn_diagonal_floor=cfg["mdn_diagonal_floor"],
            )
            model.load_state_dict(payload["model_state_dict"], strict=True)
            if payload.get("initial_state_sha256") != expected_init:
                raise RuntimeError(f"{seed}/{arm}检查点初始化哈希不一致")
            checkpoint_hashes[f"{seed}/{arm}"] = checkpoint_hash
            del model, payload

    preflight = {
        "training_report": training,
        "rmse_report": rmse_report,
        "data_manifest": manifest,
        "dataset_sha256": sha256_file(DATA),
        "training_report_sha256": sha256_file(TRAINING_REPORT),
        "rmse_report_sha256": sha256_file(RMSE_REPORT),
        "data_generator_sha256": sha256_file(DATA_GENERATOR),
        "protocol_sha256": sha256_file(PROTOCOL),
        "source_sha256": source_hashes,
        "checkpoint_sha256": checkpoint_hashes,
    }
    return preflight


def evaluate_one_case(torch, sample_symmetric_logp, means, chol, logits, seed_parts):

    threshold_seed = stable_seed(*seed_parts, "threshold")
    volume_seed = stable_seed(*seed_parts, "volume")
    threshold_generator = torch.Generator(device="cpu").manual_seed(threshold_seed)
    volume_generator = torch.Generator(device="cpu").manual_seed(volume_seed)
    started = time.perf_counter()
    _, threshold_draws = sample_symmetric_logp(
        means, chol, logits, THRESHOLD_SAMPLES, generator=threshold_generator,
    )
    thresholds = torch.quantile(
        threshold_draws[0],
        torch.tensor([1.0 - alpha for alpha in ALPHAS], dtype=threshold_draws.dtype),
    )
    _, volume_logp = sample_symmetric_logp(
        means, chol, logits, IMPORTANCE_SAMPLES, generator=volume_generator,
    )
    if not bool(torch.isfinite(threshold_draws).all()) or not bool(torch.isfinite(volume_logp).all()):
        raise ValueError("阈值或重要性样本包含非有限密度")

    level_rows = []
    for alpha_index, alpha in enumerate(ALPHAS):
        threshold = thresholds[alpha_index]
        included = volume_logp[0] >= threshold
        hit_count = int(included.sum())
        weights = torch.zeros_like(volume_logp[0])
        if hit_count:
            weights[included] = torch.exp(-volume_logp[0, included])
            volume_unit = float(weights.mean())
            volume_se_unit = float(weights.std(unbiased=True) / math.sqrt(IMPORTANCE_SAMPLES))
            weight_square_sum = float(weights.square().sum())
            ess = float(weights.sum().square() / weight_square_sum) if weight_square_sum > 0 else 0.0
            relative_se = volume_se_unit / volume_unit if volume_unit > 0 else None
            if not all(math.isfinite(value) for value in (volume_unit, volume_se_unit, ess)):
                raise ValueError("重要性体积估计、标准误或ESS非有限")
            if relative_se is not None and not math.isfinite(relative_se):
                raise ValueError("重要性体积相对标准误非有限")
        else:
            volume_unit = 0.0
            volume_se_unit = None
            ess = 0.0
            relative_se = None
        level_rows.append({
            "alpha": alpha,
            "threshold_logp_unit": float(threshold),
            "volume_unit4": volume_unit,
            "volume_m4": volume_unit * VOLUME_JACOBIAN_M4,
            "volume_mc_se_unit4": volume_se_unit,
            "volume_mc_se_m4": None if volume_se_unit is None else volume_se_unit * VOLUME_JACOBIAN_M4,
            "relative_se": relative_se,
            "importance_ess": ess,
            "importance_hits": hit_count,
            "zero_hits_not_zero_volume": hit_count == 0,
            "threshold_samples": THRESHOLD_SAMPLES,
            "importance_samples": IMPORTANCE_SAMPLES,
            "threshold_random_seed": threshold_seed,
            "volume_random_seed": volume_seed,
        })
    elapsed = time.perf_counter() - started
    for row in level_rows:
        row["sampling_seconds_four_levels"] = elapsed
    return level_rows


def exact_binomial_interval_for_rows(beta_distribution, values):
    successes = sum(bool(row["target_covered"]) for row in values)
    return successes, exact_binomial_interval(beta_distribution, successes, len(values))


def aggregate_results(np, scipy_stats, seed_rows, rmse_report):
    beta = scipy_stats.beta
    per_seed = {}
    distributions = {}
    for seed in SEEDS:
        per_seed[seed] = {}
        historical = next(row for row in rmse_report["per_seed_results"] if int(row["seed"]) == seed)
        for arm, _, _ in ARMS:
            per_seed[seed][arm] = {}
            for distribution in DISTRIBUTIONS:
                per_seed[seed][arm][distribution] = {}
                for head in HEAD_MODES:
                    rows = [row for row in seed_rows[seed] if row["arm"] == arm and row["distribution"] == distribution and row["head"] == head]
                    if len(rows) != 1600:
                        raise ValueError(f"{seed}/{arm}/{distribution}/{head}记录数应为1600，实际为{len(rows)}")
                    base_rows = [row for row in rows if row["alpha"] == 0.5]
                    nll_values = [float(row["nll_m"]) for row in base_rows]
                    scenario_key = f"{distribution}/{head}"
                    historical_rmse = historical["scenarios"][scenario_key][f"{arm}_rmse_m"]
                    summary = {
                        "n_test_cases": len(base_rows),
                        "rmse_m_historical_existing_report": historical_rmse,
                        "nll_m_mean": float(np.mean(nll_values)),
                        "nll_m_case_sd": float(np.std(nll_values, ddof=1)),
                        "alpha": {},
                    }
                    for alpha in ALPHAS:
                        level_rows = [row for row in rows if row["alpha"] == alpha]
                        successes, coverage_ci = exact_binomial_interval_for_rows(beta, level_rows)
                        volumes = [float(row["volume_m4"]) for row in level_rows]
                        volume_ses = [row["volume_mc_se_m4"] for row in level_rows]
                        valid_ses = [float(value) for value in volume_ses if value is not None]
                        relative_ses = [float(row["relative_se"]) for row in level_rows if row["relative_se"] is not None]
                        summary["alpha"][str(alpha)] = {
                            "covered_count": successes,
                            "n_test_cases": len(level_rows),
                            "coverage": successes / len(level_rows),
                            "coverage_95ci_conditional_on_sampled_thresholds": coverage_ci,
                            "volume_mean_m4": float(np.mean(volumes)),
                            "volume_mean_mc_se_m4_conditional_on_thresholds": None if len(valid_ses) != len(level_rows) else float(math.sqrt(sum(value * value for value in valid_ses)) / len(level_rows)),
                            "volume_case_sd_m4": float(np.std(volumes, ddof=1)),
                            "worst_volume_relative_se": None if len(relative_ses) != len(level_rows) else max(relative_ses),
                            "fraction_volume_relative_se_under_5pct": sum(value <= 0.05 for value in relative_ses) / len(level_rows),
                            "zero_hit_cases": sum(bool(row["zero_hits_not_zero_volume"]) for row in level_rows),
                            "median_importance_ess": float(np.median([row["importance_ess"] for row in level_rows])),
                        }
                    summary["sampling_seconds_total"] = float(sum(row["sampling_seconds_four_levels"] for row in base_rows))
                    per_seed[seed][arm][distribution][head] = summary

    paired = {}
    overall = {}
    for distribution in DISTRIBUTIONS:
        for head in HEAD_MODES:
            scenario = f"{distribution}/{head}"
            overall[scenario] = {}
            paired[scenario] = {}
            metric_values = {
                "rmse_m_historical": {arm: [] for arm, _, _ in ARMS},
                "nll_m_mean": {arm: [] for arm, _, _ in ARMS},
            }
            for seed in SEEDS:
                for arm, _, _ in ARMS:
                    summary = per_seed[seed][arm][distribution][head]
                    metric_values["rmse_m_historical"][arm].append(summary["rmse_m_historical_existing_report"])
                    metric_values["nll_m_mean"][arm].append(summary["nll_m_mean"])
            for metric, by_arm in metric_values.items():
                overall[scenario][metric] = {
                    arm: {"mean_across_seed_means": float(np.mean(values)), "sd_across_seed_means": float(np.std(values, ddof=1)), "seed_values": values}
                    for arm, values in by_arm.items()
                }
                differences = [by_arm["ordered"][i] - by_arm["symmetric"][i] for i in range(len(SEEDS))]
                paired[scenario][metric] = confidence_interval_t(scipy_stats, differences)

            for alpha in ALPHAS:
                key = str(alpha)
                overall[scenario].setdefault("alpha", {})[key] = {}
                paired[scenario].setdefault("alpha", {})[key] = {}
                for metric in ("coverage", "volume_mean_m4"):
                    by_arm = {arm: [per_seed[seed][arm][distribution][head]["alpha"][key][metric] for seed in SEEDS] for arm, _, _ in ARMS}
                    overall[scenario]["alpha"][key][metric] = {
                        arm: {"mean_across_seed_means": float(np.mean(values)), "sd_across_seed_means": float(np.std(values, ddof=1)), "seed_values": values}
                        for arm, values in by_arm.items()
                    }
                    differences = [by_arm["ordered"][i] - by_arm["symmetric"][i] for i in range(len(SEEDS))]
                    paired[scenario]["alpha"][key][metric] = confidence_interval_t(scipy_stats, differences)

    return {"per_seed": per_seed, "overall_across_seeds": overall, "paired_differences_ordered_minus_symmetric": paired}


def main():
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{OUTPUT_DIR}")
    np, torch, environment = runtime()
    torch.set_num_threads(1)
    import scipy
    from scipy import stats as scipy_stats
    from experiments.run_c1_mdn import BASE_CFG
    from models.c1_coordinate_space import SOURCE_SCALE_M as MODULE_SOURCE_SCALE_M, VOLUME_JACOBIAN_M4 as MODULE_VOLUME_JACOBIAN_M4, source_m_to_unit
    from models.pi_mdfml_mdn import sample_symmetric_logp, symmetric_log_prob_grid
    from models.pi_mdfml_mdn_d4 import build_d4c1_model
    if tuple(float(value) for value in MODULE_SOURCE_SCALE_M) != SOURCE_SCALE_M or float(MODULE_VOLUME_JACOBIAN_M4) != VOLUME_JACOBIAN_M4:
        raise RuntimeError("固定物理坐标缩放或体积雅可比与冻结方案不一致")

    preflight_started = time.perf_counter()
    evidence = check_preflight(np, torch, BASE_CFG, build_d4c1_model)
    preflight_seconds = time.perf_counter() - preflight_started
    evidence["preflight_seconds"] = preflight_seconds

    # 所有模型/数据身份检查通过后，才建立批次目录并读取测试段特征。
    OUTPUT_DIR.mkdir()
    progress = {"status": "running", "completed_seeds": [], "active_seed": None, "test_metrics_started": True,
                "training_performed": False, "preflight_seconds": preflight_seconds, "started_utc_local": time.strftime("%Y-%m-%d %H:%M:%S")}
    PROGRESS_JSON.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
    with np.load(DATA, allow_pickle=False) as archive:
        sample_ids_all = archive["sample_index"].astype(np.int64)
        split_all = archive["split"].astype(str)
        source_mean, source_std = archive["source_stats"]
        if source_mean.shape != (4,) or source_std.shape != (4,) or np.any(source_std <= 0):
            raise ValueError("source_stats尺寸或标准差无效")
        targets_m_all = archive["y_source"] * source_std + source_mean
        scenarios = {}
        for distribution in DISTRIBUTIONS:
            indices = np.flatnonzero(split_all == distribution)
            if len(indices) != 400:
                raise ValueError(f"{distribution}必须恰有400例，实际{len(indices)}")
            x_conc = archive["X_conc"][indices]
            x_head = archive["X_head"][indices]
            target_m = targets_m_all[indices]
            if not np.isfinite(x_conc).all() or not np.isfinite(x_head).all() or not np.isfinite(target_m).all():
                raise ValueError(f"{distribution}测试数组包含非有限值")
            scenarios[distribution] = {
                "ids": sample_ids_all[indices].tolist(),
                "X_conc": x_conc,
                "X_head": x_head,
                "target_m": target_m,
            }

    seed_summaries = {}
    evaluation_started = time.perf_counter()
    completed_count = 0
    try:
        for seed in SEEDS:
            seed_started = time.perf_counter()
            seed_rows = []
            pair = next(row for row in evidence["training_report"]["pairs"] if int(row["seed"]) == seed)
            progress["active_seed"] = seed
            PROGRESS_JSON.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
            for arm, folder, variant in ARMS:
                checkpoint = RUN / folder / variant / f"pi_mdfml_seed{seed}.pt"
                payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                cfg = dict(BASE_CFG)
                cfg.update(payload["config"])
                model = build_d4c1_model(
                    "B8", hidden_size=cfg["hidden_size"], num_layers=cfg["num_layers"],
                    num_kl=cfg["num_kl"], n_components=cfg["n_components"],
                    mdn_diagonal_floor=cfg["mdn_diagonal_floor"],
                )
                model.load_state_dict(payload["model_state_dict"], strict=True)
                model.eval()
                for distribution in DISTRIBUTIONS:
                    data = scenarios[distribution]
                    x_all = torch.as_tensor(data["X_conc"], dtype=torch.float32)
                    heads_all = torch.as_tensor(data["X_head"], dtype=torch.float32)
                    target_m_all = torch.as_tensor(data["target_m"], dtype=torch.float64)
                    target_unit_all = source_m_to_unit(target_m_all)
                    for head_mode in HEAD_MODES:
                        observed = head_mode == "known"
                        model_heads = heads_all if observed else torch.zeros_like(heads_all)
                        outputs = []
                        forward_seconds = 0.0
                        for start in range(0, len(x_all), 64):
                            stop = min(start + 64, len(x_all))
                            mask = torch.full((stop - start, 1), float(observed))
                            forward_start = time.perf_counter()
                            with torch.no_grad():
                                batch_output = model(
                                    x_all[start:stop], model_heads[start:stop], return_features=True,
                                    head_observed_mask=mask,
                                )
                            forward_seconds += time.perf_counter() - forward_start
                            outputs.append({key: batch_output[key].detach().cpu() for key in ("mdn_means", "mdn_chol", "mdn_logits")})

                        target_units_np = target_unit_all.cpu().numpy()
                        case_offset = 0
                        for batch_output in outputs:
                            batch_size = len(batch_output["mdn_means"])
                            target_units_batch = target_units_np[case_offset:case_offset + batch_size]
                            target_batch = torch.as_tensor(target_units_batch, dtype=torch.float32)
                            target_batch_double = torch.as_tensor(target_units_batch, dtype=torch.float64)
                            target_points = target_batch[:, None, :]
                            target_logp = symmetric_log_prob_grid(
                                batch_output["mdn_means"], batch_output["mdn_chol"], batch_output["mdn_logits"],
                                target_points, chunk=64,
                            )[:, 0]
                            target_logp_double = symmetric_log_prob_grid(
                                batch_output["mdn_means"].double(), batch_output["mdn_chol"].double(),
                                batch_output["mdn_logits"].double(), target_batch_double[:, None, :], chunk=64,
                            )[:, 0]
                            for local_index in range(batch_size):
                                global_index = case_offset + local_index
                                sample_id = int(data["ids"][global_index])
                                params = (
                                    batch_output["mdn_means"][local_index:local_index + 1],
                                    batch_output["mdn_chol"][local_index:local_index + 1],
                                    batch_output["mdn_logits"][local_index:local_index + 1],
                                )
                                seeds_for_case = (evidence["dataset_sha256"], sample_id, seed, arm, head_mode)
                                case_rows = evaluate_one_case(
                                    torch, sample_symmetric_logp, *params, seeds_for_case,
                                )
                                nll_value = -float(target_logp_double[local_index]) + math.log(VOLUME_JACOBIAN_M4)
                                coverage_logp = float(target_logp[local_index])
                                for row in case_rows:
                                    row.update({
                                        "sample_id": sample_id,
                                        "seed": seed,
                                        "arm": arm,
                                        "distribution": distribution,
                                        "head": head_mode,
                                        "target_logp_unit": coverage_logp,
                                        "target_covered": bool(coverage_logp >= row["threshold_logp_unit"]),
                                        "nll_m": nll_value,
                                        "forward_seconds_per_case": forward_seconds / len(data["ids"]),
                                    })
                                    seed_rows.append(row)
                                completed_count += 1
                                if time.perf_counter() - evaluation_started > MAX_RUNTIME_SECONDS:
                                    raise TimeoutError("超过冻结的12小时上限；停止并保留已完成种子")
                            case_offset += batch_size
                        print(f"P0-A seed={seed} arm={arm} {distribution}/{head_mode} 完成；案例累计{completed_count}/64000", flush=True)
                del model, payload

            if len(seed_rows) != 12800:
                raise RuntimeError(f"种子{seed}记录数错误：{len(seed_rows)}，应为12800")
            seed_path = OUTPUT_DIR / f"seed_{seed}_probability_metrics.csv"
            with seed_path.open("x", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(seed_rows[0]))
                writer.writeheader()
                writer.writerows(seed_rows)
                stream.flush()
                os.fsync(stream.fileno())
            seed_summaries[seed] = seed_rows
            progress["completed_seeds"].append(seed)
            progress["active_seed"] = None
            progress["completed_model_case_head_groups"] = completed_count
            progress["last_seed_seconds"] = time.perf_counter() - seed_started
            progress["latest_seed_csv_sha256"] = sha256_file(seed_path)
            PROGRESS_JSON.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")

        if sha256_file(DATA) != evidence["dataset_sha256"]:
            raise RuntimeError("评价期间数据集哈希发生变化")
        for seed in SEEDS:
            for arm, folder, variant in ARMS:
                checkpoint = RUN / folder / variant / f"pi_mdfml_seed{seed}.pt"
                if sha256_file(checkpoint) != evidence["checkpoint_sha256"][f"{seed}/{arm}"]:
                    raise RuntimeError(f"评价期间检查点哈希发生变化：{seed}/{arm}")

        summary = aggregate_results(np, scipy_stats, seed_summaries, evidence["rmse_report"])
        result = {
            "status": "completed",
            "scope": "既有GWF+GWT RMSE测试基准上的补充未校准概率评价；不是独立新测试",
            "training_performed": False,
            "test_set_previously_used_for_rmse": True,
            "test_set_used_for_new_probability_metrics": True,
            "probability_metrics_calibrated": False,
            "execution_attempt": "retry01_after_first_attempt_failed_before_any_complete_case_record",
            "previous_failed_progress_sha256": sha256_file(PREVIOUS_FAILED_PROGRESS),
            "unique_test_cases": 800,
            "model_case_head_groups": completed_count,
            "level_records": completed_count * len(ALPHAS),
            "distributions": list(DISTRIBUTIONS),
            "head_conditions": list(HEAD_MODES),
            "seeds": list(SEEDS),
            "threshold_samples": THRESHOLD_SAMPLES,
            "importance_samples": IMPORTANCE_SAMPLES,
            "alphas": list(ALPHAS),
            "volume_definition": "full labelled ordered R4 Lebesgue volume of symmetric joint HPD region; both source permutations included",
            "nll_definition": "exact symmetric joint log-density in physical m^-4, fixed coordinate Jacobian 9e8 m^4",
            "coverage_interval_scope": "95% exact binomial intervals conditional on fitted model and sampled thresholds",
            "volume_mc_error_scope": "importance-sampling SE conditional on sampled threshold; excludes threshold Monte Carlo and model uncertainty",
            "preflight_seconds": evidence["preflight_seconds"],
            "wall_seconds_probability_evaluation": time.perf_counter() - evaluation_started,
            "environment": environment,
            "plan_sha256": PLAN_SHA256,
            "script_sha256": sha256_file(Path(__file__)),
            "evidence_hashes": {key: value for key, value in evidence.items() if key not in ("training_report", "rmse_report", "data_manifest")},
            "summary": summary,
            "per_seed_csv_files": [f"seed_{seed}_probability_metrics.csv" for seed in SEEDS],
        }
        SUMMARY_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        summary_rows = []
        for scenario, arms in summary["overall_across_seeds"].items():
            for metric_name, metric_data in arms.items():
                if metric_name == "alpha":
                    continue
                for arm, values in metric_data.items():
                    summary_rows.append({"scenario": scenario, "metric": metric_name, "alpha": "", "arm": arm, "mean_across_seeds": values["mean_across_seed_means"], "sd_across_seeds": values["sd_across_seed_means"]})
            for alpha, metrics in arms.get("alpha", {}).items():
                for metric_name, metric_data in metrics.items():
                    for arm, values in metric_data.items():
                        summary_rows.append({"scenario": scenario, "metric": metric_name, "alpha": alpha, "arm": arm, "mean_across_seeds": values["mean_across_seed_means"], "sd_across_seeds": values["sd_across_seed_means"]})
        with SUMMARY_CSV.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["scenario", "metric", "alpha", "arm", "mean_across_seeds", "sd_across_seeds"])
            writer.writeheader(); writer.writerows(summary_rows)
        progress.update({"status": "completed", "completed_model_case_head_groups": completed_count, "level_records": completed_count * len(ALPHAS), "active_seed": None})
        PROGRESS_JSON.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"status": result["status"], "groups": completed_count, "level_records": result["level_records"], "summary_json": str(SUMMARY_JSON)}, ensure_ascii=False), flush=True)
    except Exception as error:
        progress.update({"status": "failed", "error": f"{type(error).__name__}: {error}", "completed_model_case_head_groups": completed_count})
        PROGRESS_JSON.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError, TimeoutError) as error:
        raise SystemExit(f"P0-A停止：{error}")
