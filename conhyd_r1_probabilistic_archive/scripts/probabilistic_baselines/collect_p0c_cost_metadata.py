"""收集P0-C真实成本并统一测量已加载模型前向耗时；不训练、不进行概率抽样。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import statistics
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = Path(r"F:\PI-MDFML_research_workstream_B\P0C_公平概率基线_20261029_数据对齐修正")
DEFAULT_OUTPUT = WORKSPACE / "outputs" / "P0C_概率基线结果"
SEEDS = (42, 123, 2024, 2025, 3407)
METHODS = ("mlp_gmm", "mlp_student_t", "pi_mdfml")
HEADS = ("known", "unknown")
BATCH_SIZE = 128


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def finite(value: object, label: str, positive: bool = False) -> float:
    require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{label}不是数值")
    number = float(value)
    require(math.isfinite(number), f"{label}不是有限值")
    require(number > 0 if positive else number >= 0, f"{label}不在允许范围")
    return number


def digest(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"缺少文件：{path}")
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(value, dict), f"{path.name}顶层不是对象")
    return value


def import_runner(path: Path):
    spec = importlib.util.spec_from_file_location("p0c_runner_for_cost_metadata", path)
    require(spec is not None and spec.loader is not None, f"不能导入P0-C主脚本：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_evaluation_costs(root: Path) -> tuple[dict, list[dict]]:
    expected = {(method, seed) for method in METHODS for seed in SEEDS}
    costs = {}
    manifest_files = []
    for path in sorted(root.glob("evaluation_manifest*.json")):
        if path.name != "evaluation_manifest.json" and not re.fullmatch(r"evaluation_manifest_seeds_\d+(?:_\d+)*\.json", path.name):
            continue
        manifest = read_json(path)
        require(manifest.get("status") == "completed", f"{path.name}尚未完成")
        seen = set()
        for record in manifest.get("records", []):
            identity = (record["method"], record["seed"])
            require(identity in expected and identity not in seen, f"{path.name}身份非法或重复：{identity}")
            seen.add(identity)
            require(record.get("status") in {"completed", "reused_complete_evaluation"},
                    f"{path.name}/{identity}不是完整评价")
            if "evaluation_seconds" not in record:
                continue
            seconds = finite(record["evaluation_seconds"], f"{identity}/evaluation_seconds", positive=True)
            required_hashes = ("checkpoint_sha256", "data_sha256", "predictions_sha256", "metrics_sha256")
            require(all(isinstance(record.get(name), str) and len(record[name]) == 64 for name in required_hashes),
                    f"{path.name}/{identity}成本记录缺少完整输入/输出哈希")
            if identity in costs:
                previous = costs[identity]
                require(seconds == previous["evaluation_seconds"]
                        and all(record[name] == previous[name] for name in required_hashes),
                        f"{identity}存在互相冲突的评价成本记录")
            else:
                costs[identity] = {**record, "source_manifest": path.name}
        require(bool(seen), f"{path.name}没有评价记录")
        manifest_files.append({"path": str(path), "sha256": digest(path)})
    require(set(costs) == expected, "尚未找到全部15组带原始秒数和完整哈希的评价成本；停止，不补估")
    return costs, manifest_files


def validate_finite_parameters(parameters: dict) -> dict:
    require(set(parameters) == {"means", "chol", "logits"}, "前向返回概率参数不完整")
    shapes = {"means": (800, 5, 4), "chol": (800, 5, 4, 4), "logits": (800, 5)}
    for name, shape in shapes.items():
        require(parameters[name].shape == shape, f"前向{name}形状错误")
        require(bool(np.isfinite(parameters[name]).all()), f"前向{name}包含非有限值")
    require(bool((np.diagonal(parameters["chol"], axis1=-2, axis2=-1) > 0).all()), "前向Cholesky对角非正")
    require(np.array_equal(parameters["chol"], np.tril(parameters["chol"])), "前向Cholesky不是下三角")
    return {"all_probability_parameters_finite": True, "positive_cholesky_diagonal": True,
            "lower_triangular": True, "n_cases": 800}


@torch.no_grad()
def predict_loaded(model, method: str, concentration: torch.Tensor,
                   input_head: torch.Tensor, observed_mask: torch.Tensor) -> dict:
    """与正式预测相同的batch128前向；模型和数据已加载，计时不含加载与落盘。"""
    blocks = {"means": [], "chol": [], "logits": []}
    for start in range(0, len(concentration), BATCH_SIZE):
        stop = start + BATCH_SIZE
        if method == "pi_mdfml":
            output = model(concentration[start:stop], input_head[start:stop], return_features=True,
                           head_observed_mask=observed_mask[start:stop])
            values = {"means": output["mdn_means"], "chol": output["mdn_chol"],
                      "logits": output["mdn_logits"]}
        else:
            values = model(concentration[start:stop], input_head[start:stop])
        for name in blocks:
            blocks[name].append(values[name].cpu().numpy())
    return {name: np.concatenate(values, axis=0) for name, values in blocks.items()}


def benchmark_head(model, method: str, concentration: torch.Tensor, head: torch.Tensor, mode: str) -> dict:
    require(mode in HEADS, "未知水头条件")
    input_head = head if mode == "known" else torch.zeros_like(head)
    mask = torch.full((len(concentration), 1), 1.0 if mode == "known" else 0.0, dtype=concentration.dtype)
    model.eval()
    # 预热与每次结果检查均在计时区间外；不调用predict_pi，避免重复加载权重。
    validate_finite_parameters(predict_loaded(model, method, concentration, input_head, mask))
    times = []
    validation = None
    for _ in range(3):
        started = time.perf_counter()
        parameters = predict_loaded(model, method, concentration, input_head, mask)
        times.append(time.perf_counter() - started)
        validation = validate_finite_parameters(parameters)
    median = statistics.median(times)
    minimum = min(times)
    return {"head": mode, "batch_size": BATCH_SIZE, "n_cases": 800, "warmup_full_passes": 1,
            "timed_full_passes": 3, "full_pass_seconds": times,
            "median_seconds_for_800": median, "minimum_seconds_for_800": minimum,
            "median_ms_per_case": median * 1000 / 800, "minimum_ms_per_case": minimum * 1000 / 800,
            "parameter_validation": validation}


def collect(args, result: dict) -> None:
    config_path = args.root / "protocol_runtime.json"
    config = read_json(config_path)
    require(config.get("seeds") == list(SEEDS) and config.get("methods") == list(METHODS[:2]), "协议身份不符")
    require(config.get("train", {}).get("historical_generator_test_size") == 400, "不是数据对齐纠正版本")
    require(config.get("device") == "cpu", "原概率评价不是CPU协议")
    project = (args.project_root or Path(config["project_root"])).resolve()
    reference_root = args.reference_root or project / "results" / "p3_d4c1_ckpt" / "B8"
    history_path = args.history_report or project / "results" / "p3_d4c1_b8_b12_5seed.json"
    runner_path = args.runner or args.root / "run_p0c_fair_probabilistic_baselines.py"
    if str(project) not in sys.path:
        sys.path.insert(0, str(project))
    runner = import_runner(runner_path)
    from models.pi_mdfml_mdn_d4 import build_d4c1_model

    training_path = args.root / "training_manifest.json"
    training = read_json(training_path)
    require(training.get("status") == "completed", "新增基线训练清单未完成")
    training_records = {}
    for record in training.get("records", []):
        identity = (record["method"], record["seed"])
        require(identity not in training_records, f"训练清单身份重复：{identity}")
        training_records[identity] = record
    require(set(training_records) == {(method, seed) for method in METHODS[:2] for seed in SEEDS},
            "新增基线训练清单不完整")
    evaluation, evaluation_manifests = read_evaluation_costs(args.root)
    history = read_json(history_path)
    history_records = {}
    for record in history.get("runs", []):
        if record.get("arm") == "B8" and record.get("seed") in SEEDS:
            require(record["seed"] not in history_records, "PI历史报告B8种子重复")
            history_records[record["seed"]] = record
    require(set(history_records) == set(SEEDS), "PI历史训练报告缺少五种子B8")
    result["evidence"] = {"protocol": {"path": str(config_path), "sha256": digest(config_path)},
                          "training_manifest": {"path": str(training_path), "sha256": digest(training_path)},
                          "evaluation_manifests": evaluation_manifests,
                          "historical_PI_training_report": {"path": str(history_path), "sha256": digest(history_path)},
                          "runner": {"path": str(runner_path), "sha256": digest(runner_path)}}
    data = {}
    for seed in SEEDS:
        path = args.root / "data" / f"outside_seed_{seed}.npz"
        concentration, head, _ = runner.load_test_data(path)
        require(concentration.shape == (800, 8, 10) and head.shape == (800, 15, 20), "计时输入形状错误")
        require(bool(torch.isfinite(concentration).all() and torch.isfinite(head).all()), "计时输入含非有限值")
        data[seed] = (concentration.cpu(), head.cpu(), digest(path))

    for method in METHODS:
        for seed in SEEDS:
            checkpoint = ((reference_root / f"pi_mdfml_seed{seed}.pt") if method == "pi_mdfml"
                          else args.root / "checkpoints" / method / f"seed_{seed}.pt")
            checkpoint_hash = digest(checkpoint)
            evaluation_record = evaluation[(method, seed)]
            concentration, head, data_hash = data[seed]
            require(checkpoint_hash == evaluation_record["checkpoint_sha256"], f"{method}/{seed}权重与评价不符")
            require(data_hash == evaluation_record["data_sha256"], f"{method}/{seed}数据与评价不符")
            require(digest(args.root / "metrics" / f"{method}_seed_{seed}.csv") == evaluation_record["metrics_sha256"],
                    f"{method}/{seed}CSV与评价成本记录不符")
            require(digest(args.root / "predictions" / f"{method}_seed_{seed}.npz") == evaluation_record["predictions_sha256"],
                    f"{method}/{seed}预测与评价成本记录不符")
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if method == "pi_mdfml":
                original = history_records[seed]
                require(original.get("status") == "completed" and original.get("updates") == 1600,
                        f"PI/{seed}历史训练状态或更新数错误")
                require(original.get("checkpoint_sha256") == checkpoint_hash, f"PI/{seed}权重SHA与历史训练报告不符")
                require(payload.get("arm") == "B8" and payload.get("seed") == seed
                        and payload.get("n_periods") == 8 and payload.get("updates") == 1600,
                        f"PI/{seed}检查点身份错误")
                model = build_d4c1_model("B8").cpu()
                model.load_state_dict(payload["model_state_dict"], strict=True)
                updates = int(payload["updates"])
                training_seconds = finite(original["wall_seconds"], f"PI/{seed}/历史wall_seconds", positive=True)
                training_source = "历史PI报告wall_seconds；原环境不同，不可与新增基线训练秒数作公平速度比"
                training_config = payload.get("config", {})
            else:
                original = training_records[(method, seed)]
                require(original.get("status") in {"completed", "reused_complete_checkpoint"}, "训练清单状态错误")
                require(original.get("checkpoint_sha256") == checkpoint_hash, f"{method}/{seed}训练清单权重SHA不符")
                require(payload.get("status") == "completed" and payload.get("method") == method
                        and payload.get("seed") == seed and payload.get("data_sha256") == data_hash,
                        f"{method}/{seed}基线权重身份或训练数据SHA错误")
                training_config = payload["config"]
                updates = int(training_config["updates"])
                require(updates == 1600 and training_config.get("epochs") == 200,
                        f"{method}/{seed}训练更新数或轮次错误")
                training_history = payload["history"]
                require(len(training_history) == 200
                        and [record["epoch"] for record in training_history] == list(range(1, 201))
                        and [record["updates"] for record in training_history] == list(range(8, 1601, 8)),
                        f"{method}/{seed}训练历史不完整")
                require(all(math.isfinite(float(record["mean_train_nll_unit"])) for record in training_history),
                        f"{method}/{seed}训练历史含非有限损失")
                family = "gaussian" if method == "mlp_gmm" else "student_t"
                require(payload.get("family") == family, "基线分布家族不符")
                model = runner.FlatMixtureNet(family).cpu()
                model.load_state_dict(payload["model_state"], strict=True)
                training_seconds = finite(payload["train_seconds"], f"{method}/{seed}/train_seconds", positive=True)
                if "train_seconds" in original:
                    require(training_seconds == float(original["train_seconds"]), "训练秒数与清单不符")
                training_source = "纠正目录基线权重train_seconds；同本轮环境，未将数据生成计入训练"
            parameter_count = sum(parameter.numel() for parameter in model.parameters())
            require(all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters()),
                    f"{method}/{seed}加载参数含非有限值")
            if method != "pi_mdfml":
                require(parameter_count == payload["parameter_count"], "基线参数量与权重登记不符")
                if "parameter_count" in original:
                    require(parameter_count == original["parameter_count"], "基线参数量与训练清单不符")
            record = {"method": method, "seed": seed, "parameter_count": parameter_count,
                      "updates": updates, "training_seconds": training_seconds,
                      "training_seconds_source": training_source, "training_config": training_config,
                      "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
                      "data_sha256": data_hash, "evaluation_seconds": evaluation_record["evaluation_seconds"],
                      "evaluation_seconds_scope": "同组800案例×两水头的概率抽样与密度/体积计算；计时开始于前向之后，结束于输出落盘之前，不含前向、权重加载、NPZ或CSV保存",
                      "evaluation_cost_source_manifest": evaluation_record["source_manifest"],
                      "forward_timings": []}
            for mode in HEADS:
                record["forward_timings"].append(benchmark_head(model, method, concentration, head, mode))
            result["models"].append(record)
            print(json.dumps({"method": method, "seed": seed, "status": "cost_collected",
                              "parameter_count": parameter_count,
                              "forward_median_ms_per_case": {row["head"]: row["median_ms_per_case"] for row in record["forward_timings"]}}, ensure_ascii=False), flush=True)
            del model, payload
    require(len(result["models"]) == 15, "成本未覆盖全部15个模型—种子组")


def save_success_csv(path: Path, models: list[dict]) -> None:
    rows = []
    for model in models:
        for timing in model["forward_timings"]:
            rows.append({"method": model["method"], "seed": model["seed"], "head": timing["head"],
                         "parameter_count": model["parameter_count"], "updates": model["updates"],
                         "training_seconds": model["training_seconds"], "training_seconds_source": model["training_seconds_source"],
                         "evaluation_seconds_for_both_heads": model["evaluation_seconds"],
                         "evaluation_cost_repeated_across_head_rows": True,
                         "forward_median_seconds_for_800": timing["median_seconds_for_800"],
                         "forward_minimum_seconds_for_800": timing["minimum_seconds_for_800"],
                         "forward_median_ms_per_case": timing["median_ms_per_case"],
                         "forward_minimum_ms_per_case": timing["minimum_ms_per_case"],
                         "forward_run_1_seconds": timing["full_pass_seconds"][0],
                         "forward_run_2_seconds": timing["full_pass_seconds"][1],
                         "forward_run_3_seconds": timing["full_pass_seconds"][2],
                         "batch_size": 128, "warmup_full_passes": 1, "timed_full_passes": 3,
                         "probability_parameters_finite": timing["parameter_validation"]["all_probability_parameters_finite"],
                         "checkpoint_sha256": model["checkpoint_sha256"], "data_sha256": model["data_sha256"]})
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="收集真实训练/评价成本并统一计时已加载模型的前向，不训练或概率抽样")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--history-report", type=Path)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = {"status": "failed", "collected_at_utc": datetime.now(timezone.utc).isoformat(),
              "source": str(args.root.resolve()), "script_sha256": digest(Path(__file__)),
              "environment": {"platform": platform.platform(), "system": platform.system(),
                  "release": platform.release(), "machine": platform.machine(), "processor": platform.processor(),
                  "logical_cpu_count": os.cpu_count(), "python": sys.version, "python_executable": sys.executable,
                  "torch": torch.__version__, "numpy": np.__version__, "device": "cpu",
                  "torch_intraop_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
                  "thread_environment": {name: os.environ.get(name) for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}},
              "timing_protocol": {"clock": "time.perf_counter", "n_cases_per_head": 800,
                  "batch_size": 128, "warmup_full_passes_per_head": 1, "timed_full_passes_per_head": 3,
                  "model_loads_per_model_seed": 1,
                  "includes": "eval模式、与正式预测相同的完整forward、概率参数转NumPy及批次拼接",
                  "excludes": "权重/数据读取、输入屏蔽与mask准备、计时外有限值检查、概率抽样/积分、输出文件保存"},
              "interpretation": ["历史PI训练wall_seconds与新增基线训练秒数来自不同环境，不能据此作公平训练速度比。",
                  "前向计时统一使用当前CPU单线程环境；不等同于完整反演或联合区域计算成本。",
                  "evaluation_seconds是一整个模型—种子组的双水头概率评价成本，CSV两水头行重复该值，不能重复求和。",
                  "当前主机负载、缓存与调度会影响墙钟计时；报告三次原值、中位数和最小值，不补估缺失成本。"],
              "models": [], "errors": []}
    try:
        collect(args, result)
        result["status"] = "completed"
    except Exception as error:
        result["errors"].append({"exception_type": type(error).__name__, "message": str(error),
                                 "traceback": traceback.format_exc()})
        print(f"成本收集停止：{type(error).__name__}: {error}", file=sys.stderr)
        traceback.print_exc()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result["csv_refreshed"] = False
    if result["status"] == "completed":
        save_success_csv(args.output_dir / "cost_metadata.csv", result["models"])
        result["csv_refreshed"] = True
    target = args.output_dir / "cost_metadata.json"
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(target)
    print(json.dumps({"status": result["status"], "model_seed_groups": len(result["models"]),
                      "forward_head_groups": sum(len(row["forward_timings"]) for row in result["models"]),
                      "output": str(target)}, ensure_ascii=False), flush=True)
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
