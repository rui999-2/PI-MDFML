"""P0-1 自动化独立复核：只读输入、JSON 标准输出，不执行训练或优化器更新。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import torch


SEEDS = (42, 123, 2024, 2025, 3407)
HEADS = ("known", "unknown")
ALPHAS = (0.50, 0.80, 0.90, 0.95)
DEFAULT_ROOT = Path(r"F:\PI-MDFML_research_workstream_B\P0_followup_20261030\P0_1_fair_nll_retrain")
DEFAULT_P0C = Path(r"F:\PI-MDFML_research_workstream_B\P0C_公平概率基线_20261029_数据对齐修正")
DEFAULT_CODE = Path(r"F:\backup_20261027\boundary_unknown")


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"缺少只读输入文件：{path}")
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with require_file(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_csv(path: Path) -> list[dict]:
    with require_file(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def finite_float(value: str, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 包含 NaN 或 Inf")
    return number


def audit_target_conversion(p0c_root: Path) -> dict:
    from models.c1_coordinate_space import source_m_to_unit

    records = []
    total_entries = 0
    max_difference = 0.0
    for seed in SEEDS:
        path = require_file(p0c_root / "data" / f"outside_seed_{seed}.npz")
        with np.load(path, allow_pickle=False) as data:
            source_m = np.asarray(data["train_source_m"], dtype=np.float32)
        if source_m.shape != (2000, 4) or not np.isfinite(source_m).all():
            raise ValueError(f"seed={seed} 训练坐标形状或有限性不符")
        legacy_mlp = source_m / np.asarray([200, 150, 200, 150], dtype=np.float32)
        new_pi = source_m_to_unit(torch.from_numpy(source_m.astype(np.float64))).to(torch.float32).numpy()
        time_matched = source_m_to_unit(torch.from_numpy(source_m).to(torch.float64)).to(torch.float32).numpy()
        unequal_legacy_pi = int(np.count_nonzero(legacy_mlp != new_pi))
        unequal_pi_time = int(np.count_nonzero(new_pi != time_matched))
        difference = max(float(np.max(np.abs(legacy_mlp - new_pi))),
                         float(np.max(np.abs(new_pi - time_matched))))
        if unequal_legacy_pi or unequal_pi_time:
            raise ValueError(f"seed={seed} 三种目标转换不逐位一致")
        total_entries += int(source_m.size)
        max_difference = max(max_difference, difference)
        records.append({"seed": seed, "coordinate_entries": int(source_m.size),
                        "unequal_legacy_mlp_vs_new_pi": unequal_legacy_pi,
                        "unequal_new_pi_vs_time_matched_mlp": unequal_pi_time,
                        "maximum_absolute_difference": difference,
                        "data_sha256": sha256_file(path)})
    return {"status": "passed", "seed_count": len(records),
            "coordinate_entries_checked": total_entries,
            "maximum_absolute_difference": max_difference, "records": records}


def audit_metric_summaries(root: Path, p0c_root: Path, include_time_matched: bool = False) -> dict:
    methods = {
        "pi_mdfml_pure_nll": (root, "pi_mdfml"),
        "mlp_gmm": (p0c_root, "mlp_gmm"),
        "mlp_student_t": (p0c_root, "mlp_student_t"),
        "pi_mdfml_legacy": (p0c_root, "pi_mdfml"),
    }
    if include_time_matched:
        methods["mlp_gmm_time_matched"] = (root / "time_matched_mlp_gmm", "mlp_gmm")
        summary_path = root / "p0_1_metrics_by_seed.csv"
    else:
        summary_path = root / "p0_1_equal_updates_metrics_by_seed.csv"
        if not summary_path.is_file():
            summary_path = root / "p0_1_metrics_by_seed.csv"
    summary_rows = load_csv(summary_path)
    summary_map = {}
    for row in summary_rows:
        if row["method"] not in methods:
            continue
        key = (row["method"], int(row["seed"]), row["head"])
        if key in summary_map:
            raise ValueError(f"摘要出现重复键：{key}")
        summary_map[key] = row
    expected_summary = {(method, seed, head) for method in methods for seed in SEEDS for head in HEADS}
    if set(summary_map) != expected_summary:
        raise ValueError(f"{len(methods)}种方法的摘要键缺失或多余；不能声明完整通过")

    file_count = row_count = cell_count = 0
    max_difference = 0.0
    records = []
    for method, (input_root, file_method) in methods.items():
        for seed in SEEDS:
            path = require_file(input_root / "metrics" / f"{file_method}_seed_{seed}.csv")
            rows = load_csv(path)
            expected_keys = {(seed, head, case, alpha) for head in HEADS
                             for case in range(800) for alpha in ALPHAS}
            keys = [(int(row["seed"]), row["head"], int(row["sample_id"]), float(row["alpha"]))
                    for row in rows]
            if len(rows) != 6400 or len(set(keys)) != 6400 or set(keys) != expected_keys:
                raise ValueError(f"{method} seed={seed} 不具备 6400 个预期唯一案例键")
            grouped = defaultdict(list)
            for row in rows:
                nll = finite_float(row["nll_m_nat"], "NLL")
                squared_error = finite_float(row["point_rmse_squared_m2"], "平方匹配误差")
                volume = finite_float(row["volume_m4"], "区域体积")
                if squared_error < 0 or volume < 0:
                    raise ValueError("平方匹配误差或区域体积为负数")
                if row["target_covered"] not in {"True", "False"}:
                    raise ValueError("联合覆盖标记不是明确的布尔值")
                grouped[(row["head"], int(row["sample_id"]))].append((nll, squared_error))
            if any(len(set(values)) != 1 for values in grouped.values()):
                raise ValueError("同一案例的 NLL/定位误差在四个覆盖水平之间不一致")

            for head in HEADS:
                summary = summary_map[(method, seed, head)]
                cases = [row for row in rows if row["head"] == head and float(row["alpha"]) == 0.5]
                computed = {
                    "rmse_m": math.sqrt(float(np.mean([float(row["point_rmse_squared_m2"]) for row in cases]))),
                    "nll_nat": float(np.mean([float(row["nll_m_nat"]) for row in cases])),
                }
                for alpha in ALPHAS:
                    selected = [row for row in rows if row["head"] == head and float(row["alpha"]) == alpha]
                    computed[f"coverage_{alpha:.2f}"] = float(np.mean([row["target_covered"] == "True" for row in selected]))
                    computed[f"volume_m4_{alpha:.2f}"] = float(np.mean([float(row["volume_m4"]) for row in selected]))
                for name, value in computed.items():
                    difference = abs(value - finite_float(summary[name], name))
                    if difference > max(1e-8, abs(value) * 1e-12):
                        raise ValueError(f"{method} seed={seed} head={head} 的 {name} 摘要不一致")
                    max_difference = max(max_difference, difference)
                    cell_count += 1
            file_count += 1
            row_count += len(rows)
            records.append({"method": method, "seed": seed, "rows": len(rows),
                            "unique_keys": len(set(keys)), "sha256": sha256_file(path)})
    return {"status": "passed", "method_count": len(methods),
            "includes_time_matched_mlp": include_time_matched, "summary_input": str(summary_path),
            "summary_sha256": sha256_file(summary_path), "metric_csv_count": file_count,
            "metric_rows_checked": row_count, "summary_numeric_cells_checked": cell_count,
            "maximum_absolute_summary_difference": max_difference, "records": records}


def audit_nll_gradient_paths(p0c_root: Path) -> dict:
    """只做一次瞬时自动微分，不创建优化器、不更新模型、不保存权重。"""
    from models.c1_coordinate_space import source_m_to_unit
    from models.pi_mdfml_mdn import permutation_symmetric_nll
    from models.pi_mdfml_mdn_d4 import build_d4c1_model

    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = build_d4c1_model("B8", dropout_rate=0.30, boundary_dropout_rate=0.30,
                            concentration_well_dropout_rate=0.30,
                            use_aux_boundary_context=True, use_fallback_context=True,
                            use_multi_token_attention=True).cpu()
    with np.load(require_file(p0c_root / "data" / "outside_seed_42.npz"), allow_pickle=False) as data:
        concentration = torch.from_numpy(np.asarray(data["train_conc"][:4], dtype=np.float32).copy())
        head = torch.from_numpy(np.asarray(data["train_head"][:4], dtype=np.float32).copy())
        target = source_m_to_unit(torch.from_numpy(np.asarray(data["train_source_m"][:4], dtype=np.float64).copy())).to(torch.float32)
    observed = torch.tensor([[1.0], [1.0], [0.0], [0.0]], dtype=torch.float32)
    model.train()
    output = model(concentration, head, return_features=True, head_observed_mask=observed)
    loss, _ = permutation_symmetric_nll(output["mdn_means"], output["mdn_chol"], output["mdn_logits"], target)
    if not torch.isfinite(loss):
        raise FloatingPointError("瞬时 NLL 非有限")
    parameters = list(model.named_parameters())
    gradients = torch.autograd.grad(loss, tuple(parameter for _, parameter in parameters), allow_unused=True)
    modules = defaultdict(lambda: {"parameter_elements": 0, "elements_without_nll_path": 0})
    for (name, parameter), gradient in zip(parameters, gradients):
        module = name.split(".", 1)[0]
        modules[module]["parameter_elements"] += parameter.numel()
        if gradient is None:
            modules[module]["elements_without_nll_path"] += parameter.numel()
        elif not torch.isfinite(gradient).all():
            raise FloatingPointError(f"瞬时自动微分非有限：{name}")
    source_lines, first_line = inspect.getsourcelines(torch.optim.AdamW._init_group)
    skip_lines = []
    for index, line in enumerate(source_lines[:-1]):
        if "if p.grad is None:" in line and source_lines[index + 1].strip() == "continue":
            skip_lines.append(first_line + index)
    return {
        "status": "passed", "scope": "4案例瞬时自动微分；没有优化器更新或训练",
        "total_parameter_elements": sum(parameter.numel() for _, parameter in parameters),
        "elements_with_nll_path": sum(parameter.numel() for (_, parameter), grad in zip(parameters, gradients) if grad is not None),
        "elements_without_nll_path": sum(parameter.numel() for (_, parameter), grad in zip(parameters, gradients) if grad is None),
        "module_summary": dict(modules),
        "adamw_live_source_file": inspect.getsourcefile(torch.optim.AdamW._init_group),
        "adamw_grad_none_skip_lines": skip_lines,
        "adamw_source_skip_confirmed": bool(skip_lines),
        "note": "有自动微分路径不等于该批次梯度非零；这里仅区分未连接(None)与有路径。",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--p0c-root", type=Path, default=DEFAULT_P0C)
    parser.add_argument("--code-root", type=Path, default=DEFAULT_CODE)
    parser.add_argument("--skip-gradient-check", action="store_true")
    parser.add_argument("--include-time-matched", action="store_true",
                        help="检查完整五方法主摘要；必须等全部评价及汇总完成后运行")
    args = parser.parse_args()
    try:
        for path in (args.root, args.p0c_root, args.code_root):
            if not path.is_dir():
                raise NotADirectoryError(f"只读输入目录不存在：{path}")
        sys.path.insert(0, str(args.code_root))
        result = {
            "status": "passed", "training_performed": False, "optimizer_steps": 0,
            "input_write_operations": 0,
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__},
            "target_conversion": audit_target_conversion(args.p0c_root),
            "metric_summary": audit_metric_summaries(args.root, args.p0c_root, args.include_time_matched),
            "audited_source_sha256": {
                str(path): sha256_file(path) for path in (
                    args.root / "run_p0_1_fair_nll.py",
                    args.root / "run_time_matched_mlp_gmm.py",
                    args.root / "summarize_p0_1_results.py",
                    args.p0c_root / "run_p0c_fair_probabilistic_baselines.py",
                    args.code_root / "experiments" / "run_c1_mdn.py",
                    args.code_root / "experiments" / "d4c1_training.py",
                    args.code_root / "models" / "pi_mdfml.py",
                    args.code_root / "models" / "pi_mdfml_mdn.py",
                )
            },
        }
        if not args.skip_gradient_check:
            result["nll_gradient_path"] = audit_nll_gradient_paths(args.p0c_root)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except Exception as error:
        print(json.dumps({"status": "failed", "training_performed": False,
                          "error_type": type(error).__name__, "error": str(error)},
                         ensure_ascii=False, indent=2, allow_nan=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
