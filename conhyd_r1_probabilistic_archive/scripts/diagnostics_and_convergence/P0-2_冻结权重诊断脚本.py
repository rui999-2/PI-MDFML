# -*- coding: utf-8 -*-
"""冻结 PI-MDFML 权重的水头输入机制诊断；不训练、不覆盖原始证据。"""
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

CODE_ROOT = Path(r"F:\backup_20261027\boundary_unknown")
PROJECT_ROOT = Path(r"F:\PI-MDFML_research_workstream_B")
P0B_ROOT = PROJECT_ROOT / "P0B_density_temperature_20261029"
CHECKPOINT_ROOT = CODE_ROOT / "results" / "p3_d4c1_ckpt" / "B8"
BACKEND_PATH = PROJECT_ROOT / "P0C_公平概率基线_20261029_数据对齐修正" / "run_p0c_fair_probabilistic_baselines.py"
OUTPUT_ROOT = PROJECT_ROOT / "P0_followup_20261030" / "P0_2_head_diagnostic" / "results"
SEEDS = (42, 123, 2024, 2025, 3407)
CONDITIONS = (
    "true_head",
    "case_permuted_head",
    "constant_zero_observed",
    "independent_standard_normal",
    "missing_zero_fallback",
    "head_encoder_output_zero",
    "true_head_no_boundary_context",
    "missing_zero_no_fallback",
)
EXPECTED_X_SHAPE = (800, 8, 10)
EXPECTED_H_SHAPE = (800, 15, 20)
EXPECTED_TARGET_SHAPE = (800, 4)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_backend():
    if not BACKEND_PATH.is_file():
        raise FileNotFoundError(f"缺少冻结概率评价后端：{BACKEND_PATH}")
    spec = importlib.util.spec_from_file_location("p0_2_p0c_backend", BACKEND_PATH)
    if spec is None or spec.loader is None:
        raise ImportError("无法载入 P0-C 对称概率评价函数")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_model(seed: int):
    if seed not in SEEDS:
        raise ValueError(f"未登记的随机种子：{seed}")
    if str(CODE_ROOT) not in sys.path:
        sys.path.insert(0, str(CODE_ROOT))
    from models.pi_mdfml_mdn_d4 import build_d4c1_model

    checkpoint = CHECKPOINT_ROOT / f"pi_mdfml_seed{seed}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"缺少 PI-MDFML 冻结检查点：{checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if int(payload.get("seed", -1)) != seed or payload.get("arm") != "B8":
        raise ValueError(f"检查点身份不匹配：{checkpoint}")
    if int(payload.get("updates", -1)) != 1600:
        raise ValueError(f"检查点更新数不是 1600：{checkpoint}")
    model = build_d4c1_model("B8").cpu()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model, checkpoint, sha256_file(checkpoint)


def load_test_data(seed: int, limit: int | None):
    path = P0B_ROOT / "data" / f"test_seed_{seed}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"缺少固定 P0-B 测试数据：{path}")
    with np.load(path, allow_pickle=False) as archive:
        x = np.asarray(archive["test_conc"], dtype=np.float32)
        h = np.asarray(archive["test_head"], dtype=np.float32)
        target = np.asarray(archive["test_source_m"], dtype=np.float64)
        sample_id = np.asarray(archive["test_sample_id"], dtype=np.int64)
    if x.shape != EXPECTED_X_SHAPE or h.shape != EXPECTED_H_SHAPE or target.shape != EXPECTED_TARGET_SHAPE:
        raise ValueError(f"测试数据形状不符：seed={seed}, x={x.shape}, h={h.shape}, target={target.shape}")
    if not all(np.isfinite(value).all() for value in (x, h, target)):
        raise FloatingPointError(f"测试数据包含非有限值：seed={seed}")
    if len(np.unique(sample_id)) != len(sample_id):
        raise ValueError(f"测试案例编号重复：seed={seed}")
    if limit is not None:
        if limit < 1 or limit > len(x):
            raise ValueError(f"案例数限制超出范围：{limit}")
        x, h, target, sample_id = x[:limit], h[:limit], target[:limit], sample_id[:limit]
    return torch.from_numpy(x), torch.from_numpy(h), target, sample_id, path


def make_derangement(count: int, seed: int) -> np.ndarray:
    if count < 2:
        raise ValueError("案例置换至少需要两个案例")
    rng = np.random.default_rng(seed)
    base = np.arange(count)
    for _ in range(100):
        permutation = rng.permutation(count)
        if np.all(permutation != base):
            return permutation
    raise RuntimeError("无法生成无固定点的案例置换")


def build_conditions(h: torch.Tensor, seed: int):
    count = len(h)
    permutation = make_derangement(count, 20261030 + seed)
    noise_rng = np.random.default_rng(20262030 + seed)
    noise = noise_rng.normal(0.0, 1.0, size=tuple(h.shape)).astype(np.float32)
    noise = torch.from_numpy(noise)
    zeros = torch.zeros_like(h)
    masks = {
        "true_head": 1.0,
        "case_permuted_head": 1.0,
        "constant_zero_observed": 1.0,
        "independent_standard_normal": 1.0,
        "missing_zero_fallback": 0.0,
        "head_encoder_output_zero": 1.0,
        "true_head_no_boundary_context": 1.0,
        "missing_zero_no_fallback": 0.0,
    }
    heads = {
        "true_head": h,
        "case_permuted_head": h[torch.as_tensor(permutation, dtype=torch.long)],
        "constant_zero_observed": zeros,
        "independent_standard_normal": noise,
        "missing_zero_fallback": zeros,
        "head_encoder_output_zero": h,
        "true_head_no_boundary_context": h,
        "missing_zero_no_fallback": zeros,
    }
    interventions = {
        "true_head": None,
        "case_permuted_head": None,
        "constant_zero_observed": None,
        "independent_standard_normal": None,
        "missing_zero_fallback": None,
        "head_encoder_output_zero": "zero_head_encoder_output",
        "true_head_no_boundary_context": "zero_boundary_context_gate",
        "missing_zero_no_fallback": "zero_fallback_gate",
    }
    return heads, masks, interventions, permutation


def predict_condition(model, x, head, observed, intervention):
    mask_value = torch.full((len(x), 1), float(observed), dtype=x.dtype)
    original_gate = None
    hook_handle = None

    def zero_encoder_output(module, inputs, output):
        if not isinstance(output, tuple) or len(output) != 2:
            raise TypeError("水头编码器输出结构改变，停止运行以免误做干预")
        return tuple(torch.zeros_like(value) for value in output)

    try:
        if intervention == "zero_head_encoder_output":
            hook_handle = model.head_encoder.register_forward_hook(zero_encoder_output)
        elif intervention in {"zero_boundary_context_gate", "zero_fallback_gate"}:
            gate_name = "boundary_context_gate" if intervention == "zero_boundary_context_gate" else "fallback_gate"
            gate = getattr(model, gate_name)
            original_gate = (gate_name, gate.detach().clone())
            with torch.no_grad():
                gate.zero_()
        outputs = {"means": [], "chol": [], "logits": []}
        with torch.inference_mode():
            for start in range(0, len(x), 128):
                stop = min(start + 128, len(x))
                out = model(
                    x[start:stop],
                    head[start:stop],
                    return_features=True,
                    head_observed_mask=mask_value[start:stop],
                )
                for key, output_key in (
                    ("means", "mdn_means"),
                    ("chol", "mdn_chol"),
                    ("logits", "mdn_logits"),
                ):
                    outputs[key].append(out[output_key].cpu())
        return {key: torch.cat(value, dim=0) for key, value in outputs.items()}
    finally:
        if hook_handle is not None:
            hook_handle.remove()
        if original_gate is not None:
            gate_name, saved = original_gate
            with torch.no_grad():
                getattr(model, gate_name).copy_(saved)


def evaluate_rows(backend, parameters, target, sample_id, seed, condition):
    means, chol, logits = parameters["means"], parameters["chol"], parameters["logits"]
    if not (torch.isfinite(means).all() and torch.isfinite(chol).all() and torch.isfinite(logits).all()):
        raise FloatingPointError(f"模型输出含非有限值：seed={seed}, condition={condition}")
    target_unit = torch.as_tensor(target / backend.SOURCE_SCALE_M.numpy(), dtype=torch.float64)
    logp = backend.symmetric_log_prob(
        target_unit,
        means.to(torch.float64),
        chol.to(torch.float64),
        logits.to(torch.float64),
        "gaussian",
    )
    if not torch.isfinite(logp).all():
        raise FloatingPointError(f"对称对数概率含非有限值：seed={seed}, condition={condition}")
    nll = -logp.numpy() + math.log(backend.VOLUME_JACOBIAN_M4)
    top = logits.argmax(dim=-1)
    point_m = means[torch.arange(len(means)), top].numpy() * backend.SOURCE_SCALE_M.numpy()
    target_swapped = target[:, [2, 3, 0, 1]]
    squared_same = np.square(point_m - target).sum(axis=1)
    squared_swapped = np.square(point_m - target_swapped).sum(axis=1)
    rmse_m = np.sqrt(np.minimum(squared_same, squared_swapped) / 2.0)
    if not np.isfinite(rmse_m).all() or not np.isfinite(nll).all():
        raise FloatingPointError(f"指标含非有限值：seed={seed}, condition={condition}")
    return [
        {
            "seed": int(seed),
            "sample_id": int(sample_id[i]),
            "condition": condition,
            "rmse_m": float(rmse_m[i]),
            "symmetric_nll_nat": float(nll[i]),
        }
        for i in range(len(sample_id))
    ]


def write_csv(path: Path, rows):
    if not rows:
        raise ValueError(f"拒绝写入空表：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def summarize(rows):
    by_key = {}
    for row in rows:
        by_key.setdefault((row["seed"], row["sample_id"]), {})[row["condition"]] = row
    conditions = {}
    for condition in CONDITIONS:
        current = [row for row in rows if row["condition"] == condition]
        rmse = np.asarray([row["rmse_m"] for row in current], dtype=float)
        nll = np.asarray([row["symmetric_nll_nat"] for row in current], dtype=float)
        differences_rmse, differences_nll, worse = [], [], []
        for values in by_key.values():
            if "true_head" in values and condition in values:
                differences_rmse.append(values[condition]["rmse_m"] - values["true_head"]["rmse_m"])
                differences_nll.append(values[condition]["symmetric_nll_nat"] - values["true_head"]["symmetric_nll_nat"])
                worse.append(values[condition]["rmse_m"] > values["true_head"]["rmse_m"])
        conditions[condition] = {
            "case_count": int(len(current)),
            "mean_rmse_m": float(rmse.mean()),
            "sd_rmse_m": float(rmse.std(ddof=1)) if len(rmse) > 1 else 0.0,
            "mean_symmetric_nll_nat": float(nll.mean()),
            "sd_symmetric_nll_nat": float(nll.std(ddof=1)) if len(nll) > 1 else 0.0,
            "paired_rmse_difference_vs_true_m": float(np.mean(differences_rmse)),
            "paired_nll_difference_vs_true_nat": float(np.mean(differences_nll)),
            "fraction_cases_rmse_worse_than_true": float(np.mean(worse)),
        }
    return conditions


def run(mode: str, threads: int):
    if threads < 1 or threads > 64:
        raise ValueError("线程数必须在 1 到 64 之间")
    torch.set_num_threads(threads)
    backend = load_backend()
    run_dir = OUTPUT_ROOT / mode
    if run_dir.exists():
        raise FileExistsError(f"输出目录已存在，为保护旧结果拒绝覆盖：{run_dir}")
    run_dir.mkdir(parents=True)
    seeds = (42,) if mode == "pilot" else SEEDS
    limit = 50 if mode == "pilot" else None
    started = time.perf_counter()
    all_rows = []
    checkpoint_hashes = {}
    data_hashes = {}
    for seed in seeds:
        x, h, target, sample_id, data_path = load_test_data(seed, limit)
        model, checkpoint, checkpoint_hash = load_model(seed)
        checkpoint_hashes[str(seed)] = {"path": str(checkpoint), "sha256": checkpoint_hash}
        data_hashes[str(seed)] = {"path": str(data_path), "sha256": sha256_file(data_path)}
        heads, masks, interventions, permutation = build_conditions(h, seed)
        seed_rows = []
        for condition in CONDITIONS:
            parameters = predict_condition(
                model,
                x,
                heads[condition],
                masks[condition],
                interventions[condition],
            )
            seed_rows.extend(evaluate_rows(backend, parameters, target, sample_id, seed, condition))
            print(f"[完成] seed={seed} 条件={condition} 案例={len(x)}", flush=True)
        write_csv(run_dir / f"seed_{seed}_per_case.csv", seed_rows)
        all_rows.extend(seed_rows)
        del model
    write_csv(run_dir / "per_case.csv", all_rows)
    summary_rows = []
    for seed in seeds:
        seed_subset = [row for row in all_rows if row["seed"] == seed]
        for condition, stats in summarize(seed_subset).items():
            summary_rows.append({"seed": seed, "condition": condition, **stats})
    write_csv(run_dir / "summary_by_seed.csv", summary_rows)
    manifest = {
        "status": "completed",
        "mode": mode,
        "device": "cpu",
        "torch_version": torch.__version__,
        "threads": threads,
        "seeds": list(seeds),
        "cases_per_seed": limit if limit is not None else 800,
        "conditions": list(CONDITIONS),
        "checkpoint_hashes": checkpoint_hashes,
        "test_data_hashes": data_hashes,
        "script_sha256": sha256_file(Path(__file__)),
        "backend_sha256": sha256_file(BACKEND_PATH),
        "control_construction": {
            "case_permutation": "固定测试输入上按种子生成无固定点的案例置换；不读取标签",
            "iid_noise": "标准化坐标系下独立 N(0,1) 噪声；随机种子为 20262030+seed",
            "zero_mask": "缺失路径沿用原模型 mask=0，输入张量置零",
            "encoder_zero": "冻结权重前向钩子将水头编码器两路输出置零；不等价于重训后删除模块",
            "gate_zero": "仅在单个冻结权重前向条件中将指定门控临时置零，结束后恢复",
        },
        "labels_used_for_control_construction": False,
        "metric_definitions": {
            "rmse_m": "top-logit 混合分量均值的双源交换对称定位 RMSE，每案例先对两种源排列取较小平方误差，再除以2开方",
            "symmetric_nll_nat": "交换对称四维混合高斯负对数密度加 log(9e8 m^4) 雅可比",
        },
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "rows": len(all_rows),
    }
    temp = run_dir / "manifest.json.tmp"
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, run_dir / "manifest.json")
    print(json.dumps({"run_dir": str(run_dir), "elapsed_seconds": manifest["elapsed_seconds"], "rows": len(all_rows)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="PI-MDFML P0-2 水头机制冻结权重诊断")
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.mode, args.threads)


if __name__ == "__main__":
    main()
