"""P0-C：在 F 盘独立目录运行公平的双源概率基线训练与评价。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


SEEDS = (42, 123, 2024, 2025, 3407)
METHODS = ("mlp_gmm", "mlp_student_t")
N_TRAIN, N_VALIDATION, N_TEST = 2000, 400, 800
EPOCHS, BATCH_SIZE, N_COMPONENTS = 200, 256, 5
LEARNING_RATE, WEIGHT_DECAY = 1e-3, 1e-4
CONCENTRATION_DROPOUT, HEAD_DROPOUT = 0.30, 0.30
DIAGONAL_FLOOR, STUDENT_T_DF = 1e-4, 5.0
ALPHAS = (0.50, 0.80, 0.90, 0.95)
THRESHOLD_SAMPLES, IMPORTANCE_SAMPLES = 65536, 4096
SOURCE_SCALE_M = torch.tensor([200.0, 150.0, 200.0, 150.0], dtype=torch.float64)
VOLUME_JACOBIAN_M4 = float(torch.prod(SOURCE_SCALE_M))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_output_dirs(output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "data").mkdir(exist_ok=True)
    (output_root / "checkpoints").mkdir(exist_ok=True)
    (output_root / "predictions").mkdir(exist_ok=True)
    (output_root / "metrics").mkdir(exist_ok=True)


def build_data(project_root: Path, output_root: Path, seed: int) -> Path:
    """按冻结的 D4-C1 B8 生成顺序保存一份可核验的训练/测试数据。"""
    path = output_root / "data" / f"outside_seed_{seed}.npz"
    if path.is_file():
        return path

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from experiments.d4_data import generate_dataset_with_periods
    from data.generate_synthetic import (
        generate_boundary_heads, generate_sources, kl_expand, simulate_concentration_head,
    )

    # 必须保留历史 n_test=400：总样本数会改变 KL 随机场相位和右边界水头。
    # 历史400例不作本次测试；本次测试另用独立种子生成。
    data = generate_dataset_with_periods(
        n_train=N_TRAIN,
        n_validation=N_VALIDATION,
        n_test=400,
        seed=seed,
        source_distribution="mixed_balanced",
        test_source_distribution="outside_hotspots",
        source_normalization="train_zscore",
        n_stress_periods=8,
        verbose=False,
    )
    source_mean, source_std = (np.asarray(value, dtype=np.float64) for value in data["source_stats"])
    test_generation_seed = 910000 + seed
    conductivity, _ = kl_expand(N_TEST, seed=test_generation_seed)
    boundary = generate_boundary_heads(N_TEST, seed=test_generation_seed)
    sources_m = generate_sources(N_TEST, seed=test_generation_seed + 100003,
                                 distribution="outside_hotspots")
    raw_concentration, raw_head = simulate_concentration_head(
        conductivity, boundary, sources_m, n_stress_periods=8, seed=test_generation_seed,
    )
    conc_mean, conc_std = (float(value) for value in data["conc_stats"])
    head_mean, head_std = (float(value) for value in data["head_stats"])
    test_sign = np.sign(raw_concentration)
    test_conc = test_sign * (np.log1p(np.abs(raw_concentration)) - conc_mean) / conc_std
    test_head = (raw_head - head_mean) / head_std

    def physical_source(name: str) -> np.ndarray:
        return np.asarray(data[name], dtype=np.float64) * source_std + source_mean

    arrays = {
        "train_conc": np.asarray(data["X_train_conc"], dtype=np.float32),
        "train_head": np.asarray(data["X_train_head"], dtype=np.float32),
        "train_source_m": physical_source("y_train_source").astype(np.float32),
        "validation_conc": np.asarray(data["X_val_conc"], dtype=np.float32),
        "validation_head": np.asarray(data["X_val_head"], dtype=np.float32),
        "validation_source_m": physical_source("y_val_source").astype(np.float32),
        "test_conc": np.asarray(test_conc, dtype=np.float32),
        "test_head": np.asarray(test_head, dtype=np.float32),
        "test_source_m": np.asarray(sources_m, dtype=np.float32),
        "source_mean_m": source_mean.astype(np.float64),
        "source_std_m": source_std.astype(np.float64),
        "test_generation_seed": np.asarray([test_generation_seed], dtype=np.int64),
        "test_sample_id": np.arange(N_TEST, dtype=np.int32),
    }
    if arrays["train_conc"].shape != (N_TRAIN, 8, 10):
        raise ValueError(f"训练浓度形状不符：{arrays['train_conc'].shape}")
    if arrays["test_conc"].shape != (N_TEST, 8, 10):
        raise ValueError(f"测试浓度形状不符：{arrays['test_conc'].shape}")
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError(f"种子 {seed} 的数据包含非有限值")

    temp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temp, **arrays)
    os.replace(temp, path)
    return path


class FlatMixtureNet(nn.Module):
    """380 维展平输入，输出五分量四维完整协方差概率混合。"""

    def __init__(self, family: str) -> None:
        super().__init__()
        if family not in {"gaussian", "student_t"}:
            raise ValueError("family 必须是 gaussian 或 student_t")
        self.family = family
        self.encoder = nn.Sequential(
            nn.Linear(380, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(),
        )
        self.mixture_head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.means = nn.Linear(64, N_COMPONENTS * 4)
        self.cholesky = nn.Linear(64, N_COMPONENTS * 10)
        self.logits = nn.Linear(64, N_COMPONENTS)
        nn.init.zeros_(self.cholesky.weight)
        nn.init.zeros_(self.cholesky.bias)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def forward(self, concentration: torch.Tensor, head: torch.Tensor) -> dict[str, torch.Tensor]:
        if concentration.ndim != 3 or tuple(concentration.shape[1:]) != (8, 10):
            raise ValueError("浓度输入必须为 (批次,8,10)")
        if head.ndim != 3 or tuple(head.shape[1:]) != (15, 20):
            raise ValueError("水头输入必须为 (批次,15,20)")
        if concentration.size(0) != head.size(0):
            raise ValueError("浓度与水头批次大小不一致")
        flat = torch.cat((concentration.flatten(1), head.flatten(1)), dim=1)
        features = self.mixture_head(self.encoder(flat))
        batch = features.size(0)
        means = self.means(features).view(batch, N_COMPONENTS, 4)
        raw = self.cholesky(features).view(batch, N_COMPONENTS, 10)
        lower = features.new_zeros((batch, N_COMPONENTS, 4, 4))
        tri = torch.tril_indices(4, 4, device=features.device)
        diagonal = tri[0] == tri[1]
        values = raw.clone()
        values[..., diagonal] = F.softplus(values[..., diagonal]) + DIAGONAL_FLOOR
        lower[..., tri[0], tri[1]] = values
        logits = self.logits(features)
        if not all(torch.isfinite(value).all() for value in (means, lower, logits)):
            raise FloatingPointError("模型输出包含非有限值")
        return {"means": means, "chol": lower, "logits": logits}


def component_log_prob(points: torch.Tensor, means: torch.Tensor, chol: torch.Tensor,
                       family: str) -> torch.Tensor:
    """返回每个混合分量的 log N 或 log 多元 Student-t 密度。"""
    if points.ndim != 2 or points.size(-1) != 4:
        raise ValueError("points 必须为 (样本数,4)")
    if means.ndim == 3:
        if means.shape[0] != points.shape[0] or chol.shape[:2] != means.shape[:2]:
            raise ValueError("批量概率参数与 points 的批次大小不一致")
        difference = points[:, None, :] - means
        solve_chol = chol
    elif means.ndim == 2:
        if chol.shape != (means.shape[0], 4, 4):
            raise ValueError("单个分布的 Cholesky 参数形状不符")
        difference = points[:, None, :] - means[None, :, :]
        solve_chol = chol.unsqueeze(0).expand(points.size(0), -1, -1, -1)
    else:
        raise ValueError("means 必须为 (B,K,4) 或 (K,4)")
    whitened = torch.linalg.solve_triangular(solve_chol, difference.unsqueeze(-1), upper=False).squeeze(-1)
    quadratic = whitened.square().sum(dim=-1).clamp_min(0.0)
    log_det = torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(dim=-1)
    if family == "gaussian":
        return -0.5 * (4 * math.log(2 * math.pi) + 2 * log_det + quadratic)
    if family == "student_t":
        nu = STUDENT_T_DF
        constant = (math.lgamma((nu + 4) / 2) - math.lgamma(nu / 2)
                    - 2 * math.log(nu * math.pi) - log_det)
        return constant - ((nu + 4) / 2) * torch.log1p(quadratic / nu)
    raise ValueError(f"未知 family: {family}")


def mixture_log_prob(points: torch.Tensor, means: torch.Tensor, chol: torch.Tensor,
                     logits: torch.Tensor, family: str) -> torch.Tensor:
    component = component_log_prob(points, means, chol, family)
    log_weights = F.log_softmax(logits, dim=-1)
    if logits.ndim == 1:
        log_weights = log_weights[None, :]
    elif logits.ndim != 2 or logits.shape[0] != points.shape[0]:
        raise ValueError("混合权重批次形状与概率评价点不匹配")
    return torch.logsumexp(log_weights + component, dim=-1)


def symmetric_log_prob(points: torch.Tensor, means: torch.Tensor, chol: torch.Tensor,
                       logits: torch.Tensor, family: str) -> torch.Tensor:
    swapped = points[:, [2, 3, 0, 1]]
    same_logp = mixture_log_prob(points, means, chol, logits, family)
    swap_logp = mixture_log_prob(swapped, means, chol, logits, family)
    return torch.logaddexp(same_logp, swap_logp) - math.log(2.0)


def symmetric_nll(output: dict[str, torch.Tensor], target: torch.Tensor, family: str) -> torch.Tensor:
    logp = symmetric_log_prob(target, output["means"], output["chol"], output["logits"], family)
    return -logp.mean()


def apply_input_dropout(concentration: torch.Tensor, head: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if concentration.size(0) != head.size(0):
        raise ValueError("输入 dropout 收到的批次大小不一致")
    drop_wells = torch.rand((concentration.size(0), 1, 10), device=concentration.device) < CONCENTRATION_DROPOUT
    all_dropped = drop_wells.all(dim=2, keepdim=True)
    if bool(all_dropped.any()):
        keep_index = torch.randint(0, 10, (concentration.size(0), 1, 1), device=concentration.device)
        keep_mask = torch.zeros_like(drop_wells)
        keep_mask.scatter_(2, keep_index, True)
        drop_wells = torch.where(all_dropped.expand_as(drop_wells), ~keep_mask, drop_wells)
    concentration = torch.where(drop_wells, torch.zeros_like(concentration), concentration)
    drop_head = torch.rand((head.size(0), 1, 1), device=head.device) < HEAD_DROPOUT
    head = torch.where(drop_head, torch.zeros_like(head), head)
    return concentration, head


def train_one(project_root: Path, output_root: Path, method: str, seed: int, data_path: Path) -> dict:
    checkpoint = output_root / "checkpoints" / method / f"seed_{seed}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved.get("status") == "completed" and saved.get("method") == method and saved.get("seed") == seed:
            return {"method": method, "seed": seed, "status": "reused_complete_checkpoint",
                    "updates": saved.get("updates", saved.get("config", {}).get("updates")),
                    "train_seconds": saved.get("train_seconds"),
                    "checkpoint_sha256": sha256_file(checkpoint)}
        raise FileExistsError(f"发现不完整或身份不符的检查点，禁止覆盖：{checkpoint}")

    set_seed(seed)
    with np.load(data_path) as data:
        x_np = np.asarray(data["train_conc"], dtype=np.float32)
        h_np = np.asarray(data["train_head"], dtype=np.float32)
        y_m = np.asarray(data["train_source_m"], dtype=np.float32)
    scales = SOURCE_SCALE_M.numpy().astype(np.float32)
    x_train = torch.from_numpy(x_np)
    h_train = torch.from_numpy(h_np)
    target = torch.from_numpy(y_m / scales)
    if len(x_train) != N_TRAIN or target.shape != (N_TRAIN, 4):
        raise ValueError(f"种子 {seed} 的训练数组形状不符")

    family = "gaussian" if method == "mlp_gmm" else "student_t"
    model = FlatMixtureNet(family).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    history: list[dict] = []
    updates = 0
    started = time.perf_counter()
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(N_TRAIN)
        total_loss = 0.0
        for start in range(0, N_TRAIN, BATCH_SIZE):
            indices = order[start:start + BATCH_SIZE]
            batch_x, batch_h = apply_input_dropout(x_train[indices], h_train[indices])
            optimizer.zero_grad(set_to_none=True)
            output = model(batch_x, batch_h)
            loss = symmetric_nll(output, target[indices], family)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{method} seed={seed} 第 {epoch + 1} 轮 loss 非有限")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"{method} seed={seed} 第 {epoch + 1} 轮梯度非有限")
            optimizer.step()
            updates += 1
            total_loss += float(loss.detach()) * len(indices)
        history.append({"epoch": epoch + 1, "mean_train_nll_unit": total_loss / N_TRAIN,
                        "updates": updates})

    train_seconds = time.perf_counter() - started
    if updates != 1600:
        raise RuntimeError(f"训练更新数为 {updates}，预期 1600")
    payload = {
        "status": "completed", "method": method, "family": family, "seed": seed,
        "degrees_of_freedom": STUDENT_T_DF if family == "student_t" else None,
        "model_state": model.state_dict(), "config": {
            "n_train": N_TRAIN, "epochs": EPOCHS, "updates": updates,
            "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY, "n_components": N_COMPONENTS,
            "diagonal_floor": DIAGONAL_FLOOR,
            "concentration_dropout": CONCENTRATION_DROPOUT,
            "head_dropout": HEAD_DROPOUT, "student_t_df": STUDENT_T_DF,
            "objective": "symmetric_joint_nll_only",
        },
        "train_seconds": train_seconds,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "data_sha256": sha256_file(data_path), "history": history,
    }
    temp = checkpoint.with_name(checkpoint.stem + ".tmp.pt")
    torch.save(payload, temp)
    os.replace(temp, checkpoint)
    return {"method": method, "seed": seed, "status": "completed", "updates": updates,
            "train_seconds": train_seconds, "parameter_count": payload["parameter_count"],
            "checkpoint_sha256": sha256_file(checkpoint), "data_sha256": sha256_file(data_path)}


def load_test_data(data_path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with np.load(data_path) as data:
        x = torch.from_numpy(np.asarray(data["test_conc"], dtype=np.float32))
        h = torch.from_numpy(np.asarray(data["test_head"], dtype=np.float32))
        target_m = torch.from_numpy(np.asarray(data["test_source_m"], dtype=np.float64))
    if x.shape != (N_TEST, 8, 10) or h.shape != (N_TEST, 15, 20) or target_m.shape != (N_TEST, 4):
        raise ValueError(f"测试数据形状不符：x={tuple(x.shape)}, h={tuple(h.shape)}, y={tuple(target_m.shape)}")
    return x, h, target_m


@torch.no_grad()
def predict_mlp(model: FlatMixtureNet, x: torch.Tensor, h: torch.Tensor, head_mode: str) -> dict[str, np.ndarray]:
    if head_mode not in {"known", "unknown"}:
        raise ValueError("head_mode 必须是 known 或 unknown")
    model.eval()
    input_head = h if head_mode == "known" else torch.zeros_like(h)
    blocks = {"means": [], "chol": [], "logits": []}
    for start in range(0, len(x), 128):
        out = model(x[start:start + 128], input_head[start:start + 128])
        for key in blocks:
            blocks[key].append(out[key].cpu().numpy())
    return {key: np.concatenate(parts, axis=0) for key, parts in blocks.items()}


@torch.no_grad()
def predict_pi(project_root: Path, checkpoint_path: Path, x: torch.Tensor, h: torch.Tensor,
               head_mode: str) -> dict[str, np.ndarray]:
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from models.pi_mdfml_mdn_d4 import build_d4c1_model

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    recorded_objective = payload.get("objective")
    if (payload.get("arm") != "B8" or payload.get("seed") not in SEEDS
            or recorded_objective not in {None, "symmetric_joint_nll"}
            or payload.get("n_periods") != 8 or payload.get("updates") != 1600):
        raise ValueError(f"PI-MDFML 参照检查点身份不符：{checkpoint_path}")
    model = build_d4c1_model("B8").cpu()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    head_observed = 1.0 if head_mode == "known" else 0.0
    input_head = h if head_mode == "known" else torch.zeros_like(h)
    blocks = {"means": [], "chol": [], "logits": []}
    for start in range(0, len(x), 128):
        xb, hb = x[start:start + 128], input_head[start:start + 128]
        mask = torch.full((len(xb), 1), head_observed, dtype=xb.dtype)
        out = model(xb, hb, return_features=True, head_observed_mask=mask)
        blocks["means"].append(out["mdn_means"].cpu().numpy())
        blocks["chol"].append(out["mdn_chol"].cpu().numpy())
        blocks["logits"].append(out["mdn_logits"].cpu().numpy())
    return {key: np.concatenate(parts, axis=0) for key, parts in blocks.items()}


def mixture_sample(means: torch.Tensor, chol: torch.Tensor, logits: torch.Tensor,
                   family: str, count: int, generator: torch.Generator) -> torch.Tensor:
    weights = torch.softmax(logits, dim=-1)
    indices = torch.multinomial(weights, count, replacement=True, generator=generator)
    selected_means = means[indices]
    selected_chol = chol[indices]
    normal = torch.randn((count, 4), generator=generator, dtype=means.dtype)
    perturbation = torch.bmm(selected_chol, normal.unsqueeze(-1)).squeeze(-1)
    if family == "student_t":
        gamma = torch._standard_gamma(torch.full((count,), STUDENT_T_DF / 2, dtype=means.dtype),
                                      generator=generator)
        perturbation = perturbation * torch.sqrt(STUDENT_T_DF / (2 * gamma))[:, None]
    samples = selected_means + perturbation
    swap_mask = torch.rand((count,), generator=generator) < 0.5
    swapped = samples[:, [2, 3, 0, 1]]
    return torch.where(swap_mask[:, None], swapped, samples)


def deterministic_seed(*parts: object) -> int:
    value = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big") % (2**63 - 1)


def evaluate_distribution_one(means_np: np.ndarray, chol_np: np.ndarray, logits_np: np.ndarray,
                              target_m: np.ndarray, family: str, seed_parts: tuple,
                              model_label: str, seed: int, head_mode: str, sample_id: int) -> list[dict]:
    means = torch.as_tensor(means_np, dtype=torch.float64)
    chol = torch.as_tensor(chol_np, dtype=torch.float64)
    logits = torch.as_tensor(logits_np, dtype=torch.float64)
    target_unit = torch.as_tensor(target_m / SOURCE_SCALE_M.numpy(), dtype=torch.float64).reshape(1, 4)
    if means.shape != (N_COMPONENTS, 4) or chol.shape != (N_COMPONENTS, 4, 4) or logits.shape != (N_COMPONENTS,):
        raise ValueError("概率参数的分量或坐标形状不符")
    if not all(torch.isfinite(value).all() for value in (means, chol, logits, target_unit)):
        raise FloatingPointError("概率评价输入包含非有限值")
    if not bool((torch.diagonal(chol, dim1=-2, dim2=-1) > 0).all()) or not torch.equal(chol, torch.tril(chol)):
        raise ValueError("尺度 Cholesky 矩阵必须为正对角下三角矩阵")

    target_logp = float(symmetric_log_prob(target_unit, means, chol, logits, family)[0])
    nll_m = -target_logp + math.log(VOLUME_JACOBIAN_M4)
    top_component = int(torch.argmax(logits))
    point_m = (means[top_component].numpy() * SOURCE_SCALE_M.numpy())
    same = float(np.square(point_m - target_m).sum())
    swapped = float(np.square(point_m - target_m[[2, 3, 0, 1]]).sum())
    rmse_squared = min(same, swapped) / 2.0

    threshold_generator = torch.Generator(device="cpu").manual_seed(deterministic_seed(*seed_parts, "threshold"))
    threshold_draws = mixture_sample(means, chol, logits, family, THRESHOLD_SAMPLES, threshold_generator)
    threshold_logp = symmetric_log_prob(threshold_draws, means, chol, logits, family)
    if not bool(torch.isfinite(threshold_logp).all()):
        raise FloatingPointError("阈值密度包含非有限值")
    levels = torch.quantile(threshold_logp, torch.tensor([1 - a for a in ALPHAS], dtype=torch.float64))

    importance_generator = torch.Generator(device="cpu").manual_seed(deterministic_seed(*seed_parts, "volume"))
    volume_draws = mixture_sample(means, chol, logits, family, IMPORTANCE_SAMPLES, importance_generator)
    volume_logp = symmetric_log_prob(volume_draws, means, chol, logits, family)
    if not bool(torch.isfinite(volume_logp).all()):
        raise FloatingPointError("体积重要性密度包含非有限值")

    rows = []
    for alpha, threshold in zip(ALPHAS, levels):
        included = volume_logp >= threshold
        hit_count = int(included.sum())
        weights = torch.zeros_like(volume_logp)
        if hit_count:
            weights[included] = torch.exp(-volume_logp[included])
            volume_unit = float(weights.mean())
            volume_se_unit = float(weights.std(unbiased=True) / math.sqrt(IMPORTANCE_SAMPLES))
            weight_sum = float(weights.sum())
            weight_square_sum = float(weights.square().sum())
            ess = weight_sum * weight_sum / weight_square_sum if weight_square_sum > 0 else 0.0
            relative_se = volume_se_unit / volume_unit if volume_unit > 0 else None
        else:
            volume_unit, volume_se_unit, ess, relative_se = 0.0, None, 0.0, None
        covered = target_logp >= float(threshold)
        rows.append({
            "model": model_label, "seed": seed, "head": head_mode, "sample_id": sample_id,
            "alpha": alpha, "nominal_coverage": alpha,
            "target_covered": bool(covered), "target_logp_unit": target_logp,
            "nll_m_nat": nll_m, "point_rmse_squared_m2": rmse_squared,
            "threshold_logp_unit": float(threshold),
            "volume_m4": volume_unit * VOLUME_JACOBIAN_M4,
            "volume_mc_se_m4": None if volume_se_unit is None else volume_se_unit * VOLUME_JACOBIAN_M4,
            "volume_relative_se": relative_se, "importance_ess": ess,
            "importance_hits": hit_count, "zero_hits_not_zero_volume": hit_count == 0,
            "threshold_samples": THRESHOLD_SAMPLES, "importance_samples": IMPORTANCE_SAMPLES,
            "family": family, "student_t_df": STUDENT_T_DF if family == "student_t" else None,
        })
    return rows


def evaluate_model_seed(project_root: Path, output_root: Path, method: str, seed: int,
                        data_path: Path, checkpoint_path: Path) -> dict:
    metric_path = output_root / "metrics" / f"{method}_seed_{seed}.csv"
    prediction_path = output_root / "predictions" / f"{method}_seed_{seed}.npz"
    if metric_path.exists() and prediction_path.exists():
        return {"method": method, "seed": seed, "status": "reused_complete_evaluation",
                "metrics_sha256": sha256_file(metric_path), "predictions_sha256": sha256_file(prediction_path)}
    if metric_path.exists() or prediction_path.exists():
        raise FileExistsError(f"评价输出不完整，禁止覆盖：{method} seed={seed}")

    x, h, target_m = load_test_data(data_path)
    if method == "pi_mdfml":
        family = "gaussian"
        model = "pi_mdfml_b8_symmetric"
        parameter_by_head = {mode: predict_pi(project_root, checkpoint_path, x, h, mode)
                             for mode in ("known", "unknown")}
        parameter_count = None
        train_seconds = None
    else:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        family = payload["family"]
        model = method
        network = FlatMixtureNet(family).cpu()
        network.load_state_dict(payload["model_state"], strict=True)
        parameter_count = int(payload["parameter_count"])
        train_seconds = float(payload["train_seconds"])
        parameter_by_head = {mode: predict_mlp(network, x, h, mode) for mode in ("known", "unknown")}

    rows: list[dict] = []
    saved: dict[str, np.ndarray] = {"target_m": target_m.numpy(), "sample_id": np.arange(N_TEST, dtype=np.int32)}
    started = time.perf_counter()
    for mode, params in parameter_by_head.items():
        for key, value in params.items():
            saved[f"{mode}_{key}"] = value
        for sample_id in range(N_TEST):
            rows.extend(evaluate_distribution_one(
                params["means"][sample_id], params["chol"][sample_id], params["logits"][sample_id],
                target_m[sample_id].numpy(), family,
                (model, seed, mode, sample_id), model, seed, mode, sample_id,
            ))
    evaluation_seconds = time.perf_counter() - started

    npz_temp = prediction_path.with_name(prediction_path.stem + ".tmp.npz")
    np.savez_compressed(npz_temp, **saved)
    os.replace(npz_temp, prediction_path)
    csv_temp = metric_path.with_name(metric_path.name + ".tmp")
    with csv_temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(csv_temp, metric_path)
    return {"method": method, "seed": seed, "status": "completed", "n_test": N_TEST,
            "head_conditions": ["known", "unknown"], "rows": len(rows),
            "parameter_count": parameter_count, "train_seconds": train_seconds,
            "evaluation_seconds": evaluation_seconds,
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "data_sha256": sha256_file(data_path),
            "predictions_sha256": sha256_file(prediction_path), "metrics_sha256": sha256_file(metric_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="P0-C 概率基线训练与统一评价")
    parser.add_argument("--project-root", type=Path, default=Path(r"F:\backup_20261027\boundary_unknown"))
    parser.add_argument("--output-root", type=Path,
                        default=Path(r"F:\PI-MDFML_research_workstream_B\P0C_公平概率基线_20261029_数据对齐修正"))
    parser.add_argument("--stage", choices=("all", "prepare", "train", "evaluate"), default="all")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    output_root = args.output_root.resolve()
    if not project_root.is_dir():
        raise FileNotFoundError(f"源码项目目录不存在：{project_root}")
    if not set(args.seeds).issubset(SEEDS) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError(f"seeds 必须是 {SEEDS} 的无重复子集")
    if torch.cuda.is_available():
        raise RuntimeError("冻结协议指定 CPU；当前环境检测到 CUDA，需明确指定 CPU 后再执行")
    torch.set_num_threads(1)
    make_output_dirs(output_root)
    config = {
        "seeds": list(SEEDS), "methods": list(METHODS),
        "train": {"n_train": N_TRAIN, "n_validation": N_VALIDATION, "n_test": N_TEST,
                  "historical_generator_test_size": 400,
                  "epochs": EPOCHS, "batch_size": BATCH_SIZE, "updates_per_seed": 1600,
                  "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
                  "concentration_dropout": CONCENTRATION_DROPOUT, "head_dropout": HEAD_DROPOUT,
                  "n_components": N_COMPONENTS, "student_t_df": STUDENT_T_DF},
        "evaluation": {"test_distribution": "outside_hotspots", "heads": ["known", "unknown"],
                       "alphas": list(ALPHAS), "threshold_samples": THRESHOLD_SAMPLES,
                       "importance_samples": IMPORTANCE_SAMPLES, "volume_jacobian_m4": VOLUME_JACOBIAN_M4},
        "project_root": str(project_root), "output_root": str(output_root),
        "python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
        "device": "cpu", "training_objective": "symmetric_joint_nll_only",
        "reference_checkpoints": str(project_root / "results" / "p3_d4c1_ckpt" / "B8"),
    }
    config_path = output_root / "protocol_runtime.json"
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if old != config:
            raise RuntimeError("现有运行配置与当前冻结配置不一致；不覆盖既有运行")
    else:
        atomic_json(config_path, config)

    data_paths: dict[int, Path] = {}
    if args.stage in {"all", "prepare", "train"}:
        for seed in args.seeds:
            data_paths[seed] = build_data(project_root, output_root, seed)
    if args.stage in {"all", "train"}:
        train_records = []
        for method in METHODS:
            for seed in args.seeds:
                record = train_one(project_root, output_root, method, seed, data_paths[seed])
                train_records.append(record)
                print(json.dumps(record, ensure_ascii=False), flush=True)
        atomic_json(output_root / "training_manifest.json", {
            "status": "completed" if all(r["status"] in {"completed", "reused_complete_checkpoint"} for r in train_records) else "failed",
            "records": train_records,
        })

    if args.stage in {"all", "evaluate"}:
        if not data_paths:
            data_paths = {seed: output_root / "data" / f"outside_seed_{seed}.npz" for seed in args.seeds}
        eval_records = []
        for seed in args.seeds:
            data_path = data_paths[seed]
            if not data_path.is_file():
                raise FileNotFoundError(f"缺少冻结测试数据：{data_path}")
            for method in METHODS:
                checkpoint = output_root / "checkpoints" / method / f"seed_{seed}.pt"
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"缺少完整基线检查点：{checkpoint}")
                record = evaluate_model_seed(project_root, output_root, method, seed, data_path, checkpoint)
                eval_records.append(record)
                print(json.dumps(record, ensure_ascii=False), flush=True)
            reference = project_root / "results" / "p3_d4c1_ckpt" / "B8" / f"pi_mdfml_seed{seed}.pt"
            if not reference.is_file():
                raise FileNotFoundError(f"缺少 PI-MDFML 参照检查点：{reference}")
            record = evaluate_model_seed(project_root, output_root, "pi_mdfml", seed, data_path, reference)
            eval_records.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
        manifest_name = ("evaluation_manifest.json" if set(args.seeds) == set(SEEDS)
                         else "evaluation_manifest_seeds_" + "_".join(map(str, args.seeds)) + ".json")
        atomic_json(output_root / manifest_name, {
            "status": "completed" if all(r["status"] in {"completed", "reused_complete_evaluation"} for r in eval_records) else "failed",
            "records": eval_records,
        })


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"P0-C 停止：{type(error).__name__}: {error}", file=sys.stderr, flush=True)
        raise
