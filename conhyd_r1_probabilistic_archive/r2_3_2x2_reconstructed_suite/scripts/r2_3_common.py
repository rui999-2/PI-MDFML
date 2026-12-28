# -*- coding: utf-8 -*-
"""R2-3 2x2 Observation-Count x Time-Horizon Independent Reconstructed Benchmark.

Strictly self-contained reconstructed suite for CONHYD-D-26-01604 Reviewer 2 #3.
- Models: MLP-GMM (FlatMixtureNet) and PI-MDFML-R (reconstructed from Supplement Method S30,
  models/pi_mdfml.py, and P0-1_独立复核结果.json; explicitly distinct from original F: checkpoints).
- Zero writes outside outputs/R2_3_2x2_reconstruction.
- Zero modifications to original source code, manuscript, or supplement.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# Frozen Experiment Constants (R2-3 2x2 Design)
# =============================================================================
SEEDS: Tuple[int, ...] = (42, 123, 2024, 2025, 3407)

ARMS: Dict[str, Dict[str, object]] = {
    "T8_D240": {
        "n_obs": 8,
        "horizon_days": 240,
        "dates_days": [30, 60, 90, 120, 150, 180, 210, 240],
        "label": "8 obs / 240 d (orig. B8 dates)",
    },
    "T8_D360": {
        "n_obs": 8,
        "horizon_days": 360,
        "dates_days": [45, 90, 135, 180, 225, 270, 315, 360],
        "label": "8 obs / 360 d (sparse-360)",
    },
    "T12_D240": {
        "n_obs": 12,
        "horizon_days": 240,
        "dates_days": [20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240],
        "label": "12 obs / 240 d (dense-240)",
    },
    "T12_D360": {
        "n_obs": 12,
        "horizon_days": 360,
        "dates_days": [30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330, 360],
        "label": "12 obs / 360 d (orig. B12 dates)",
    },
}

ARM_ORDER: Tuple[str, ...] = ("T8_D240", "T8_D360", "T12_D240", "T12_D360")
MODEL_ORDER: Tuple[str, ...] = ("mlp_gmm", "pi_mdfml_r")

N_TRAIN = 2000
N_VAL = 400
N_TEST_OUTSIDE = 400
N_TEST_INSIDE = 400

EPOCHS = 200
BATCH_SIZE = 256
EXPECTED_UPDATES = 1600
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 1.0

CONCENTRATION_DROPOUT = 0.30
HEAD_DROPOUT = 0.30
FUSION_DROPOUT = 0.30

N_COMPONENTS = 5
DIAGONAL_FLOOR = 1e-4

ALPHAS: Tuple[float, ...] = (0.50, 0.80, 0.90, 0.95)
THRESHOLD_SAMPLES = 65536
IMPORTANCE_SAMPLES = 4096

SOURCE_SCALE_NP = np.array([200.0, 150.0, 200.0, 150.0], dtype=np.float64)
SOURCE_SCALE_T = torch.tensor([200.0, 150.0, 200.0, 150.0], dtype=torch.float64)
VOLUME_JACOBIAN_M4 = float(200.0 * 150.0 * 200.0 * 150.0)  # 9e8 m^4

# Fixed 10 monitoring wells (Supplement & generate_synthetic.py)
WELL_X = np.array([40.0, 80.0, 120.0, 160.0, 60.0, 100.0, 140.0, 50.0, 90.0, 130.0], dtype=np.float64)
WELL_Y = np.array([40.0, 70.0, 40.0, 70.0, 110.0, 60.0, 110.0, 90.0, 30.0, 130.0], dtype=np.float64)

# Four circular sampling clusters (radius 20 m; Supplement Section 3.1 & generate_synthetic.py)
CLUSTER_CENTERS = np.array(
    [[60.0, 50.0], [140.0, 50.0], [60.0, 100.0], [140.0, 100.0]], dtype=np.float64
)
CLUSTER_RADIUS = 20.0
SOURCE_X_BOUNDS = (20.0, 180.0)
SOURCE_Y_BOUNDS = (20.0, 130.0)

# Noise scales verified from generate_synthetic.py & Supplement Eqs. G2-G4 (p. 33)
CONC_NOISE_REL_SD = 0.002
CONC_NOISE_OFFSET = 1e-6
HEAD_NOISE_SD = 0.005

# Reference parameter counts verified against Supplement Table S23/S49 & P0-1_独立复核结果.json
EXPECTED_MLP_GMM_PARAMS_T8 = 376587
EXPECTED_MLP_GMM_PARAMS_T12 = 376587 + (12 - 8) * 10 * 512  # 397067
EXPECTED_PI_MDFML_R_PARAMS = 876257
EXPECTED_PI_MDFML_R_NLL_CONNECTED = 696303
EXPECTED_PI_MDFML_R_NON_NLL = 179954

EXPECTED_PI_SUBMODULE_PARAMS: Dict[str, Tuple[int, int]] = {
    # module_name: (total_params, without_nll_path_params) from P0-1_独立复核结果.json
    "boundary_context_gate": (1, 0),
    "fallback_gate": (1, 0),
    "conc_encoder": (486410, 17802),
    "head_encoder": (150592, 123008),
    "cross_attention": (116096, 0),
    "conc_decoder": (37642, 37642),
    "conc_boundary_predictor": (24898, 0),
    "pos_embed": (640, 640),
    "fc1": (32896, 0),
    "bn1": (256, 0),
    "fc2": (8256, 0),
    "bn2": (128, 0),
    "fc3": (2080, 0),
    "boundary_context": (160, 0),
    "conc_source_context": (4192, 0),
    "source_head": (132, 132),
    "kl_head": (660, 660),
    "boundary_head": (66, 66),
    "adaptive_weight": (4, 4),
    "mdn": (11147, 0),
}


# =============================================================================
# Utility & Deterministic Seeding Helpers
# =============================================================================
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(contiguous.dtype).encode("utf-8"))
    h.update(str(contiguous.shape).encode("utf-8"))
    h.update(contiguous.tobytes())
    return h.hexdigest()


def deterministic_uint64(*parts: object) -> int:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def deterministic_seed63(*parts: object) -> int:
    return deterministic_uint64(*parts) % (2**63 - 1)


def deterministic_seed32(*parts: object) -> int:
    return deterministic_uint64(*parts) % (2**32 - 1)


def set_training_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


# =============================================================================
# Paired Synthetic Physical Generator (Eqs. G2-G4 + SHA-256 Paired Noise)
# =============================================================================
def kl_expand_verified(
    n_samples: int,
    seed: int,
    mean_lnK: float = 2.0,
    var_lnK: float = 0.5,
    lx: float = 30.0,
    ly: float = 20.0,
    nx: int = 20,
    ny: int = 15,
    n_terms: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact KL hydraulic-conductivity expansion from generate_synthetic.py."""
    rng = np.random.RandomState(seed)
    eigenvalues = np.array(
        [
            var_lnK * (np.pi**2 / ((i + 1) ** 2 * np.pi**2 / (2.0 * lx) ** 2 + (j + 1) ** 2 * np.pi**2 / (2.0 * ly) ** 2))
            for i in range(n_terms)
            for j in range(n_terms)
        ][:n_terms],
        dtype=np.float64,
    )
    eigenvalues = eigenvalues / eigenvalues.sum() * var_lnK
    kl_coeffs = rng.randn(n_samples, n_terms) * np.sqrt(eigenvalues)

    x = np.linspace(0.0, 200.0, nx)
    y = np.linspace(0.0, 150.0, ny)
    X, Y = np.meshgrid(x, y)

    modes = np.empty((n_terms, ny, nx), dtype=np.float64)
    for t in range(n_terms):
        mode_x = (t % 5 + 1) * np.pi * X / 200.0
        mode_y = (t // 5 + 1) * np.pi * Y / 150.0
        modes[t] = np.cos(mode_x) * np.cos(mode_y)

    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_samples, n_terms))
    weights = kl_coeffs * np.exp(-phases * 0.1)  # (N, 20)
    log_fields = mean_lnK + np.tensordot(weights, modes, axes=([1], [0]))  # (N, ny, nx)
    K_fields = np.exp(log_fields)
    return K_fields, kl_coeffs


def generate_boundary_heads_verified(
    n_samples: int,
    seed: int,
    h_left_range: Tuple[float, float] = (10.0, 14.0),
    h_right_range: Tuple[float, float] = (10.0, 12.0),
) -> np.ndarray:
    """Exact boundary head sampling from generate_synthetic.py."""
    rng = np.random.RandomState(seed)
    h_left = rng.uniform(*h_left_range, n_samples)
    h_right = rng.uniform(*h_right_range, n_samples)
    return np.column_stack([h_left, h_right]).astype(np.float64)


def _sample_inside_point(rng: np.random.RandomState) -> Tuple[float, float]:
    cx, cy = CLUSTER_CENTERS[rng.randint(0, 4)]
    angle = rng.uniform(0.0, 2.0 * np.pi)
    radius = rng.uniform(0.0, CLUSTER_RADIUS)
    x_pos = float(np.clip(cx + radius * np.cos(angle), SOURCE_X_BOUNDS[0], SOURCE_X_BOUNDS[1]))
    y_pos = float(np.clip(cy + radius * np.sin(angle), SOURCE_Y_BOUNDS[0], SOURCE_Y_BOUNDS[1]))
    return x_pos, y_pos


def _is_inside_any_cluster(x_pos: float, y_pos: float) -> bool:
    dx = CLUSTER_CENTERS[:, 0] - x_pos
    dy = CLUSTER_CENTERS[:, 1] - y_pos
    return bool(np.any((dx * dx + dy * dy) <= (CLUSTER_RADIUS * CLUSTER_RADIUS)))


def _sample_outside_point(rng: np.random.RandomState) -> Tuple[float, float]:
    for _ in range(10000):
        x_pos = float(rng.uniform(*SOURCE_X_BOUNDS))
        y_pos = float(rng.uniform(*SOURCE_Y_BOUNDS))
        if not _is_inside_any_cluster(x_pos, y_pos):
            return x_pos, y_pos
    raise RuntimeError("Rejection sampling failed for outside_hotspots")


def _sample_uniform_point(rng: np.random.RandomState) -> Tuple[float, float]:
    return float(rng.uniform(*SOURCE_X_BOUNDS)), float(rng.uniform(*SOURCE_Y_BOUNDS))


def generate_sources_verified(n_samples: int, seed: int, distribution: str) -> np.ndarray:
    """Generate dual-source coordinates (N, 4) in meters."""
    rng = np.random.RandomState(seed)
    sources = np.zeros((n_samples, 4), dtype=np.float64)

    if distribution == "hotspot_radius_uniform":
        for i in range(n_samples):
            sources[i, 0:2] = _sample_inside_point(rng)
            sources[i, 2:4] = _sample_inside_point(rng)
    elif distribution == "outside_hotspots":
        for i in range(n_samples):
            sources[i, 0:2] = _sample_outside_point(rng)
            sources[i, 2:4] = _sample_outside_point(rng)
    elif distribution == "uniform":
        for i in range(n_samples):
            sources[i, 0:2] = _sample_uniform_point(rng)
            sources[i, 2:4] = _sample_uniform_point(rng)
    elif distribution == "mixed_balanced":
        # Case-level roughly equal 1/3 inside, 1/3 outside, 1/3 uniform (Manuscript Sec. 3.1)
        n_in = n_samples // 3
        n_out = n_samples // 3
        n_uni = n_samples - n_in - n_out
        modes = ["hotspot_radius_uniform"] * n_in + ["outside_hotspots"] * n_out + ["uniform"] * n_uni
        perm = rng.permutation(n_samples)
        for idx, mode_idx in enumerate(perm):
            mode = modes[mode_idx]
            if mode == "hotspot_radius_uniform":
                sources[idx, 0:2] = _sample_inside_point(rng)
                sources[idx, 2:4] = _sample_inside_point(rng)
            elif mode == "outside_hotspots":
                sources[idx, 0:2] = _sample_outside_point(rng)
                sources[idx, 2:4] = _sample_outside_point(rng)
            else:
                sources[idx, 0:2] = _sample_uniform_point(rng)
                sources[idx, 2:4] = _sample_uniform_point(rng)
    else:
        raise ValueError(f"Unknown source distribution: {distribution}")
    return sources


def paired_unit_normal(seed: int, split: str, case_id: int, var_name: str, sensor_id: int, day_int: int) -> float:
    """Stable SHA-256 keyed unit-normal noise sample using PCG64 (never Python hash())."""
    subseed = deterministic_uint64("R2_3_NOISE_V1", seed, split, case_id, var_name, sensor_id, day_int)
    rng = np.random.Generator(np.random.PCG64(subseed))
    return float(rng.standard_normal())


def generate_latent_split(seed: int, split: str, n_samples: int, distribution: str) -> Dict[str, np.ndarray]:
    """Generate shared physical cases + paired head grids ONCE per (seed, split)."""
    phys_seed = deterministic_seed32("R2_3_PHYS_V1", seed, split)
    src_seed = deterministic_seed32("R2_3_SRC_V1", seed, split)

    K_fields, kl_coeffs = kl_expand_verified(n_samples, seed=phys_seed)
    boundary_heads = generate_boundary_heads_verified(n_samples, seed=phys_seed)
    sources = generate_sources_verified(n_samples, seed=src_seed, distribution=distribution)

    # Static 15x20 head grid (Eq. G4) with SHA-256 paired Gaussian noise (SD = 0.005 m)
    ny, nx = 15, 20
    x_grid = np.linspace(0.0, 200.0, nx)
    x_frac = (x_grid / 200.0) ** 1.1  # (20,)
    h_left = boundary_heads[:, 0:1]
    h_right = boundary_heads[:, 1:2]
    head_noiseless = h_left + (h_right - h_left) * x_frac[None, :]  # (N, 20)
    head_raw = np.broadcast_to(head_noiseless[:, None, :], (n_samples, ny, nx)).copy()

    # Exact SHA-256 keyed per-(seed, split, case_id, grid_idx, day=0) unit normal * 0.005
    # Generate all 300 nodes per case from deterministic per-(seed, split, case_id, "head", node_idx, 0)
    for c in range(n_samples):
        for r in range(ny):
            for col in range(nx):
                node_idx = r * nx + col
                z = paired_unit_normal(seed, split, c, "head", node_idx, 0)
                head_raw[c, r, col] += z * HEAD_NOISE_SD

    K_geo = np.exp(np.mean(np.log(K_fields), axis=(1, 2)))  # (N,)
    return {
        "K_geo": K_geo.astype(np.float64),
        "kl_coeffs": kl_coeffs.astype(np.float64),
        "boundary_heads": boundary_heads.astype(np.float64),
        "sources_m": sources.astype(np.float64),
        "head_raw": head_raw.astype(np.float64),
        "case_id": np.arange(n_samples, dtype=np.int32),
    }


def simulate_arm_concentrations(
    latent: Dict[str, np.ndarray],
    seed: int,
    split: str,
    dates_days: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate exact Eqs. G2-G3 at arbitrary positive integer dates with SHA-256 paired noise.

    Returns (raw_noisy_conc, noiseless_conc) of shape (N, T, 10).
    """
    K_geo = latent["K_geo"]  # (N,)
    boundary_heads = latent["boundary_heads"]  # (N, 2)
    sources = latent["sources_m"]  # (N, 4)
    n_samples = len(K_geo)
    n_periods = len(dates_days)
    n_wells = len(WELL_X)

    D_eff = 0.01 * K_geo  # (N,)
    velocity = np.abs(boundary_heads[:, 0] - boundary_heads[:, 1]) / 200.0 * K_geo / 0.3  # (N,)

    # Distances from each source to 10 fixed wells: shape (N, 10)
    dx0 = WELL_X[None, :] - sources[:, 0:1]
    dy0 = WELL_Y[None, :] - sources[:, 1:2]
    dist0 = np.sqrt(dx0 * dx0 + dy0 * dy0) + 1e-3

    dx1 = WELL_X[None, :] - sources[:, 2:3]
    dy1 = WELL_Y[None, :] - sources[:, 3:4]
    dist1 = np.sqrt(dx1 * dx1 + dy1 * dy1) + 1e-3

    exp_decay0 = np.exp(-0.04 * dist0)
    exp_decay1 = np.exp(-0.04 * dist1)
    dist0_sq = dist0 * dist0
    dist1_sq = dist1 * dist1

    conc_noiseless = np.zeros((n_samples, n_periods, n_wells), dtype=np.float64)
    conc_noisy = np.zeros((n_samples, n_periods, n_wells), dtype=np.float64)

    for t_idx, day in enumerate(dates_days):
        day_int = int(day)
        p_eff = day_int / 30.0 - 1.0  # Continuous extension (Supplement Table S7 p. 11)
        tau_p = day_int * 86400.0 / 1e6  # Eq. G2 (Supplement p. 33)

        amp0 = 1200.0 + 800.0 * math.sin(p_eff * math.pi / 3.0 + 0.0)
        amp1 = 1200.0 + 800.0 * math.sin(p_eff * math.pi / 3.0 + math.pi / 2.0)

        denom = 4.0 * math.pi * D_eff * tau_p + 1e-6  # (N,)
        sigma_sq = 2.0 * D_eff * tau_p + (velocity * tau_p) ** 2 + 50.0  # (N,)

        c0 = (amp0 / denom[:, None]) * np.exp(-dist0_sq / (2.0 * sigma_sq[:, None])) * exp_decay0
        c1 = (amp1 / denom[:, None]) * np.exp(-dist1_sq / (2.0 * sigma_sq[:, None])) * exp_decay1
        c_sum = c0 + c1  # (N, 10)
        conc_noiseless[:, t_idx, :] = c_sum

        signal_max = np.max(c_sum, axis=1) + CONC_NOISE_OFFSET  # (N,)
        noise_sd = signal_max * CONC_NOISE_REL_SD  # (N,)

        # Exact SHA-256 paired sensor noise keyed by (seed, split, case_id, "conc", well_id, day_int)
        noise_mat = np.empty((n_samples, n_wells), dtype=np.float64)
        for c in range(n_samples):
            sd_c = noise_sd[c]
            for w in range(n_wells):
                noise_mat[c, w] = paired_unit_normal(seed, split, c, "conc", w, day_int) * sd_c
        conc_noisy[:, t_idx, :] = c_sum + noise_mat

    return conc_noisy, conc_noiseless


def build_or_load_seed_dataset(data_dir: Path, seed: int) -> Dict[str, object]:
    """Build or load the paired 4-arm dataset for a seed, with train-only standardization per arm."""
    data_dir.mkdir(parents=True, exist_ok=True)
    seed_file = data_dir / f"paired_2x2_seed_{seed}.npz"
    meta_file = data_dir / f"paired_2x2_seed_{seed}_meta.json"

    if seed_file.is_file() and meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta.get("file_sha256") == sha256_file(seed_file) and meta.get("seed") == seed:
            return {"npz_path": seed_file, "meta_path": meta_file, "meta": meta}
        raise ValueError(f"Corrupted or mismatched cached dataset for seed={seed}: {seed_file}")

    t0 = time.perf_counter()
    latents = {
        "train": generate_latent_split(seed, "train", N_TRAIN, "mixed_balanced"),
        "val": generate_latent_split(seed, "val", N_VAL, "mixed_balanced"),
        "test_outside": generate_latent_split(seed, "test_outside", N_TEST_OUTSIDE, "outside_hotspots"),
        "test_inside": generate_latent_split(seed, "test_inside", N_TEST_INSIDE, "hotspot_radius_uniform"),
    }

    # Check zero exact overlap of canonicalized source coordinates across splits
    def canon_set(src: np.ndarray) -> set:
        out = set()
        for row in src:
            p1 = (round(float(row[0]), 4), round(float(row[1]), 4))
            p2 = (round(float(row[2]), 4), round(float(row[3]), 4))
            out.add((p1, p2) if p1 <= p2 else (p2, p1))
        return out

    sets = {k: canon_set(v["sources_m"]) for k, v in latents.items()}
    split_names = list(sets.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            overlap = len(sets[split_names[i]] & sets[split_names[j]])
            if overlap != 0:
                raise RuntimeError(f"Unexpected split overlap {split_names[i]} vs {split_names[j]}: {overlap}")

    # Head standardization from train split only (identical across arms since head grid is static)
    head_mean = float(latents["train"]["head_raw"].mean())
    head_std = float(latents["train"]["head_raw"].std() + 1e-6)  # NumPy ddof=0 per Method S30

    arrays: Dict[str, np.ndarray] = {}
    for sp, lat in latents.items():
        arrays[f"{sp}_head"] = ((lat["head_raw"] - head_mean) / head_std).astype(np.float32)
        arrays[f"{sp}_source_m"] = lat["sources_m"].astype(np.float32)
        arrays[f"{sp}_kl"] = lat["kl_coeffs"].astype(np.float32)
        arrays[f"{sp}_boundary"] = lat["boundary_heads"].astype(np.float32)
        arrays[f"{sp}_case_id"] = lat["case_id"].astype(np.int32)

    arm_stats: Dict[str, Dict[str, float]] = {}
    arm_raw_hashes: Dict[str, str] = {}
    raw_by_arm_train: Dict[str, np.ndarray] = {}

    for arm_name in ARM_ORDER:
        dates = ARMS[arm_name]["dates_days"]
        raw_splits: Dict[str, np.ndarray] = {}
        for sp in ("train", "val", "test_outside", "test_inside"):
            noisy_c, _ = simulate_arm_concentrations(latents[sp], seed, sp, dates)
            raw_splits[sp] = noisy_c

        raw_by_arm_train[arm_name] = raw_splits["train"]
        # Train-only concentration standardization (Method S30 p. 52 exact formula)
        train_log = np.log1p(np.abs(raw_splits["train"]))
        c_mean = float(train_log.mean())
        c_std = float(train_log.std() + 1e-6)
        arm_stats[arm_name] = {
            "conc_mean": c_mean,
            "conc_std": c_std,
            "head_mean": head_mean,
            "head_std": head_std,
        }
        arm_raw_hashes[arm_name] = sha256_array(raw_splits["train"])
        for sp in ("train", "val", "test_outside", "test_inside"):
            c_raw = raw_splits[sp]
            c_norm = np.sign(c_raw) * (np.log1p(np.abs(c_raw)) - c_mean) / c_std
            arrays[f"{arm_name}_{sp}_conc"] = c_norm.astype(np.float32)
            # Save raw test_outside for auditability of shared-date bitwise pairing
            if sp == "test_outside":
                arrays[f"{arm_name}_test_outside_conc_raw"] = c_raw.astype(np.float64)

    # Verify bitwise identity at shared dates across arms (e.g. day 60, 120, 180, 240; day 90, 180)
    pairing_checks = {}
    pairs_to_check = [
        ("T8_D240", 30, "T12_D360", 30),
        ("T8_D240", 60, "T12_D240", 60),
        ("T8_D240", 90, "T8_D360", 90),
        ("T8_D240", 180, "T8_D360", 180),
        ("T8_D240", 180, "T12_D240", 180),
        ("T8_D240", 240, "T12_D240", 240),
        ("T8_D360", 180, "T12_D360", 180),
        ("T8_D360", 360, "T12_D360", 360),
    ]
    for arm_a, day_a, arm_b, day_b in pairs_to_check:
        idx_a = ARMS[arm_a]["dates_days"].index(day_a)
        idx_b = ARMS[arm_b]["dates_days"].index(day_b)
        diff = np.max(np.abs(raw_by_arm_train[arm_a][:, idx_a, :] - raw_by_arm_train[arm_b][:, idx_b, :]))
        pairing_checks[f"{arm_a}@d{day_a}_vs_{arm_b}@d{day_b}"] = float(diff)
        if diff != 0.0:
            raise RuntimeError(f"Shared-date paired noise mismatch for {arm_a}@d{day_a} vs {arm_b}@d{day_b}: {diff}")

    for k, arr in arrays.items():
        if not np.isfinite(arr).all():
            raise FloatingPointError(f"Non-finite values in generated array {k} for seed={seed}")

    tmp_npz = seed_file.with_name(seed_file.stem + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp_npz, **arrays)
    os.replace(tmp_npz, seed_file)

    meta = {
        "seed": seed,
        "counts": {
            "train": N_TRAIN,
            "val": N_VAL,
            "test_outside": N_TEST_OUTSIDE,
            "test_inside": N_TEST_INSIDE,
        },
        "arm_stats_train_only": arm_stats,
        "train_raw_conc_sha256": arm_raw_hashes,
        "shared_date_max_abs_diff": pairing_checks,
        "file_sha256": sha256_file(seed_file),
        "generation_seconds": round(time.perf_counter() - t0, 3),
    }
    atomic_write_json(meta_file, meta)
    return {"npz_path": seed_file, "meta_path": meta_file, "meta": meta}


# =============================================================================
# Model 1: MLP-GMM (Verbatim FlatMixtureNet from run_p0c_fair_probabilistic_baselines.py)
# =============================================================================
class FlatMixtureNet(nn.Module):
    """Flat MLP + 5-component full-covariance 4D Gaussian mixture.

    At n_periods=8: input_dim = 8*10 + 15*20 = 380 -> 376,587 parameters (exact Supplement match).
    At n_periods=12: input_dim = 12*10 + 15*20 = 420 -> 397,067 parameters (+20,480 from 40 extra inputs).
    """

    def __init__(self, n_periods: int, family: str = "gaussian") -> None:
        super().__init__()
        if family != "gaussian":
            raise ValueError("R2-3 suite runs gaussian MLP-GMM only")
        if n_periods not in (8, 12):
            raise ValueError(f"Unsupported n_periods: {n_periods}")
        self.n_periods = int(n_periods)
        self.family = family
        input_dim = self.n_periods * 10 + 15 * 20
        self.input_dim = input_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(),
        )
        self.mixture_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
        )
        self.means = nn.Linear(64, N_COMPONENTS * 4)
        self.cholesky = nn.Linear(64, N_COMPONENTS * 10)
        self.logits = nn.Linear(64, N_COMPONENTS)
        nn.init.zeros_(self.cholesky.weight)
        nn.init.zeros_(self.cholesky.bias)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def forward(self, concentration: torch.Tensor, head: torch.Tensor) -> Dict[str, torch.Tensor]:
        if concentration.ndim != 3 or tuple(concentration.shape[1:]) != (self.n_periods, 10):
            raise ValueError(f"Expected concentration shape (B, {self.n_periods}, 10), got {tuple(concentration.shape)}")
        if head.ndim != 3 or tuple(head.shape[1:]) != (15, 20):
            raise ValueError(f"Expected head shape (B, 15, 20), got {tuple(head.shape)}")
        if concentration.size(0) != head.size(0):
            raise ValueError("Batch size mismatch between concentration and head")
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
        if not all(torch.isfinite(v).all() for v in (means, lower, logits)):
            raise FloatingPointError("Non-finite output in FlatMixtureNet")
        return {"means": means, "chol": lower, "logits": logits}


# =============================================================================
# Model 2: PI-MDFML-R (Reconstructed from Supplement Method S30, models/pi_mdfml.py,
# and P0-1_独立复核结果.json — exact 876,257 trainable params & 20 submodules)
# =============================================================================
class PhysicsGuidedPositionalEncoding(nn.Module):
    def __init__(self, d_model: int = 128, max_time: float = 300.0, max_dist: float = 200.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_time = max_time
        self.max_dist = max_dist


class ConcentrationEncoderR(nn.Module):
    """Exact 486,410-parameter concentration encoder (17,802 unused when time_steps=None)."""

    def __init__(self, hidden_size: int = 128, num_layers: int = 3, num_heads: int = 4) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(
            input_size=10,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=num_heads, dim_feedforward=256, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.norm = nn.LayerNorm(hidden_size)
        self.phys_pe = PhysicsGuidedPositionalEncoding(hidden_size, max_time=300.0)
        self.pe_projection = nn.Linear(hidden_size, hidden_size)
        self.pe_to_input = nn.Linear(hidden_size, 10)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, 10). Physical time is NOT passed to encoder (Method S30 p. 54).
        batch_size = x.size(0)
        h0 = x.new_zeros((self.lstm.num_layers, batch_size, self.hidden_size))
        c0 = x.new_zeros((self.lstm.num_layers, batch_size, self.hidden_size))
        out, _ = self.lstm(x, (h0, c0))  # (B, T, 128)
        out_t = out.permute(1, 0, 2)  # (T, B, 128)
        attn_out = self.transformer(out_t).permute(1, 0, 2)  # (B, T, 128)
        seq_tokens = self.norm(attn_out)  # F_C: (B, T, 128)
        final_feat = seq_tokens[:, -1, :]  # f_C: (B, 128)
        return final_feat, seq_tokens


class HeadEncoderR(nn.Module):
    """Exact 150,592-parameter head encoder (123,008 unused flattened fc when multi-token enabled)."""

    def __init__(self, hidden_size: int = 128) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc = nn.Linear(64 * 3 * 5, hidden_size)
        self.spatial_proj = nn.Linear(64, hidden_size)
        self.spatial_norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_in = x.unsqueeze(1)  # (B, 1, 15, 20)
        h = self.pool(F.relu(self.bn1(self.conv1(x_in))))  # (B, 32, 7, 10)
        h = self.pool(F.relu(self.bn2(self.conv2(h))))  # (B, 64, 3, 5)
        batch = h.size(0)
        # Spatial tokens F_H: (B, 15, 128)
        tokens = h.flatten(2).transpose(1, 2)  # (B, 15, 64)
        spatial_tokens = self.spatial_norm(self.spatial_proj(tokens))  # (B, 15, 128)
        # Flattened global branch (computed for architectural fidelity; unused in multi-token fusion)
        global_feat = F.relu(self.fc(h.reshape(batch, -1)))
        return global_feat, spatial_tokens


class PhysicsGuidedCrossAttentionR(nn.Module):
    """Exact 116,096-parameter 8-head bidirectional multi-token cross-attention (Eq. S30.1)."""

    def __init__(self, dim: int = 128, num_heads: int = 8) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_conc = nn.Linear(dim, dim)
        self.k_head = nn.Linear(dim, dim)
        self.v_head = nn.Linear(dim, dim)
        self.q_head = nn.Linear(dim, dim)
        self.k_conc = nn.Linear(dim, dim)
        self.v_conc = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, conc_tokens: torch.Tensor, head_tokens: torch.Tensor) -> torch.Tensor:
        # conc_tokens: (B, T, 128), head_tokens: (B, 15, 128)
        B, T, D = conc_tokens.shape
        S = head_tokens.size(1)

        # Concentration queries Head (C <- H)
        Qc = self.q_conc(conc_tokens).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        Kh = self.k_head(head_tokens).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        Vh = self.v_head(head_tokens).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        attn_ch = F.softmax(torch.matmul(Qc, Kh.transpose(-2, -1)) * self.scale, dim=-1)
        out_ch = torch.matmul(attn_ch, Vh).transpose(1, 2).reshape(B, T, D).mean(dim=1)
        c_fused = self.norm1(conc_tokens.mean(dim=1) + self.proj(out_ch))

        # Head queries Concentration (H <- C)
        Qh = self.q_head(head_tokens).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        Kc = self.k_conc(conc_tokens).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        Vc = self.v_conc(conc_tokens).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        attn_hc = F.softmax(torch.matmul(Qh, Kc.transpose(-2, -1)) * self.scale, dim=-1)
        out_hc = torch.matmul(attn_hc, Vc).transpose(1, 2).reshape(B, S, D).mean(dim=1)
        h_fused = self.norm2(head_tokens.mean(dim=1) + self.proj(out_hc))

        return torch.cat([c_fused, h_fused], dim=-1)  # (B, 256)


class TimeConditionedConcentrationDecoderR(nn.Module):
    """Exact 37,642-parameter shared time-conditioned decoder (Eq. S30.4: 136->256->10)."""

    def __init__(self, hidden_size: int = 128, n_wells: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size + 8, 256),
            nn.ReLU(),
            nn.Linear(256, n_wells),
        )

    @staticmethod
    def encode_times(dates_days: torch.Tensor) -> torch.Tensor:
        # Four sines then four cosines: sin(k*pi*t/240), cos(k*pi*t/240), k=1..4 (Method S30 p. 54)
        ks = torch.arange(1, 5, device=dates_days.device, dtype=dates_days.dtype)
        args = dates_days.unsqueeze(-1) * (math.pi / 240.0) * ks.unsqueeze(0)  # (T, 4)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (T, 8)

    def forward(self, conc_feat: torch.Tensor, dates_days: torch.Tensor) -> torch.Tensor:
        # conc_feat: (B, 128), dates_days: (T,)
        B = conc_feat.size(0)
        T = dates_days.size(0)
        t_enc = self.encode_times(dates_days).unsqueeze(0).expand(B, T, 8)
        f_exp = conc_feat.unsqueeze(1).expand(B, T, conc_feat.size(-1))
        inp = torch.cat([f_exp, t_enc], dim=-1)  # (B, T, 136)
        return self.net(inp)  # (B, T, 10)


class ConcBoundaryPredictorR(nn.Module):
    """Exact 24,898-parameter concentration-to-boundary auxiliary branch."""

    def __init__(self, hidden_size: int = 128) -> None:
        super().__init__()
        self.predictor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 2),
        )

    def forward(self, conc_feat: torch.Tensor) -> torch.Tensor:
        return self.predictor(conc_feat)


class AdaptiveLossWeightingR(nn.Module):
    def __init__(self, n_tasks: int = 4) -> None:
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))


class MDNHeadR(nn.Module):
    """Exact 11,147-parameter 5-component full-covariance 4D Gaussian mixture head."""

    def __init__(self, in_dim: int = 32, hidden_dim: int = 64, n_components: int = N_COMPONENTS) -> None:
        super().__init__()
        self.n_components = n_components
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.means = nn.Linear(hidden_dim, n_components * 4)
        self.cholesky = nn.Linear(hidden_dim, n_components * 10)
        self.logits = nn.Linear(hidden_dim, n_components)
        nn.init.zeros_(self.cholesky.weight)
        nn.init.zeros_(self.cholesky.bias)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)

    def forward(self, fs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.trunk(fs)
        B = h.size(0)
        means = self.means(h).view(B, self.n_components, 4)
        raw = self.cholesky(h).view(B, self.n_components, 10)
        lower = h.new_zeros((B, self.n_components, 4, 4))
        tri = torch.tril_indices(4, 4, device=h.device)
        diag = tri[0] == tri[1]
        vals = raw.clone()
        vals[..., diag] = F.softplus(vals[..., diag]) + DIAGONAL_FLOOR
        lower[..., tri[0], tri[1]] = vals
        logits = self.logits(h)
        return means, lower, logits


class PIMDFMLReconstructed(nn.Module):
    """PI-MDFML-R reconstructed from Supplement Method S30, models/pi_mdfml.py, and P0-1 audit.

    Exact parameter count: 876,257 (696,303 NLL-connected, 179,954 auxiliary/unused), invariant to T.
    Explicitly labelled PI-MDFML-R (reconstructed; NOT original F:-drive checkpoints).
    """

    def __init__(
        self,
        dates_days: Sequence[int],
        hidden_size: int = 128,
        num_layers: int = 3,
        num_kl: int = 20,
        dropout_rate: float = FUSION_DROPOUT,
    ) -> None:
        super().__init__()
        self.register_buffer("dates_days_buf", torch.tensor([float(d) for d in dates_days], dtype=torch.float32))
        self.n_periods = len(dates_days)

        self.boundary_context_gate = nn.Parameter(torch.tensor(0.1))
        self.fallback_gate = nn.Parameter(torch.tensor(1.0))

        self.conc_encoder = ConcentrationEncoderR(hidden_size, num_layers, num_heads=4)
        self.head_encoder = HeadEncoderR(hidden_size)
        self.cross_attention = PhysicsGuidedCrossAttentionR(hidden_size, num_heads=8)
        self.conc_decoder = TimeConditionedConcentrationDecoderR(hidden_size, n_wells=10)
        self.conc_boundary_predictor = ConcBoundaryPredictorR(hidden_size)

        self.pos_embed = nn.Linear(4, hidden_size)
        self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.bn2 = nn.BatchNorm1d(hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, hidden_size // 4)
        self.dropout = nn.Dropout(dropout_rate)

        self.boundary_context = nn.Sequential(nn.Linear(2, 32), nn.LayerNorm(32), nn.ReLU())
        self.conc_source_context = nn.Sequential(nn.Linear(hidden_size, 32), nn.LayerNorm(32), nn.ReLU())

        self.source_head = nn.Linear(32, 4)
        self.kl_head = nn.Linear(32, num_kl)
        self.boundary_head = nn.Linear(32, 2)
        self.adaptive_weight = AdaptiveLossWeightingR(n_tasks=4)
        self.mdn = MDNHeadR(in_dim=32, hidden_dim=64, n_components=N_COMPONENTS)

    def forward(
        self,
        concentration: torch.Tensor,
        head: torch.Tensor,
        head_observed_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if concentration.ndim != 3 or tuple(concentration.shape[1:]) != (self.n_periods, 10):
            raise ValueError(f"Expected concentration (B, {self.n_periods}, 10), got {tuple(concentration.shape)}")
        if head.ndim != 3 or tuple(head.shape[1:]) != (15, 20):
            raise ValueError(f"Expected head (B, 15, 20), got {tuple(head.shape)}")
        B = concentration.size(0)
        if head_observed_mask.shape != (B, 1):
            raise ValueError(f"Expected head_observed_mask (B, 1), got {tuple(head_observed_mask.shape)}")

        f_c, seq_c = self.conc_encoder(concentration)  # (B, 128), (B, T, 128)
        _, seq_h = self.head_encoder(head)  # _, (B, 15, 128)
        fused_256 = self.cross_attention(seq_c, seq_h)  # (B, 256)

        x = F.relu(self.bn1(self.fc1(fused_256)))
        x = self.dropout(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        f = F.relu(self.fc3(x))  # (B, 32)

        b_hat_c = self.conc_boundary_predictor(f_c)  # (B, 2)
        r_h = 1.0 - head_observed_mask  # 0 when complete, 1 when missing (Eq. S30.2)
        f_s = f + self.boundary_context_gate * self.boundary_context(b_hat_c) + self.fallback_gate * r_h * self.conc_source_context(f_c)

        means, chol, logits = self.mdn(f_s)
        kl_pred = self.kl_head(f)
        boundary_pred = self.boundary_head(f)
        recon_conc = self.conc_decoder(f_c, self.dates_days_buf)

        if not all(torch.isfinite(v).all() for v in (means, chol, logits, kl_pred, boundary_pred, recon_conc, b_hat_c)):
            raise FloatingPointError("Non-finite output in PIMDFMLReconstructed")

        return {
            "means": means,
            "chol": chol,
            "logits": logits,
            "kl_coeffs": kl_pred,
            "boundary_heads": boundary_pred,
            "boundary_from_conc": b_hat_c,
            "recon_conc": recon_conc,
        }


# =============================================================================
# Loss Functions (Symmetric Joint NLL + Method S30 Eqs. S30.6-S30.9)
# =============================================================================
def component_log_prob_reference(points: torch.Tensor, means: torch.Tensor, chol: torch.Tensor) -> torch.Tensor:
    """Exact reference Gaussian log-density using solve_triangular (from run_p0c)."""
    if means.ndim == 3:
        diff = points[:, None, :] - means
        solve_chol = chol
    elif means.ndim == 2:
        diff = points[:, None, :] - means[None, :, :]
        solve_chol = chol.unsqueeze(0).expand(points.size(0), -1, -1, -1)
    else:
        raise ValueError("means must be (B,K,4) or (K,4)")
    whitened = torch.linalg.solve_triangular(solve_chol, diff.unsqueeze(-1), upper=False).squeeze(-1)
    quad = whitened.square().sum(dim=-1).clamp_min(0.0)
    log_det = torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(dim=-1)
    return -0.5 * (4.0 * math.log(2.0 * math.pi) + 2.0 * log_det + quad)


def symmetric_log_prob_batch(points: torch.Tensor, means: torch.Tensor, chol: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Batch symmetric log density log[(q(z) + q(Pz))/2] for training and point scoring."""
    log_w = F.log_softmax(logits, dim=-1)
    same = torch.logsumexp(log_w + component_log_prob_reference(points, means, chol), dim=-1)
    swapped = torch.logsumexp(log_w + component_log_prob_reference(points[:, [2, 3, 0, 1]], means, chol), dim=-1)
    return torch.logaddexp(same, swapped) - math.log(2.0)


def symmetric_nll_loss(means: torch.Tensor, chol: torch.Tensor, logits: torch.Tensor, target_unit: torch.Tensor) -> torch.Tensor:
    return -symmetric_log_prob_batch(target_unit, means, chol, logits).mean()


def compute_heuristic_regularizers(u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Eqs. S30.7-S30.9 from Supplement Method S30 pp. 55-56."""
    # u: (B, T, W) dimensionless reconstructed concentrations
    dt = u[:, 1:, :] - u[:, :-1, :]  # (B, T-1, W)
    dw = u[:, :, 1:] - u[:, :, :-1]  # (B, T, W-1)
    l_sm = dt.square().mean() + dw.square().mean()
    l_neg = (u.clamp_max(0.0).square()).mean()

    dt_mean_w = dt.mean(dim=2, keepdim=True)
    l_var = (dt - dt_mean_w).square().mean() + 0.1 * l_neg

    # Second differences across well index (interior 3-point, endpoints 1st-diff)
    lap = torch.zeros_like(dt)
    lap[:, :, 1:-1] = dt[:, :, 2:] - 2.0 * dt[:, :, 1:-1] + dt[:, :, :-2]
    lap[:, :, 0] = dt[:, :, 1] - dt[:, :, 0]
    lap[:, :, -1] = dt[:, :, -1] - dt[:, :, -2]

    a = dt.reshape(u.size(0), -1)
    b = lap.reshape(u.size(0), -1)
    a_c = a - a.mean(dim=1, keepdim=True)
    b_c = b - b.mean(dim=1, keepdim=True)
    rho = (a_c * b_c).sum(dim=1) / (a_c.norm(dim=1) * b_c.norm(dim=1) + 1e-8)

    total_c = u.sum(dim=2)  # (B, T)
    d2_total = total_c[:, 2:] - 2.0 * total_c[:, 1:-1] + total_c[:, :-2]
    l_corr = (1.0 - rho).mean() + 0.1 * l_neg + 0.1 * F.relu(d2_total).mean()
    return l_sm, l_var, l_corr


def pi_mdfml_r_total_loss(
    out: Dict[str, torch.Tensor],
    target_unit: torch.Tensor,
    target_kl: torch.Tensor,
    target_boundary: torch.Tensor,
    target_conc: torch.Tensor,
    epoch: int,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Exact Eq. (13) & Eq. (S30.6) loss for PI-MDFML-R."""
    l_prob = symmetric_nll_loss(out["means"], out["chol"], out["logits"], target_unit)
    l_med = F.mse_loss(out["kl_coeffs"], target_kl)
    l_b = F.mse_loss(out["boundary_heads"], target_boundary)
    l_rec = F.mse_loss(out["recon_conc"], target_conc)
    l_a = F.mse_loss(out["boundary_from_conc"], target_boundary)
    l_sm, l_var, l_corr = compute_heuristic_regularizers(out["recon_conc"])

    w_m = 0.3 * float(epoch) / 199.0
    w_d = 0.0 if epoch < 50 else 0.1 * float(epoch - 50) / 149.0
    l_phys = w_m * (l_sm + l_var) + w_d * l_corr

    total = l_prob + l_med + l_b + 0.3 * l_rec + 0.3 * l_a + 0.05 * l_phys
    parts = {
        "total": float(total.detach()),
        "l_prob": float(l_prob.detach()),
        "l_med": float(l_med.detach()),
        "l_b": float(l_b.detach()),
        "l_rec": float(l_rec.detach()),
        "l_a": float(l_a.detach()),
        "l_phys": float(l_phys.detach()),
    }
    return total, parts


def apply_training_input_dropout(
    concentration: torch.Tensor, head: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 0.30 concentration-well masking (keeping >=1 well) & 0.30 whole-head masking."""
    B = concentration.size(0)
    drop_wells = torch.rand((B, 1, 10), device=concentration.device) < CONCENTRATION_DROPOUT
    all_dropped = drop_wells.all(dim=2, keepdim=True)
    if bool(all_dropped.any()):
        keep_idx = torch.randint(0, 10, (B, 1, 1), device=concentration.device)
        keep_mask = torch.zeros_like(drop_wells)
        keep_mask.scatter_(2, keep_idx, True)
        drop_wells = torch.where(all_dropped.expand_as(drop_wells), ~keep_mask, drop_wells)
    conc_masked = torch.where(drop_wells, torch.zeros_like(concentration), concentration)

    drop_head = torch.rand((B, 1, 1), device=head.device) < HEAD_DROPOUT
    head_masked = torch.where(drop_head, torch.zeros_like(head), head)
    head_observed = (~drop_head.view(B, 1)).to(dtype=concentration.dtype)
    return conc_masked, head_masked, head_observed


# =============================================================================
# Fast-Verified Exact Full-Space Evaluation (65,536 Threshold / 4,096 Importance)
# =============================================================================
def _precompute_single_dist(means: torch.Tensor, chol: torch.Tensor, logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute exact L^{-1} and constants for K=5 4x4 Cholesky matrices (float64)."""
    K = means.size(0)
    eye = torch.eye(4, dtype=torch.float64, device=chol.device).unsqueeze(0).expand(K, 4, 4)
    chol_inv = torch.linalg.solve_triangular(chol, eye, upper=False)  # (K, 4, 4)
    log_det = torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(dim=-1)  # (K,)
    log_w = F.log_softmax(logits, dim=-1)  # (K,)
    log_const = log_w - 2.0 * math.log(2.0 * math.pi) - log_det  # (K,)
    return means, chol_inv, log_const, torch.softmax(logits, dim=-1)


def symmetric_log_prob_single_fast(
    points: torch.Tensor,
    means: torch.Tensor,
    chol_inv: torch.Tensor,
    log_const: torch.Tensor,
) -> torch.Tensor:
    """Exact symmetric log density for N points against one K-component Gaussian mixture (float64).

    Mathematically identical to component_log_prob_reference + symmetric log-sum-exp,
    avoiding redundant 65,536x Cholesky triangular solves.
    """
    # points: (N, 4), means: (K, 4), chol_inv: (K, 4, 4)
    # diff_k = points - means[k], whitened_k = diff_k @ chol_inv[k]^T
    def _mix_logp(pts: torch.Tensor) -> torch.Tensor:
        # Compute in chunks of 16384 to stay cache-friendly and low-memory
        N = pts.size(0)
        K = means.size(0)
        out = torch.empty((N,), dtype=torch.float64, device=pts.device)
        chol_inv_t = chol_inv.transpose(-1, -2)  # (K, 4, 4)
        for start in range(0, N, 16384):
            p = pts[start : start + 16384]  # (C, 4)
            # (C, K, 4)
            diff = p[:, None, :] - means[None, :, :]
            # einsum 'ckd,kde->cke' == (diff @ chol_inv_t)
            whitened = torch.einsum("ckd,kde->cke", diff, chol_inv_t)
            quad = whitened.square().sum(dim=-1).clamp_min(0.0)  # (C, K)
            out[start : start + 16384] = torch.logsumexp(log_const[None, :] - 0.5 * quad, dim=-1)
        return out

    same = _mix_logp(points)
    swapped = _mix_logp(points[:, [2, 3, 0, 1]])
    return torch.logaddexp(same, swapped) - math.log(2.0)


def sample_symmetric_gaussian_mixture(
    means: torch.Tensor,
    chol: torch.Tensor,
    weights: torch.Tensor,
    count: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Exact i.i.d. sampling from p_sym (same order as run_p0c)."""
    indices = torch.multinomial(weights, count, replacement=True, generator=generator)
    sel_means = means[indices]
    sel_chol = chol[indices]
    normal = torch.randn((count, 4), generator=generator, dtype=torch.float64)
    pert = torch.bmm(sel_chol, normal.unsqueeze(-1)).squeeze(-1)
    samples = sel_means + pert
    swap_mask = torch.rand((count,), generator=generator) < 0.5
    swapped = samples[:, [2, 3, 0, 1]]
    return torch.where(swap_mask[:, None], swapped, samples)


def evaluate_distribution_one_case(
    means_np: np.ndarray,
    chol_np: np.ndarray,
    logits_np: np.ndarray,
    target_m: np.ndarray,
    seed_parts: Tuple[object, ...],
    model_label: str,
    arm_name: str,
    seed: int,
    spatial_stratum: str,
    head_mode: str,
    sample_id: int,
    threshold_samples: int = THRESHOLD_SAMPLES,
    importance_samples: int = IMPORTANCE_SAMPLES,
) -> List[dict]:
    """Evaluate one 4D symmetric Gaussian mixture on all 4 nominal levels (exact P0-C definition)."""
    means = torch.as_tensor(means_np, dtype=torch.float64)
    chol = torch.as_tensor(chol_np, dtype=torch.float64)
    logits = torch.as_tensor(logits_np, dtype=torch.float64)
    target_unit = torch.as_tensor(target_m / SOURCE_SCALE_NP, dtype=torch.float64).reshape(1, 4)

    if means.shape != (N_COMPONENTS, 4) or chol.shape != (N_COMPONENTS, 4, 4) or logits.shape != (N_COMPONENTS,):
        raise ValueError("Invalid mixture parameter shapes")
    if not all(torch.isfinite(v).all() for v in (means, chol, logits, target_unit)):
        raise FloatingPointError("Non-finite evaluation inputs")
    if not bool((torch.diagonal(chol, dim1=-2, dim2=-1) > 0).all()) or not torch.equal(chol, torch.tril(chol)):
        raise ValueError("Cholesky factor must be lower-triangular with positive diagonal")

    means_p, chol_inv, log_const, weights = _precompute_single_dist(means, chol, logits)

    target_logp = float(symmetric_log_prob_single_fast(target_unit, means_p, chol_inv, log_const)[0])
    nll_m = -target_logp + math.log(VOLUME_JACOBIAN_M4)

    # Highest-weight component mean point estimate (P0-C / P0-1 protocol)
    top_k = int(torch.argmax(logits))
    point_m = means[top_k].numpy() * SOURCE_SCALE_NP
    sq_same = float(np.square(point_m - target_m).sum())
    sq_swap = float(np.square(point_m - target_m[[2, 3, 0, 1]]).sum())
    point_rmse_sq = min(sq_same, sq_swap) / 2.0

    # HPD threshold draws (65,536)
    th_gen = torch.Generator(device="cpu").manual_seed(deterministic_seed63(*seed_parts, "threshold"))
    th_draws = sample_symmetric_gaussian_mixture(means, chol, weights, threshold_samples, th_gen)
    th_logp = symmetric_log_prob_single_fast(th_draws, means_p, chol_inv, log_const)
    if not bool(torch.isfinite(th_logp).all()):
        raise FloatingPointError("Non-finite threshold log densities")
    levels = torch.quantile(th_logp, torch.tensor([1.0 - a for a in ALPHAS], dtype=torch.float64))

    # Independent inverse-density importance draws (4,096)
    imp_gen = torch.Generator(device="cpu").manual_seed(deterministic_seed63(*seed_parts, "volume"))
    imp_draws = sample_symmetric_gaussian_mixture(means, chol, weights, importance_samples, imp_gen)
    imp_logp = symmetric_log_prob_single_fast(imp_draws, means_p, chol_inv, log_const)
    if not bool(torch.isfinite(imp_logp).all()):
        raise FloatingPointError("Non-finite importance log densities")

    rows: List[dict] = []
    for alpha, thresh in zip(ALPHAS, levels):
        thresh_f = float(thresh)
        included = imp_logp >= thresh_f
        hits = int(included.sum())
        w_imp = torch.zeros_like(imp_logp)
        if hits > 0:
            w_imp[included] = torch.exp(-imp_logp[included])
            vol_unit = float(w_imp.mean())
            vol_se_unit = float(w_imp.std(unbiased=True) / math.sqrt(importance_samples))
            w_sum = float(w_imp.sum())
            w_sq = float(w_imp.square().sum())
            ess = (w_sum * w_sum / w_sq) if w_sq > 0 else 0.0
            rel_se = (vol_se_unit / vol_unit) if vol_unit > 0 else None
        else:
            vol_unit, vol_se_unit, ess, rel_se = 0.0, None, 0.0, None

        rows.append(
            {
                "model": model_label,
                "arm": arm_name,
                "n_obs": ARMS[arm_name]["n_obs"],
                "horizon_days": ARMS[arm_name]["horizon_days"],
                "seed": int(seed),
                "spatial_stratum": spatial_stratum,
                "head_mode": head_mode,
                "sample_id": int(sample_id),
                "alpha": float(alpha),
                "target_covered": bool(target_logp >= thresh_f),
                "target_logp_unit": target_logp,
                "nll_m_nat": nll_m,
                "point_rmse_squared_m2": point_rmse_sq,
                "threshold_logp_unit": thresh_f,
                "volume_m4": vol_unit * VOLUME_JACOBIAN_M4,
                "volume_mc_se_m4": None if vol_se_unit is None else vol_se_unit * VOLUME_JACOBIAN_M4,
                "volume_relative_se": rel_se,
                "importance_ess": ess,
                "importance_hits": hits,
                "zero_hits_not_zero_volume": bool(hits == 0),
                "threshold_samples": int(threshold_samples),
                "importance_samples": int(importance_samples),
            }
        )
    return rows


def exact_sign_flip_p_value(diffs: Sequence[float]) -> float:
    """Exact two-sided paired sign-flip test over 2^n assignments."""
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    obs = abs(float(arr.mean()))
    count = 0
    total = 1 << n
    for mask in range(total):
        signs = np.array([1.0 if (mask & (1 << i)) else -1.0 for i in range(n)], dtype=np.float64)
        if abs(float((arr * signs).mean())) >= obs - 1e-12:
            count += 1
    return float(count / total)
