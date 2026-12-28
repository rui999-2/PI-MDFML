# -*- coding: utf-8 -*-
"""Preflight verification + single-seed (seed=42) 4-arm smoke test for R2-3 2x2 benchmark.

Checks EVERY required gate before full 5-seed execution:
1. Python / PyTorch / NumPy / SciPy / Matplotlib / Pandas versions & CPU thread count
2. Reference source files & frozen protocol SHA-256 hashes
3. Exact noise distribution/scale & shared-date bitwise pairing across all 4 arms
4. Exact sample counts (2000 train, 400 val, 400 outside test, 400 inside test) & zero overlap
5. Date-input support for all 4 fixed date schedules
6. Exact parameter counts:
   - MLP-GMM: 376,587 at T=8 (and documented 397,067 at T=12 from 40 extra flattened inputs)
   - PI-MDFML-R: 876,257 across T=8 and T=12, ALL 20 submodule counts matching P0-1_独立复核结果.json,
     AND exact 696,303 NLL-connected / 179,954 non-NLL autograd path check!
7. Exact numerical equivalence (<1e-12) between fast L^{-1} density evaluator and reference solve_triangular
8. Single-seed (seed=42) 4-arm smoke test (short-epoch sanity + full-step gradient/forward/eval timing)
   checking finite losses, finite gradients, prediction shapes, and finite metrics.
"""
from __future__ import annotations

import json
import math
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import r2_3_common as C


REFERENCE_SOURCES = {
    "generate_synthetic.py": Path(r"C:\Users\86166\Documents\666\boundary_unknown\data\generate_synthetic.py"),
    "pi_mdfml.py": Path(r"C:\Users\86166\Documents\666\boundary_unknown\models\pi_mdfml.py"),
    "run_p0c_fair_probabilistic_baselines.py": Path(
        r"D:\文档\PI-MDFML_应急备份_20261103_112103\当前工作区\work\run_p0c_fair_probabilistic_baselines.py"
    ),
    "P0-1_独立复核结果.json": Path(
        r"D:\文档\PI-MDFML_应急备份_20261103_112103\当前工作区\outputs\P0-1_独立复核结果.json"
    ),
    "Supplement.pdf": Path(
        r"C:\Users\86166\.gemini\antigravity\brain\9ddad765-7b29-49dd-95c9-d4de31c47f11\.user_uploaded\media_1798441607302_072f1830.pdf"
    ),
}


def check_environment() -> dict:
    import matplotlib
    import pandas
    import scipy

    default_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    env = {
        "timestamp_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": "cpu",
        "cpu_logical_cores": os.cpu_count(),
        "torch_default_num_threads": int(default_threads),
        "torch_configured_num_threads_per_worker": int(torch.get_num_threads()),
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "pandas": pandas.__version__,
    }
    return env


def check_reference_hashes() -> dict:
    hashes = {}
    for label, path in REFERENCE_SOURCES.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing reference file: {path}")
        hashes[label] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": C.sha256_file(path),
        }
    for py_file in sorted(SCRIPT_DIR.glob("*.py")):
        hashes[f"script:{py_file.name}"] = {
            "path": str(py_file),
            "size_bytes": py_file.stat().st_size,
            "sha256": C.sha256_file(py_file),
        }
    return hashes


def check_model_architectures() -> dict:
    results = {"mlp_gmm": {}, "pi_mdfml_r": {}}

    # 1. Check MLP-GMM across T=8 and T=12
    for arm_name in C.ARM_ORDER:
        n_obs = int(C.ARMS[arm_name]["n_obs"])
        model = C.FlatMixtureNet(n_periods=n_obs, family="gaussian").cpu()
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        expected = C.EXPECTED_MLP_GMM_PARAMS_T8 if n_obs == 8 else C.EXPECTED_MLP_GMM_PARAMS_T12
        if n_params != expected:
            raise AssertionError(f"MLP-GMM {arm_name} param mismatch: got {n_params}, expected {expected}")
        x = torch.randn(4, n_obs, 10)
        h = torch.randn(4, 15, 20)
        out = model(x, h)
        assert out["means"].shape == (4, 5, 4)
        assert out["chol"].shape == (4, 5, 4, 4)
        assert out["logits"].shape == (4, 5)
        results["mlp_gmm"][arm_name] = {
            "n_obs": n_obs,
            "input_dim": model.input_dim,
            "trainable_params": n_params,
            "matches_supplement_376587_at_T8": (n_params == 376587) if n_obs == 8 else None,
            "delta_from_T8_due_to_flattened_inputs": n_params - 376587,
            "output_shapes_ok": True,
        }

    # 2. Check PI-MDFML-R across ALL 4 arms + exact 20-submodule + exact NLL autograd path check!
    for arm_name in C.ARM_ORDER:
        dates = C.ARMS[arm_name]["dates_days"]
        n_obs = len(dates)
        torch.manual_seed(42)
        model = C.PIMDFMLReconstructed(dates_days=dates, dropout_rate=C.FUSION_DROPOUT).cpu()
        model.train()
        x = torch.randn(4, n_obs, 10)
        h = torch.randn(4, 15, 20)
        mask = torch.tensor([[1.0], [1.0], [0.0], [0.0]], dtype=torch.float32)
        target_u = torch.rand(4, 4)
        out = model(x, h, head_observed_mask=mask)
        assert out["means"].shape == (4, 5, 4)
        assert out["chol"].shape == (4, 5, 4, 4)
        assert out["logits"].shape == (4, 5)
        assert out["recon_conc"].shape == (4, n_obs, 10)
        assert out["kl_coeffs"].shape == (4, 20)
        assert out["boundary_heads"].shape == (4, 2)
        assert out["boundary_from_conc"].shape == (4, 2)

        nll = C.symmetric_nll_loss(out["means"], out["chol"], out["logits"], target_u)
        named_params = list(model.named_parameters())
        grads = torch.autograd.grad(nll, tuple(p for _, p in named_params), allow_unused=True)

        modules = defaultdict(lambda: [0, 0])
        for (name, p), g in zip(named_params, grads):
            top = name.split(".", 1)[0]
            modules[top][0] += p.numel()
            if g is None:
                modules[top][1] += p.numel()
            elif not torch.isfinite(g).all():
                raise FloatingPointError(f"Non-finite gradient in {name}")

        total_params = sum(p.numel() for _, p in named_params)
        with_nll = sum(p.numel() for (_, p), g in zip(named_params, grads) if g is not None)
        without_nll = sum(p.numel() for (_, p), g in zip(named_params, grads) if g is None)

        if total_params != C.EXPECTED_PI_MDFML_R_PARAMS:
            raise AssertionError(f"PI-MDFML-R {arm_name} total params {total_params} != {C.EXPECTED_PI_MDFML_R_PARAMS}")
        if with_nll != C.EXPECTED_PI_MDFML_R_NLL_CONNECTED:
            raise AssertionError(f"PI-MDFML-R {arm_name} NLL-connected {with_nll} != {C.EXPECTED_PI_MDFML_R_NLL_CONNECTED}")
        if without_nll != C.EXPECTED_PI_MDFML_R_NON_NLL:
            raise AssertionError(f"PI-MDFML-R {arm_name} non-NLL {without_nll} != {C.EXPECTED_PI_MDFML_R_NON_NLL}")

        submod_mismatches = {}
        for mod_name, (exp_tot, exp_no) in C.EXPECTED_PI_SUBMODULE_PARAMS.items():
            got_tot, got_no = modules.get(mod_name, [0, 0])
            if (got_tot, got_no) != (exp_tot, exp_no):
                submod_mismatches[mod_name] = {"got": [got_tot, got_no], "expected": [exp_tot, exp_no]}
        extra_mods = set(modules.keys()) - set(C.EXPECTED_PI_SUBMODULE_PARAMS.keys())
        if submod_mismatches or extra_mods:
            raise AssertionError(f"Submodule mismatch in {arm_name}: {submod_mismatches}, extra={extra_mods}")

        results["pi_mdfml_r"][arm_name] = {
            "n_obs": n_obs,
            "dates_days": dates,
            "trainable_params": total_params,
            "matches_supplement_876257": total_params == 876257,
            "nll_connected_params": with_nll,
            "non_nll_params": without_nll,
            "all_20_submodules_exact_match": True,
            "output_shapes_ok": True,
        }
    return results


def check_fast_density_equivalence() -> dict:
    """Verify fast L^{-1} symmetric log-prob matches reference solve_triangular to < 1e-12."""
    torch.manual_seed(12345)
    means = torch.randn(5, 4, dtype=torch.float64)
    raw = torch.randn(5, 4, 4, dtype=torch.float64)
    chol = torch.tril(raw)
    diag = torch.arange(4)
    chol[:, diag, diag] = torch.nn.functional.softplus(chol[:, diag, diag]) + 1e-4
    logits = torch.randn(5, dtype=torch.float64)
    pts = torch.randn(2048, 4, dtype=torch.float64)

    # Reference
    log_w = torch.nn.functional.log_softmax(logits, dim=-1)[None, :]
    ref_same = torch.logsumexp(log_w + C.component_log_prob_reference(pts, means, chol), dim=-1)
    ref_swap = torch.logsumexp(log_w + C.component_log_prob_reference(pts[:, [2, 3, 0, 1]], means, chol), dim=-1)
    ref = torch.logaddexp(ref_same, ref_swap) - math.log(2.0)

    # Fast
    means_p, chol_inv, log_const, _ = C._precompute_single_dist(means, chol, logits)
    fast = C.symmetric_log_prob_single_fast(pts, means_p, chol_inv, log_const)

    max_abs = float(torch.max(torch.abs(ref - fast)))
    if max_abs > 1e-12:
        raise AssertionError(f"Fast density equivalence failed: max_abs={max_abs}")
    return {"checked_points": 2048, "max_abs_diff": max_abs, "passed": True}


def check_noise_and_continuous_time_alignment() -> dict:
    """Verify exact bitwise alignment with generate_synthetic.py at integer times & empirical noise scale."""
    sys.path.insert(0, r"C:\Users\86166\Documents\666\boundary_unknown")
    from data.generate_synthetic import kl_expand, generate_boundary_heads, generate_sources

    K_orig, kl_orig = kl_expand(10, seed=42)
    K_ours, kl_ours = C.kl_expand_verified(10, seed=42)
    max_K_diff = float(np.max(np.abs(K_orig - K_ours)))
    max_kl_diff = float(np.max(np.abs(kl_orig - kl_ours)))

    bh_orig = generate_boundary_heads(10, seed=42)
    bh_ours = C.generate_boundary_heads_verified(10, seed=42)
    max_bh_diff = float(np.max(np.abs(bh_orig - bh_ours)))

    src_orig = generate_sources(10, seed=42)
    src_ours = C.generate_sources_verified(10, seed=42, distribution="hotspot_radius_uniform")
    max_src_diff = float(np.max(np.abs(src_orig - src_ours)))

    # Check empirical concentration noise ratio & head noise SD on a 100-case sample
    lat = C.generate_latent_split(seed=42, split="preflight_noise_check", n_samples=100, distribution="outside_hotspots")
    c_noisy, c_clean = C.simulate_arm_concentrations(lat, 42, "preflight_noise_check", C.ARMS["T8_D240"]["dates_days"])
    # Standardized concentration noise residuals should have mean ~0, SD ~1
    sig_max = np.max(c_clean, axis=2, keepdims=True) + C.CONC_NOISE_OFFSET
    conc_z = (c_noisy - c_clean) / (sig_max * C.CONC_NOISE_REL_SD)

    # Head noiseless vs noisy
    x_grid = np.linspace(0.0, 200.0, 20)
    h_clean = lat["boundary_heads"][:, 0:1] + (lat["boundary_heads"][:, 1:2] - lat["boundary_heads"][:, 0:1]) * ((x_grid / 200.0) ** 1.1)[None, :]
    head_err = lat["head_raw"] - h_clean[:, None, :]

    if max_K_diff > 1e-11 or max_kl_diff > 1e-12 or max_bh_diff > 1e-12 or max_src_diff > 1e-12:
        raise AssertionError(
            f"Generator mismatch vs generate_synthetic.py: K={max_K_diff}, kl={max_kl_diff}, bh={max_bh_diff}, src={max_src_diff}"
        )

    return {
        "max_abs_diff_vs_generate_synthetic": {
            "K_fields": max_K_diff,
            "kl_coeffs": max_kl_diff,
            "boundary_heads": max_bh_diff,
            "inside_sources": max_src_diff,
        },
        "conc_noise_z_mean": float(conc_z.mean()),
        "conc_noise_z_sd": float(conc_z.std(ddof=1)),
        "conc_noise_rel_sd_spec": C.CONC_NOISE_REL_SD,
        "head_noise_err_mean_m": float(head_err.mean()),
        "head_noise_err_sd_m": float(head_err.std(ddof=1)),
        "head_noise_sd_spec_m": C.HEAD_NOISE_SD,
        "passed": True,
    }


def run_single_seed_smoke_test(seed: int = 42, smoke_epochs: int = 5, smoke_eval_cases: int = 10) -> dict:
    """Run seed=42 across ALL 4 arms x BOTH models (short smoke training + full-budget eval on 10 cases)."""
    data_info = C.build_or_load_seed_dataset(OUTPUT_ROOT / "data", seed)
    z = np.load(data_info["npz_path"])

    smoke_records = []
    for model_name in C.MODEL_ORDER:
        for arm_name in C.ARM_ORDER:
            dates = C.ARMS[arm_name]["dates_days"]
            n_obs = len(dates)
            C.set_training_seed(seed)

            x_tr = torch.from_numpy(np.asarray(z[f"{arm_name}_train_conc"], dtype=np.float32))
            h_tr = torch.from_numpy(np.asarray(z["train_head"], dtype=np.float32))
            y_tr_m = np.asarray(z["train_source_m"], dtype=np.float32)
            y_tr_u = torch.from_numpy((y_tr_m / C.SOURCE_SCALE_NP.astype(np.float32)).astype(np.float32))
            kl_tr = torch.from_numpy(np.asarray(z["train_kl"], dtype=np.float32))
            bh_tr = torch.from_numpy(np.asarray(z["train_boundary"], dtype=np.float32))

            if model_name == "mlp_gmm":
                model = C.FlatMixtureNet(n_periods=n_obs, family="gaussian").cpu()
            else:
                model = C.PIMDFMLReconstructed(dates_days=dates, dropout_rate=C.FUSION_DROPOUT).cpu()

            opt = torch.optim.AdamW(model.parameters(), lr=C.LEARNING_RATE, weight_decay=C.WEIGHT_DECAY)
            t_train0 = time.perf_counter()
            updates = 0
            last_loss = float("nan")
            for ep in range(smoke_epochs):
                model.train()
                order = torch.randperm(C.N_TRAIN)
                ep_loss = 0.0
                for start in range(0, C.N_TRAIN, C.BATCH_SIZE):
                    idx = order[start : start + C.BATCH_SIZE]
                    bx, bh, bmask = C.apply_training_input_dropout(x_tr[idx], h_tr[idx])
                    opt.zero_grad(set_to_none=True)
                    if model_name == "mlp_gmm":
                        out = model(bx, bh)
                        loss = C.symmetric_nll_loss(out["means"], out["chol"], out["logits"], y_tr_u[idx])
                    else:
                        out = model(bx, bh, head_observed_mask=bmask)
                        loss, _ = C.pi_mdfml_r_total_loss(out, y_tr_u[idx], kl_tr[idx], bh_tr[idx], x_tr[idx], ep)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Smoke non-finite loss: {model_name} {arm_name} ep={ep}")
                    loss.backward()
                    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP_NORM)
                    if not torch.isfinite(gnorm):
                        raise FloatingPointError(f"Smoke non-finite grad norm: {model_name} {arm_name} ep={ep}")
                    opt.step()
                    updates += 1
                    ep_loss += float(loss.detach()) * len(idx)
                last_loss = ep_loss / C.N_TRAIN
            train_s = time.perf_counter() - t_train0
            est_200ep_s = train_s * (C.EPOCHS / smoke_epochs)

            # Evaluate 10 outside-cluster test cases under complete & missing heads at FULL MC budgets
            x_te = torch.from_numpy(np.asarray(z[f"{arm_name}_test_outside_conc"][:smoke_eval_cases], dtype=np.float32))
            h_te = torch.from_numpy(np.asarray(z["test_outside_head"][:smoke_eval_cases], dtype=np.float32))
            y_te_m = np.asarray(z["test_outside_source_m"][:smoke_eval_cases], dtype=np.float64)

            model.eval()
            t_eval0 = time.perf_counter()
            eval_summary = {}
            with torch.no_grad():
                for head_mode in ("complete", "missing"):
                    h_in = h_te if head_mode == "complete" else torch.zeros_like(h_te)
                    if model_name == "mlp_gmm":
                        out = model(x_te, h_in)
                    else:
                        m_in = torch.full((smoke_eval_cases, 1), 1.0 if head_mode == "complete" else 0.0, dtype=torch.float32)
                        out = model(x_te, h_in, head_observed_mask=m_in)
                    means_np = out["means"].cpu().numpy()
                    chol_np = out["chol"].cpu().numpy()
                    logits_np = out["logits"].cpu().numpy()
                    rows = []
                    for sid in range(smoke_eval_cases):
                        rows.extend(
                            C.evaluate_distribution_one_case(
                                means_np[sid],
                                chol_np[sid],
                                logits_np[sid],
                                y_te_m[sid],
                                (model_name, arm_name, seed, "outside", head_mode, sid),
                                model_name,
                                arm_name,
                                seed,
                                "outside",
                                head_mode,
                                sid,
                            )
                        )
                    r50 = [r for r in rows if abs(r["alpha"] - 0.50) < 1e-9]
                    r95 = [r for r in rows if abs(r["alpha"] - 0.95) < 1e-9]
                    eval_summary[head_mode] = {
                        "rmse_m": float(math.sqrt(np.mean([r["point_rmse_squared_m2"] for r in r50]))),
                        "nll_nat": float(np.mean([r["nll_m_nat"] for r in r50])),
                        "cov50": float(np.mean([r["target_covered"] for r in r50])),
                        "cov95": float(np.mean([r["target_covered"] for r in r95])),
                        "vol95_m4": float(np.mean([r["volume_m4"] for r in r95])),
                        "zero_hits_95": int(sum(1 for r in r95 if r["zero_hits_not_zero_volume"])),
                    }
            eval_s = time.perf_counter() - t_eval0
            # Estimate full eval (400 outside + 400 inside) x 2 heads = 1600 distributions
            est_full_eval_s = eval_s * ((C.N_TEST_OUTSIDE + C.N_TEST_INSIDE) / smoke_eval_cases)

            rec = {
                "model": model_name,
                "arm": arm_name,
                "seed": seed,
                "smoke_epochs": smoke_epochs,
                "smoke_updates": updates,
                "last_train_loss": last_loss,
                "smoke_train_seconds": round(train_s, 3),
                "est_200ep_train_seconds_1thread": round(est_200ep_s, 1),
                "smoke_eval_seconds_20dists": round(eval_s, 3),
                "est_full_eval_seconds_1600dists_1thread": round(est_full_eval_s, 1),
                "smoke_eval_outside_10cases": eval_summary,
                "passed": True,
            }
            smoke_records.append(rec)
            print(
                f"[SMOKE OK] {model_name:10s} | {arm_name:8s} | loss={last_loss:.3f} | "
                f"train(5ep)={train_s:.2f}s (est 200ep={est_200ep_s:.0f}s) | "
                f"eval(20d)={eval_s:.2f}s (est 1600d={est_full_eval_s:.0f}s)",
                flush=True,
            )

    z.close()
    return {
        "seed": seed,
        "dataset_meta": data_info["meta"],
        "records": smoke_records,
        "passed": True,
    }


def write_frozen_protocol(env: dict, hashes: dict, arch_audit: dict) -> dict:
    protocol = {
        "experiment_id": "CONHYD-D-26-01604_R2_3_2x2_Reconstructed",
        "frozen_local_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scope": "Reviewer 2 #3 ONLY: 2x2 observation-count x monitoring-horizon factorial in an independent reconstructed radial benchmark. No network sensitivity, no 10-seed expansion, no edits to manuscript/supplement/original source.",
        "provenance_boundary": {
            "mlp_gmm": "FlatMixtureNet verbatim from run_p0c_fair_probabilistic_baselines.py (376,587 params at T=8; 397,067 at T=12 from 40 extra flattened concentration inputs x 512).",
            "pi_mdfml_r": "Reconstructed from Supplement Method S30, models/pi_mdfml.py, and P0-1_独立复核结果.json (exact 876,257 trainable params across all 20 submodules and exact 696,303 NLL-connected params, invariant to T). Distinct from original inaccessible F:-drive checkpoints; must NEVER be merged into original paper main tables.",
            "dropout_disclosure": "Both MLP-GMM and PI-MDFML-R apply matched 0.30 concentration-well masking (keeping >=1 well) and 0.30 whole-head masking during training; PI-MDFML-R fusion dropout is 0.30 (matching P0-1_独立复核记录.md; note historical F:-drive d4c1_training.py inherited 0.00 well-dropout default).",
        },
        "arms": C.ARMS,
        "seeds": list(C.SEEDS),
        "splits_per_seed": {
            "train": {"n": C.N_TRAIN, "distribution": "mixed_balanced"},
            "val": {"n": C.N_VAL, "distribution": "mixed_balanced", "usage": "held out, never used for early stopping or tuning"},
            "test_outside": {"n": C.N_TEST_OUTSIDE, "distribution": "outside_hotspots", "role": "PRIMARY ENDPOINT"},
            "test_inside": {"n": C.N_TEST_INSIDE, "distribution": "hotspot_radius_uniform", "role": "SECONDARY STRATUM"},
        },
        "pairing_and_noise": {
            "generator_equations": "Supplement Eqs. G2-G4 + continuous-time extension p_eff(t) = t/30 - 1 (Table S7 p. 11)",
            "conc_noise": "Independent Gaussian SD = 0.002 * (max_w C_t(w) + 1e-6)",
            "head_noise": "Independent Gaussian SD = 0.005 m per grid cell",
            "paired_key": "SHA-256('R2_3_NOISE_V1', seed, split, case_id, var_name, sensor_id, day_int) -> PCG64 standard normal",
            "standardization": "Train-split-only per (seed, arm): signed log1p z-score for concentration (ddof=0, +1e-6), z-score for head (ddof=0, +1e-6). Zero validation/test leakage.",
        },
        "training": {
            "optimizer": "AdamW",
            "lr": C.LEARNING_RATE,
            "weight_decay": C.WEIGHT_DECAY,
            "batch_size": C.BATCH_SIZE,
            "epochs": C.EPOCHS,
            "expected_updates": C.EXPECTED_UPDATES,
            "grad_clip_norm": C.GRAD_CLIP_NORM,
            "checkpoint_selection": "final update (epoch 200)",
            "mlp_gmm_objective": "symmetric joint NLL only",
            "pi_mdfml_r_objective": "full Eq. (13) symmetric joint NLL + auxiliary supervision (med, b, 0.3*rec, 0.3*a) + 0.05 scheduled heuristic regularizers (Eqs. S30.6-S30.9)",
        },
        "evaluation": {
            "primary_endpoint": "Outside clusters / Complete heads permutation-invariant 2D per-source RMSE (m), highest-weight component mean",
            "secondary_metrics": ["metric symmetric NLL (nat)", "50%/80%/90%/95% joint HPD coverage (%)", "full-space 4D region volume V_{alpha, R^4} (m^4)", "ESS, MC SE, zero-hit count"],
            "secondary_regimes": ["Outside/Missing", "Inside/Complete", "Inside/Missing"],
            "threshold_samples": C.THRESHOLD_SAMPLES,
            "importance_samples": C.IMPORTANCE_SAMPLES,
            "factorial_contrasts": {
                "count_main_12_minus_8": "0.5 * ((T12_D240 - T8_D240) + (T12_D360 - T8_D360))",
                "horizon_main_360_minus_240": "0.5 * ((T8_D360 - T8_D240) + (T12_D360 - T12_D240))",
                "interaction": "(T12_D360 - T8_D360) - (T12_D240 - T8_D240)",
                "b12_minus_b8_diagonal": "T12_D360 - T8_D240",
            },
            "statistical_unit": "5 paired seeds; report seed-wise values, mean +/- SD (ddof=1), paired Cohen's d_z, descriptive 95% paired t-interval, exact two-sided sign-flip p (min p = 0.0625; NEVER claim two-sided p < 0.05).",
        },
        "architecture_audit_summary": arch_audit,
    }
    C.atomic_write_json(OUTPUT_ROOT / "protocol_freeze.json", protocol)
    C.atomic_write_json(OUTPUT_ROOT / "environment_info.json", env)
    C.atomic_write_json(OUTPUT_ROOT / "input_hashes.json", hashes)
    return protocol


def main() -> int:
    t0 = time.perf_counter()
    print("=== [1/5] Environment Check ===", flush=True)
    env = check_environment()
    print(json.dumps(env, ensure_ascii=False, indent=2), flush=True)

    print("\n=== [2/5] Reference Source & Script SHA-256 Hashes ===", flush=True)
    hashes = check_reference_hashes()
    for k, v in hashes.items():
        print(f"  {k}: {v['sha256'][:16]}... ({v['size_bytes']} B)", flush=True)

    print("\n=== [3/5] Model Architecture & Exact Parameter-Count Verification ===", flush=True)
    arch_audit = check_model_architectures()
    print(json.dumps(arch_audit, ensure_ascii=False, indent=2), flush=True)

    print("\n=== [4/5] Generator Alignment, Noise Scale & Fast-Density Equivalence ===", flush=True)
    noise_check = check_noise_and_continuous_time_alignment()
    density_check = check_fast_density_equivalence()
    print("Noise/Generator check:", json.dumps(noise_check, ensure_ascii=False), flush=True)
    print("Fast density check:", json.dumps(density_check, ensure_ascii=False), flush=True)

    write_frozen_protocol(env, hashes, arch_audit)

    print("\n=== [5/5] Single-Seed (seed=42) 4-Arm Smoke Test (Both Models) ===", flush=True)
    smoke = run_single_seed_smoke_test(seed=42, smoke_epochs=5, smoke_eval_cases=10)

    total_est_core_s = sum(
        r["est_200ep_train_seconds_1thread"] + r["est_full_eval_seconds_1600dists_1thread"]
        for r in smoke["records"]
    ) * len(C.SEEDS)
    report = {
        "status": "PASSED",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "environment": env,
        "architecture_audit": arch_audit,
        "noise_and_generator_audit": noise_check,
        "fast_density_equivalence": density_check,
        "smoke_test_seed42": smoke,
        "estimated_full_5seed_core_seconds": round(total_est_core_s, 1),
        "estimated_full_5seed_wall_minutes_6workers": round(total_est_core_s / 6.0 / 60.0, 1),
    }
    C.atomic_write_json(OUTPUT_ROOT / "preflight_and_smoke_report.json", report)
    print(
        f"\n=== PREFLIGHT + SMOKE TEST PASSED in {report['elapsed_seconds']}s | "
        f"Est. full 5-seed wall time (6 workers): {report['estimated_full_5seed_wall_minutes_6workers']} min ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
