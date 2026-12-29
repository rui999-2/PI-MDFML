# -*- coding: utf-8 -*-
"""Standalone preflight verification + single-seed 4-arm smoke test for the
reconstructed 2x2 observation-schedule sensitivity suite (Supplementary Section S7).

Public standalone mode (default) requires ZERO author-local paths or external drives:
1. Environment & single-thread CPU verification
2. Public suite script & metadata SHA-256 hashes (author-local historical file checks
   explicitly recorded as NOT_RUN unless --check-historical-refs is requested)
3. Exact architecture, output-shape, 20-submodule, and autograd NLL-path parameter checks:
   - MLP-GMM: 376,587 at T=8; 397,067 at T=12
   - PI-MDFML-R: 876,257 total (696,303 NLL-connected / 179,954 non-NLL) invariant to T
4. Fast L^{-1} symmetric log-density equivalence (< 1e-12 vs solve_triangular)
5. Self-contained generator finiteness, empirical noise-scale check, and shared-date
   bitwise pairing check across schedules (historical generate_synthetic.py comparison
   explicitly recorded as NOT_RUN unless --check-historical-refs is requested)
6. Single-seed 4-arm x 2-model smoke training & evaluation written strictly to --out-dir.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
SUITE_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import r2_3_common as C


def check_environment() -> dict:
    import matplotlib
    import pandas
    import scipy

    default_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    return {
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


def check_public_and_historical_hashes(
    check_historical_refs: bool = False,
    historical_ref_json: Optional[Path] = None,
) -> dict:
    """Hash all public suite scripts/metadata; keep optional historical reference check strictly separated."""
    public_hashes: Dict[str, dict] = {}
    for py_file in sorted(SCRIPT_DIR.glob("*.py")):
        public_hashes[f"script:{py_file.name}"] = {
            "path": py_file.name,
            "size_bytes": py_file.stat().st_size,
            "sha256": C.sha256_file(py_file),
        }
    meta_dir = SUITE_ROOT / "metadata"
    if meta_dir.is_dir():
        for jf in sorted(meta_dir.glob("*.json")):
            public_hashes[f"archived_metadata:{jf.name}"] = {
                "path": f"metadata/{jf.name}",
                "size_bytes": jf.stat().st_size,
                "sha256": C.sha256_file(jf),
            }

    if not check_historical_refs:
        historical_block: dict = {
            "status": "NOT_RUN",
            "reason": (
                "Standalone public execution mode: author-local historical files are not "
                "bundled in the public release. See archived metadata/input_hashes.json "
                "for the original author-side SHA-256 record."
            ),
            "files": {},
        }
    else:
        if historical_ref_json is None or not historical_ref_json.is_file():
            raise FileNotFoundError(
                "--check-historical-refs requires --historical-ref-json pointing to a JSON "
                "mapping {label: absolute_or_relative_path}."
            )
        ref_map = json.loads(historical_ref_json.read_text(encoding="utf-8"))
        hist_files = {}
        missing = []
        for label, raw_p in ref_map.items():
            p = Path(raw_p)
            if not p.is_file():
                missing.append(f"{label}: {p}")
            else:
                hist_files[label] = {
                    "path": str(p),
                    "size_bytes": p.stat().st_size,
                    "sha256": C.sha256_file(p),
                }
        if missing:
            raise FileNotFoundError("Missing historical reference files:\n  " + "\n  ".join(missing))
        historical_block = {"status": "PASSED", "files": hist_files}

    return {
        "public_suite_hashes": public_hashes,
        "historical_reference_hashes": historical_block,
    }


def check_model_architectures() -> dict:
    results = {"mlp_gmm": {}, "pi_mdfml_r": {}}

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

    log_w = torch.nn.functional.log_softmax(logits, dim=-1)[None, :]
    ref_same = torch.logsumexp(log_w + C.component_log_prob_reference(pts, means, chol), dim=-1)
    ref_swap = torch.logsumexp(log_w + C.component_log_prob_reference(pts[:, [2, 3, 0, 1]], means, chol), dim=-1)
    ref = torch.logaddexp(ref_same, ref_swap) - math.log(2.0)

    means_p, chol_inv, log_const, _ = C._precompute_single_dist(means, chol, logits)
    fast = C.symmetric_log_prob_single_fast(pts, means_p, chol_inv, log_const)

    max_abs = float(torch.max(torch.abs(ref - fast)))
    if max_abs > 1e-12:
        raise AssertionError(f"Fast density equivalence failed: max_abs={max_abs}")
    return {"checked_points": 2048, "max_abs_diff": max_abs, "passed": True}


def check_noise_and_shared_date_pairing(
    seed: int = 42,
    historical_repo_dir: Optional[Path] = None,
) -> dict:
    """Standalone empirical noise-scale & bitwise shared-date pairing check; optional historical diff."""
    lat = C.generate_latent_split(seed=seed, split="preflight_noise_check", n_samples=100, distribution="outside_hotspots")
    arms_noisy = {}
    arms_clean = {}
    for arm_name in C.ARM_ORDER:
        cn, cc = C.simulate_arm_concentrations(lat, seed, "preflight_noise_check", C.ARMS[arm_name]["dates_days"])
        if not (np.isfinite(cn).all() and np.isfinite(cc).all()):
            raise FloatingPointError(f"Non-finite concentration in {arm_name}")
        arms_noisy[arm_name] = cn
        arms_clean[arm_name] = cc

    # Empirical concentration noise standardization check on T8_D240
    c_noisy, c_clean = arms_noisy["T8_D240"], arms_clean["T8_D240"]
    sig_max = np.max(c_clean, axis=2, keepdims=True) + C.CONC_NOISE_OFFSET
    conc_z = (c_noisy - c_clean) / (sig_max * C.CONC_NOISE_REL_SD)

    # Empirical head noise check
    x_grid = np.linspace(0.0, 200.0, 20)
    h_clean = lat["boundary_heads"][:, 0:1] + (lat["boundary_heads"][:, 1:2] - lat["boundary_heads"][:, 0:1]) * ((x_grid / 200.0) ** 1.1)[None, :]
    head_err = lat["head_raw"] - h_clean[:, None, :]

    # Bitwise equality across ALL shared dates between pairs of schedules
    shared_date_max_diff: Dict[str, float] = {}
    arm_list = list(C.ARM_ORDER)
    for i in range(len(arm_list)):
        for j in range(i + 1, len(arm_list)):
            a1, a2 = arm_list[i], arm_list[j]
            d1 = C.ARMS[a1]["dates_days"]
            d2 = C.ARMS[a2]["dates_days"]
            common = sorted(set(d1) & set(d2))
            if not common:
                continue
            diffs = [
                float(np.max(np.abs(arms_noisy[a1][:, d1.index(d), :] - arms_noisy[a2][:, d2.index(d), :])))
                for d in common
            ]
            mx = max(diffs)
            shared_date_max_diff[f"{a1}_vs_{a2}_days_{common}"] = mx
            if mx != 0.0:
                raise AssertionError(f"Shared-date paired noise mismatch {a1} vs {a2}: max_abs={mx}")

    # Optional historical generate_synthetic.py comparison (NEVER fake PASS when absent!)
    if historical_repo_dir is None:
        hist_align: dict = {
            "status": "NOT_RUN",
            "reason": (
                "Standalone public mode: historical boundary_unknown/data/generate_synthetic.py "
                "is not bundled; pass --historical-repo-dir to run local reference comparison. "
                "See archived metadata/preflight_and_smoke_report.json for the frozen author-side check."
            ),
        }
    else:
        if not historical_repo_dir.is_dir():
            raise FileNotFoundError(f"Historical repo directory not found: {historical_repo_dir}")
        sys.path.insert(0, str(historical_repo_dir))
        from data.generate_synthetic import kl_expand, generate_boundary_heads, generate_sources

        K_orig, kl_orig = kl_expand(10, seed=42)
        K_ours, kl_ours = C.kl_expand_verified(10, seed=42)
        bh_orig = generate_boundary_heads(10, seed=42)
        bh_ours = C.generate_boundary_heads_verified(10, seed=42)
        src_orig = generate_sources(10, seed=42)
        src_ours = C.generate_sources_verified(10, seed=42, distribution="hotspot_radius_uniform")
        diffs_hist = {
            "K_fields": float(np.max(np.abs(K_orig - K_ours))),
            "kl_coeffs": float(np.max(np.abs(kl_orig - kl_ours))),
            "boundary_heads": float(np.max(np.abs(bh_orig - bh_ours))),
            "inside_sources": float(np.max(np.abs(src_orig - src_ours))),
        }
        if diffs_hist["K_fields"] > 1e-11 or diffs_hist["kl_coeffs"] > 1e-12 or diffs_hist["boundary_heads"] > 1e-12 or diffs_hist["inside_sources"] > 1e-12:
            raise AssertionError(f"Historical generator mismatch: {diffs_hist}")
        hist_align = {"status": "PASSED", "max_abs_diff_vs_generate_synthetic": diffs_hist}

    return {
        "standalone_noise_and_pairing_status": "PASSED",
        "conc_noise_z_mean": float(conc_z.mean()),
        "conc_noise_z_sd": float(conc_z.std(ddof=1)),
        "conc_noise_rel_sd_spec": C.CONC_NOISE_REL_SD,
        "head_noise_err_mean_m": float(head_err.mean()),
        "head_noise_err_sd_m": float(head_err.std(ddof=1)),
        "head_noise_sd_spec_m": C.HEAD_NOISE_SD,
        "shared_date_bitwise_max_abs_diff": shared_date_max_diff,
        "historical_generate_synthetic_alignment": hist_align,
    }


def run_single_seed_smoke_test(
    out_dir: Path,
    seed: int = 42,
    smoke_epochs: int = 5,
    smoke_eval_cases: int = 10,
) -> dict:
    """Run one seed across all 4 arms x both models (mini smoke training + evaluation) inside out_dir."""
    data_info = C.build_or_load_seed_dataset(out_dir / "data", seed)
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
                "smoke_eval_seconds": round(eval_s, 3),
                "est_full_eval_seconds_1600dists_1thread": round(est_full_eval_s, 1),
                "smoke_eval_outside": eval_summary,
                "passed": True,
            }
            smoke_records.append(rec)
            print(
                f"[SMOKE OK] {model_name:10s} | {arm_name:8s} | loss={last_loss:.3f} | "
                f"train({smoke_epochs}ep)={train_s:.2f}s (est 200ep={est_200ep_s:.0f}s) | "
                f"eval({2*smoke_eval_cases}d)={eval_s:.2f}s",
                flush=True,
            )

    z.close()
    return {
        "mode": "smoke_test_subset",
        "seed": seed,
        "smoke_epochs": smoke_epochs,
        "smoke_eval_cases": smoke_eval_cases,
        "dataset_meta": data_info["meta"],
        "records": smoke_records,
        "passed": True,
    }


def write_frozen_protocol(out_dir: Path, env: dict, hashes: dict, arch_audit: dict) -> dict:
    protocol = {
        "experiment_id": "CONHYD-D-26-01604_R2_3_2x2_Reconstructed",
        "frozen_local_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scope": "Independent reconstructed 2x2 observation-count x monitoring-horizon radial benchmark (Supplementary Section S7).",
        "provenance_boundary": {
            "mlp_gmm": "FlatMixtureNet (376,587 params at T=8; 397,067 at T=12 from 40 extra flattened concentration inputs x 512).",
            "pi_mdfml_r": "Reconstructed from Supplementary Method S30 (876,257 trainable params across 20 submodules; 696,303 NLL-connected params, invariant to T). Distinct from historical inaccessible checkpoints; never merged into original primary tables.",
        },
        "arms": C.ARMS,
        "seeds": list(C.SEEDS),
        "splits_per_seed": {
            "train": {"n": C.N_TRAIN, "distribution": "mixed_balanced"},
            "val": {"n": C.N_VAL, "distribution": "mixed_balanced", "usage": "held out, never used for early stopping or tuning"},
            "test_outside": {"n": C.N_TEST_OUTSIDE, "distribution": "outside_hotspots", "role": "PRIMARY ENDPOINT"},
            "test_inside": {"n": C.N_TEST_INSIDE, "distribution": "hotspot_radius_uniform", "role": "SECONDARY STRATUM"},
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
        },
        "evaluation": {
            "primary_endpoint": "Outside clusters / Complete heads permutation-invariant 2D per-source RMSE (m), highest-weight component mean",
            "threshold_samples": C.THRESHOLD_SAMPLES,
            "importance_samples": C.IMPORTANCE_SAMPLES,
            "statistical_unit": "5 paired seeds; exact two-sided sign-flip min p = 0.0625 (> 0.05).",
        },
        "architecture_audit_summary": arch_audit,
    }
    C.atomic_write_json(out_dir / "protocol_freeze.json", protocol)
    C.atomic_write_json(out_dir / "environment_info.json", env)
    C.atomic_write_json(out_dir / "input_hashes.json", hashes)
    return protocol


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone preflight verification and single-seed smoke test for the reconstructed 2x2 suite")
    parser.add_argument("--out-dir", type=Path, default=SUITE_ROOT, help="Output directory for generated dataset, protocol files, and smoke report")
    parser.add_argument("--seed", type=int, default=42, help="Seed for single-seed smoke test (default: 42)")
    parser.add_argument("--smoke-epochs", type=int, default=5, help="Epochs per arm/model for smoke test (default: 5; full protocol uses 200)")
    parser.add_argument("--smoke-eval-cases", type=int, default=10, help="Outside-cluster cases evaluated in smoke test (default: 10; full protocol uses 400)")
    parser.add_argument("--check-historical-refs", action="store_true", help="Opt-in author-side check against external historical reference files (requires --historical-ref-json)")
    parser.add_argument("--historical-ref-json", type=Path, default=None, help="JSON map of external historical reference file paths (author-side only)")
    parser.add_argument("--historical-repo-dir", type=Path, default=None, help="Optional author-side path containing data/generate_synthetic.py for historical comparison")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"=== [1/5] Environment Check (out_dir={out_dir}) ===", flush=True)
    env = check_environment()
    print(json.dumps(env, ensure_ascii=False, indent=2), flush=True)

    print("\n=== [2/5] Public Suite SHA-256 Hashes (Historical Check Separated) ===", flush=True)
    hashes = check_public_and_historical_hashes(
        check_historical_refs=args.check_historical_refs,
        historical_ref_json=args.historical_ref_json,
    )
    print(f"  Public suite files hashed: {len(hashes['public_suite_hashes'])}", flush=True)
    print(f"  Historical reference hash check: {hashes['historical_reference_hashes']['status']}", flush=True)

    print("\n=== [3/5] Model Architecture & Exact Parameter-Count Verification ===", flush=True)
    arch_audit = check_model_architectures()
    print(
        f"  MLP-GMM T8={arch_audit['mlp_gmm']['T8_D240']['trainable_params']} / "
        f"T12={arch_audit['mlp_gmm']['T12_D360']['trainable_params']} | "
        f"PI-MDFML-R={arch_audit['pi_mdfml_r']['T8_D240']['trainable_params']} "
        f"(20/20 submodules exact match across all 4 schedules)",
        flush=True,
    )

    print("\n=== [4/5] Standalone Noise-Scale, Shared-Date Pairing & Fast-Density Equivalence ===", flush=True)
    noise_check = check_noise_and_shared_date_pairing(seed=args.seed, historical_repo_dir=args.historical_repo_dir)
    density_check = check_fast_density_equivalence()
    print(
        f"  Standalone noise/pairing: {noise_check['standalone_noise_and_pairing_status']} | "
        f"Historical generate_synthetic comparison: {noise_check['historical_generate_synthetic_alignment']['status']} | "
        f"Fast density max_abs_diff={density_check['max_abs_diff']:.2e}",
        flush=True,
    )

    write_frozen_protocol(out_dir, env, hashes, arch_audit)

    print(
        f"\n=== [5/5] Single-Seed Smoke Test (seed={args.seed}, epochs={args.smoke_epochs}, eval_cases={args.smoke_eval_cases}) ===",
        flush=True,
    )
    smoke = run_single_seed_smoke_test(
        out_dir=out_dir,
        seed=args.seed,
        smoke_epochs=args.smoke_epochs,
        smoke_eval_cases=args.smoke_eval_cases,
    )

    total_est_core_s = sum(
        r["est_200ep_train_seconds_1thread"] + r["est_full_eval_seconds_1600dists_1thread"]
        for r in smoke["records"]
    ) * len(C.SEEDS)
    report = {
        "status": "PASSED_STANDALONE_PREFLIGHT_AND_SMOKE",
        "historical_checks_status": {
            "historical_reference_hashes": hashes["historical_reference_hashes"]["status"],
            "historical_generate_synthetic_alignment": noise_check["historical_generate_synthetic_alignment"]["status"],
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "out_dir": str(out_dir),
        "environment": env,
        "architecture_audit": arch_audit,
        "noise_and_pairing_audit": noise_check,
        "fast_density_equivalence": density_check,
        "smoke_test": smoke,
        "estimated_full_5seed_core_seconds": round(total_est_core_s, 1),
        "estimated_full_5seed_wall_minutes_6workers": round(total_est_core_s / 6.0 / 60.0, 1),
    }
    C.atomic_write_json(out_dir / "preflight_and_smoke_report.json", report)
    print(
        f"\n=== STANDALONE PREFLIGHT + SMOKE TEST PASSED in {report['elapsed_seconds']}s | "
        f"Historical checks: {report['historical_checks_status']} ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
