# -*- coding: utf-8 -*-
"""Full 5-seed x 4-arm x 2-model runner for the reconstructed 2x2 benchmark.

Executes up to all 40 jobs (MLP-GMM & PI-MDFML-R x T8_D240/T8_D360/T12_D240/T12_D360 x 5 seeds)
using ProcessPoolExecutor with 1 CPU torch thread per worker for deterministic reproducibility.
All outputs stay strictly inside --out-dir (defaulting to the suite root directory).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
SUITE_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import r2_3_common as C


def _prepare_seed_worker(args_tuple: Tuple[str, int]) -> dict:
    out_dir_str, seed = args_tuple
    warnings.filterwarnings("ignore", category=UserWarning)
    info = C.build_or_load_seed_dataset(Path(out_dir_str) / "data", seed)
    return {
        "seed": seed,
        "npz_path": str(info["npz_path"]),
        "file_sha256": info["meta"]["file_sha256"],
        "generation_seconds": info["meta"]["generation_seconds"],
    }


def _train_and_eval_job(job: Tuple[str, str, str, int, int, Optional[int]]) -> dict:
    """Train one (model_name, arm_name, seed) and run probability evaluation inside out_dir."""
    warnings.filterwarnings("ignore", category=UserWarning)
    torch.set_num_threads(1)

    out_dir_str, model_name, arm_name, seed, epochs, eval_cases = job
    out_root = Path(out_dir_str)
    dates = C.ARMS[arm_name]["dates_days"]
    n_obs = len(dates)
    expected_updates = epochs * math.ceil(C.N_TRAIN / C.BATCH_SIZE)

    data_path = out_root / "data" / f"paired_2x2_seed_{seed}.npz"
    if not data_path.is_file():
        raise FileNotFoundError(f"Missing paired dataset: {data_path}")
    data_sha = C.sha256_file(data_path)

    ckpt_path = out_root / "checkpoints" / model_name / f"{arm_name}_seed_{seed}.pt"
    per_case_path = out_root / "per_case" / f"{model_name}_{arm_name}_seed_{seed}_per_case.csv"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    per_case_path.parent.mkdir(parents=True, exist_ok=True)

    if ckpt_path.is_file() and per_case_path.is_file():
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if (
            saved.get("status") == "completed"
            and saved.get("model") == model_name
            and saved.get("arm") == arm_name
            and int(saved.get("seed", -1)) == seed
            and int(saved.get("updates", -1)) == expected_updates
            and saved.get("data_sha256") == data_sha
        ):
            return {
                "model": model_name,
                "arm": arm_name,
                "seed": seed,
                "status": "reused_complete",
                "param_count": int(saved["parameter_count"]),
                "updates": int(saved["updates"]),
                "train_seconds": float(saved["train_seconds"]),
                "eval_seconds": 0.0,
                "checkpoint_sha256": C.sha256_file(ckpt_path),
                "per_case_sha256": C.sha256_file(per_case_path),
                "data_sha256": data_sha,
            }
        raise FileExistsError(f"Mismatched or incomplete artifact found; refusing to overwrite: {ckpt_path}")

    with np.load(data_path) as z:
        x_tr = torch.from_numpy(np.asarray(z[f"{arm_name}_train_conc"], dtype=np.float32))
        h_tr = torch.from_numpy(np.asarray(z["train_head"], dtype=np.float32))
        y_tr_m = np.asarray(z["train_source_m"], dtype=np.float32)
        y_tr_u = torch.from_numpy((y_tr_m / C.SOURCE_SCALE_NP.astype(np.float32)).astype(np.float32))
        kl_tr = torch.from_numpy(np.asarray(z["train_kl"], dtype=np.float32))
        bh_tr = torch.from_numpy(np.asarray(z["train_boundary"], dtype=np.float32))

        test_data = {}
        for stratum, sp_key in (("outside", "test_outside"), ("inside", "test_inside")):
            sl = slice(None, eval_cases) if eval_cases is not None else slice(None)
            test_data[stratum] = {
                "conc": torch.from_numpy(np.asarray(z[f"{arm_name}_{sp_key}_conc"][sl], dtype=np.float32)),
                "head": torch.from_numpy(np.asarray(z[f"{sp_key}_head"][sl], dtype=np.float32)),
                "source_m": np.asarray(z[f"{sp_key}_source_m"][sl], dtype=np.float64),
            }

    C.set_training_seed(seed)
    if model_name == "mlp_gmm":
        model = C.FlatMixtureNet(n_periods=n_obs, family="gaussian").cpu()
        expected_params = C.EXPECTED_MLP_GMM_PARAMS_T8 if n_obs == 8 else C.EXPECTED_MLP_GMM_PARAMS_T12
    elif model_name == "pi_mdfml_r":
        model = C.PIMDFMLReconstructed(dates_days=dates, dropout_rate=C.FUSION_DROPOUT).cpu()
        expected_params = C.EXPECTED_PI_MDFML_R_PARAMS
    else:
        raise ValueError(f"Unknown model: {model_name}")

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if param_count != expected_params:
        raise AssertionError(f"Param count mismatch for {model_name} {arm_name}: {param_count} != {expected_params}")

    if ckpt_path.is_file():
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if (
            saved.get("status") == "completed"
            and saved.get("model") == model_name
            and saved.get("arm") == arm_name
            and int(saved.get("seed", -1)) == seed
            and int(saved.get("updates", -1)) == expected_updates
            and saved.get("data_sha256") == data_sha
        ):
            model.load_state_dict(saved["model_state"], strict=True)
            train_seconds = float(saved["train_seconds"])
            updates = int(saved["updates"])
            final_train_loss = float(saved["history"][-1]["mean_train_loss"])
        else:
            raise FileExistsError(f"Corrupted checkpoint refused: {ckpt_path}")
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=C.LEARNING_RATE, weight_decay=C.WEIGHT_DECAY)
        history: List[dict] = []
        updates = 0
        t_tr0 = time.perf_counter()
        for ep in range(epochs):
            model.train()
            order = torch.randperm(C.N_TRAIN)
            ep_total = 0.0
            ep_prob = 0.0
            for start in range(0, C.N_TRAIN, C.BATCH_SIZE):
                idx = order[start : start + C.BATCH_SIZE]
                bx, bh, bmask = C.apply_training_input_dropout(x_tr[idx], h_tr[idx])
                optimizer.zero_grad(set_to_none=True)
                if model_name == "mlp_gmm":
                    out = model(bx, bh)
                    loss = C.symmetric_nll_loss(out["means"], out["chol"], out["logits"], y_tr_u[idx])
                    prob_val = float(loss.detach())
                else:
                    out = model(bx, bh, head_observed_mask=bmask)
                    loss, parts = C.pi_mdfml_r_total_loss(out, y_tr_u[idx], kl_tr[idx], bh_tr[idx], x_tr[idx], ep)
                    prob_val = parts["l_prob"]

                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss in {model_name} {arm_name} seed={seed} ep={ep+1}")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP_NORM)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"Non-finite grad_norm in {model_name} {arm_name} seed={seed} ep={ep+1}")
                optimizer.step()
                updates += 1
                bs = len(idx)
                ep_total += float(loss.detach()) * bs
                ep_prob += prob_val * bs
            history.append(
                {
                    "epoch": ep + 1,
                    "updates": updates,
                    "mean_train_loss": ep_total / C.N_TRAIN,
                    "mean_train_sym_nll_unit": ep_prob / C.N_TRAIN,
                }
            )
        train_seconds = time.perf_counter() - t_tr0
        if updates != expected_updates:
            raise RuntimeError(f"Expected {expected_updates} updates, got {updates}")
        final_train_loss = float(history[-1]["mean_train_loss"])

        payload = {
            "status": "completed",
            "model": model_name,
            "model_identity": (
                "MLP-GMM (FlatMixtureNet T=8 / input-extended T=12)"
                if model_name == "mlp_gmm"
                else "PI-MDFML-R (reconstructed from Supplement Method S30; NOT historical checkpoint)"
            ),
            "arm": arm_name,
            "dates_days": list(dates),
            "n_obs": n_obs,
            "horizon_days": int(C.ARMS[arm_name]["horizon_days"]),
            "seed": seed,
            "epochs": epochs,
            "updates": updates,
            "parameter_count": param_count,
            "train_seconds": train_seconds,
            "data_sha256": data_sha,
            "config": {
                "epochs": epochs,
                "batch_size": C.BATCH_SIZE,
                "lr": C.LEARNING_RATE,
                "weight_decay": C.WEIGHT_DECAY,
                "grad_clip": C.GRAD_CLIP_NORM,
                "conc_dropout": C.CONCENTRATION_DROPOUT,
                "head_dropout": C.HEAD_DROPOUT,
                "fusion_dropout": C.FUSION_DROPOUT if model_name == "pi_mdfml_r" else None,
            },
            "model_state": model.state_dict(),
            "history": history,
        }
        tmp_pt = ckpt_path.with_name(ckpt_path.stem + f".{os.getpid()}.tmp.pt")
        torch.save(payload, tmp_pt)
        os.replace(tmp_pt, ckpt_path)

    model.eval()
    t_ev0 = time.perf_counter()
    all_rows: List[dict] = []
    with torch.no_grad():
        for stratum in ("outside", "inside"):
            xc = test_data[stratum]["conc"]
            xh = test_data[stratum]["head"]
            ym = test_data[stratum]["source_m"]
            n_cases = len(ym)
            for head_mode in ("complete", "missing"):
                h_in = xh if head_mode == "complete" else torch.zeros_like(xh)
                means_list, chol_list, logits_list = [], [], []
                for start in range(0, n_cases, 128):
                    xb = xc[start : start + 128]
                    hb = h_in[start : start + 128]
                    if model_name == "mlp_gmm":
                        out = model(xb, hb)
                    else:
                        mb = torch.full(
                            (len(xb), 1), 1.0 if head_mode == "complete" else 0.0, dtype=torch.float32
                        )
                        out = model(xb, hb, head_observed_mask=mb)
                    means_list.append(out["means"].cpu().numpy())
                    chol_list.append(out["chol"].cpu().numpy())
                    logits_list.append(out["logits"].cpu().numpy())

                means_all = np.concatenate(means_list, axis=0)
                chol_all = np.concatenate(chol_list, axis=0)
                logits_all = np.concatenate(logits_list, axis=0)

                for sid in range(n_cases):
                    all_rows.extend(
                        C.evaluate_distribution_one_case(
                            means_all[sid],
                            chol_all[sid],
                            logits_all[sid],
                            ym[sid],
                            (model_name, arm_name, seed, stratum, head_mode, sid),
                            model_name,
                            arm_name,
                            seed,
                            stratum,
                            head_mode,
                            sid,
                        )
                    )
    eval_seconds = time.perf_counter() - t_ev0
    C.atomic_write_csv(per_case_path, all_rows)

    oc50 = [
        r
        for r in all_rows
        if r["spatial_stratum"] == "outside" and r["head_mode"] == "complete" and abs(r["alpha"] - 0.50) < 1e-9
    ]
    oc95 = [
        r
        for r in all_rows
        if r["spatial_stratum"] == "outside" and r["head_mode"] == "complete" and abs(r["alpha"] - 0.95) < 1e-9
    ]
    primary_rmse = float(math.sqrt(np.mean([r["point_rmse_squared_m2"] for r in oc50])))
    primary_nll = float(np.mean([r["nll_m_nat"] for r in oc50]))
    primary_c50 = float(np.mean([r["target_covered"] for r in oc50])) * 100.0
    primary_c95 = float(np.mean([r["target_covered"] for r in oc95])) * 100.0
    primary_v95_1e8 = float(np.mean([r["volume_m4"] for r in oc95])) / 1e8

    return {
        "model": model_name,
        "arm": arm_name,
        "seed": seed,
        "status": "completed",
        "param_count": param_count,
        "epochs": epochs,
        "updates": updates,
        "eval_cases_per_stratum": len(test_data["outside"]["source_m"]),
        "final_train_loss": round(final_train_loss, 4),
        "train_seconds": round(train_seconds, 2),
        "eval_seconds": round(eval_seconds, 2),
        "primary_outside_complete": {
            "rmse_m": round(primary_rmse, 3),
            "nll_nat": round(primary_nll, 4),
            "cov50_pct": round(primary_c50, 2),
            "cov95_pct": round(primary_c95, 2),
            "vol95_1e8_m4": round(primary_v95_1e8, 4),
        },
        "rows_written": len(all_rows),
        "checkpoint_sha256": C.sha256_file(ckpt_path),
        "per_case_sha256": C.sha256_file(per_case_path),
        "data_sha256": data_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reconstructed 2x2 observation-schedule benchmark")
    parser.add_argument("--out-dir", type=Path, default=SUITE_ROOT, help="Output directory for data, checkpoints, per_case CSVs, and run_manifest.json")
    parser.add_argument("--workers", type=int, default=6, help="Parallel CPU worker processes (1 torch thread/worker)")
    parser.add_argument("--models", nargs="+", choices=C.MODEL_ORDER, default=list(C.MODEL_ORDER))
    parser.add_argument("--arms", nargs="+", choices=C.ARM_ORDER, default=list(C.ARM_ORDER))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS))
    parser.add_argument("--epochs", type=int, default=C.EPOCHS, help=f"Training epochs per run (frozen protocol default: {C.EPOCHS})")
    parser.add_argument("--eval-cases", type=int, default=None, help="Optional subset of test cases per stratum for fast smoke tests (default: full 400 outside + 400 inside)")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    is_full_protocol = (
        set(args.models) == set(C.MODEL_ORDER)
        and set(args.arms) == set(C.ARM_ORDER)
        and list(args.seeds) == list(C.SEEDS)
        and args.epochs == C.EPOCHS
        and args.eval_cases is None
    )
    run_mode = "full_protocol" if is_full_protocol else "smoke_subset"

    t_all = time.perf_counter()
    print(f"=== [Stage 1/2] Preparing paired 4-arm datasets in {out_dir} (mode={run_mode}, seeds={args.seeds}) ===", flush=True)
    data_records = []
    if args.workers <= 1 or len(args.seeds) == 1:
        for s in args.seeds:
            rec = _prepare_seed_worker((str(out_dir), s))
            data_records.append(rec)
            print(
                f"  [DATA OK] seed={rec['seed']} | sha256={rec['file_sha256'][:16]}... | gen={rec['generation_seconds']}s",
                flush=True,
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(args.seeds))) as ex:
            futs = {ex.submit(_prepare_seed_worker, (str(out_dir), s)): s for s in args.seeds}
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                data_records.append(rec)
                print(
                    f"  [DATA OK] seed={rec['seed']} | sha256={rec['file_sha256'][:16]}... | gen={rec['generation_seconds']}s",
                    flush=True,
                )
    data_records.sort(key=lambda r: r["seed"])

    jobs: List[Tuple[str, str, str, int, int, Optional[int]]] = []
    ordered_models = [m for m in ("pi_mdfml_r", "mlp_gmm") if m in args.models]
    ordered_arms = [a for a in ("T12_D360", "T12_D240", "T8_D360", "T8_D240") if a in args.arms]
    for m in ordered_models:
        for a in ordered_arms:
            for s in args.seeds:
                jobs.append((str(out_dir), m, a, s, args.epochs, args.eval_cases))

    print(f"\n=== [Stage 2/2] Running {len(jobs)} jobs (epochs={args.epochs}, eval_cases={args.eval_cases or 'ALL(400)'}, workers={args.workers}) ===", flush=True)
    results = []
    failures = []
    done = 0
    if args.workers <= 1:
        for j in jobs:
            done += 1
            try:
                rec = _train_and_eval_job(j)
                results.append(rec)
                oc = rec.get("primary_outside_complete", {})
                print(
                    f"  [{done:2d}/{len(jobs)}] [OK] {rec['model']:10s} | {rec['arm']:8s} | seed={rec['seed']:4d} | "
                    f"train={rec['train_seconds']:6.1f}s eval={rec['eval_seconds']:5.1f}s | "
                    f"Out/Comp RMSE={oc.get('rmse_m','-')}m NLL={oc.get('nll_nat','-')} "
                    f"C50={oc.get('cov50_pct','-')}% C95={oc.get('cov95_pct','-')}%",
                    flush=True,
                )
            except Exception as err:
                failures.append({"job": list(j[1:]), "error": f"{type(err).__name__}: {err}"})
                print(f"  [{done:2d}/{len(jobs)}] [FAIL] {j[1:]}: {type(err).__name__}: {err}", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_train_and_eval_job, j): j for j in jobs}
            for fut in concurrent.futures.as_completed(futs):
                job = futs[fut]
                done += 1
                try:
                    rec = fut.result()
                    results.append(rec)
                    oc = rec.get("primary_outside_complete", {})
                    print(
                        f"  [{done:2d}/{len(jobs)}] [OK] {rec['model']:10s} | {rec['arm']:8s} | seed={rec['seed']:4d} | "
                        f"train={rec['train_seconds']:6.1f}s eval={rec['eval_seconds']:5.1f}s | "
                        f"Out/Comp RMSE={oc.get('rmse_m','-')}m NLL={oc.get('nll_nat','-')} "
                        f"C50={oc.get('cov50_pct','-')}% C95={oc.get('cov95_pct','-')}%",
                        flush=True,
                    )
                except Exception as err:
                    failures.append({"job": list(job[1:]), "error": f"{type(err).__name__}: {err}"})
                    print(f"  [{done:2d}/{len(jobs)}] [FAIL] {job[1:]}: {type(err).__name__}: {err}", flush=True)

    results.sort(key=lambda r: (C.MODEL_ORDER.index(r["model"]), C.ARM_ORDER.index(r["arm"]), r["seed"]))
    manifest = {
        "status": "completed" if not failures else "failed",
        "run_mode": run_mode,
        "out_dir": str(out_dir),
        "epochs": args.epochs,
        "eval_cases_per_stratum": args.eval_cases if args.eval_cases is not None else C.N_TEST_OUTSIDE,
        "completed_local_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "workers": args.workers,
        "torch_threads_per_worker": 1,
        "datasets": data_records,
        "jobs_completed": len(results),
        "jobs_failed": len(failures),
        "failures": failures,
        "records": results,
    }
    C.atomic_write_json(out_dir / "summaries" / "run_manifest.json", manifest)
    print(
        f"\n=== RUN FINISHED ({run_mode}): status={manifest['status']} | ok={len(results)}/{len(jobs)} | "
        f"wall={manifest['total_wall_seconds']/60.0:.2f} min ===",
        flush=True,
    )
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
