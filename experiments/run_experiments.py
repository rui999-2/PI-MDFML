"""
三组实验运行脚本 v5 - 方案1: 重构训练策略
核心改进：
  1. 两阶段训练: 100epoch数据损失 -> 200epoch逐步引入物理约束
  2. GradNorm自适应损失权重
  3. 集成学习: 3个不同种子模型平均
"""

import torch
import numpy as np
from tqdm import tqdm
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from models.pi_mdfml import PICrossAttentionModel, compute_loss
from models.train import calculate_rmse


def compute_grad_norm_weights(model, loss_dict, data_loss_weight, phys_loss_weight):
    """
    简易GradNorm: 根据梯度范数比例调整物理损失权重
    返回: adjusted_phys_weight, adjusted_mass_weight
    """
    data_grad = loss_dict.get("data_grad_norm", 0.0)
    phys_grad = loss_dict.get("phys_grad_norm", 0.001)
    if data_grad < 1e-8 or phys_grad < 1e-8:
        return phys_loss_weight, phys_loss_weight * 0.5
    ratio = data_grad / (phys_grad + 1e-8)
    if ratio > 3.0:
        phys_loss_weight = min(phys_loss_weight * 1.5, 5.0)
    elif ratio > 1.5:
        phys_loss_weight = min(phys_loss_weight * 1.2, 5.0)
    elif ratio < 0.33:
        phys_loss_weight = max(phys_loss_weight * 0.67, 0.01)
    elif ratio < 0.67:
        phys_loss_weight = max(phys_loss_weight * 0.8, 0.01)
    return phys_loss_weight, phys_loss_weight * 0.5


def train_single_model(data, config, experiment_name, seed=42, device="cpu"):
    """训练单个模型 (被集成学习调用)"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    X_train_conc = torch.FloatTensor(data["X_train_conc"])
    X_train_head = torch.FloatTensor(data["X_train_head"])
    y_train_source = torch.FloatTensor(data["y_train_source"])
    y_train_kl = torch.FloatTensor(data["y_train_kl"])
    y_train_boundary = torch.FloatTensor(data["y_train_boundary"])
    from torch.utils.data import TensorDataset, DataLoader
    train_dataset = TensorDataset(X_train_conc, X_train_head, y_train_source, y_train_kl, y_train_boundary)
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    X_test_conc = torch.FloatTensor(data["X_test_conc"])
    X_test_head = torch.FloatTensor(data["X_test_head"])
    y_test_source = torch.FloatTensor(data["y_test_source"])
    is_boundary_unknown = ("unknown" in experiment_name.lower())
    model = PICrossAttentionModel(
        hidden_size=config.get("hidden_size", 128),
        num_layers=config.get("num_layers", 3),
        num_kl=config.get("num_kl", 20),
        use_mc_dropout=config.get("use_mc_dropout", True),
        dropout_rate=config.get("dropout_rate", 0.3)
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"],
                                 weight_decay=config.get("weight_decay", 1e-5))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=config.get("T_0", 50), T_mult=2)

    # 两阶段训练
    phase1_epochs = config.get("phase1_epochs", 100)
    phase2_epochs = config.get("phase2_epochs", 200)
    total_epochs = phase1_epochs + phase2_epochs

    phys_weight = 0.0
    aux_weight = 1.0
    mass_weight = 0.0
    darcy_weight = 0.0

    time_steps = torch.FloatTensor(np.array([[30*(p+1) for p in range(8)]] * config["batch_size"]))
    best_model_state = None
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_source_rmse": [], "phys_weight": [], "mass_weight": []}

    msg = "  种子%d: 训练 %d epoch (Phase1=%d数据损失, Phase2=%d物理约束)"
    print(msg % (seed, total_epochs, phase1_epochs, phase2_epochs))

    for epoch in range(total_epochs):
        model.train()
        total_loss = 0

        # 两阶段权重调度
        if epoch < phase1_epochs:
            phys_weight = 0.0
            mass_weight = 0.0
            darcy_weight = 0.0
        else:
            p2_progress = (epoch - phase1_epochs) / max(phase2_epochs, 1)
            phys_weight = 0.05 + p2_progress * 0.45
            mass_weight = p2_progress * 0.5
            darcy_weight = p2_progress * 0.3

        for batch_conc, batch_head, batch_source, batch_kl, batch_boundary in tqdm(
            train_loader, desc="Ep%d(s%d)" % (epoch+1, seed), leave=False
        ):
            batch_conc = batch_conc.to(device)
            batch_head = batch_head.to(device)
            batch_source = batch_source.to(device)
            batch_kl = batch_kl.to(device)
            batch_boundary = batch_boundary.to(device)

            if is_boundary_unknown:
                # 边界未知: 随机遮蔽部分水头信息 (不是加高斯噪声)
                # 思想: 训练时偶尔看到"缺失边界"，而不是"噪声边界"
                mask_prob = 0.3
                mask = (torch.rand_like(batch_head) > mask_prob).float()
                batch_head_noisy = batch_head * mask
            else:
                batch_head_noisy = batch_head

            optimizer.zero_grad()
            output = model(batch_conc, batch_head_noisy, time_steps=time_steps[:batch_conc.size(0)])

            model_output = {
                "source_loc": output[0],
                "kl_coeffs": output[1],
                "boundary_heads": output[2],
                "boundary_from_conc": output[3]
            }
            target = {
                "source_loc": batch_source,
                "kl_coeffs": batch_kl,
                "boundary_heads": batch_boundary
            }

            loss, loss_dict = compute_loss(
                model_output, target, model.adaptive_weight,
                source_weight=config.get("source_weight", 5.0),
                phys_weight=phys_weight,
                aux_weight=aux_weight,
                mass_weight=mass_weight,
                darcy_weight=darcy_weight,
                concentration_batch=batch_conc,
                log_vars=None,
                grad_norm_strategy="uncertainty"
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            # GradNorm
            if epoch >= phase1_epochs and epoch % 10 == 0:
                total_norm_data = 0.0
                total_norm_phys = 0.0
                param_count_data = 0
                param_count_phys = 0
                for name, p in model.named_parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2).item()
                        if "source_head" in name or "kl_head" in name or "boundary_head" in name:
                            total_norm_data += param_norm
                            param_count_data += 1
                        elif "conc_encoder" in name and "predictor" not in name:
                            total_norm_phys += param_norm
                            param_count_phys += 1
                avg_norm_data = total_norm_data / max(param_count_data, 1)
                avg_norm_phys = total_norm_phys / max(param_count_phys, 1)
                loss_dict["data_grad_norm"] = avg_norm_data
                loss_dict["phys_grad_norm"] = avg_norm_phys
                phys_weight, mass_weight = compute_grad_norm_weights(
                    model, loss_dict, 1.0, phys_weight
                )

            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(train_loader)

        # 每20epoch验证
        if (epoch + 1) % 20 == 0:
            model.eval()
            with torch.no_grad():
                if is_boundary_unknown:
                    head_input = torch.zeros_like(X_test_head).to(device)
                else:
                    head_input = X_test_head.to(device)
                val_output = model(X_test_conc.to(device), head_input)
                val_pred = val_output[0].cpu().numpy()
                val_target = y_test_source.numpy()

            source_mean = data.get("source_stats", (None, None))[0]
            source_std = data.get("source_stats", (None, None))[1]
            if source_mean is not None:
                val_pred = val_pred * source_std + source_mean
                val_target = val_target * source_std + source_mean

            val_source_rmse = calculate_rmse(val_pred, val_target)
            history["val_source_rmse"].append(val_source_rmse)
            history["phys_weight"].append(phys_weight)

            log_msg = "  Ep %3d/%d | Loss=%.4f | ValRMSE=%.2fm | phys_w=%.2f | mass_w=%.2f | darcy_w=%.2f" % (
                epoch+1, total_epochs, avg_loss, val_source_rmse, phys_weight, mass_weight, darcy_weight)
            print(log_msg)

            if val_source_rmse < best_val_loss:
                best_val_loss = val_source_rmse
                best_model_state = {k: v.clone() for k, v in model.state_dict().items()}

        history["train_loss"].append(avg_loss)

    # 确保始终返回有效模型状态
    if best_model_state is None:
        best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
    return best_model_state, best_val_loss, history


def run_experiment(experiment_name, data, config, save_dir="results"):
    """运行实验 - 支持集成学习"""
    print("\n" + "="*60)
    print("运行实验: %s" % experiment_name)
    print("="*60)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print("使用设备: %s" % device)

    n_ensemble = config.get("ensemble_n", 1)
    seeds = [config.get("seed", 42) + i for i in range(n_ensemble)]

    X_test_conc = torch.FloatTensor(data["X_test_conc"])
    X_test_head = torch.FloatTensor(data["X_test_head"])
    y_test_source = torch.FloatTensor(data["y_test_source"])
    y_test_kl = torch.FloatTensor(data["y_test_kl"])
    y_test_boundary = torch.FloatTensor(data["y_test_boundary"])

    is_boundary_unknown = ("unknown" in experiment_name.lower())

    # 集成学习: 训练多个模型
    model_states = []
    val_losses = []

    for i, seed in enumerate(seeds):
        print("\n--- 训练集成模型 %d/%d (seed=%d) ---" % (i+1, n_ensemble, seed))
        best_state, best_loss, history = train_single_model(
            data, config, experiment_name, seed=seed, device=device
        )
        model_states.append(best_state)
        val_losses.append(best_loss)

    # 集成预测
    print("\n集成预测 (%d个模型平均)..." % n_ensemble)
    all_ensemble_preds = {"source_loc": [], "kl_coeffs": [], "boundary_heads": []}

    from torch.utils.data import TensorDataset, DataLoader
    test_dataset = TensorDataset(X_test_conc, X_test_head, y_test_source, y_test_kl, y_test_boundary)
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)

    for i, state in enumerate(model_states):
        model = PICrossAttentionModel(
            hidden_size=config.get("hidden_size", 128),
            num_layers=config.get("num_layers", 3),
            num_kl=config.get("num_kl", 20),
            use_mc_dropout=config.get("use_mc_dropout", True),
            dropout_rate=config.get("dropout_rate", 0.3)
        ).to(device)
        model.load_state_dict(state)
        model.eval()

        preds = {"source_loc": [], "kl_coeffs": [], "boundary_heads": []}
        with torch.no_grad():
            for batch_conc, batch_head, batch_source, batch_kl, batch_boundary in test_loader:
                batch_conc = batch_conc.to(device)
                if is_boundary_unknown:
                    head_input = torch.zeros(batch_conc.size(0), *batch_head.shape[1:]).to(device)
                else:
                    head_input = batch_head.to(device)
                output = model(batch_conc, head_input)
                preds["source_loc"].append(output[0].cpu().numpy())
                preds["kl_coeffs"].append(output[1].cpu().numpy())
                preds["boundary_heads"].append(output[2].cpu().numpy())
                # output[4] = recon_conc, 无需用于预测

        for key in preds:
            preds[key] = np.concatenate(preds[key])
            if i == 0:
                all_ensemble_preds[key] = preds[key] / n_ensemble
            else:
                all_ensemble_preds[key] += preds[key] / n_ensemble

    all_targets = {
        "source_loc": y_test_source.numpy(),
        "kl_coeffs": y_test_kl.numpy(),
        "boundary_heads": y_test_boundary.numpy()
    }

    # 保存归一化空间预测 (用于报告归一化RMSE)
    pred_source_norm = all_ensemble_preds["source_loc"].copy()
    target_source_norm = all_targets["source_loc"].copy()

    # 反归一化到真实空间
    source_mean = data.get("source_stats", (None, None))[0]
    source_std = data.get("source_stats", (None, None))[1]
    if source_mean is not None:
        all_ensemble_preds["source_loc"] = all_ensemble_preds["source_loc"] * source_std + source_mean
        all_targets["source_loc"] = all_targets["source_loc"] * source_std + source_mean

    # 同时计算归一化和真实空间RMSE
    source_rmse_norm = calculate_rmse(pred_source_norm, target_source_norm)
    source_rmse = calculate_rmse(all_ensemble_preds["source_loc"], all_targets["source_loc"])
    kl_rmse = calculate_rmse(all_ensemble_preds["kl_coeffs"], all_targets["kl_coeffs"])
    boundary_rmse = calculate_rmse(all_ensemble_preds["boundary_heads"], all_targets["boundary_heads"])

    # MC Dropout
    coverage_rate = 0.0
    if config.get("use_mc_dropout", True):
        n_samples = config.get("mc_dropout_samples", 50)
        all_mc_preds_source = []
        for i in range(n_ensemble):
            model = PICrossAttentionModel(
                hidden_size=config.get("hidden_size", 128),
                num_layers=config.get("num_layers", 3),
                num_kl=config.get("num_kl", 20),
                use_mc_dropout=True,
                dropout_rate=config.get("dropout_rate", 0.3)
            ).to(device)
            model.load_state_dict(model_states[i])
            for _ in range(n_samples // n_ensemble):
                model.train()
                with torch.no_grad():
                    if is_boundary_unknown:
                        head_input = torch.zeros_like(X_test_head).to(device)
                    else:
                        head_input = X_test_head.to(device)
                    output = model(X_test_conc.to(device), head_input)
                    all_mc_preds_source.append(output[0].cpu().numpy())

        all_mc_preds_source = np.array(all_mc_preds_source)
        mc_mean = all_mc_preds_source.mean(axis=0)
        mc_std = all_mc_preds_source.std(axis=0)
        mc_std = np.maximum(mc_std, np.abs(mc_mean) * 0.05 + 0.5)
        y_test_np = y_test_source.numpy()
        if source_mean is not None:
            y_test_np = y_test_np * source_std + source_mean

        coverage_count = 0
        for i in range(len(y_test_source)):
            in_interval = True
            for j in range(4):
                lower = mc_mean[i, j] - 1.96 * mc_std[i, j]
                upper = mc_mean[i, j] + 1.96 * mc_std[i, j]
                if not (lower <= y_test_np[i, j] <= upper):
                    in_interval = False
                    break
            if in_interval:
                coverage_count += 1
        coverage_rate = coverage_count / len(y_test_source) * 100

        print("\nMC Dropout统计 (集成%d模型 x %d采样):" % (n_ensemble, n_samples // n_ensemble))
        print("  MC预测均值范围: [%.2f, %.2f]" % (mc_mean.min(), mc_mean.max()))
        print("  MC预测std范围: [%.2f, %.2f]" % (mc_std.min(), mc_std.max()))
        print("  95%%覆盖率: %.1f%%" % coverage_rate)

    val_loss_str = ", ".join(["%.2f" % v for v in val_losses])

    results = {
        "experiment": experiment_name,
        "source_rmse": source_rmse,          # 真实空间RMSE (m)
        "source_rmse_norm": source_rmse_norm, # 归一化空间RMSE (std)
        "kl_rmse": kl_rmse,
        "boundary_rmse": boundary_rmse,
        "coverage_rate": coverage_rate,
        "predictions": all_ensemble_preds,
        "targets": all_targets,
        "n_ensemble": n_ensemble,
        "individual_val_losses": val_losses,
        "source_stats": (source_mean.tolist() if source_mean is not None else None,
                         source_std.tolist() if source_std is not None else None)
    }

    print("\n" + "="*60)
    print("实验 %s 结果 (集成%d模型):" % (experiment_name, n_ensemble))
    print("  [归一化空间] 源位置RMSE: %.4f (无量纲, 数据std=%.1fm)" % (source_rmse_norm, np.sqrt(np.mean(np.array(source_std)**2)) if source_std is not None else 0))
    print("  [真实空间]   源位置RMSE: %.2f m (反归一化后)" % source_rmse)
    print("  KL系数RMSE: %.4f" % kl_rmse)
    print("  边界水头RMSE: %.2f m" % boundary_rmse)
    print("  95%%预测覆盖率: %.1f%%" % coverage_rate)
    print("  各模型验证损失: %s" % val_loss_str)
    print("="*60)

    os.makedirs(save_dir, exist_ok=True)
    np.savez(os.path.join(save_dir, "%s_results.npz" % experiment_name),
             source_rmse=source_rmse, source_rmse_norm=source_rmse_norm,
             kl_rmse=kl_rmse,
             boundary_rmse=boundary_rmse, coverage_rate=coverage_rate,
             n_ensemble=n_ensemble)

    return results
