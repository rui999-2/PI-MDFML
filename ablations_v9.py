"""
消融实验 v2 — 复用 v9_complete.py 的训练流程

用和 v9 完全相同的训练配置（2000样本, 200epoch, AdamW, 相同loss权重）
仅通过开关控制每个创新点的启用/禁用

创新点:
  1 = 对比学习辅助分支 (aux_weight)
  2 = 质量守恒软约束 (mass_weight)
  3 = 物理位置编码 (time_steps)
  5 = 达西方程残差 (darcy_weight)
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import torch
import numpy as np
from models.pi_mdfml import PICrossAttentionModel, compute_loss
from data.generate_synthetic import generate_synthetic_dataset


def train_ablated(data, config, device, seed=42):
    """
    用 v9 的训练流程训练一个消融配置

    config 控制哪些创新点启用:
        use_aux: 创新点1 (对比学习)
        use_mass: 创新点2 (质量守恒)
        use_time_pe: 创新点3 (物理位置编码)
        use_darcy: 创新点5 (达西残差)
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    X = torch.FloatTensor(data["X_train_conc"])
    H = torch.FloatTensor(data["X_train_head"])
    S = torch.FloatTensor(data["y_train_source"])
    K = torch.FloatTensor(data["y_train_kl"])
    B = torch.FloatTensor(data["y_train_boundary"])

    X_test = torch.FloatTensor(data["X_test_conc"])
    H_test = torch.FloatTensor(data["X_test_head"])
    S_test = torch.FloatTensor(data["y_test_source"])

    # 基础超参 (固定, 匹配v9最优)
    lr = 1e-3
    weight_decay = 1e-4
    batch_size = 256
    n_epochs = 200
    source_weight = 2.0
    phys_weight = 0.05

    # 创新点开关 → loss最终权重（带热身调度）
    aux_weight_target = 0.3 if config["use_aux"] else 0.0
    mass_weight_target = 0.3 if config["use_mass"] else 0.0
    darcy_weight_target = 0.1 if config["use_darcy"] else 0.0

    # 热身参数
    WARMUP_MASS = 150
    WARMUP_DARCY_START = 50
    WARMUP_DARCY_END = 150

    # 创新点3: 物理时间步长
    time_steps = None
    if config["use_time_pe"]:
        time_steps = torch.FloatTensor(
            np.array([[30 * (p + 1) for p in range(8)]] * X.size(0))
        )

    model = PICrossAttentionModel(
        hidden_size=128, num_layers=3, num_kl=20, dropout_rate=0.05
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch in range(n_epochs):
        # 热身调度: 物理损失权重逐步增加
        mass_weight = mass_weight_target * min(1.0, epoch / max(WARMUP_MASS, 1))
        if epoch < WARMUP_DARCY_START:
            darcy_weight = 0.0
        else:
            progress = (epoch - WARMUP_DARCY_START) / max(WARMUP_DARCY_END - WARMUP_DARCY_START, 1)
            darcy_weight = darcy_weight_target * min(1.0, progress)

        model.train()
        n = X.size(0)
        indices = torch.randperm(n)

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = indices[start:end]

            if time_steps is not None:
                output = model(X[idx], H[idx], time_steps=time_steps[idx])
            else:
                output = model(X[idx], H[idx])

            mo = {
                "source_loc": output[0],
                "kl_coeffs": output[1],
                "boundary_heads": output[2],
                "boundary_from_conc": output[3],
            }
            tg = {"source_loc": S[idx], "kl_coeffs": K[idx], "boundary_heads": B[idx]}

            loss, _ = compute_loss(
                mo, tg, None,
                source_weight=source_weight,
                phys_weight=phys_weight,
                aux_weight=aux_weight_target,
                mass_weight=mass_weight,
                darcy_weight=darcy_weight,
                concentration_batch=X[idx],
                grad_norm_strategy="uncertainty",
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    # 评估 (边界已知 + 边界未知)
    model.eval()
    sm, ss = data["source_stats"]

    def evaluate(head_input):
        with torch.no_grad():
            if config["use_time_pe"]:
                ts_test = time_steps[:X_test.size(0)]
                pred = model(X_test, head_input, time_steps=ts_test)[0].numpy()
            else:
                pred = model(X_test, head_input)[0].numpy()
        pred_real = pred * ss + sm
        true_real = S_test.numpy() * ss + sm
        return np.sqrt(np.mean((pred_real - true_real) ** 2))

    rmse_known = evaluate(H_test)
    rmse_unknown = evaluate(torch.zeros_like(H_test))

    return rmse_known, rmse_unknown


def run():
    print("=" * 70)
    print("  消融实验 v2 — 复用 v9 训练流程")
    print("=" * 70)

    # 使用v9相同的数据量
    data = generate_synthetic_dataset(n_train=2000, n_test=400, seed=42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"训练样本: 2000, 测试样本: 400")

    # 7种消融配置 (每个跑3个种子)
    configs = [
        ("Baseline",         {"use_aux": False, "use_mass": False, "use_time_pe": False, "use_darcy": False}),
        ("+ 创新点1 (对比)",  {"use_aux": True,  "use_mass": False, "use_time_pe": False, "use_darcy": False}),
        ("+ 创新点2 (质量)",  {"use_aux": False, "use_mass": True,  "use_time_pe": False, "use_darcy": False}),
        ("+ 创新点3 (物理PE)",{"use_aux": False, "use_mass": False, "use_time_pe": True,  "use_darcy": False}),
        ("+ 创新点5 (达西)",  {"use_aux": False, "use_mass": False, "use_time_pe": False, "use_darcy": True}),
        ("v9 (1+2)",         {"use_aux": True,  "use_mass": True,  "use_time_pe": False, "use_darcy": False}),
        ("v10 (全部)",       {"use_aux": True,  "use_mass": True,  "use_time_pe": True,  "use_darcy": True}),
    ]

    seeds = [42, 123, 456]
    results = []

    for name, cfg in configs:
        print(f"\n{'='*70}")
        print(f"  实验: {name}")
        print(f"  cfg: {cfg}")
        print(f"{'='*70}")

        known_list, unknown_list = [], []
        for trial, seed in enumerate(seeds):
            print(f"  Trial {trial+1} (seed={seed})...", end=" ", flush=True)
            rmse_k, rmse_u = train_ablated(data, cfg, device, seed=seed)
            known_list.append(rmse_k)
            unknown_list.append(rmse_u)
            print(f"已知={rmse_k:.1f}m, 未知={rmse_u:.1f}m")

        mean_k, std_k = np.mean(known_list), np.std(known_list)
        mean_u, std_u = np.mean(unknown_list), np.std(unknown_list)
        gap = abs(mean_u - mean_k)

        results.append({
            "name": name, "cfg": cfg,
            "known": f"{mean_k:.1f} +/- {std_k:.1f}",
            "unknown": f"{mean_u:.1f} +/- {std_u:.1f}",
            "gap": f"{gap:.1f}m",
            "known_val": mean_k, "unknown_val": mean_u,
            "known_all": known_list, "unknown_all": unknown_list,
        })

        print(f"  => 平均: 已知={mean_k:.1f}m, 未知={mean_u:.1f}m, 差距={gap:.1f}m")

    # 汇总
    print(f"\n{'='*70}")
    print("  消融实验汇总 (v9训练流程)")
    print(f"{'='*70}")
    print(f"{'配置':<28} {'边界已知RMSE':<18} {'边界未知RMSE':<18} {'差距':<10}")
    print("-" * 74)

    for r in results:
        print(f"{r['name']:<28} {r['known']:<18} {r['unknown']:<18} {r['gap']:<10}")

    print(f"\n{'='*70}")
    print("结论:")
    print(f"{'='*70}")

    # 先保存文件 (避免emoji打印崩溃导致丢失)
    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "ablation_v9_results.txt")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("消融实验 v2 结果 (复用v9训练流程)\n")
        f.write(f"训练样本: 2000, 测试样本: 400, 种子: {seeds}\n")
        f.write("=" * 70 + "\n\n")
        for r in results:
            f.write(f"{r['name']}: 已知={r['known']}, 未知={r['unknown']}, 差距={r['gap']}\n")
            f.write(f"  详情: 已知={r['known_all']}, 未知={r['unknown_all']}\n")

    print(f"\n结果已保存: {out_path}")

    baseline = results[0]["known_val"]
    for r in results[1:]:
        imp = (baseline - r["known_val"]) / baseline * 100
        tag = "+" if imp > 0 else "-"
        print(f"  {r['name']:<24}: {r['known_val']:.1f}m ({imp:+.1f}%) {tag}")

    return results


if __name__ == "__main__":
    run()
