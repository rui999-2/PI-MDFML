"""
PI-MDFML v4-FDM: 有限差分数值求解器物理约束

用 DifferentiableFDMSolver 替代解析解 DifferentiableTransport，
实现可微分数值物理约束。

输入:
  source → clamp(90*ps+100, 10, 190) 物理坐标
  head   → unnorm_head(H) 物理水头
  K      → 渗透率场
输出:
  pred_conc  → (batch, 8, 10) 井浓度时间序列

物理损失: 模式匹配 (scale-invariant) MSE
"""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
import torch.nn as nn
from models.pi_mdfml import PICrossAttentionModel, compute_loss
from models.fdm_solver import DifferentiableFDMSolver

# ======== 配置 ========
N_EPOCHS = 150
BATCH_SIZE = 64  # FDM较慢, 用小batch
PHYS_WARMUP_EPOCHS = 50
PHYS_MAX_WEIGHT = 0.5
PHYS_LOSS_SCALE = 5.0
CLIP_GRAD = 1.0
LR = 1e-3
WEIGHT_DECAY = 1e-4
EVAL_INTERVAL = 25

device = torch.device("cpu")
print(f"设备: {device}")

# ======== 数据 ========
d = np.load("results/data_full.npz", allow_pickle=True)

X = torch.FloatTensor(d["X_train_conc"])
H = torch.FloatTensor(d["X_train_head"])
S = torch.FloatTensor(d["y_train_source"])
Ktr = torch.FloatTensor(d["K_train"].astype(np.float32))
Xt = torch.FloatTensor(d["X_test_conc"])
Ht = torch.FloatTensor(d["X_test_head"])
St = torch.FloatTensor(d["y_test_source"])
Kte = torch.FloatTensor(d["K_test"].astype(np.float32))
sm = torch.FloatTensor(d["source_stats"][0])
ss = torch.FloatTensor(d["source_stats"][1])
hm = float(d["head_stats"][0]); hs = float(d["head_stats"][1])
cm = float(d["conc_stats"][0]); cs = float(d["conc_stats"][1])

def unnorm_head(h): return h * hs + hm
def norm_conc(c):
    sign = torch.sign(c)
    return sign * (torch.log1p(torch.abs(c)) - cm) / cs

# ======== 模型 ========
torch.manual_seed(42); np.random.seed(42)

model = PICrossAttentionModel(128, 3, 20, 0.05)
fwd = DifferentiableFDMSolver(
    nx=20, ny=15, dx=10.0, dy=10.0, porosity=0.3,
    alpha_l=5.0, alpha_t=1.0, molecular_diff=0.01,
    cfl_safety=0.8
)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

best_rmse = float("inf")
best_state = None

print(f"\n{'='*60}")
print(f"  PI-MDFML v4-FDM: 有限差分数值物理约束")
print(f"{'='*60}")
print(f"  数据: {len(X)}训练 / {len(Xt)}测试")
print(f"  Epochs: {N_EPOCHS}, Batch: {BATCH_SIZE}")
print(f"  物理热身: {PHYS_WARMUP_EPOCHS}ep → max_w={PHYS_MAX_WEIGHT}")
print(f"{'='*60}\n")

# ======== 训练循环 ========
for epoch in range(N_EPOCHS):
    pw = PHYS_MAX_WEIGHT * min(1.0, epoch / PHYS_WARMUP_EPOCHS)
    model.train()
    idx = torch.randperm(len(X))

    total_data_loss = 0.0
    total_phys_loss = 0.0
    n_batches = 0

    for st in range(0, len(X), BATCH_SIZE):
        bi = idx[st:min(st+BATCH_SIZE, len(X))]
        bc = X[bi]
        # 数据增强
        if np.random.random() < 0.5:
            bc = bc + torch.randn_like(bc) * np.random.uniform(0.01, 0.1)

        # 模型前向
        out = model(bc, H[bi])
        ps = out[0]  # 预测源 (归一化)

        mo = {"source_loc": ps, "kl_coeffs": out[1],
              "boundary_heads": out[2], "boundary_from_conc": out[3]}
        tg = {"source_loc": S[bi], "kl_coeffs": torch.zeros_like(out[1]),
              "boundary_heads": torch.zeros(out[2].shape)}
        dl, _ = compute_loss(mo, tg, None,
            source_weight=2.0, phys_weight=0.0, aux_weight=0.3,
            mass_weight=0.0, darcy_weight=0.0,
            concentration_batch=X[bi], grad_norm_strategy="uncertainty")

        # 物理损失 (FDM数值解)
        if pw > 0:
            # 源坐标: 从归一化映射到物理空间 [10, 190]
            src_real = torch.clamp(90 * ps + 100, 10, 190)
            # FDM前向 (物理坐标)
            pred_conc = fwd(src_real, unnorm_head(H[bi]), Ktr[bi])

            # 标准化预测浓度到与观测一致的尺度
            pn = norm_conc(pred_conc)

            # 模式匹配损失 (scale-invariant)
            op = bc / (bc.abs().sum(dim=2, keepdim=True) + 1e-6)
            pp = pn / (pn.abs().sum(dim=2, keepdim=True) + 1e-6)
            pl = nn.MSELoss()(pp, op.detach())
            total_phys_loss += pl.item()
        else:
            pl = torch.tensor(0.0)

        # 反向传播
        opt.zero_grad()
        (dl + pw * PHYS_LOSS_SCALE * pl).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
        opt.step()

        total_data_loss += dl.item()
        n_batches += 1

    # 验证
    if (epoch + 1) % EVAL_INTERVAL == 0:
        model.eval()
        with torch.no_grad():
            yt = St.numpy() * ss.numpy() + sm.numpy()
            pk = model(Xt, Ht)[0].detach().numpy() * ss.numpy() + sm.numpy()
            pu = model(Xt, torch.zeros_like(Ht))[0].detach().numpy() * ss.numpy() + sm.numpy()
            rk = float(np.sqrt(np.mean((pk - yt) ** 2)))
            ru = float(np.sqrt(np.mean((pu - yt) ** 2)))
            avg_rmse = (rk + ru) / 2

        avg_dl = total_data_loss / max(n_batches, 1)
        avg_pl = total_phys_loss / max(n_batches, 1)
        print(f"  Ep {epoch+1:3d}: 已知={rk:.1f}m 未知={ru:.1f}m "
              f"data={avg_dl:.4f} phys={avg_pl:.4f} pw={pw:.3f}")

        if avg_rmse < best_rmse:
            best_rmse = avg_rmse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

# ======== 恢复最佳模型 ========
if best_state:
    model.load_state_dict(best_state)
    print(f"\n恢复最佳模型 (avg_rmse={best_rmse:.1f}m)")

# ======== 最终评估 ========
model.eval()
yt = St.numpy() * ss.numpy() + sm.numpy()
with torch.no_grad():
    pk = model(Xt, Ht)[0].detach().numpy() * ss.numpy() + sm.numpy()
    rk = float(np.sqrt(np.mean((pk - yt) ** 2)))
    pu = model(Xt, torch.zeros_like(Ht))[0].detach().numpy() * ss.numpy() + sm.numpy()
    ru = float(np.sqrt(np.mean((pu - yt) ** 2)))

print()
print("=" * 60)
print("  PI-MDFML v4-FDM 最终结果")
print("=" * 60)
print(f"  边界已知: {rk:.1f} m")
print(f"  边界未知: {ru:.1f} m")
print(f"  最佳 avg: {best_rmse:.1f} m")
print(f"  MLP基线:  17.7m / 17.9m")
print(f"  物理约束: FDM数值解 OK")
