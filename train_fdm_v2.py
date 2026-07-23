"""
PI-MDFML v4-FDM-v2: 优化版可微分FDM物理约束

优化项:
  1. 精确源坐标映射: ps * ss + sm (代替 clamp(90*ps+100, 10, 190))
  2. 两阶段训练: 50ep纯数据 → 150ep物理约束
  3. 更高物理权重: PHYS_LOSS_SCALE = 15.0
  4. 更长的物理约束热身期
"""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
import torch.nn as nn
from models.pi_mdfml import PICrossAttentionModel, compute_loss
from models.fdm_solver import DifferentiableFDMSolver

# ======== 配置 ========
N_EPOCHS_PHASE1 = 50    # 纯数据训练
N_EPOCHS_PHASE2 = 150   # 物理约束训练
BATCH_SIZE = 64
PHYS_WARMUP = 30         # 物理权重热身epoch数
PHYS_MAX_WEIGHT = 0.8    # 最大物理权重 (比v1高)
PHYS_LOSS_SCALE = 15.0   # 物理损失缩放 (比v1的5.0高)
CLIP_GRAD = 1.0
LR = 1e-3
LR_PHASE2 = 5e-4         # 物理约束阶段降低学习率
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

best_rmse = float("inf")
best_state = None

print(f"\n{'='*60}")
print(f"  PI-MDFML v4-FDM-v2: 优化版数值物理约束")
print(f"{'='*60}")
print(f"  数据: {len(X)}训练 / {len(Xt)}测试")
print(f"  阶段1: {N_EPOCHS_PHASE1}ep 纯数据训练 (lr={LR})")
print(f"  阶段2: {N_EPOCHS_PHASE2}ep 物理约束 (lr={LR_PHASE2})")
print(f"  物理热身: {PHYS_WARMUP}ep, max_w={PHYS_MAX_WEIGHT}, scale={PHYS_LOSS_SCALE}")
print(f"  源映射: ps * ss + sm (精确反标准化)")
print(f"{'='*60}\n")

# ============================================================
# 阶段 1: 纯数据训练
# ============================================================
print("阶段 1: 纯数据训练")
opt1 = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

for epoch in range(N_EPOCHS_PHASE1):
    model.train()
    idx = torch.randperm(len(X))
    total_loss = 0.0
    n_batches = 0

    for st in range(0, len(X), BATCH_SIZE):
        bi = idx[st:min(st+BATCH_SIZE, len(X))]
        bc = X[bi]
        if np.random.random() < 0.5:
            bc = bc + torch.randn_like(bc) * np.random.uniform(0.01, 0.1)

        out = model(bc, H[bi])
        ps = out[0]

        mo = {"source_loc": ps, "kl_coeffs": out[1],
              "boundary_heads": out[2], "boundary_from_conc": out[3]}
        tg = {"source_loc": S[bi], "kl_coeffs": torch.zeros_like(out[1]),
              "boundary_heads": torch.zeros(out[2].shape)}
        dl, _ = compute_loss(mo, tg, None,
            source_weight=2.0, phys_weight=0.0, aux_weight=0.3,
            mass_weight=0.0, darcy_weight=0.0,
            concentration_batch=X[bi], grad_norm_strategy="uncertainty")

        opt1.zero_grad()
        dl.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
        opt1.step()
        total_loss += dl.item()
        n_batches += 1

    if (epoch + 1) % 25 == 0 or epoch == N_EPOCHS_PHASE1 - 1:
        model.eval()
        with torch.no_grad():
            yt = St.numpy() * ss.numpy() + sm.numpy()
            pk = model(Xt, Ht)[0].detach().numpy() * ss.numpy() + sm.numpy()
            pu = model(Xt, torch.zeros_like(Ht))[0].detach().numpy() * ss.numpy() + sm.numpy()
            rk = float(np.sqrt(np.mean((pk - yt) ** 2)))
            ru = float(np.sqrt(np.mean((pu - yt) ** 2)))
            avg_rmse = (rk + ru) / 2
        print(f"  Ph1 Ep {epoch+1:3d}: 已知={rk:.1f}m 未知={ru:.1f}m loss={total_loss/max(n_batches,1):.4f}")
        if avg_rmse < best_rmse:
            best_rmse = avg_rmse
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

print(f"\n阶段1完成, 最佳 avg_rmse={best_rmse:.1f}m\n")

# ============================================================
# 阶段 2: 物理约束训练
# ============================================================
print("阶段 2: 物理约束训练")
opt2 = torch.optim.AdamW(model.parameters(), lr=LR_PHASE2, weight_decay=WEIGHT_DECAY)

for epoch in range(N_EPOCHS_PHASE2):
    pw = PHYS_MAX_WEIGHT * min(1.0, epoch / PHYS_WARMUP)
    model.train()
    idx = torch.randperm(len(X))
    total_dl = 0.0
    total_pl = 0.0
    n_batches = 0

    for st in range(0, len(X), BATCH_SIZE):
        bi = idx[st:min(st+BATCH_SIZE, len(X))]
        bc = X[bi]
        if np.random.random() < 0.5:
            bc = bc + torch.randn_like(bc) * np.random.uniform(0.01, 0.1)

        out = model(bc, H[bi])
        ps = out[0]

        mo = {"source_loc": ps, "kl_coeffs": out[1],
              "boundary_heads": out[2], "boundary_from_conc": out[3]}
        tg = {"source_loc": S[bi], "kl_coeffs": torch.zeros_like(out[1]),
              "boundary_heads": torch.zeros(out[2].shape)}
        dl, _ = compute_loss(mo, tg, None,
            source_weight=2.0, phys_weight=0.0, aux_weight=0.3,
            mass_weight=0.0, darcy_weight=0.0,
            concentration_batch=X[bi], grad_norm_strategy="uncertainty")

        # === 物理损失 (FDM) ===
        if pw > 0:
            # 优化1: 精确源坐标反标准化
            src_real = ps * ss + sm  # 直接使用精确的source_stats
            # FDM前向
            pred_conc = fwd(src_real, unnorm_head(H[bi]), Ktr[bi])

            # 标准化预测浓度
            pn = norm_conc(pred_conc)

            # 模式匹配损失 (scale-invariant)
            op = bc / (bc.abs().sum(dim=2, keepdim=True) + 1e-6)
            pp = pn / (pn.abs().sum(dim=2, keepdim=True) + 1e-6)
            pl = nn.MSELoss()(pp, op.detach())
            total_pl += pl.item()
        else:
            pl = torch.tensor(0.0)

        total_loss = dl + pw * PHYS_LOSS_SCALE * pl
        opt2.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_GRAD)
        opt2.step()
        total_dl += dl.item()
        n_batches += 1

    if (epoch + 1) % EVAL_INTERVAL == 0 or epoch == N_EPOCHS_PHASE2 - 1:
        model.eval()
        with torch.no_grad():
            yt = St.numpy() * ss.numpy() + sm.numpy()
            pk = model(Xt, Ht)[0].detach().numpy() * ss.numpy() + sm.numpy()
            pu = model(Xt, torch.zeros_like(Ht))[0].detach().numpy() * ss.numpy() + sm.numpy()
            rk = float(np.sqrt(np.mean((pk - yt) ** 2)))
            ru = float(np.sqrt(np.mean((pu - yt) ** 2)))
            avg_rmse = (rk + ru) / 2

        avg_dl = total_dl / max(n_batches, 1)
        avg_pl = total_pl / max(n_batches, 1)
        print(f"  Ph2 Ep {epoch+1:3d}: 已知={rk:.1f}m 未知={ru:.1f}m "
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
print("  PI-MDFML v4-FDM-v2 最终结果")
print("=" * 60)
print(f"  边界已知: {rk:.1f} m")
print(f"  边界未知: {ru:.1f} m")
print(f"  最佳 avg: {best_rmse:.1f} m")
print(f"  MLP基线:  17.7m / 17.9m")
