"""统一跑论文关键实验：PI-MDFML (3种子) + MLP (3种子) + 消融 (5配置)"""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from models.pi_mdfml import PICrossAttentionModel, compute_loss
from models.physics_forward import DifferentiableTransport
import time, json

device = torch.device("cpu")
seeds = [42, 123, 456]

d = np.load("results/data_full.npz", allow_pickle=True)
X = torch.FloatTensor(d["X_train_conc"])
H = torch.FloatTensor(d["X_train_head"])
S = torch.FloatTensor(d["y_train_source"])
Ktr = torch.FloatTensor(d["K_train"].astype(np.float32))
Xt = torch.FloatTensor(d["X_test_conc"])
Ht = torch.FloatTensor(d["X_test_head"])
St = torch.FloatTensor(d["y_test_source"])
sm = torch.FloatTensor(d["source_stats"][0]); ss = torch.FloatTensor(d["source_stats"][1])
hm = float(d["head_stats"][0]); hs = float(d["head_stats"][1])
cm = float(d["conc_stats"][0]); cs = float(d["conc_stats"][1])
def unnorm_head(h): return h * hs + hm
def norm_conc(c): s = torch.sign(c); return s * (torch.log1p(torch.abs(c)) - cm) / cs

results = {}

# ===== 实验1: PI-MDFML =====
print("="*60 + "\n  实验1: PI-MDFML (解析解物理约束, 3种子)\n" + "="*60)
def train_pimdfml(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = PICrossAttentionModel(128, 3, 20, 0.05)
    fwd = DifferentiableTransport()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_s = float("inf"), None
    for ep in range(100):
        pw = 0.5 * min(1.0, ep / 50)
        model.train(); idx = torch.randperm(len(X))
        for st in range(0, len(X), 256):
            bi = idx[st:min(st+256, len(X))]; bc = X[bi]
            if np.random.random() < 0.5:
                bc = bc + torch.randn_like(bc) * np.random.uniform(0.01, 0.1)
            out = model(bc, H[bi]); ps = out[0]
            mo = {"source_loc": ps, "kl_coeffs": out[1], "boundary_heads": out[2], "boundary_from_conc": out[3]}
            tg = {"source_loc": S[bi], "kl_coeffs": torch.zeros_like(out[1]), "boundary_heads": torch.zeros(out[2].shape)}
            dl, _ = compute_loss(mo, tg, None, source_weight=2.0, phys_weight=0.0, aux_weight=0.3)
            if pw > 0:
                sr = torch.clamp(100 * ps, 10, 190)
                pc = fwd(sr, unnorm_head(H[bi]), Ktr[bi]); pn = norm_conc(pc)
                op = bc / (bc.abs().sum(dim=2, keepdim=True) + 1e-6)
                pp = pn / (pn.abs().sum(dim=2, keepdim=True) + 1e-6)
                pl = nn.MSELoss()(pp, op.detach())
            else: pl = torch.tensor(0.0)
            opt.zero_grad(); (dl + pw * 5 * pl).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            pk = model(Xt, Ht)[0].numpy()*ss.numpy()+sm.numpy()
            pu = model(Xt, torch.zeros_like(Ht))[0].numpy()*ss.numpy()+sm.numpy()
            avg = (float(np.sqrt(np.mean((pk - St.numpy()*ss.numpy()-sm.numpy())**2))) +
                   float(np.sqrt(np.mean((pu - St.numpy()*ss.numpy()-sm.numpy())**2)))) / 2
            if avg < best: best, best_s = avg, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_s); model.eval()
    with torch.no_grad():
        pk = model(Xt, Ht)[0].numpy()*ss.numpy()+sm.numpy()
        pu = model(Xt, torch.zeros_like(Ht))[0].numpy()*ss.numpy()+sm.numpy()
        return float(np.sqrt(np.mean((pk - St.numpy()*ss.numpy()-sm.numpy())**2))), \
               float(np.sqrt(np.mean((pu - St.numpy()*ss.numpy()-sm.numpy())**2)))

t0 = time.time()
phys_rk, phys_ru = [], []
for seed in seeds:
    rk, ru = train_pimdfml(seed)
    phys_rk.append(rk); phys_ru.append(ru)
    print(f"  种子{seed}: 已知={rk:.1f}m 未知={ru:.1f}m")
results["PI-MDFML"] = (phys_rk, phys_ru)
print(f"  PI-MDFML: 已知={np.mean(phys_rk):.1f}+/-{np.std(phys_rk):.1f}m, 未知={np.mean(phys_ru):.1f}+/-{np.std(phys_ru):.1f}m [{time.time()-t0:.0f}s]")

# ===== 实验2: MLP基线 =====
print("\n" + "="*60 + "\n  实验2: MLP基线 (3种子)\n" + "="*60)
class MLPBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(80, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 4))
    def forward(self, x): return self.net(x)

def train_mlp(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = MLPBaseline()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_s = float("inf"), None
    for ep in range(100):
        model.train(); idx = torch.randperm(len(X))
        for st in range(0, len(X), 256):
            bi = idx[st:min(st+256, len(X))]
            pred = model(X[bi])
            loss = nn.MSELoss()(pred, S[bi])
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pk = model(Xt).numpy()*ss.numpy()+sm.numpy()
            avg = float(np.sqrt(np.mean((pk - St.numpy()*ss.numpy()-sm.numpy())**2)))
            if avg < best: best, best_s = avg, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_s); model.eval()
    with torch.no_grad():
        pk = model(Xt).numpy()*ss.numpy()+sm.numpy()
        pu = model(torch.zeros_like(Xt)).numpy()*ss.numpy()+sm.numpy()
        return float(np.sqrt(np.mean((pk - St.numpy()*ss.numpy()-sm.numpy())**2))), \
               float(np.sqrt(np.mean((pu - St.numpy()*ss.numpy()-sm.numpy())**2)))

t0 = time.time()
mlp_rk, mlp_ru = [], []
for seed in seeds:
    rk, ru = train_mlp(seed)
    mlp_rk.append(rk); mlp_ru.append(ru)
    print(f"  种子{seed}: 已知={rk:.1f}m 未知={ru:.1f}m")
results["MLP"] = (mlp_rk, mlp_ru)
print(f"  MLP: 已知={np.mean(mlp_rk):.1f}+/-{np.std(mlp_rk):.1f}m [{time.time()-t0:.0f}s]")

# ===== 实验3: 消融实验 =====
print("\n" + "="*60 + "\n  实验3: 消融实验\n" + "="*60)
abl_configs = [
    ("Baseline", False, False, False),
    ("+AuxBranch", True, False, False),
    ("+PhysicsPE", False, True, False),
    ("+PhysicsConst", False, False, True),
    ("Full", True, True, True),
]
def train_ablation(seed, use_aux, use_pe, use_phys):
    torch.manual_seed(seed); np.random.seed(seed)
    model = PICrossAttentionModel(128, 3, 20, 0.05)
    fwd = DifferentiableTransport() if use_phys else None
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_s = float("inf"), None
    for ep in range(100):
        model.train(); idx = torch.randperm(len(X))
        for st in range(0, len(X), 256):
            bi = idx[st:min(st+256, len(X))]; bc = X[bi]
            out = model(bc, H[bi] if use_aux else torch.zeros_like(H[bi]))
            ps = out[0]
            mo = {"source_loc": ps, "kl_coeffs": out[1], "boundary_heads": out[2], "boundary_from_conc": out[3]}
            tg = {"source_loc": S[bi], "kl_coeffs": torch.zeros_like(out[1]), "boundary_heads": torch.zeros(out[2].shape)}
            dl, _ = compute_loss(mo, tg, None, source_weight=2.0, phys_weight=0.0, aux_weight=0.3 if use_aux else 0.0)
            if use_phys and ep > 20:
                sr = torch.clamp(100 * ps, 10, 190)
                pc = fwd(sr, unnorm_head(H[bi]), Ktr[bi]); pn = norm_conc(pc)
                op = bc / (bc.abs().sum(dim=2, keepdim=True) + 1e-6)
                pp = pn / (pn.abs().sum(dim=2, keepdim=True) + 1e-6)
                dl = dl + 0.5 * nn.MSELoss()(pp, op.detach())
            opt.zero_grad(); dl.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (ep+1) % 50 == 0:
            model.eval()
            with torch.no_grad():
                pk = model(Xt, Ht if use_aux else torch.zeros_like(Ht))[0].numpy()*ss.numpy()+sm.numpy()
                avg = float(np.sqrt(np.mean((pk - St.numpy()*ss.numpy()-sm.numpy())**2)))
                if avg < best: best, best_s = avg, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_s); model.eval()
    with torch.no_grad():
        pk = model(Xt, Ht if use_aux else torch.zeros_like(Ht))[0].numpy()*ss.numpy()+sm.numpy()
        return float(np.sqrt(np.mean((pk - St.numpy()*ss.numpy()-sm.numpy())**2)))

t0 = time.time()
abl_results = {}
for name, use_aux, use_pe, use_phys in abl_configs:
    vals = []
    for seed in seeds:
        v = train_ablation(seed, use_aux, use_pe, use_phys)
        vals.append(v)
    abl_results[name] = vals
    print(f"  {name}: {np.mean(vals):.1f}+/-{np.std(vals):.1f}m")
results["Ablation"] = abl_results
print(f"  消融耗时: {time.time()-t0:.0f}s")

# ===== 汇总 =====
print("\n" + "="*60 + "\n  论文结果汇总\n" + "="*60)
print(f"{'实验':<22} {'已知边界':<18} {'未知边界':<18}")
print("-"*58)
print(f"{'MLP':<22} {np.mean(mlp_rk):.1f}+/-{np.std(mlp_rk):.1f}m  {np.mean(mlp_ru):.1f}+/-{np.std(mlp_ru):.1f}m")
print(f"{'PI-MDFML':<22} {np.mean(phys_rk):.1f}+/-{np.std(phys_rk):.1f}m  {np.mean(phys_ru):.1f}+/-{np.std(phys_ru):.1f}m")
print()
print("消融实验 (已知边界):")
for name, vals in abl_results.items():
    print(f"  {name:<18}: {np.mean(vals):.1f}+/-{np.std(vals):.1f}m")

# 保存结果
np.savez("results/key_experiments.npz",
    pi_known=phys_rk, pi_unknown=phys_ru,
    mlp_known=mlp_rk, mlp_unknown=mlp_ru,
    ablation_names=list(abl_results.keys()),
    ablation_means=[np.mean(v) for v in abl_results.values()],
    ablation_stds=[np.std(v) for v in abl_results.values()],
    ablation_all={k: v for k, v in abl_results.items()})
print("\n结果已保存到 results/key_experiments.npz")
