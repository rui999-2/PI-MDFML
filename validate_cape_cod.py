"""Cape Cod真实数据验证 - 完整流程"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch

# ========== 1. 训练模型并保存 ==========
print("="*70)
print("  [1/4] 训练v9模型 (高斯数据)")
print("="*70)

from models.pi_mdfml import PICrossAttentionModel, compute_loss
from data.generate_synthetic import generate_synthetic_dataset

seed = 42
torch.manual_seed(seed)
np.random.seed(seed)

data = generate_synthetic_dataset(n_train=2000, n_test=400, seed=seed)
device = torch.device("cpu")

X = torch.FloatTensor(data["X_train_conc"])
H = torch.FloatTensor(data["X_train_head"])
S = torch.FloatTensor(data["y_train_source"])
K_t = torch.FloatTensor(data["y_train_kl"])
B = torch.FloatTensor(data["y_train_boundary"])

model = PICrossAttentionModel(hidden_size=128, num_layers=3, num_kl=20, dropout_rate=0.05).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

base_cfg = {"source_weight": 2.0, "phys_weight": 0.05, "aux_weight": 0.3}
N_EPOCHS = 200

for epoch in range(N_EPOCHS):
    mass_weight = min(0.3, 0.3 * epoch / 150)
    darcy_weight = 0.0 if epoch < 50 else min(0.1, 0.1 * (epoch-50)/100)

    model.train()
    n = X.size(0)
    indices = torch.randperm(n)
    for start in range(0, n, 256):
        end = min(start+256, n)
        idx = indices[start:end]
        if np.random.random() < 0.5:
            noise = np.random.uniform(0.01, 0.1)
            batch_conc = X[idx] + torch.randn_like(X[idx]) * noise
        else:
            batch_conc = X[idx]
        output = model(batch_conc, H[idx])
        mo = {"source_loc": output[0], "kl_coeffs": output[1],
              "boundary_heads": output[2], "boundary_from_conc": output[3]}
        tg = {"source_loc": S[idx], "kl_coeffs": K_t[idx], "boundary_heads": B[idx]}
        loss, _ = compute_loss(mo, tg, None,
            source_weight=base_cfg["source_weight"],
            phys_weight=base_cfg["phys_weight"],
            aux_weight=base_cfg["aux_weight"],
            mass_weight=mass_weight, darcy_weight=darcy_weight,
            concentration_batch=X[idx], grad_norm_strategy="uncertainty")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

# 保存模型权重
torch.save(model.state_dict(), "results/v9_model.pt")
print("模型已保存: results/v9_model.pt")

# ========== 2. 加载Cape Cod数据 ==========
print("\n" + "="*70)
print("  [2/4] 加载Cape Cod真实数据")
print("="*70)

import csv
from math import radians, sin, cos, sqrt, asin

# 加载水质数据
samples = []
qw_path = os.path.join("cape_cod_data", "queries", "QRY_QWSamplesFormatted_v1.1.csv")
with open(qw_path, encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        samples.append(row)

# 解析坐标并提取氯离子数据
well_data = {}
for s in samples:
    site_id = s.get("USGSSiteID", "").strip()
    if not site_id:
        continue
    lat_str = s.get("Latitude_NAD27", "").strip()
    lon_str = s.get("Longitude_NAD27", "").strip()
    if len(lat_str) < 5 or len(lon_str) < 5:
        continue
    try:
        lat_d = float(lat_str[:2])
        lat_m = float(lat_str[2:4]) / 60
        lat_s = float(lat_str[4:]) / 3600
        lon_d = float(lon_str[:3])
        lon_m = float(lon_str[3:5]) / 60
        lon_s = float(lon_str[5:]) / 3600
        if lon_d > 180:
            lon_str = "0" + lon_str
            lon_d = float(lon_str[:3])
            lon_m = float(lon_str[3:5]) / 60
            lon_s = float(lon_str[5:]) / 3600
        lat = lat_d + lat_m + lat_s
        lon = -(lon_d + lon_m + lon_s)
    except:
        continue

    cl_str = s.get("Chloride_uM", "").strip()
    if not cl_str:
        continue
    try:
        cl = float(cl_str)
    except:
        continue

    date_str = s.get("Date", "").strip()
    from datetime import datetime
    try:
        dt = datetime.strptime(date_str, "%m/%d/%Y")
    except:
        continue

    if site_id not in well_data:
        well_data[site_id] = {"lat": lat, "lon": lon, "dates": [], "conc": []}
    well_data[site_id]["dates"].append(dt)
    well_data[site_id]["conc"].append(cl)

print(f"加载 {len(well_data)} 口有氯离子数据的井")

# ========== 3. 选择井群并准备数据 ==========
print("\n" + "="*70)
print("  [3/4] 准备验证数据")
print("="*70)

# 源位置: 处理床 (41.6465, -70.5439)
src_lat, src_lon = 41.6465, -70.5439

# 计算到源的距离
well_list = []
for sid, wd in well_data.items():
    if len(wd["conc"]) < 20:
        continue
    dlat = radians(wd["lat"] - src_lat)
    dlon = radians(wd["lon"] - src_lon)
    a = sin(dlat/2)**2 + cos(radians(src_lat))*cos(radians(wd["lat"]))*sin(dlon/2)**2
    dist = 2 * 6371000 * asin(sqrt(a))
    well_list.append({**wd, "site_id": sid, "dist": dist, "n": len(wd["conc"])})

well_list.sort(key=lambda w: w["dist"])

print(f"有>=20样本的井: {len(well_list)}")
print(f"距源最近的5口井:")
for w in well_list[:5]:
    print(f"  {w['site_id']}: {w['dist']:.0f}m, {w['n']}样本")

# 挑选10口最近的井
selected = well_list[:10]

# 生成(8, 10)浓度矩阵
conc_matrix = np.zeros((8, 10))
for w_idx, w in enumerate(selected):
    dates = np.array([d.timestamp() for d in w["dates"]])
    conc = np.array(w["conc"])
    idx_sort = np.argsort(dates)
    dates_s = dates[idx_sort]
    conc_s = conc[idx_sort]

    if len(conc_s) >= 8:
        sample_idx = np.linspace(0, len(conc_s)-1, 8, dtype=int)
        conc_matrix[:, w_idx] = conc_s[sample_idx]
    else:
        conc_matrix[:len(conc_s), w_idx] = conc_s
        conc_matrix[len(conc_s):, w_idx] = conc_s[-1]

# 标准化 (使用和训练数据相同的log标准化)
conc_log = np.log1p(np.abs(conc_matrix))
conc_log_mean = conc_log.mean()
conc_log_std = conc_log.std() + 1e-6
conc_norm = np.sign(conc_matrix) * (conc_log - conc_log_mean) / conc_log_std

# 模型输入: (1, 8, 10)
X_cape = torch.FloatTensor(conc_norm).unsqueeze(0)
H_cape = torch.zeros(1, 15, 20)  # 边界未知

print(f"\n验证数据shape: {X_cape.shape}")
print(f"氯离子浓度范围: [{conc_matrix.min():.1f}, {conc_matrix.max():.1f}] uM")

# ========== 4. 模型预测 ==========
print("\n" + "="*70)
print("  [4/4] 模型预测与结果分析")
print("="*70)

model.eval()
with torch.no_grad():
    # 边界未知预测
    pred = model(X_cape, H_cape)[0].numpy()[0]

# 反标准化
sm, ss = data["source_stats"]
pred_real = pred * ss + sm

src_x, src_y = pred_real[0], pred_real[1]
print(f"\n模型预测源位置 (归一化空间): [{pred[0]:.2f}, {pred[1]:.2f}]")
print(f"模型预测源位置 (真实空间): x={src_x:.1f}m, y={src_y:.1f}m")

# MODFLOW模拟域是 200m x 150m, 从(0,0)到(200,150)
# Cape Cod的实际坐标范围: 经度-70.55到-70.50, 纬度41.61到41.65
# 映射: 模型坐标 → 地理坐标
lon_range = (-70.55, -70.50)
lat_range = (41.61, 41.65)

pred_lon = lon_range[0] + (src_x / 200) * (lon_range[1] - lon_range[0])
pred_lat = lat_range[0] + (src_y / 150) * (lat_range[1] - lat_range[0])

print(f"\n映射到Cape Cod坐标:")
print(f"  预测源: ({pred_lat:.4f}, {pred_lon:.4f})")
print(f"  真实源: ({src_lat:.4f}, {src_lon:.4f}) (处理床)")
print(f"  差距: {((pred_lat-src_lat)*111000):.0f}m N/S, {((pred_lon-src_lon)*85000):.0f}m E/W")

# 计算实际距离
dlat = radians(pred_lat - src_lat)
dlon = radians(pred_lon - src_lon)
a = sin(dlat/2)**2 + cos(radians(src_lat))*cos(radians(pred_lat))*sin(dlon/2)**2
real_dist = 2 * 6371000 * asin(sqrt(a))
print(f"  地理距离: {real_dist:.0f}m")

# 评估结果
print(f"\n{'='*70}")
print(f"  Cape Cod真实验证结论")
print(f"{'='*70}")
if real_dist < 2000:
    print(f"  ✅ 模型在真实数据上成功定位！")
    print(f"  预测位置距已知源仅 {real_dist:.0f}m")
elif real_dist < 5000:
    print(f"  ⚠️ 模型定位在合理范围内")
    print(f"  预测位置距已知源 {real_dist:.0f}m (羽流全长~7km)")
else:
    print(f"  ❌ 模型未能正确定位")
    print(f"  预测位置距已知源 {real_dist:.0f}m")

print(f"\n真实源: 联合基地Cape Cod处理床")
print(f"预测源: ({pred_lat:.4f}, {pred_lon:.4f})")
print()
