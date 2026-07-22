"""
Cape Cod 真实数据验证脚本

用USGS Cape Cod废水羽流数据验证PI-MDFML模型
"""
import sys, os, math
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch


def load_cape_cod_data():
    """加载Cape Cod数据并提取模型可用的格式"""
    import csv

    # 加载水质数据
    samples = []
    base_dir = os.path.dirname(os.path.dirname(__file__))  # 项目根目录
    qw_path = os.path.join(base_dir, "cape_cod_data",
                           "queries", "QRY_QWSamplesFormatted_v1.1.csv")
    with open(qw_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            samples.append(row)

    # 加载水头数据
    heads = {}
    wl_path = os.path.join(base_dir, "cape_cod_data",
                           "queries", "QRY_AverageWellWaterLevel.csv")
    with open(wl_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            site_raw = row["SiteID"].strip()
            # 处理科学计数法 (如 4.13443070330901e+14 → "413443070330901")
            try:
                site_id = str(int(float(site_raw)))
            except:
                site_id = site_raw
            try:
                elev = float(row["LandSurfaceAltitude_ftmsl"])
                depth = float(row["AvgOfDepthToWater_ftbls"])
                head_ft = elev - depth  # 水头 = 地表高程 - 埋深
                heads[site_id] = head_ft * 0.3048  # 英尺→米
            except:
                pass

    print(f"加载 {len(samples)} 个水质样本, {len(heads)} 个水头记录")
    return samples, heads


def extract_well_timeseries(samples, heads, tracer="Chloride_uM",
                            min_samples=20):
    """提取适合模型验证的井群时间序列"""
    from collections import defaultdict
    from datetime import datetime

    # 按井ID分组
    well_data = defaultdict(lambda: {"dates": [], "conc": [], "lat": None, "lon": None})

    for s in samples:
        site_id = s.get("USGSSiteID", "").strip()
        if not site_id:
            continue

        # 日期
        date_str = s.get("Date", "")
        try:
            dt = datetime.strptime(date_str.strip(), "%m/%d/%Y")
        except:
            continue

        # 浓度
        conc_str = s.get(tracer, "").strip()
        if not conc_str:
            continue
        try:
            conc = float(conc_str)
        except:
            continue

        # 坐标: USGS格式 DDMMSS.ss (如 413731=41°37'31", 413703.64=41°37'03.64")
        lat_str = s.get("Latitude_NAD27", "").strip()
        lon_str = s.get("Longitude_NAD27", "").strip()
        if len(lat_str) >= 5 and len(lon_str) >= 5:
            try:
                lat_d = float(lat_str[:2])
                lat_m = float(lat_str[2:4]) / 60
                lat_s = float(lat_str[4:]) / 3600  # 剩余部分为秒(可能含小数)
                lon_d = float(lon_str[:3])
                lon_m = float(lon_str[3:5]) / 60
                lon_s = float(lon_str[5:]) / 3600
                if lon_d > 180:  # 前导零丢失(如703236→0703236)
                    lon_str = "0" + lon_str  # 补回前导零
                    lon_d = float(lon_str[:3])
                    lon_m = float(lon_str[3:5]) / 60
                    lon_s = float(lon_str[5:]) / 3600
                lat = lat_d + lat_m + lat_s
                lon = -(lon_d + lon_m + lon_s)  # 西经为负
            except:
                continue

        well_data[site_id]["dates"].append(dt)
        well_data[site_id]["conc"].append(conc)
        well_data[site_id]["lat"] = lat
        well_data[site_id]["lon"] = lon

    # 筛选有足够样本且有坐标的井
    candidates = []
    for site_id, data in well_data.items():
        if len(data["conc"]) >= min_samples and data["lat"] is not None:
            candidates.append({
                "site_id": site_id,
                "lat": data["lat"],
                "lon": data["lon"],
                "n_samples": len(data["conc"]),
                "dates": np.array([d.timestamp() for d in data["dates"]]),
                "conc": np.array(data["conc"]),
                "head": heads.get(site_id, np.nan),
                "has_head": site_id in heads,
            })

    print(f"\n{tracer} 追踪: 找到 {len(candidates)} 口符合条件的井")
    wells_with_head = sum(1 for c in candidates if c["has_head"])
    print(f"  其中 {wells_with_head} 口有水头数据")

    return candidates


def find_plume_wells(candidates, source_lat=41.64, source_lon=-70.52):
    """找到沿羽流方向排列的井群"""
    # 污水处理床大致坐标: 41.64°N, 70.52°W
    # 羽流向东南方向延伸约4.5英里到Vineyard Sound

    from math import radians, sin, cos, sqrt, asin

    source = (source_lat, source_lon)

    for c in candidates:
        well = (c["lat"], c["lon"])
        # Haversine公式计算距离
        R = 6371000  # 地球半径(m)
        d_lat = radians(c["lat"] - source_lat)
        d_lon = radians(c["lon"] - source_lon)
        a = sin(d_lat/2)**2 + cos(radians(source_lat))*cos(radians(c["lat"]))*sin(d_lon/2)**2
        c_dist = 2 * R * asin(sqrt(a))
        
        # 方位角
        y = sin(d_lon) * cos(radians(c["lat"]))
        x = cos(radians(source_lat))*sin(radians(c["lat"])) - sin(radians(source_lat))*cos(radians(c["lat"]))*cos(d_lon)
        bearing = (math.degrees(math.atan2(y, x)) + 360) % 360
        
        c["dist_m"] = c_dist
        c["bearing_deg"] = bearing

    # 排序: 按距离
    sorted_wells = sorted(candidates, key=lambda c: c["dist_m"])

    print(f"\n沿羽流方向的井群 (源: {source_lat}, {source_lon}):")
    print(f"{'距离(m)':<12} {'井ID':<22} {'样本数':<8} {'水头':<8}")
    print("-" * 50)
    for c in sorted_wells[:15]:
        head_str = f"{c['head']:.1f}m" if c["has_head"] else "N/A"
        print(f"{c['dist_m']:<12.0f} {c['site_id'][:20]:<22} {c['n_samples']:<8} {head_str}")

    return sorted_wells


def prepare_validation_data(wells, n_wells=10, n_time=8):
    """将真实数据转换成模型输入格式"""
    # 选择最近的n_wells口井
    selected = wells[:n_wells * 2]  # 多选一些备用
    if len(selected) < n_wells:
        print(f"警告: 只有 {len(selected)} 口井, 需要 {n_wells}")
        return None

    # 对每口井, 在时间轴上均匀采样n_time个点
    conc_matrix = np.zeros((n_time, n_wells))
    for w in range(n_wells):
        well = selected[w]
        dates = well["dates"]
        conc = well["conc"]

        # 按时间排序
        idx = np.argsort(dates)
        dates_sorted = dates[idx]
        conc_sorted = conc[idx]

        # 均匀采样n_time个时间点
        if len(conc_sorted) >= n_time:
            sample_idx = np.linspace(0, len(conc_sorted) - 1, n_time, dtype=int)
            conc_matrix[:, w] = conc_sorted[sample_idx]
        else:
            # 不足的用最后值填充
            conc_matrix[:len(conc_sorted), w] = conc_sorted
            conc_matrix[len(conc_sorted):, w] = conc_sorted[-1]

    # 对数标准化
    conc_log = np.log1p(np.abs(conc_matrix))
    conc_mean = conc_log.mean()
    conc_std = conc_log.std() + 1e-6
    conc_norm = np.sign(conc_matrix) * (conc_log - conc_mean) / conc_std

    return conc_norm[np.newaxis, :, :]  # (1, 8, 10)


def validate_real_data():
    """完整验证流程"""
    print("=" * 70)
    print("  Cape Cod 真实数据验证")
    print("=" * 70)

    # 1. 加载数据
    print("\n[1/4] 加载Cape Cod数据...")
    samples, heads = load_cape_cod_data()

    # 2. 提取井群时间序列 (使用氯离子Cl⁻作为保守示踪剂)
    print("\n[2/4] 提取示踪剂时间序列...")
    wells = extract_well_timeseries(samples, heads, tracer="Chloride_uM")

    # 3. 找到沿羽流方向的井
    print("\n[3/4] 定位沿羽流井群...")
    sorted_wells = find_plume_wells(wells)

    # 4. 准备模型输入
    print("\n[4/4] 准备验证数据...")
    conc_input = prepare_validation_data(sorted_wells)
    if conc_input is not None:
        print(f"\n验证数据格式: {conc_input.shape}")
        print(f"浓度范围: [{conc_input.min():.2f}, {conc_input.max():.2f}]")

    # 加载训练好的模型并预测
    print("\n" + "=" * 70)
    print("  加载模型进行预测验证...")
    print("=" * 70)

    model_path = os.path.join(os.path.dirname(__file__), "results", "v9_complete_results.npz")
    if os.path.exists(model_path):
        print(f"找到训练结果: {model_path}")
        # 这里需要实际训练好的模型文件
        # 目前先输出数据质量报告
    else:
        print("未找到模型文件, 先输出数据概览")

    print(f"\n数据质量报告:")
    print(f"  - 总水质样本数: {len(samples):,}")
    print(f"  - 有水头记录的井: {sum(1 for s in sorted_wells[:20] if s['has_head'])}/20")
    print(f"  - 距源最近的井: {sorted_wells[0]['dist_m']:.0f}m" if sorted_wells else "")
    print(f"  - 距源最远的井: {sorted_wells[-1]['dist_m']:.0f}m" if sorted_wells else "")

    print(f"\n✅ Cape Cod数据验证准备就绪!")
    print(f"可以用这 {len(sorted_wells)} 口井的氯离子数据训练/验证模型")

    return sorted_wells


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracer", default="Chloride_uM",
                        choices=["Chloride_uM", "Nitrate_uM", "Ammonium_uM"])
    args = parser.parse_args()
    validate_real_data()
