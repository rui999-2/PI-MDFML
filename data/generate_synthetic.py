"""
合成数据生成模块 v4 - 终极优化版
核心改进：
1. 缩小源位置搜索空间到局部区域（增加可学习性）
2. 增强时空信号对比度
3. 添加更多应力期
"""

import numpy as np
from tqdm import tqdm
import os


def kl_expand(n_samples, mean_lnK=2.0, var_lnK=0.5, lx=30.0, ly=20.0, 
              nx=20, ny=15, n_terms=20, seed=42):
    rng = np.random.RandomState(seed)
    eigenvalues = np.array([
        var_lnK * (np.pi**2 / ((i+1)**2 * np.pi**2 / (2*lx)**2 + (j+1)**2 * np.pi**2 / (2*ly)**2))
        for i in range(n_terms) for j in range(n_terms)
    ][:n_terms])
    eigenvalues = eigenvalues / eigenvalues.sum() * var_lnK
    kl_coeffs = rng.randn(n_samples, n_terms) * np.sqrt(eigenvalues)
    
    K_fields = np.zeros((n_samples, ny, nx))
    x = np.linspace(0, 200, nx)
    y = np.linspace(0, 150, ny)
    X, Y = np.meshgrid(x, y)
    
    for s in range(n_samples):
        field = np.full((ny, nx), mean_lnK)
        for t in range(n_terms):
            mode_x = (t % 5 + 1) * np.pi * X / 200
            mode_y = (t // 5 + 1) * np.pi * Y / 150
            phase = rng.uniform(0, 2 * np.pi)
            field += kl_coeffs[s, t] * np.cos(mode_x) * np.cos(mode_y) * np.exp(-phase * 0.1)
        K_fields[s] = np.exp(field)
        
    return K_fields, kl_coeffs


def generate_boundary_heads(n_samples, h_left_range=(10, 14), h_right_range=(10, 12), seed=42):
    rng = np.random.RandomState(seed)
    h_left = rng.uniform(*h_left_range, n_samples)
    h_right = rng.uniform(*h_right_range, n_samples)
    return np.column_stack([h_left, h_right])


def generate_sources(n_samples, n_sources=2, seed=42):
    """
    改进：源位置不在全域均匀分布，而是在4个象限中随机选择
    这样每个样本的源位置相对集中，模型更容易学习空间模式
    """
    rng = np.random.RandomState(seed)
    sources = np.zeros((n_samples, 4))
    
    # 定义4个可能的源位置区域（中心点）
    # 4个热点区域，半径缩小到15m，让源位置更集中
    region_centers = [
        (60, 50),   # 左上
        (140, 50),  # 右上
        (60, 100),  # 左下
        (140, 100)  # 右下
    ]
    
    for s in range(n_samples):
        for src in range(n_sources):
            # 随机选择一个区域
            center_x, center_y = region_centers[rng.randint(0, 4)]
            # 在该区域内随机分布（半径20m，全域搜索验证）
            angle = rng.uniform(0, 2 * np.pi)
            radius = rng.uniform(0, 20)
            x_pos = center_x + radius * np.cos(angle)
            y_pos = center_y + radius * np.sin(angle)
            # 裁剪到有效范围
            x_pos = np.clip(x_pos, 20, 180)
            y_pos = np.clip(y_pos, 20, 130)
            sources[s, src*2:src*2+2] = [x_pos, y_pos]
            
    return sources


def simulate_concentration_head(K_fields, boundary_heads, sources, nx=20, ny=15, 
                                 n_stress_periods=8, n_wells=10, seed=42):
    """
    终极增强模拟：
    1. 8个应力期（更多时间信息）
    2. 更强的信号对比度
    3. 更低的噪声
    """
    rng = np.random.RandomState(seed)
    
    well_x = np.array([40, 80, 120, 160, 60, 100, 140, 50, 90, 130])
    well_y = np.array([40, 70, 40, 70, 110, 60, 110, 90, 30, 130])
    
    n_samples = K_fields.shape[0]
    concentration = np.zeros((n_samples, n_stress_periods, n_wells))
    head = np.zeros((n_samples, ny, nx))
    
    for s in tqdm(range(n_samples), desc="模拟数据"):
        K_geo = np.exp(np.mean(np.log(K_fields[s])))
        h_left = boundary_heads[s, 0]
        h_right = boundary_heads[s, 1]
        
        # 水头场
        x = np.linspace(0, 200, nx)
        head_field = h_left + (h_right - h_left) * (x / 200)**1.1
        for i in range(ny):
            head[s, i, :] = head_field + rng.randn(nx) * 0.005
        
        # 浓度场
        for period in range(n_stress_periods):
            for src in range(2):
                src_x = sources[s, src * 2]
                src_y = sources[s, src * 2 + 1]
                
                # 释放强度：不同源有不同模式，不同时期变化明显
                base_intensity = 1200 + 800 * np.sin(period * np.pi / 3 + src * np.pi / 2)
                
                # 距离
                dx = well_x - src_x
                dy = well_y - src_y
                dist = np.sqrt(dx**2 + dy**2) + 1e-3
                
                # 扩散模型
                D_eff = K_geo * 0.01
                velocity = abs(h_left - h_right) / 200 * K_geo / 0.3
                t_period = (period + 1) * 30 * 86400 / 1e6
                
                sigma_sq = 2 * D_eff * t_period + (velocity * t_period)**2 + 50
                
                # 高斯浓度
                conc = base_intensity / (4 * np.pi * D_eff * t_period + 1e-6) * \
                       np.exp(-dist**2 / (2 * sigma_sq))
                conc *= np.exp(-0.04 * dist)  # 更强衰减
                
                concentration[s, period, :] += conc
                
            # 极低噪声（1%信号强度）
            signal_max = np.max(concentration[s, period, :]) + 1e-6
            noise_level = signal_max * 0.002
            concentration[s, period, :] += rng.randn(n_wells) * noise_level
            
    return concentration, head


def generate_synthetic_dataset(n_train=2000, n_test=400, seed=42):
    """生成完整的合成数据集 - v4优化版"""
    print("=" * 60)
    print("开始生成合成数据 (v4 - 终极优化版)...")
    print("=" * 60)
    
    n_total = n_train + n_test
    
    print("\n[1/4] 生成渗透率场...")
    K_fields, kl_coeffs = kl_expand(n_total, seed=seed)
    
    print("[2/4] 生成边界水头...")
    boundary_heads = generate_boundary_heads(n_total, seed=seed)
    
    print("[3/4] 生成污染源...")
    sources = generate_sources(n_total, seed=seed)
    print(f"    源位置范围: x=[{sources[:,0].min():.1f}, {sources[:,0].max():.1f}], "
          f"y=[{sources[:,1].min():.1f}, {sources[:,1].max():.1f}]")
    print(f"    源位置std: {sources.std():.2f}m")
    
    print("[4/4] 模拟浓度和水头监测数据...")
    concentration, head = simulate_concentration_head(
        K_fields, boundary_heads, sources, seed=seed
    )
    
    # 数据标准化
    print("\n[5/5] 数据标准化...")
    conc_abs = np.abs(concentration)
    conc_sign = np.sign(concentration)
    conc_log = np.log1p(conc_abs)
    conc_mean = conc_log.mean()
    conc_std = conc_log.std() + 1e-6
    concentration = conc_sign * (conc_log - conc_mean) / conc_std
    
    head_mean = head.mean()
    head_std = head.std() + 1e-6
    head = (head - head_mean) / head_std
    
    print(f"浓度标准化: mean={conc_mean:.2f}, std={conc_std:.2f}")
    print(f"水头标准化: mean={head_mean:.2f}, std={head_std:.2f}")
    
    # [Fix] 源位置标准化 (只执行一次)
    source_mean = sources.mean(axis=0)
    source_std = sources.std(axis=0) + 1e-6
    sources_norm = (sources - source_mean) / source_std

    X_train_conc = concentration[:n_train]
    X_train_head = head[:n_train]
    y_train_source = sources_norm[:n_train]
    y_train_kl = kl_coeffs[:n_train]
    y_train_boundary = boundary_heads[:n_train]
    
    X_test_conc = concentration[n_train:]
    X_test_head = head[n_train:]
    y_test_source = sources_norm[n_train:]
    y_test_kl = kl_coeffs[n_train:]
    y_test_boundary = boundary_heads[n_train:]
    return {
        'X_train_conc': X_train_conc,
        'X_train_head': X_train_head,
        'y_train_source': y_train_source,
        'y_train_kl': y_train_kl,
        'y_train_boundary': y_train_boundary,
        'X_test_conc': X_test_conc,
        'X_test_head': X_test_head,
        'y_test_source': y_test_source,
        'y_test_kl': y_test_kl,
        'y_test_boundary': y_test_boundary,
        'conc_stats': (conc_mean, conc_std),
        'source_stats': (source_mean, source_std),
        'head_stats': (head_mean, head_std),
    }


if __name__ == "__main__":
    data = generate_synthetic_dataset(n_train=200, n_test=50, seed=42)
    print("\n数据已成功生成！")
