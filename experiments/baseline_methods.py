"""
传统基线方法对比
用于论文中的基线对比实验

包含:
1. 粒子滤波 (Particle Filter) - 基于蒙特卡洛的序贯估计
2. 简化集合卡尔曼滤波 (EnKF) - 数据同化经典方法
3. 网格搜索 (Grid Search) - 暴力优化基线
"""

import numpy as np
import torch
from scipy.optimize import minimize
from tqdm import tqdm


def simulate_concentration_simple(source_x, source_y, well_x, well_y, K_mean=10, 
                                   recharge=0.001, time=365, distance_factor=0.01):
    """
    简化的浓度模拟函数 (高斯扩散近似)
    用于粒子滤波和EnKF的"前向模型"
    
    参数:
        source_x, source_y: 源位置 (m)
        well_x, well_y: 监测井位置 (m)
        K_mean: 平均渗透率 (m/d)
        recharge: 补给率
        time: 时间 (天)
        distance_factor: 距离衰减因子
    
    返回:
        concentration: (n_wells,) 各井的浓度
    """
    dx = well_x - source_x
    dy = well_y - source_y
    dist = np.sqrt(dx**2 + dy**2) + 1e-6
    
    # 达西流速
    velocity = K_mean * recharge / 0.3  # 简化
    
    # 高斯扩散
    sigma_sq = 2 * K_mean * 0.01 * time + (velocity * time / 1e6)**2
    conc = 1000 / (4 * np.pi * K_mean * 0.01 * time + 1e-6) * np.exp(-dist**2 / (2 * sigma_sq + 1))
    conc *= np.exp(-distance_factor * dist)
    
    return conc


def particle_filter(observed_conc, well_x, well_y, n_particles=500, n_iterations=50, 
                    source_bounds=None, noise_std=50):
    """
    粒子滤波 - 地下水污染源定位基线方法
    
    原理:
    1. 初始化N个随机粒子(源位置候选)
    2. 每个粒子用前向模型计算预测浓度
    3. 根据观测数据计算粒子权重
    4. 重采样高权重粒子
    5. 迭代n_iterations次
    
    参数:
        observed_conc: (n_time, n_wells) 观测浓度
        well_x, well_y: 监测井坐标
        n_particles: 粒子数
        n_iterations: 迭代次数
        source_bounds: (xmin, xmax, ymin, ymax) 搜索范围
        noise_std: 观测噪声标准差
    
    返回:
        estimated_source: (4,) 估计的2个源位置
        uncertainty: (4,) 估计的不确定性
    """
    if source_bounds is None:
        source_bounds = (20, 180, 20, 130)
    
    xmin, xmax, ymin, ymax = source_bounds
    n_wells = len(well_x)
    n_time = observed_conc.shape[0]
    
    # 初始化粒子: 每个粒子包含2个源的位置 (4维)
    particles = np.random.uniform(
        [xmin, ymin, xmin, ymin],
        [xmax, ymax, xmax, ymax],
        size=(n_particles, 4)
    )
    
    weights = np.ones(n_particles) / n_particles
    
    for iteration in range(n_iterations):
        # 前向模型: 为每个粒子计算预测浓度
        predictions = np.zeros((n_particles, n_time, n_wells))
        for p in range(n_particles):
            for t in range(n_time):
                predictions[p, t, :] = simulate_concentration_simple(
                    particles[p, 0], particles[p, 1],
                    well_x, well_y,
                    time=t * 30  # 每期30天
                )
        
        # 计算权重 (基于似然)
        for p in range(n_particles):
            log_likelihood = 0
            for t in range(n_time):
                residual = observed_conc[t, :] - predictions[p, t, :]
                log_likelihood -= np.sum(residual**2) / (2 * noise_std**2)
            weights[p] = np.exp(log_likelihood - np.max(log_likelihood))  # 数值稳定
        
        weights /= weights.sum()
        
        # 重采样
        if np.min(weights) < 1e-10:
            indices = np.random.choice(n_particles, size=n_particles, p=weights)
            particles = particles[indices].copy()
            weights = np.ones(n_particles) / n_particles
    
    # 最终估计: 加权平均
    estimated_source = (particles * weights[:, np.newaxis]).sum(axis=0)
    uncertainty = np.sqrt((weights[:, np.newaxis] * (particles - estimated_source[np.newaxis, :])**2).sum(axis=0))
    
    return estimated_source, uncertainty, weights


def ensemble_kf(observed_conc, well_x, well_y, n_ensemble=100, n_iterations=30,
                source_bounds=None, noise_std=50):
    """
    简化集合卡尔曼滤波 (EnKF) - 数据同化基线方法
    
    原理:
    1. 初始化N个集合成员(源位置候选)
    2. 前向传播: 每个成员预测浓度
    3. 卡尔曼增益更新: 结合观测修正成员
    4. 迭代
    
    参数同 particle_filter
    返回同 particle_filter
    """
    if source_bounds is None:
        source_bounds = (20, 180, 20, 130)
    
    xmin, xmax, ymin, ymax = source_bounds
    
    # 初始化集合
    members = np.random.uniform(
        [xmin, ymin, xmin, ymin],
        [xmax, ymax, xmax, ymax],
        size=(n_ensemble, 4)
    )
    
    R = noise_std**2 * np.eye(10)  # 观测协方差 (10个井)
    Q = 100**2 * np.eye(4)  # 过程噪声协方差 (4维源位置)
    
    for iteration in range(n_iterations):
        # 前向传播
        predictions = np.zeros((n_ensemble, 8, 10))
        for m in range(n_ensemble):
            for t in range(8):
                predictions[m, t, :] = simulate_concentration_simple(
                    members[m, 0], members[m, 1],
                    well_x, well_y,
                    time=t * 30
                )
        
        # 卡尔曼更新 (简化版: 每个时间步独立更新)
        for t in range(8):
            obs = observed_conc[t, :]
            
            # 计算残差
            residuals = predictions[:, t, :] - obs[np.newaxis, :]  # (N, 10)
            
            # 观测协方差
            H = residuals  # 简化: 雅可比矩阵用残差近似
            
            # 卡尔曼增益
            PHt = np.cov(residuals.T) + R  # (10, 10)
            K = np.linalg.solve(PHt, residuals.T).T  # (N, 10) -> (N, 4) via Jacobian approx
            
            # 更新成员
            members += K @ residuals.T / n_ensemble
    
    # 最终估计
    estimated_source = members.mean(axis=0)
    uncertainty = members.std(axis=0)
    
    return estimated_source, uncertainty


def grid_search(observed_conc, well_x, well_y, resolution=10, source_bounds=None):
    """
    网格搜索 - 最简单的基线方法
    
    在全空间网格上枚举所有可能的源位置，选择最优的
    计算量大，但可以作为性能上限参考
    
    参数:
        resolution: 网格分辨率 (m)
    
    返回:
        best_source: 最佳源位置估计
        best_rmse: 对应的RMSE
    """
    if source_bounds is None:
        source_bounds = (20, 180, 20, 130)
    
    xmin, xmax, ymin, ymax = source_bounds
    
    x_grid = np.arange(xmin, xmax, resolution)
    y_grid = np.arange(ymin, ymax, resolution)
    
    best_rmse = float("inf")
    best_source = None
    
    for x in x_grid:
        for y in y_grid:
            predicted = simulate_concentration_simple(x, y, well_x, well_y, time=120)
            rmse = np.sqrt(np.mean((predicted - observed_conc[2, :])**2))
            if rmse < best_rmse:
                best_rmse = rmse
                best_source = np.array([x, y, x + 20, y + 20])  # 假设2个源
    
    return best_source, best_rmse


def evaluate_baseline(baseline_name, observed_conc, well_x, well_y, true_source, 
                      source_bounds=None):
    """
    统一评估接口
    """
    import time
    start = time.time()
    
    if baseline_name == "particle_filter":
        est, unc, wts = particle_filter(observed_conc, well_x, well_y, 
                                          source_bounds=source_bounds)
    elif baseline_name == "ensemble_kf":
        est, unc = ensemble_kf(observed_conc, well_x, well_y,
                                source_bounds=source_bounds)
    elif baseline_name == "grid_search":
        est, rmse = grid_search(observed_conc, well_x, well_y, resolution=10,
                                 source_bounds=source_bounds)
        return {"estimated_source": est, "rmse": rmse, "time": time.time()-start,
                "method": baseline_name}
    else:
        raise ValueError(f"Unknown baseline: {baseline_name}")
    
    # 计算RMSE (真实空间)
    if source_bounds is None:
        source_bounds = (20, 180, 20, 130)
    sm = np.array([(source_bounds[0]+source_bounds[1])/2, (source_bounds[2]+source_bounds[3])/2]*2)
    ss = np.array([(source_bounds[1]-source_bounds[0])/4]*4)
    
    est_real = est * ss + sm
    true_real = true_source * ss + sm
    rmse = np.sqrt(np.mean((est_real - true_real)**2))
    
    elapsed = time.time() - start
    
    return {
        "estimated_source": est,
        "uncertainty": unc if baseline_name != "grid_search" else None,
        "rmse": rmse,
        "time": elapsed,
        "method": baseline_name
    }
