"""
MODFLOW 6 辅助数据生成器

核心策略:
  1. 使用 MODFLOW 6 计算真实水头场 (替代高斯近似)
  2. 基于MODFLOW流速场做简化溶质运移 (避免复杂GWT设置)
  3. 保持和原 generate_synthetic.py 相同的输出格式

这比纯高斯扩散更真实，比完整MT3DMS更实用
"""

import numpy as np
import os
import shutil
import sys
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from data.generate_synthetic import kl_expand, generate_sources, generate_boundary_heads

MF6_EXE = os.path.join(os.path.dirname(__file__), "..", "modflow_exe", "mf6.exe")
WS = os.path.join(os.path.dirname(__file__), "..", "modflow_workspace")

NCOL, NROW = 20, 15
DELR = 10.0
DELC = 10.0
BOTM = -20.0
TOP = 0.0

well_x = np.array([40, 80, 120, 160, 60, 100, 140, 50, 90, 130])
well_y = np.array([40, 70, 40, 70, 110, 60, 110, 90, 30, 130])


def build_mf6_flow(sim_path, k_grid, h_left, h_right):
    """仅构建MODFLOW 6流模型，返回模拟对象"""
    import flopy
    if os.path.exists(sim_path):
        shutil.rmtree(sim_path)
    os.makedirs(sim_path)

    sim = flopy.mf6.MFSimulation(sim_ws=sim_path, exe_name=MF6_EXE)
    td = flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(1.0, 1, 1.0)], time_units="DAYS")
    ims = flopy.mf6.ModflowIms(sim, complexity="MODERATE")

    gwf = flopy.mf6.ModflowGwf(sim, modelname="flow", save_flows=True)
    dis = flopy.mf6.ModflowGwfdis(gwf, nrow=NROW, ncol=NCOL, delr=DELR, delc=DELC, top=TOP, botm=BOTM)
    ic = flopy.mf6.ModflowGwfic(gwf, strt=(h_left + h_right) / 2)
    npf = flopy.mf6.ModflowGwfnpf(gwf, k=k_grid, icelltype=0)

    chd_data = [[(0, i, 0), h_left] for i in range(NROW)] + \
               [[(0, i, NCOL - 1), h_right] for i in range(NROW)]
    chd = flopy.mf6.ModflowGwfchd(gwf, stress_period_data={0: chd_data})

    oc = flopy.mf6.ModflowGwfoc(gwf, head_filerecord="flow.hds",
                                 saverecord=[("HEAD", "ALL")])
    return sim


def simulate_flow(k_grid, h_left, h_right, sim_id=0):
    """运行MODFLOW流模型并返回水头场"""
    sim_path = os.path.join(WS, f"flow_{sim_id:04d}")
    try:
        sim = build_mf6_flow(sim_path, k_grid, h_left, h_right)
        sim.write_simulation()
        sim.run_simulation(silent=True)

        import flopy.utils.binaryfile as bf
        hds_file = os.path.join(sim_path, "flow.hds")
        if not os.path.exists(hds_file):
            raise FileNotFoundError(f"水头文件不存在: {hds_file}")

        hdsobj = bf.HeadFile(hds_file)
        times = hdsobj.get_times()
        head = hdsobj.get_data(totim=times[-1])  # (NLAY, NROW, NCOL)
        if head.ndim == 3:
            head = head[0]  # 取第1层 (单层模型)
        return head
    except Exception as e:
        print(f"  MODFLOW模拟 {sim_id} 失败: {e}")
        # 退回解析解
        x = np.linspace(0, NCOL * DELR, NCOL)
        head = np.tile(h_left + (h_right - h_left) * (x / (NCOL * DELR)), (NROW, 1))
        return head


def compute_transport(head, k_grid, source_x, source_y, porosity=0.3):
    """
    基于MODFLOW水头场计算简化溶质运移

    1. 从水头场计算达西流速
    2. 从源位置释放示踪剂
    3. 高斯扩散 + 对流
    """
    n_stress = 8
    n_wells = 10

    # 计算达西流速场
    grad_x = np.zeros((NROW, NCOL))
    grad_y = np.zeros((NROW, NCOL))
    grad_x[:, 1:-1] = (head[:, 2:] - head[:, :-2]) / (2 * DELR)
    grad_x[:, 0] = (head[:, 1] - head[:, 0]) / DELR
    grad_x[:, -1] = (head[:, -1] - head[:, -2]) / DELR
    grad_y[1:-1, :] = (head[:-2, :] - head[2:, :]) / (2 * DELC)  # MODFLOW y向上为正
    grad_y[0, :] = (head[0, :] - head[1, :]) / DELC
    grad_y[-1, :] = (head[-2, :] - head[-1, :]) / DELC

    # 达西流速: q = -K * grad(h)  (用负号因为水从高到低流)
    vx = -k_grid * grad_x / porosity  # 实际流速
    vy = -k_grid * grad_y / porosity

    # 在源位置计算局部流速
    src_col = int(source_x / DELR)
    src_row = int((NROW * DELC - source_y) / DELC)
    src_col = np.clip(src_col, 0, NCOL - 1)
    src_row = np.clip(src_row, 0, NROW - 1)

    v_src_x = vx[src_row, src_col]
    v_src_y = vy[src_row, src_col]

    concentration = np.zeros((n_stress, n_wells))

    for period in range(n_stress):
        t = (period + 1) * 30  # 天数

        # 机械弥散 (随流速变化)
        alpha_l = 5.0  # 纵向弥散度
        alpha_t = 1.0  # 横向弥散度
        D_l = alpha_l * np.sqrt(v_src_x**2 + v_src_y**2) + 0.01
        D_t = alpha_t * np.sqrt(v_src_x**2 + v_src_y**2) + 0.01

        # 假设对流方向主要是x方向，计算各井的浓度
        for w in range(n_wells):
            dx = well_x[w] - source_x
            dy = well_y[w] - source_y

            # 沿流向旋转坐标系
            flow_angle = np.arctan2(v_src_y, v_src_x) if abs(v_src_x) > 1e-10 else 0
            cos_a = np.cos(flow_angle)
            sin_a = np.sin(flow_angle)
            xi = dx * cos_a + dy * sin_a  # 纵向距离
            eta = -dx * sin_a + dy * cos_a  # 横向距离

            # 只有在下游方向才有显著浓度
            if xi < 0:
                continue

            # 2D对流-弥散解析解
            base_intensity = 1200 + 800 * np.sin(period * np.pi / 3)
            denom = 4 * np.pi * t * np.sqrt(D_l * D_t) + 1e-6
            conc = base_intensity / denom * \
                   np.exp(-(xi - np.sqrt(v_src_x**2 + v_src_y**2) * t)**2 / (4 * D_l * t + 1)) * \
                   np.exp(-eta**2 / (4 * D_t * t + 1))
            conc *= np.exp(-0.04 * np.sqrt(dx**2 + dy**2))  # 衰减项

            concentration[period, w] = conc

    # 添加噪声 (0.2%信号强度，和之前一致)
    for period in range(n_stress):
        signal_max = np.max(concentration[period, :]) + 1e-6
        noise = signal_max * 0.002 * np.random.randn(n_wells)
        concentration[period, :] += noise

    return concentration


def generate_modflow_dataset(n_train=2000, n_test=400, seed=42):
    """生成基于MODFLOW水头的完整数据集"""
    print("=" * 60)
    print("  MODFLOW 6 真实感数据生成器")
    print("  水头: MODFLOW 6 数值模拟")
    print("  运移: 基于流速场的对流-弥散")
    print("=" * 60)

    n_total = n_train + n_test
    rng = np.random.RandomState(seed)

    if os.path.exists(WS):
        shutil.rmtree(WS)
    os.makedirs(WS)

    print("\n[1/4] 生成渗透率场...")
    K_fields, kl_coeffs = kl_expand(n_total, seed=seed)

    print("[2/4] 生成边界水头和源位置...")
    boundary_heads = generate_boundary_heads(n_total, seed=seed)
    sources = generate_sources(n_total, seed=seed)

    print(f"[3/4] MODFLOW 水头模拟 ({n_total}个样本)...")
    head_list = []
    for s in tqdm(range(n_total), desc="MODFLOW"):
        head = simulate_flow(K_fields[s], boundary_heads[s, 0],
                             boundary_heads[s, 1], sim_id=s)
        head_list.append(head)
    head = np.array(head_list)

    print("[4/4] 基于流速场的溶质运移计算...")
    concentration_list = []
    for s in tqdm(range(n_total), desc="Transport"):
        conc = compute_transport(
            head[s], K_fields[s],
            sources[s, 0], sources[s, 1]
        )
        concentration_list.append(conc)
    concentration = np.array(concentration_list)

    # 标准化 (和generate_synthetic.py一致)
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

    source_mean = sources.mean(axis=0)
    source_std = sources.std(axis=0) + 1e-6
    sources_norm = (sources - source_mean) / source_std

    # 分训练/测试
    data = {
        'X_train_conc': concentration[:n_train],
        'X_train_head': head[:n_train],
        'y_train_source': sources_norm[:n_train],
        'y_train_kl': kl_coeffs[:n_train],
        'y_train_boundary': boundary_heads[:n_train],
        'X_test_conc': concentration[n_train:],
        'X_test_head': head[n_train:],
        'y_test_source': sources_norm[n_train:],
        'y_test_kl': kl_coeffs[n_train:],
        'y_test_boundary': boundary_heads[n_train:],
        'conc_stats': (conc_mean, conc_std),
        'source_stats': (source_mean, source_std),
        'head_stats': (head_mean, head_std),
    }

    shutil.rmtree(WS, ignore_errors=True)
    print(f"\nMODFLOW数据生成完成!")
    print(f"  训练: {n_train}, 测试: {n_test}")
    return data


if __name__ == "__main__":
    print("测试: 生成5个样本验证MODFLOW流程...")
    data = generate_modflow_dataset(n_train=3, n_test=2, seed=42)
    print(f"\n浓度shape: {data['X_train_conc'].shape}")
    print(f"水头shape: {data['X_train_head'].shape}")
    print(f"浓度范围: [{data['X_train_conc'].min():.2f}, {data['X_train_conc'].max():.2f}]")
    print(f"水头(标准化前)范围: {data['head_stats']}")
    print("验证通过!" if data['X_train_conc'].shape == (3, 8, 10) else "失败")
