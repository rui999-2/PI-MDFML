"""
可微分2D有限差分数值求解器 — 替代解析解模型

求解 2D 对流-弥散方程 (ADE):
  ∂C/∂t = -∇·(vC) + ∇·(D·∇C) + S

使用显式有限差分法:
  - 对流: 一阶迎风格式 (稳定)
  - 弥散: 各向异性张量, 中心差分
  - 源: 双线性分配到网格节点
  - 时间推进: 动态子时间步 (CFL条件)
  - 边界: 零通量 (Neumann ∂C/∂n=0)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DifferentiableFDMSolver(nn.Module):
    """
    可微分2D有限差分数值求解器

    输入:
        source: (batch, 4) 2个源物理坐标 (x1,y1,x2,y2)
        head:   (batch, ny, nx) 水头场
        K:      (batch, ny, nx) 渗透率场
    输出:
        conc:   (batch, 8, 10) 8时间步×10口井的浓度
    """
    def __init__(self, nx=20, ny=15, dx=10.0, dy=10.0, porosity=0.3,
                 alpha_l=5.0, alpha_t=1.0, molecular_diff=0.01,
                 cfl_safety=0.8):
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.dy = dy
        self.porosity = porosity
        self.alpha_l = alpha_l
        self.alpha_t = alpha_t
        self.molecular_diff = molecular_diff
        self.cfl_safety = cfl_safety

        # 井坐标 (固定)
        self.register_buffer("well_x", torch.tensor(
            [40, 80, 120, 160, 60, 100, 140, 50, 90, 130], dtype=torch.float))
        self.register_buffer("well_y", torch.tensor(
            [40, 70, 40, 70, 110, 60, 110, 90, 30, 130], dtype=torch.float))

        # 主时间步 (天)
        self.register_buffer("stress_periods", torch.tensor(
            [30, 60, 90, 120, 150, 180, 210, 240], dtype=torch.float))

        # 到网格中心坐标的偏移 (用于双线性插值)
        self.register_buffer("x_centers", torch.linspace(dx/2, nx*dx - dx/2, nx))
        self.register_buffer("y_centers", torch.linspace(dy/2, ny*dy - dy/2, ny))

    # ============ 速度场计算 ============

    def _compute_velocity(self, head, K):
        """
        从水头场计算达西流速
        Args:
            head: (batch, ny, nx) 物理水头
            K: (batch, ny, nx) 渗透率
        Returns:
            vx, vy: (batch, ny, nx) 实际流速 [m/day]
        """
        # x方向梯度 (中心差分)
        grad_x = torch.zeros_like(head)
        grad_x[:, :, 1:-1] = (head[:, :, 2:] - head[:, :, :-2]) / (2 * self.dx)
        grad_x[:, :, 0] = (head[:, :, 1] - head[:, :, 0]) / self.dx
        grad_x[:, :, -1] = (head[:, :, -1] - head[:, :, -2]) / self.dx

        # y方向梯度 (MODFLOW y向上为正)
        grad_y = torch.zeros_like(head)
        grad_y[:, 1:-1, :] = (head[:, :-2, :] - head[:, 2:, :]) / (2 * self.dy)
        grad_y[:, 0, :] = (head[:, 0, :] - head[:, 1, :]) / self.dy
        grad_y[:, -1, :] = (head[:, -2, :] - head[:, -1, :]) / self.dy

        # 达西流速 q = -K·∇h, 实际流速 v = q / porosity
        vx = -K * grad_x / self.porosity
        vy = -K * grad_y / self.porosity

        return vx, vy

    # ============ 源强度 ============

    def _source_intensity(self, period_idx):
        """
        计算每个应力期的源释放强度 (与解析解一致)
        1200 + 800 * sin(t * pi / 3)
        """
        t = torch.tensor(float(period_idx))
        return 1200.0 + 800.0 * torch.sin(t * np.pi / 3.0)

    # ============ 源分配到网格 ============

    def _add_source_to_grid(self, C, src_x, src_y, intensity, dt, period_length):
        """
        将点源质量分配到网格节点 (双线性插值权重)
        使用 scatter_add 保持计算图完整（非 inplace）
        Args:
            C: (batch, ny, nx) 浓度场
            src_x, src_y: (batch,) 源物理坐标
            intensity: float 该应力期总释放质量
            dt: float 子时间步长
            period_length: float 该应力期总天数
        Returns:
            C_new: (batch, ny, nx) 更新后的浓度场
        """
        batch_size, ny, nx = C.shape

        # 子步释放质量 = 总释放强度 / 子步数
        n_steps = max(1, int(period_length / dt))
        mass_per_step = intensity / n_steps

        # 源位置转网格索引
        xi = src_x / self.dx
        yi = src_y / self.dy

        # 四邻域节点索引
        i0 = torch.clamp(torch.floor(xi).long(), 0, nx - 2)
        i1 = i0 + 1
        j0 = torch.clamp(torch.floor(yi).long(), 0, ny - 2)
        j1 = j0 + 1

        # 双线性权重
        fx = xi - i0.float()
        fy = yi - j0.float()

        w00 = (1 - fx) * (1 - fy)
        w01 = (1 - fx) * fy
        w10 = fx * (1 - fy)
        w11 = fx * fy

        # 浓度增量因子
        cell_area = self.dx * self.dy * self.porosity
        conc_add = mass_per_step / cell_area

        # 构建稀疏增量: 使用 scatter_add (非 inplace)
        # 展平网格到 (batch, ny*nx)
        flat_indices_00 = j0 * nx + i0  # (batch,)
        flat_indices_01 = j0 * nx + i1
        flat_indices_10 = j1 * nx + i0
        flat_indices_11 = j1 * nx + i1

        # 合并索引和值
        all_idx = torch.stack([flat_indices_00, flat_indices_01,
                                flat_indices_10, flat_indices_11], dim=1)  # (batch, 4)
        all_val = torch.stack([w00, w01, w10, w11], dim=1) * conc_add  # (batch, 4)

        # 构建 delta 增量张量
        delta = torch.zeros(batch_size, ny * nx, device=C.device)
        delta = delta.scatter_add(dim=1, index=all_idx, src=all_val)
        delta = delta.view(batch_size, ny, nx)

        return C + delta

    # ============ 对流步 (一阶迎风) ============

    def _advection_step(self, C, vx, vy, dt):
        """
        一阶迎风有限差分对流步
        ∂C/∂t = -vx·∂C/∂x - vy·∂C/∂y

        迎风: 根据流速方向选择上游差分方向
        """
        # x方向迎风差分
        # 左边界填充 (Neumann: ∂C/∂x=0)
        C_left = F.pad(C[:, :, :-1], (1, 0), mode='replicate')
        C_right = F.pad(C[:, :, 1:], (0, 1), mode='replicate')

        # 迎风选择: vx>0 用后向差分, vx<0 用前向差分
        dC_dx = torch.where(vx > 0,
                            (C - C_left) / self.dx,
                            (C_right - C) / self.dx)

        # y方向迎风差分
        C_down = F.pad(C[:, :-1, :], (0, 0, 1, 0), mode='replicate')
        C_up = F.pad(C[:, 1:, :], (0, 0, 0, 1), mode='replicate')

        dC_dy = torch.where(vy > 0,
                            (C - C_down) / self.dy,
                            (C_up - C) / self.dy)

        # 对流更新
        C = C - dt * (vx * dC_dx + vy * dC_dy)

        return C

    # ============ 弥散步 (各向异性, 中心差分) ============

    def _dispersion_step(self, C, vx, vy, dt):
        """
        各向异性弥散步 (中心差分, 界面离散)

        ∂C/∂t = ∂/∂x(D_xx·∂C/∂x + D_xy·∂C/∂y)
              + ∂/∂y(D_xy·∂C/∂x + D_yy·∂C/∂y)

        在节点 (i,j) 离散:
          ∂F_x/∂x ≈ (F_x(i+½) - F_x(i-½)) / dx
          ∂F_y/∂y ≈ (F_y(j+½) - F_y(j-½)) / dy

        界面通量:
          F_x(i+½,j) = D_xx_face·(C[i+1]-C[i])/dx + D_xy_face·(∂C/∂y at i+½,j)
          F_y(i,j+½) = D_yy_face·(C[j+1]-C[j])/dy + D_xy_face·(∂C/∂x at i,j+½)

        边界条件: 零通量 (Neumann ∂C/∂n = 0)
        """
        device = C.device
        batch_size, ny, nx = C.shape

        # 流速大小
        v_mag = torch.sqrt(vx**2 + vy**2) + 1e-8

        # === 弥散张量分量 (在网格节点上) ===
        vx2_norm = vx**2 / v_mag
        vy2_norm = vy**2 / v_mag
        vxvy_norm = vx * vy / v_mag

        D_xx = self.alpha_l * vx2_norm + self.alpha_t * vy2_norm + self.molecular_diff
        D_yy = self.alpha_l * vy2_norm + self.alpha_t * vx2_norm + self.molecular_diff
        D_xy = (self.alpha_l - self.alpha_t) * vxvy_norm

        # === dC/dx 和 dC/dy 在网格节点上 (中心差分, 边界单边) ===
        dC_dx = torch.zeros_like(C)
        dC_dx[:, :, 1:-1] = (C[:, :, 2:] - C[:, :, :-2]) / (2 * self.dx)
        dC_dx[:, :, 0] = (C[:, :, 1] - C[:, :, 0]) / self.dx
        dC_dx[:, :, -1] = (C[:, :, -1] - C[:, :, -2]) / self.dx

        dC_dy = torch.zeros_like(C)
        dC_dy[:, 1:-1, :] = (C[:, 2:, :] - C[:, :-2, :]) / (2 * self.dy)
        dC_dy[:, 0, :] = (C[:, 1, :] - C[:, 0, :]) / self.dy
        dC_dy[:, -1, :] = (C[:, -1, :] - C[:, -2, :]) / self.dy

        # === x方向通量 F_x (在x-界面 i+½,j) ===
        # D_xx_face: 节点值平均 → (batch, ny, nx-1)
        D_xx_face = (D_xx[:, :, 1:] + D_xx[:, :, :-1]) / 2
        # D_xy_face: 节点值平均 → (batch, ny, nx-1)
        D_xy_face_x = (D_xy[:, :, 1:] + D_xy[:, :, :-1]) / 2

        # C_diff_x = C[i+1] - C[i] 在 x-界面 → (batch, ny, nx-1)
        C_diff_x = C[:, :, 1:] - C[:, :, :-1]

        # ∂C/∂y 在 x-界面 (i+½,j): 相邻节点 dC_dy 平均 → (batch, ny, nx-1)
        dC_dy_face_x = (dC_dy[:, :, 1:] + dC_dy[:, :, :-1]) / 2

        # x方向总通量 → (batch, ny, nx-1)
        F_x = D_xx_face * C_diff_x / self.dx + D_xy_face_x * dC_dy_face_x

        # F_x 散度: (F_x(i+½) - F_x(i-½)) / dx → (batch, ny, nx)
        div_Fx = torch.zeros(batch_size, ny, nx, device=device)
        div_Fx[:, :, 1:-1] = (F_x[:, :, 1:] - F_x[:, :, :-1]) / self.dx
        # 边界处: F_x(-½) = 0 (零通量), F_x(nx-½) = 0
        div_Fx[:, :, 0] = F_x[:, :, 0] / self.dx  # 只有正向通量
        div_Fx[:, :, -1] = -F_x[:, :, -1] / self.dx  # 只有负向通量

        # === y方向通量 F_y (在y-界面 i,j+½) ===
        # D_yy_face: 节点值平均 → (batch, ny-1, nx)
        D_yy_face = (D_yy[:, 1:, :] + D_yy[:, :-1, :]) / 2
        # D_xy_face_y: 节点值平均 → (batch, ny-1, nx)
        D_xy_face_y = (D_xy[:, 1:, :] + D_xy[:, :-1, :]) / 2

        # C_diff_y = C[j+1] - C[j] 在 y-界面 → (batch, ny-1, nx)
        C_diff_y = C[:, 1:, :] - C[:, :-1, :]

        # ∂C/∂x 在 y-界面 (i,j+½): 相邻节点 dC_dx 平均 → (batch, ny-1, nx)
        dC_dx_face_y = (dC_dx[:, 1:, :] + dC_dx[:, :-1, :]) / 2

        # y方向总通量 → (batch, ny-1, nx)
        F_y = D_yy_face * C_diff_y / self.dy + D_xy_face_y * dC_dx_face_y

        # F_y 散度: (F_y(j+½) - F_y(j-½)) / dy → (batch, ny, nx)
        div_Fy = torch.zeros(batch_size, ny, nx, device=device)
        div_Fy[:, 1:-1, :] = (F_y[:, 1:, :] - F_y[:, :-1, :]) / self.dy
        # 边界处: F_y(-½) = 0 (零通量), F_y(ny-½) = 0
        div_Fy[:, 0, :] = F_y[:, 0, :] / self.dy
        div_Fy[:, -1, :] = -F_y[:, -1, :] / self.dy

        # 弥散更新
        C = C + dt * (div_Fx + div_Fy)

        # 确保非负
        C = torch.clamp(C, min=0.0)

        return C

    # ============ 井浓度插值 ============

    def _interp_at_wells(self, C):
        """
        从网格浓度双线性插值到井位置
        Args:
            C: (batch, ny, nx) 浓度场
        Returns:
            well_conc: (batch, n_wells)
        """
        batch_size = C.size(0)
        n_wells = self.well_x.size(0)

        # 井坐标 -> 归一化grid坐标 [-1, 1]
        grid_x = 2.0 * self.well_x / (self.nx * self.dx) - 1.0
        grid_y = 2.0 * self.well_y / (self.ny * self.dy) - 1.0

        # grid_sample 期望 (batch, H, W, 2) 其中坐标是 (x, y)
        grid = torch.stack([grid_x, grid_y], dim=-1)  # (n_wells, 2)
        grid = grid.unsqueeze(0).expand(batch_size, -1, -1)  # (batch, n_wells, 2)
        grid = grid.unsqueeze(1)  # (batch, 1, n_wells, 2)

        well_conc = F.grid_sample(
            C.unsqueeze(1),  # (batch, 1, ny, nx)
            grid,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        )  # (batch, 1, 1, n_wells)

        return well_conc.squeeze(1).squeeze(1)  # (batch, n_wells)

    # ============ 主前向 ============

    def forward(self, source, head, K, return_velocity=False, return_fields=False):
        """
        Args:
            source: (batch, 4) 源物理坐标 (x1,y1,x2,y2)
                    注意: 与解析解版本不同，这里直接是物理坐标 [m]，
                    不是归一化值。调用方应传入类似 clamp(90*ps+100, 10, 190) 的值
            head:   (batch, ny, nx) 物理水头
            K:      (batch, ny, nx) 渗透率场
            return_velocity: bool 是否返回流速场
        Returns:
            conc:   (batch, 8, 10) 8个时间步×10口井的浓度
            或 (conc, vx, vy) 当 return_velocity=True
        """
        device = source.device
        batch_size = source.size(0)

        # 提取源坐标 (直接作为物理坐标)
        src_x1 = source[:, 0]
        src_y1 = source[:, 1]
        src_x2 = source[:, 2]
        src_y2 = source[:, 3]

        # 计算流速场
        vx, vy = self._compute_velocity(head, K)

        # ====== CFL条件计算 ======
        # 需要每个batch样本独立计算最严格的CFL
        v_mag_flat = torch.sqrt(vx**2 + vy**2).view(batch_size, -1)  # (batch, nx*ny)
        v_max_batch = v_mag_flat.max(dim=1)[0]  # (batch,)
        # 弥散主导的CFL: dt ≤ dx² / (2*D_max)
        D_max_batch = self.alpha_l * v_max_batch + self.molecular_diff
        dt_cfl_adv = self.dx / (v_max_batch + 1e-8)
        dt_cfl_diff = self.dx**2 / (2 * D_max_batch + 1e-8)
        # 取保守值
        dt_cfl = self.cfl_safety * torch.min(dt_cfl_adv, dt_cfl_diff)  # (batch,)
        # 所有样本统一用最小dt (保证所有样本稳定)
        dt_global = torch.min(dt_cfl).item()

        # ====== 时间推进 ======
        # 初始化浓度场 (batch, ny, nx)
        C = torch.zeros(batch_size, self.ny, self.nx, device=device)

        well_conc_list = []
        field_list = [] if return_fields else None
        t_current = 0.0

        for period_idx in range(8):
            period_end = self.stress_periods[period_idx].item()
            period_length = period_end - t_current

            # 当前应力期的源释放强度
            src_intensity = self._source_intensity(period_idx).item()

            # 子时间步
            n_substeps = max(1, int(np.ceil(period_length / dt_global)))
            actual_dt = period_length / n_substeps

            for _ in range(n_substeps):
                # 添加源1
                C = self._add_source_to_grid(C, src_x1, src_y1,
                                              src_intensity, actual_dt, period_length)
                # 添加源2
                C = self._add_source_to_grid(C, src_x2, src_y2,
                                              src_intensity, actual_dt, period_length)

                # 对流步
                C = self._advection_step(C, vx, vy, actual_dt)

                # 弥散步
                C = self._dispersion_step(C, vx, vy, actual_dt)

            # 记录当前应力期的井浓度
            well_conc = self._interp_at_wells(C)  # (batch, 10)
            well_conc_list.append(well_conc)
            if return_fields:
                field_list.append(C.clone())

            t_current = period_end

        # 堆叠时间步
        conc = torch.stack(well_conc_list, dim=1)  # (batch, 8, 10)

        if return_velocity and return_fields:
            return conc, vx, vy, torch.stack(field_list, dim=1)
        if return_fields:
            return conc, torch.stack(field_list, dim=1)
        if return_velocity:
            return conc, vx, vy
        return conc
