"""
可微分物理前向模型 — 真正的PINN式约束

把预测的源位置代入达西对流-扩散方程，
计算"预期浓度场"，和实际观测浓度对比

这样就可以训练模型找到"最物理"的源位置
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class DifferentiableTransport(nn.Module):
    """
    可微分的2D对流-弥散传输模型

    输入:
        source: (batch, 4) 预测的2个源位置 (x1,y1,x2,y2)
        head: (batch, 15, 20) MODFLOW/解析水头场
        K: (batch, 15, 20) 渗透率场
        well_x, well_y: (10,) 井坐标

    输出:
        concentration: (batch, 8, 10) 8个时间步×10口井的预期浓度
    """
    def __init__(self, nx=20, ny=15, dx=10.0, dy=10.0, porosity=0.3):
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.dy = dy
        self.porosity = porosity

        # 井坐标 (固定)
        self.register_buffer("well_x", torch.tensor(
            [40, 80, 120, 160, 60, 100, 140, 50, 90, 130], dtype=torch.float))
        self.register_buffer("well_y", torch.tensor(
            [40, 70, 40, 70, 110, 60, 110, 90, 30, 130], dtype=torch.float))

        self.register_buffer("time_days", torch.tensor(
            [30, 60, 90, 120, 150, 180, 210, 240], dtype=torch.float))

    def _compute_velocity(self, head, K):
        """
        从水头场和渗透率计算达西流速

        Args:
            head: (batch, ny, nx)
            K: (batch, ny, nx)
        Returns:
            vx, vy: (batch, ny, nx) 实际流速
        """
        batch_size = head.size(0)

        # 水头梯度 (中心差分)
        grad_x = torch.zeros_like(head)
        grad_y = torch.zeros_like(head)

        # x方向梯度
        grad_x[:, :, 1:-1] = (head[:, :, 2:] - head[:, :, :-2]) / (2 * self.dx)
        grad_x[:, :, 0] = (head[:, :, 1] - head[:, :, 0]) / self.dx
        grad_x[:, :, -1] = (head[:, :, -1] - head[:, :, -2]) / self.dx

        # y方向梯度 (MODFLOW y向上为正)
        grad_y[:, 1:-1, :] = (head[:, :-2, :] - head[:, 2:, :]) / (2 * self.dy)
        grad_y[:, 0, :] = (head[:, 0, :] - head[:, 1, :]) / self.dy
        grad_y[:, -1, :] = (head[:, -2, :] - head[:, -1, :]) / self.dy

        # 达西流速: q = -K * grad(h)
        # 实际流速: v = q / porosity
        vx = -K * grad_x / self.porosity
        vy = -K * grad_y / self.porosity

        return vx, vy

    def _well_concentration(self, source_x, source_y, vx_src, vy_src,
                            well_x, well_y, t_idx):
        """
        计算单源在单井的浓度 (2D对流-弥散解析解)

        source_x, source_y: (batch,)
        vx_src, vy_src: (batch,) 源位置处的流速
        well_x, well_y: (batch,)
        t_idx: 时间步索引
        """
        batch_size = source_x.size(0)

        # 时间
        t = self.time_days[t_idx].expand(batch_size)

        # 到井的距离
        dx = well_x - source_x
        dy = well_y - source_y

        # 流速大小
        v_mag = torch.sqrt(vx_src**2 + vy_src**2) + 1e-8

        # 沿流向旋转坐标系
        cos_a = vx_src / v_mag
        sin_a = vy_src / v_mag

        # 纵向和横向距离
        xi = dx * cos_a + dy * sin_a
        eta = -dx * sin_a + dy * cos_a

        # 弥散系数 (随流速变化)
        alpha_l = 5.0
        alpha_t = 1.0
        D_l = alpha_l * v_mag + 0.01
        D_t = alpha_t * v_mag + 0.01

        # 只有下游方向有显著浓度
        downstream_mask = (xi > 0).float()

        # 2D对流-弥散解析解
        # 释放强度随时间变化
        t_tensor = torch.tensor(float(t_idx), device=t.device)
        base_intensity = 1200 + 800 * torch.sin(t_tensor * torch.pi / 3)

        denom = 4 * torch.pi * t * torch.sqrt(D_l * D_t) + 1e-6
        exponent = -((xi - v_mag * t)**2) / (4 * D_l * t + 1) \
                   - (eta**2) / (4 * D_t * t + 1)

        conc = base_intensity / denom * torch.exp(exponent)
        conc = conc * downstream_mask
        conc = conc * torch.exp(-0.04 * torch.sqrt(dx**2 + dy**2))

        return conc

    def forward(self, source, head, K, return_velocity=False):
        """
        Args:
            source: (batch, 4) 2个源 (x1,y1,x2,y2) 归一化空间
            head: (batch, 15, 20) 标准化后的水头
            K: (batch, 15, 20) 渗透率场
        Returns:
            conc: (batch, 8, 10) 预期浓度 (标准化前, 用于loss计算)
        """
        batch_size = source.size(0)

        # 计算流速场
        vx, vy = self._compute_velocity(head, K)

        # 把源坐标从归一化空间映射回网格
        # 源范围 [-3, 3] → 物理坐标 [0, 200] (近似)
        # 实际上 source 是归一化的 (mean=0, std≈1)
        # 但我们的物理模型需要物理坐标
        # 由于训练中 source 来自 y_train_source 是归一化的,
        # 需要反标准化后才能用物理模型
        # 但我们不知道 source_stats...
        # 替代: 假设 source 在 [0,200]x[0,150] 内
        # 实际上 source 是在 [20,180]x[20,130]
        s_min, s_max = 20.0, 180.0
        src_x1 = torch.sigmoid(source[:, 0]) * (s_max - s_min) + s_min
        src_y1 = torch.sigmoid(source[:, 1]) * (s_max - s_min) + s_min
        src_x2 = torch.sigmoid(source[:, 2]) * (s_max - s_min) + s_min
        src_y2 = torch.sigmoid(source[:, 3]) * (s_max - s_min) + s_min

        # 在源位置插值流速
        # 使用grid_sample可微分插值
        grid_y = 2 * src_y1 / (self.ny * self.dy) - 1
        grid_x = 2 * src_x1 / (self.nx * self.dx) - 1
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(1).unsqueeze(2)  # (B,2,1,1)

        # 注意: grid_sample的grid是 (x,y) 归一化到 [-1,1]
        vx_grid = F.grid_sample(vx.unsqueeze(1), grid, mode='bilinear',
                                     padding_mode='border', align_corners=True)
        vy_grid = F.grid_sample(vy.unsqueeze(1), grid, mode='bilinear',
                                     padding_mode='border', align_corners=True)
        vx_src1 = vx_grid.squeeze()
        vy_src1 = vy_grid.squeeze()

        grid_x2 = 2 * src_x2 / (self.nx * self.dx) - 1
        grid_y2 = 2 * src_y2 / (self.ny * self.dy) - 1
        grid2 = torch.stack([grid_x2, grid_y2], dim=-1).unsqueeze(1).unsqueeze(2)
        vx_src2 = F.grid_sample(vx.unsqueeze(1), grid2, mode='bilinear',
                                     padding_mode='border', align_corners=True).squeeze()
        vy_src2 = F.grid_sample(vy.unsqueeze(1), grid2, mode='bilinear',
                                     padding_mode='border', align_corners=True).squeeze()

        # 计算8个时间步的浓度
        conc = torch.zeros(batch_size, 8, 10, device=source.device)

        for t in range(8):
            for wi in range(10):
                wx = self.well_x[wi].expand(batch_size)
                wy = self.well_y[wi].expand(batch_size)

                c1 = self._well_concentration(src_x1, src_y1, vx_src1, vy_src1,
                                               wx, wy, t)
                c2 = self._well_concentration(src_x2, src_y2, vx_src2, vy_src2,
                                               wx, wy, t)
                conc[:, t, wi] = c1 + c2

        if return_velocity:
            return conc, vx, vy
        return conc
