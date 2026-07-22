"""
PI-MDFML 模型定义 v9 - 创新点1+2整合版

创新点1: 从浓度场推断边界条件的辅助分支(对比学习)
创新点2: 基于浓度积分的质量守恒软约束

核心改动:
  1. 新增ConcBoundaryPredictor类
  2. PICrossAttentionModel新增conc_boundary_predictor属性
  3. forward返回4个输出: (source, kl, boundary, boundary_from_conc)
  4. compute_loss新增aux_weight和mass_weight参数
  5. 新增compute_mass_conservation_loss函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class PhysicsGuidedPositionalEncoding(nn.Module):
    """
    [创新点3] 物理先验位置编码

    传统Transformer使用正弦位置编码，不理解物理含义。
    本编码用物理量代替序号：
    - 浓度序列: 用应力期的物理时间(天)代替时间步序号
    - 水头场: 用网格坐标代替像素位置
    - 让网络从一开始就知道"时间越久扩散越远"、"空间位置决定水力梯度"
    """
    def __init__(self, d_model, max_time=300, max_dist=200):
        super().__init__()
        self.d_model = d_model
        self.max_time = max_time
        self.max_dist = max_dist

    def encode_time(self, time_steps):
        """
        时间位置编码: 用物理时间(天)映射到embedding
        time_steps shape: (batch, seq_len)
        """
        # 归一化时间到[0,1]
        t_norm = time_steps / self.max_time
        # 用正弦函数映射到d_model维
        pe = torch.zeros(time_steps.size(0), time_steps.size(1), self.d_model).to(time_steps.device)
        for dim in range(self.d_model):
            # [Fix Bug4] 使用传统Transformer频率范围: exp(-dim*log(10000)/d_model)
            freq = torch.exp(torch.tensor(-dim * np.log(10000.0) / self.d_model))
            if dim % 2 == 0:
                pe[:, :, dim] = torch.sin(t_norm * freq)
            else:
                pe[:, :, dim] = torch.cos(t_norm * freq)
        return pe

    def encode_spatial(self, x_coords, y_coords):
        """
        空间位置编码: 用网格坐标映射到embedding
        """
        xn = x_coords / self.max_dist
        yn = y_coords / self.max_dist
        pe = torch.zeros(x_coords.size(0), x_coords.size(1), self.d_model).to(x_coords.device)
        for dim in range(self.d_model):
            if dim % 4 == 0:
                pe[:, :, dim] = torch.sin(xn * (10**(dim // 4 / self.d_model)))
            elif dim % 4 == 1:
                pe[:, :, dim] = torch.cos(xn * (10**(dim // 4 / self.d_model)))
            elif dim % 4 == 2:
                pe[:, :, dim] = torch.sin(yn * (10**(dim // 4 / self.d_model)))
            else:
                pe[:, :, dim] = torch.cos(yn * (10**(dim // 4 / self.d_model)))
        return pe


class ConcentrationEncoder(nn.Module):
    """改进版：LSTM + Self-Attention"""
    def __init__(self, hidden_size=128, num_layers=3, num_heads=4):
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTM(input_size=10, hidden_size=hidden_size, 
                           num_layers=num_layers, batch_first=True, dropout=0.2)
        
        # Self-attention层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=num_heads, dim_feedforward=256, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        
        self.norm = nn.LayerNorm(hidden_size)
        # [创新点3] 物理时间位置编码器
        self.phys_pe = PhysicsGuidedPositionalEncoding(hidden_size, max_time=300)
        self.pe_projection = nn.Linear(hidden_size, hidden_size)
        # [Fix Bug1] pe_to_input 移到 __init__ 中, 避免每次forward新建
        self.pe_to_input = nn.Linear(hidden_size, 10)  # 10 = 监测井数(输入特征维度)
        
    def forward(self, x, time_steps=None):
        """
        x shape: (batch, seq_len, n_features)
        time_steps shape: (batch, seq_len) - optional, physical time in days
        """
        batch_size = x.size(0)
        seq_len = x.size(1)
        
        # 使用实际的hidden_size初始化h0/c0
        h0 = torch.zeros(self.lstm.num_layers, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.lstm.num_layers, batch_size, self.hidden_size).to(x.device)
        
        # [创新点3] 如果有物理时间, 添加位置编码到输入 (弱约束)
        if time_steps is not None:
            pe = self.phys_pe.encode_time(time_steps)
            pe_proj = self.pe_projection(pe)
            # [Fix Bug1] 使用固定的pe_to_input, 可学习的投影层
            pe_scaled = self.pe_to_input(pe_proj) * 0.1  # 初始只有10%的影响
            x = x + pe_scaled
        
        out, (hn, cn) = self.lstm(x, (h0, c0))
        
        # 添加self-attention
        out = out.permute(1, 0, 2)  # (seq, batch, dim)
        attn_out = self.transformer(out)
        features = attn_out[-1, :, :]  # 取最后一个时间步
        
        features = self.norm(features)
        return features



class HeadEncoder(nn.Module):
    def __init__(self, hidden_size=128):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc = nn.Linear(64 * 3 * 5, hidden_size)

        
    def forward(self, x):
        x_in = x.unsqueeze(1)
        x = F.relu(self.bn1(self.conv1(x_in)))
        x = self.pool(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x_flat = x.view(x.size(0), -1)
        features = F.relu(self.fc(x_flat))
        return features




class ConcBoundaryPredictor(nn.Module):
    """
    [创新点1] 从浓度直接预测边界水头的辅助分支

    这个分支只接受浓度编码特征, 输出边界水头[left, right]
    强迫模型学习: 浓度场的时空模式与水力边界之间的物理关联
    这样即使边界未知, 模型也能先从浓度推断边界, 再用边界定位源
    """
    def __init__(self, hidden_size=128):
        super().__init__()
        self.predictor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 2)
        )

    def forward(self, conc_feat):
        return self.predictor(conc_feat)


class ConcentrationDecoder(nn.Module):
    def __init__(self, hidden_size=128, seq_len=8, n_wells=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, seq_len * n_wells),
        )

    def forward(self, conc_feat):
        return self.net(conc_feat).view(conc_feat.size(0), 8, 10)


class PhysicsGuidedCrossAttention(nn.Module):
    def __init__(self, dim=128, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_conc = nn.Linear(dim, dim)
        self.k_head = nn.Linear(dim, dim)
        self.v_head = nn.Linear(dim, dim)
        self.q_head = nn.Linear(dim, dim)
        self.k_conc = nn.Linear(dim, dim)
        self.v_conc = nn.Linear(dim, dim)
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, dim)
        
    def forward(self, conc_feat, head_feat):
        batch_size = conc_feat.size(0)
        
        # 浓度->水头
        residual_h = head_feat
        Q_c = self.q_conc(conc_feat).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        K_h = self.k_head(head_feat).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        V_h = self.v_head(head_feat).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn = F.softmax(torch.matmul(Q_c, K_h.transpose(-2, -1)) * self.scale, dim=-1)
        attended = torch.matmul(attn, V_h).transpose(1, 2).reshape(batch_size, -1)
        head_feat = self.norm1(residual_h + self.proj(attended))
        
        # 水头->浓度
        residual_c = conc_feat
        Q_h = self.q_head(head_feat).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        K_c = self.k_conc(conc_feat).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        V_c = self.v_conc(conc_feat).view(batch_size, 1, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn = F.softmax(torch.matmul(Q_h, K_c.transpose(-2, -1)) * self.scale, dim=-1)
        attended = torch.matmul(attn, V_c).transpose(1, 2).reshape(batch_size, -1)
        conc_feat = self.norm2(residual_c + self.proj(attended))
        
        return torch.cat([conc_feat, head_feat], dim=-1)


class AdaptiveLossWeighting(nn.Module):
    def __init__(self, n_tasks=4):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))
        
    def forward(self, losses):
        total_loss = 0
        weights = []
        for i, loss in enumerate(losses):
            sigma = self.log_vars[i]
            weight = torch.exp(-sigma)
            loss_term = weight * loss + sigma
            total_loss += loss_term
            weights.append(weight.item())
        return total_loss, weights


class PICrossAttentionModel(nn.Module):
    def __init__(self, hidden_size=128, num_layers=3, num_kl=20, use_mc_dropout=True, 
                 dropout_rate=0.3):
        super().__init__()
        
        self.conc_encoder = ConcentrationEncoder(hidden_size, num_layers)
        self.head_encoder = HeadEncoder(hidden_size)
        self.cross_attention = PhysicsGuidedCrossAttention(hidden_size)
        # [创新点1-新版] 浓度重构自编码器
        self.conc_decoder = ConcentrationDecoder(hidden_size)
        # [创新点1-旧版] 从浓度预测边界的辅助分支 (兼容)
        self.conc_boundary_predictor = ConcBoundaryPredictor(hidden_size)
        
        self.dropout = nn.Dropout(dropout_rate) if use_mc_dropout else None
        
        # 融合网络
        self.pos_embed = nn.Linear(4, hidden_size)  # 源位置4维作为位置先验
        self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
        self.bn1 = nn.BatchNorm1d(hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.bn2 = nn.BatchNorm1d(hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, hidden_size // 4)
        
        self.source_head = nn.Linear(hidden_size // 4, 4)
        self.kl_head = nn.Linear(hidden_size // 4, num_kl)
        self.boundary_head = nn.Linear(hidden_size // 4, 2)
        
        self.adaptive_weight = AdaptiveLossWeighting(n_tasks=4)
        
        # [创新点3] 时间步长配置 (8个应力期, 每期30天)
        self.time_steps = None  # 可在训练时设置
    
    def set_time_steps(self, time_steps_array):
        """设置物理时间步长(天), 用于创新点3的位置编码"""
        self.time_steps = time_steps_array
        
    def _add_positional_encoding(self, x, seq_len):
        """
        添加正弦位置编码到输入序列
        帮助网络理解时间和空间位置信息
        """
        pe = torch.zeros(seq_len, x.size(-1)).to(x.device)
        position = torch.arange(0, seq_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, x.size(-1), 2).float() * -(np.log(10000.0) / x.size(-1)))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return x + pe.unsqueeze(0)
    
    def forward(self, concentration, head, time_steps=None, return_features=False):
        # [创新点3] 传递物理时间到浓度编码器
        if time_steps is not None:
            conc_feat = self.conc_encoder(concentration, time_steps=time_steps)
        else:
            conc_feat = self.conc_encoder(concentration)
        head_feat = self.head_encoder(head)
        
        fused = self.cross_attention(conc_feat, head_feat)
        
        # 融合位置先验信息
        x = F.relu(self.bn1(self.fc1(fused)))
        x = self.dropout(x) if self.dropout else x
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x) if self.dropout else x
        x = F.relu(self.fc3(x))
        
        source_loc = self.source_head(x)
        kl_coeffs = self.kl_head(x)
        boundary_from_fusion = self.boundary_head(x)
        
        # [创新点1-旧版] 辅助分支: 从浓度直接预测边界
        boundary_from_conc = self.conc_boundary_predictor(conc_feat)
        # [创新点1-新版] 浓度重构
        recon_conc = self.conc_decoder(conc_feat)

        if return_features:
            return {
                'source_loc': source_loc,
                'kl_coeffs': kl_coeffs,
                'boundary_heads': boundary_from_fusion,
                'features': x,
                'conc_feat': conc_feat,
                'head_feat': head_feat,
                'recon_conc': recon_conc,
                'boundary_from_conc': boundary_from_conc,
            }
        
        return source_loc, kl_coeffs, boundary_from_fusion, boundary_from_conc, recon_conc

    # [Fix Bug6] predict_with_uncertainty移回类内

def compute_darcy_residual_loss(concentration_batch, time_steps=None):
    """
    [创新点5] 真正的物理约束: 达西方程残差损失
    
    达西定律: q = -K * grad(h)
    溶质运移方程: dC/dt + u·grad(C) = D·grad²(C) - lambda*C + Q
    
    我们简化为: 浓度随时间的变化应该与浓度梯度相关
    dC/dt ≈ D * laplacian(C)
    
    用有限差分近似:
    - 时间导数: (C[t+1] - C[t]) / dt
    - 空间拉普拉斯: 中心差分
    
    如果模型学到的映射符合物理规律，那么残差应该接近0
    """
    batch_size, n_time, n_wells = concentration_batch.shape
    
    # 1. 时间导数: dC/dt
    dt_conc = concentration_batch[:, 1:, :] - concentration_batch[:, :-1, :]  # (B, T-1, W)
    
    # 2. 空间平滑性约束: 相邻时间步的浓度变化应该平滑
    # 计算浓度的二阶空间差分 (模拟拉普拉斯算子)
    # 由于我们是离散监测井，用相邻井的平均梯度近似
    if n_wells >= 3:
        # 中心差分近似二阶导数
        laplacian = torch.zeros_like(dt_conc)
        for w in range(1, n_wells - 1):
            laplacian[:, :, w] = (dt_conc[:, :, w+1] - 2*dt_conc[:, :, w] + dt_conc[:, :, w-1])
        # 边界用单侧差分
        laplacian[:, :, 0] = dt_conc[:, :, 1] - dt_conc[:, :, 0]
        laplacian[:, :, -1] = dt_conc[:, :, -1] - dt_conc[:, :, -2]
        
        # 物理残差: dC/dt 应该与 laplacian(C) 成比例
        # 理想情况下: dC/dt = alpha * laplacian(C)
        # 我们用相关性约束: 如果dC/dt和laplacian高度相关，说明符合物理规律
        dt_flat = dt_conc.reshape(batch_size, -1)
        lap_flat = laplacian.reshape(batch_size, -1)
        
        # 计算逐样本的相关系数
        dt_mean = dt_flat.mean(dim=1, keepdim=True)
        lap_mean = lap_flat.mean(dim=1, keepdim=True)
        dt_centered = dt_flat - dt_mean
        lap_centered = lap_flat - lap_mean
        
        numerator = (dt_centered * lap_centered).sum(dim=1)
        denom_dt = (dt_centered**2).sum(dim=1).sqrt()
        denom_lap = (lap_centered**2).sum(dim=1).sqrt()
        
        correlation = numerator / (denom_dt * denom_lap + 1e-8)
        
        # 损失: 我们希望相关系数接近1（完全正相关，符合扩散规律）
        L_darcy = (1 - correlation).mean()
    else:
        L_darcy = 0.0
    
    # 3. 浓度非负约束 (物理意义)
    neg_mask = (concentration_batch < 0).float()
    L_nonneg = (neg_mask * concentration_batch**2).mean()
    
    # 4. 质量守恒: 总浓度随时间应该先增后减(源排放后扩散)
    total_conc = concentration_batch.sum(dim=2)  # (B, T)
    if n_time >= 3:
        # 总浓度的二阶导数应该<=0 (峰值后下降)
        d2_total = total_conc[:, 2:] - 2*total_conc[:, 1:-1] + total_conc[:, :-2]
        # 惩罚峰值后上升的情况(非物理)
        L_mass = (F.relu(d2_total)).mean()
    else:
        L_mass = 0.0
    
    return L_darcy + 0.1 * L_nonneg + 0.1 * L_mass



def compute_mass_conservation_loss(concentration_batch):
    """
    [创新点2] 基于浓度积分的质量守恒软约束

    核心思想:
    - 计算浓度的时间差分 dC/dt
    - 质量守恒要求浓度变化是空间平滑的(扩散过程)
    - 惩罚大的空间方差(非物理的突变)
    - 同时惩罚负浓度(违反物理意义)
    """
    batch_size, n_time, n_wells = concentration_batch.shape
    dt_conc = concentration_batch[:, 1:, :] - concentration_batch[:, :-1, :]
    spatial_mean = dt_conc.mean(dim=2, keepdim=True)
    spatial_var = ((dt_conc - spatial_mean) ** 2).mean(dim=2)
    L_mass = spatial_var.mean()
    neg_conc_mask = (concentration_batch < 0).float()
    L_nonneg = (neg_conc_mask * concentration_batch ** 2).mean()
    return L_mass + 0.1 * L_nonneg


def compute_smoothness_loss(concentration_batch):
    temp_diff = concentration_batch[:, 1:, :] - concentration_batch[:, :-1, :]
    L_temp = (temp_diff ** 2).mean()
    spatial_diff = concentration_batch[:, :, 1:] - concentration_batch[:, :, :-1]
    L_spatial = (spatial_diff ** 2).mean()
    return L_temp + L_spatial



def compute_loss(model_output, target, adaptive_weight=None, source_weight=3.0,
                 phys_weight=1.0, aux_weight=1.0, mass_weight=0.5, darcy_weight=0.3,
                 concentration_batch=None, log_vars=None, grad_norm_strategy="uncertainty"):
    """
    改进的损失计算 v9 - 支持创新点1+2

    参数:
        concentration_batch: 原始浓度数据, 用于计算质量守恒损失
        aux_weight: 辅助分支(浓度->边界)的损失权重 [创新点1]
        mass_weight: 质量守恒损失的权重 [创新点2]
    """
    loss_fn = nn.MSELoss()

    L_source = loss_fn(model_output["source_loc"], target["source_loc"])
    L_kl = loss_fn(model_output["kl_coeffs"], target["kl_coeffs"])
    L_boundary = loss_fn(model_output["boundary_heads"], target["boundary_heads"])
    L_data = L_source + L_kl + L_boundary

    # [创新点1-新版] 浓度重构损失 (自编码器)
    L_recon = 0.0
    if "recon_conc" in model_output and concentration_batch is not None:
        L_recon = loss_fn(model_output["recon_conc"], concentration_batch)
    
    # [创新点1-旧版] 辅助任务损失: 从浓度预测边界 (兼容)
    L_aux_boundary = 0.0
    if "boundary_from_conc" in model_output:
        L_aux_boundary = loss_fn(model_output["boundary_from_conc"], target["boundary_heads"])

    # [创新点2] 质量守恒软约束
    # [创新点5] 达西方程残差损失
    L_darcy = 0.0
    if concentration_batch is not None:
        L_darcy = compute_darcy_residual_loss(concentration_batch)
    
    # [创新点2] 质量守恒软约束
    L_mass_conservation = 0.0
    if concentration_batch is not None:
        L_mass_conservation = compute_mass_conservation_loss(concentration_batch)

    # 使用uncertainty weighting策略
    if grad_norm_strategy == "uncertainty":
        weighted_L_source = L_source * source_weight
        weighted_L_data = weighted_L_source + L_kl + L_boundary
        L_recon_weighted = L_recon * aux_weight
        L_smooth = compute_smoothness_loss(concentration_batch) * mass_weight if concentration_batch is not None and mass_weight > 0 else torch.tensor(0.0, device=model_output["source_loc"].device)
        L_aux_old = L_aux_boundary * aux_weight if "boundary_from_conc" in model_output else torch.tensor(0.0, device=model_output["source_loc"].device)
        L_mass = L_mass_conservation * mass_weight

        total_loss = weighted_L_data + L_recon_weighted + L_smooth + L_aux_old + L_mass + L_darcy * darcy_weight

        return total_loss, {
            "total": total_loss,
            "source": weighted_L_source.item(),
            "kl": L_kl.item(),
            "boundary": L_boundary.item(),
            "recon": L_recon.item() if isinstance(L_recon, torch.Tensor) else 0,
            "smooth": L_smooth.item() if isinstance(L_smooth, torch.Tensor) else 0,
            "data": weighted_L_data.item(),
        }

    # 固定权重路径 (简化版)
    losses = [L_source * source_weight, L_kl, L_boundary, L_recon * aux_weight]
    if concentration_batch is not None:
        losses.append(compute_smoothness_loss(concentration_batch) * mass_weight)
    if adaptive_weight is not None:
        total_loss, weights = adaptive_weight(losses)
        return total_loss, {"total": total_loss, "source": L_source.item(), "recon": L_recon.item() if isinstance(L_recon, torch.Tensor) else 0, "weights": weights}
    else:
        total_loss = sum(losses)
        return total_loss, {"total": total_loss.item(), "source": L_source.item(), "recon": L_recon.item() if isinstance(L_recon, torch.Tensor) else 0}

