"""
PI-MDFML 模型训练模块
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import numpy as np
import os

from .pi_mdfml import PICrossAttentionModel, compute_loss


def train_epoch(model, dataloader, optimizer, device, adaptive_weight=None):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    
    for batch_conc, batch_head, batch_source, batch_kl, batch_boundary in tqdm(dataloader, desc="训练"):
        batch_conc = batch_conc.to(device)
        batch_head = batch_head.to(device)
        batch_source = batch_source.to(device)
        batch_kl = batch_kl.to(device)
        batch_boundary = batch_boundary.to(device)
        
        optimizer.zero_grad()
        
        output = model(batch_conc, batch_head)
        model_output = {
            'source_loc': output[0],
            'kl_coeffs': output[1],
            'boundary_heads': output[2]
        }
        target = {
            'source_loc': batch_source,
            'kl_coeffs': batch_kl,
            'boundary_heads': batch_boundary
        }
        
        loss, loss_dict = compute_loss(model_output, target, adaptive_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss_dict['total']
    
    return total_loss / len(dataloader)


def validate(model, dataloader, device):
    """验证模型"""
    model.eval()
    all_preds = {'source_loc': [], 'kl_coeffs': [], 'boundary_heads': []}
    all_targets = {'source_loc': [], 'kl_coeffs': [], 'boundary_heads': []}
    
    with torch.no_grad():
        for batch_conc, batch_head, batch_source, batch_kl, batch_boundary in tqdm(dataloader, desc="验证"):
            batch_conc = batch_conc.to(device)
            batch_head = batch_head.to(device)
            
            output = model(batch_conc, batch_head)
            
            for i, key in enumerate(['source_loc', 'kl_coeffs', 'boundary_heads']):
                all_preds[key].append(output[i].cpu().numpy())
                all_targets[key].append(eval(f'batch_{key.split()[0]}').cpu().numpy())
    
    # 合并所有批次
    for key in all_preds:
        all_preds[key] = np.concatenate(all_preds[key])
        all_targets[key] = np.concatenate(all_targets[key])
    
    return all_preds, all_targets


def calculate_rmse(pred, target):
    """计算RMSE"""
    return np.sqrt(np.mean((pred - target) ** 2))


def train_model(data, config, save_path=None):
    """
    完整训练流程
    
    参数:
        data: 字典包含训练数据
        config: 训练配置字典
        save_path: 模型保存路径
    返回:
        model: 训练好的模型
        history: 训练历史
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")
    
    # 准备数据
    X_train_conc = torch.FloatTensor(data['X_train_conc'])
    X_train_head = torch.FloatTensor(data['X_train_head'])
    y_train_source = torch.FloatTensor(data['y_train_source'])
    y_train_kl = torch.FloatTensor(data['y_train_kl'])
    y_train_boundary = torch.FloatTensor(data['y_train_boundary'])
    
    train_dataset = TensorDataset(X_train_conc, X_train_head, y_train_source, y_train_kl, y_train_boundary)
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
    
    # 初始化模型
    model = PICrossAttentionModel(
        hidden_size=config.get('hidden_size', 64),
        num_layers=config.get('num_layers', 2),
        num_kl=config.get('num_kl', 20),
        use_mc_dropout=config.get('use_mc_dropout', True),
        dropout_rate=config.get('dropout_rate', 0.2)
    ).to(device)
    
    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    
    # 自适应权重
    adaptive_weight = model.adaptive_weight
    
    # 训练循环
    best_val_loss = float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'val_source_rmse': [], 'val_boundary_rmse': []}
    
    print(f"\n开始训练，共{config['epochs']}个epoch...")
    print("=" * 60)
    
    for epoch in range(config['epochs']):
        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, device, adaptive_weight)
        
        # 验证
        preds, targets = validate(model, train_loader, device)
        val_source_rmse = calculate_rmse(preds['source_loc'], targets['source_loc'])
        val_boundary_rmse = calculate_rmse(preds['boundary_heads'], targets['boundary_heads'])
        
        # 学习率调度
        scheduler.step(train_loss)
        
        history['train_loss'].append(train_loss)
        history['val_source_rmse'].append(val_source_rmse)
        history['val_boundary_rmse'].append(val_boundary_rmse)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{config['epochs']}], "
                  f"Train Loss: {train_loss:.4f}, "
                  f"Source RMSE: {val_source_rmse:.2f}m, "
                  f"Boundary RMSE: {val_boundary_rmse:.2f}m")
        
        # 早停
        if val_source_rmse < best_val_loss:
            best_val_loss = val_source_rmse
            patience_counter = 0
            if save_path:
                torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= config.get('patience', 20):
                print(f"\n早停触发！在epoch {epoch+1}停止训练")
                break
    
    print("=" * 60)
    print(f"训练完成！最佳验证Source RMSE: {best_val_loss:.2f}m")
    
    # 加载最佳模型
    if save_path and os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path))
    
    return model, history
