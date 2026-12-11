import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import random
import os
import pickle  # 添加pickle用于保存scaler对象
import sys
from sklearn.metrics import r2_score

# 设置matplotlib中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
matplotlib.rcParams['font.family'] = 'sans-serif'

def setup_chinese_font():
    """
    设置matplotlib中文字体显示
    """
    # 尝试不同的中文字体，优先选择支持特殊字符的字体
    chinese_fonts = ['Microsoft YaHei', 'SimHei', 'WenQuanYi Micro Hei', 'AR PL UMing CN', 'Noto Sans CJK SC']
    
    for font in chinese_fonts:
        try:
            plt.rcParams['font.sans-serif'] = [font, 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            # 测试中文字体
            fig, ax = plt.subplots(figsize=(1,1))
            ax.text(0.5, 0.5, '测试', fontsize=10)
            plt.close(fig)
            print(f"使用中文字体: {font}")
            return
        except:
            continue
    
    # 如果没有找到中文字体，使用默认设置并警告
    print("警告: 未找到中文字体，可能显示中文字符异常")
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

# 添加项目根目录到Python路径，以便导入options模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from options import get_args, print_args, save_args_to_file  # 导入超参数管理
from utils import set_seeds, BatteryDataset, BatteryMamba, calculate_rul_pytorch  # 导入工具函数和类

# 添加创建实验文件夹的函数
# 文件夹创建功能已移至options.py的create_directories函数
# 随机种子设置和数据集类已移至utils.py模块

# 设置将在main函数中使用args.seed覆盖
# Mamba模型和RUL计算函数已移至utils.py模块

# 训练函数
def train_model(model, train_loader, val_loader, criterion, optimizer, args, device='cuda'):
    """
    训练模型并保存最佳模型 - 支持多数据集训练
    """
    model = model.to(device)
    best_val_loss = float('inf')

    # 初始化历史记录，包含多数据集的维纳损失
    history = {'train_loss': [], 'val_loss': [], 'a': [], 'b': [], 'c': [], 'd': [], 'sigma_B': [],
               'initial_health': [], 'end_th': [], 'capacity_loss': []}

    # 为每个数据集添加单独的维纳损失记录
    if args.use_multi_datasets:
        for dataset_name in args.dataset_names:
            history[f'wiener_loss_{dataset_name}'] = []
        history['total_wiener_loss'] = []
    
    # 创建特征索引字典 - 用于查找特定特征在特征向量中的位置
    feature_indices = {}
    # 查找特征的位置
    for i, feature_name in enumerate(args.feature_mapping.values()):
        chinese_name = list(args.feature_mapping.keys())[list(args.feature_mapping.values()).index(feature_name)]
        feature_indices[chinese_name] = torch.tensor(i, device=device)
    
    print(f"找到特征索引: {feature_indices}")
    
    # 创建容量预测特征索引字典
    capacity_feature_indices = {}
    for i, (chinese_name, english_name) in enumerate(args.feature_mapping.items()):
        if chinese_name in args.capacity_feature_mapping:
            capacity_feature_indices[chinese_name] = i
    
    print(f"找到容量预测特征索引: {capacity_feature_indices}")
    
    # 为模型设置容量预测特征索引
    model.set_capacity_feature_indices(capacity_feature_indices)
    
    for epoch in range(args.num_epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        capacity_loss_total = 0.0
        
        for batch in train_loader:
            # 解析批次数据，支持不同的数据组合
            batch_tensors = [b.to(device) for b in batch]
            features = batch_tensors[0]
            cycles = batch_tensors[1]
            labels = batch_tensors[2] if len(batch_tensors) > 2 else None

            # 根据批次长度确定数据类型
            has_capacity_data = False
            has_dataset_ids = False
            capacities = None
            dataset_ids = None

            if len(batch_tensors) == 3:  # features, cycles, labels
                pass
            elif len(batch_tensors) == 4:  # features, cycles, labels, capacities 或 features, cycles, labels, dataset_ids
                if args.use_multi_datasets:
                    dataset_ids = batch_tensors[3]
                    has_dataset_ids = True
                else:
                    capacities = batch_tensors[3]
                    has_capacity_data = True
            elif len(batch_tensors) == 5:  # features, cycles, labels, capacities, dataset_ids
                capacities = batch_tensors[3]
                dataset_ids = batch_tensors[4]
                has_capacity_data = True
                has_dataset_ids = True
            
            # 前向传播
            if has_capacity_data:
                health_indicators, predicted_capacity = model(features, cycles, feature_indices)
            else:
                health_indicators, _ = model(features, cycles)
            
            # 计算预测的RUL
            predicted_ruls, current_velocity = calculate_rul_pytorch(
                health_indicators, cycles, model.end_th, 
                model.a, model.b, model.c, model.d, args
            )
            
            # 非对称损失函数 - RUL预测损失
            # 计算预测误差：positive表示预测大于实际，negative表示预测小于实际
            error = predicted_ruls - labels
            
            # 处理权重为0的特殊情况
            if args.overestimate_weight == 0 and args.underestimate_weight == 0:
                # 当两个权重都为0时，使用传统MSE损失
                mse_loss = criterion(predicted_ruls, labels)
            else:
                # 分别处理高估和低估的情况
                overestimate_mask = error > 0  # 预测大于实际（高估）
                underestimate_mask = error <= 0  # 预测小于等于实际（低估）
                
                # 获取权重
                overestimate_weight = args.overestimate_weight
                underestimate_weight = args.underestimate_weight
                
                # 计算非对称MSE损失
                loss_components = []
                if overestimate_weight > 0:
                    loss_components.append(overestimate_mask * overestimate_weight * error**2)
                if underestimate_weight > 0:
                    loss_components.append(underestimate_mask * underestimate_weight * error**2)
                
                if loss_components:
                    mse_loss = torch.mean(torch.sum(torch.stack(loss_components), dim=0))
                else:
                    # 如果两个权重都为0，回退到传统MSE
                    mse_loss = criterion(predicted_ruls, labels)
            
            # 容量预测损失
            capacity_loss = 0.0
            if has_capacity_data and predicted_capacity is not None:
                capacity_loss = criterion(predicted_capacity, capacities)
                capacity_loss_total += capacity_loss.item() * features.size(0)
            
            # 计算多数据集的维纳损失
            if args.use_multi_datasets and has_dataset_ids and dataset_ids is not None:
                # 多数据集模式：为每个数据集分别计算维纳损失
                total_wiener_loss = 0.0
                dataset_wiener_losses = {}

                # 获取当前批次中的唯一数据集ID
                unique_dataset_ids = torch.unique(dataset_ids.squeeze())

                for dataset_idx in unique_dataset_ids:
                    # 为每个数据集计算维纳损失
                    dataset_mask = (dataset_ids.squeeze() == dataset_idx)

                    if dataset_mask.sum() > 1:  # 确保有足够的数据点计算增量
                        dataset_health = health_indicators[dataset_mask]
                        dataset_cycles = cycles[dataset_mask]

                        # 确保健康指标和循环次数按循环次数排序
                        _, sorted_indices = torch.sort(dataset_cycles.squeeze())
                        sorted_health = dataset_health.squeeze()[sorted_indices]
                        sorted_cycles = dataset_cycles.squeeze()[sorted_indices]

                        if len(sorted_health) > 1:
                            # 计算增量
                            delta_health = torch.diff(sorted_health)
                            delta_t = torch.diff(sorted_cycles)

                            # 计算双指数过程的理论增量
                            n = len(delta_t)
                            expected_delta = torch.zeros(n, device=device)

                            for i in range(n):
                                t1 = sorted_cycles[i]
                                t2 = sorted_cycles[i+1]
                                # 根据双指数模型计算期望增量（使用相同的维纳过程参数）
                                expected_delta[i] = model.a * (torch.exp(model.b * t2) - torch.exp(model.b * t1)) + \
                                                   model.c * (torch.exp(model.d * t2) - torch.exp(model.d * t1))

                            # 计算该数据集的维纳损失
                            dataset_wiener_loss = 0.5 * torch.sum(((delta_health - expected_delta) / model.sigma_B)**2) + \
                                                 0.5 * n * torch.log(2 * torch.pi * model.sigma_B**2)

                            dataset_name = args.dataset_names[dataset_idx.item()]
                            dataset_wiener_losses[dataset_name] = dataset_wiener_loss
                            total_wiener_loss += dataset_wiener_loss

                wiener_loss = total_wiener_loss

            else:
                # 单数据集模式（原始逻辑）
                # 确保健康指标和循环次数按循环次数排序
                _, sorted_indices = torch.sort(cycles.squeeze())
                sorted_health = health_indicators.squeeze()[sorted_indices]
                sorted_cycles = cycles.squeeze()[sorted_indices]

                # 计算增量
                delta_health = torch.diff(sorted_health)
                delta_t = torch.diff(sorted_cycles)

                # 计算双指数过程的理论增量
                n = len(delta_t)
                expected_delta = torch.zeros(n, device=device)

                for i in range(n):
                    t1 = sorted_cycles[i]
                    t2 = sorted_cycles[i+1]
                    # 根据双指数模型计算期望增量
                    # delta_h = a * (exp(b*t2) - exp(b*t1)) + c * (exp(d*t2) - exp(d*t1))
                    expected_delta[i] = model.a * (torch.exp(model.b * t2) - torch.exp(model.b * t1)) + \
                                       model.c * (torch.exp(model.d * t2) - torch.exp(model.d * t1))

                # 双指数过程似然函数（负对数似然）
                wiener_loss = 0.5 * torch.sum(((delta_health - expected_delta) / model.sigma_B)**2) + \
                             0.5 * n * torch.log(2 * torch.pi * model.sigma_B**2)
            
            # 衰减形状正则化：促使健康指标随着循环次数的增加而减小
            decay_loss = 0.0
            if len(sorted_cycles) > 1:
                # 计算相邻健康指标的差值
                health_diff = torch.diff(sorted_health)
                # 对于健康指标不减小的情况进行惩罚
                decay_loss = args.decay_loss_weight * torch.sum(torch.relu(health_diff))
            
            # 总损失函数 - 添加容量预测损失
            loss = mse_loss + args.wiener_loss_weight * wiener_loss + decay_loss
            if has_capacity_data and predicted_capacity is not None:
                loss += args.capacity_loss_weight * capacity_loss
            
            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # 强制约束参数符合物理意义
            with torch.no_grad():
                model.b.copy_(-torch.abs(model.b))  # b必须为负值
                model.d.copy_(-torch.abs(model.d))  # d必须为负值
                model.sigma_B.copy_(torch.abs(model.sigma_B))  # sigma_B必须为正
                model.initial_health.copy_(torch.clamp(model.initial_health, 
                                                     min=args.min_initial_health, 
                                                     max=args.max_initial_health))
                model.end_th.copy_(torch.clamp(model.end_th, 
                                             min=args.min_end_th, 
                                             max=args.max_end_th))
            
            train_loss += loss.item() * features.size(0)
        
        train_loss /= len(train_loader.dataset)
        if capacity_loss_total > 0:
            capacity_loss_avg = capacity_loss_total / len(train_loader.dataset)
            history['capacity_loss'].append(capacity_loss_avg)
        else:
            history['capacity_loss'].append(0.0)
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                # 解析验证批次数据
                batch_tensors = [b.to(device) for b in batch]
                features = batch_tensors[0]
                cycles = batch_tensors[1]
                labels = batch_tensors[2] if len(batch_tensors) > 2 else None

                # 根据批次长度确定数据类型
                has_capacity_data = False
                has_dataset_ids = False
                capacities = None
                dataset_ids = None

                if len(batch_tensors) == 3:  # features, cycles, labels
                    pass
                elif len(batch_tensors) == 4:  # features, cycles, labels, capacities 或 features, cycles, labels, dataset_ids
                    if args.use_multi_datasets:
                        dataset_ids = batch_tensors[3]
                        has_dataset_ids = True
                    else:
                        capacities = batch_tensors[3]
                        has_capacity_data = True
                elif len(batch_tensors) == 5:  # features, cycles, labels, capacities, dataset_ids
                    capacities = batch_tensors[3]
                    dataset_ids = batch_tensors[4]
                    has_capacity_data = True
                    has_dataset_ids = True
                
                # 前向传播
                if has_capacity_data:
                    health_indicators, predicted_capacity = model(features, cycles, feature_indices)
                else:
                    health_indicators, _ = model(features, cycles)
                
                # 计算预测的RUL
                predicted_ruls, _ = calculate_rul_pytorch(
                    health_indicators, cycles, model.end_th, 
                    model.a, model.b, model.c, model.d, args
                )
                
                # 计算非对称损失
                error = predicted_ruls - labels
                
                # 处理权重为0的特殊情况
                if args.overestimate_weight == 0 and args.underestimate_weight == 0:
                    # 当两个权重都为0时，使用传统MSE损失
                    val_mse = criterion(predicted_ruls, labels)
                else:
                    overestimate_mask = error > 0
                    underestimate_mask = error <= 0
                    overestimate_weight = args.overestimate_weight
                    underestimate_weight = args.underestimate_weight
                    
                    # 计算非对称MSE损失
                    loss_components = []
                    if overestimate_weight > 0:
                        loss_components.append(overestimate_mask * overestimate_weight * error**2)
                    if underestimate_weight > 0:
                        loss_components.append(underestimate_mask * underestimate_weight * error**2)
                    
                    if loss_components:
                        val_mse = torch.mean(torch.sum(torch.stack(loss_components), dim=0))
                    else:
                        # 如果两个权重都为0，回退到传统MSE
                        val_mse = criterion(predicted_ruls, labels)
                val_loss += val_mse.item() * features.size(0)
            
            val_loss /= len(val_loader.dataset)
        
        # 保存训练历史
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['a'].append(model.a.item())
        history['b'].append(model.b.item())
        history['c'].append(model.c.item())
        history['d'].append(model.d.item())
        history['sigma_B'].append(model.sigma_B.item())
        history['initial_health'].append(model.initial_health.item())
        history['end_th'].append(model.end_th.item())

        # 记录多数据集的维纳损失（如果适用）
        if args.use_multi_datasets:
            if 'dataset_wiener_losses' in locals() and dataset_wiener_losses:
                for dataset_name in args.dataset_names:
                    if dataset_name in dataset_wiener_losses:
                        history[f'wiener_loss_{dataset_name}'].append(dataset_wiener_losses[dataset_name].item())
                    else:
                        history[f'wiener_loss_{dataset_name}'].append(0.0)
                history['total_wiener_loss'].append(wiener_loss.item() if hasattr(wiener_loss, 'item') else wiener_loss)
            else:
                # 如果没有数据集维纳损失，填充0值
                for dataset_name in args.dataset_names:
                    history[f'wiener_loss_{dataset_name}'].append(0.0)
                history['total_wiener_loss'].append(0.0)
        
        # 打印训练状态
        capacity_info = f"| 容量损失: {history['capacity_loss'][-1]:.4f}" if history['capacity_loss'][-1] > 0 else ""
        
        # 根据权重设置确定损失模式描述
        if args.overestimate_weight == 0 and args.underestimate_weight == 0:
            loss_mode = "传统MSE"
        elif args.overestimate_weight == 0:
            loss_mode = f"仅低估权重{args.underestimate_weight:.1f}"
        elif args.underestimate_weight == 0:
            loss_mode = f"仅高估权重{args.overestimate_weight:.1f}"
        else:
            loss_mode = f"高估/低估: {args.overestimate_weight:.1f}/{args.underestimate_weight:.1f}"
        
        # 构建维纳损失信息字符串
        wiener_info = ""
        if args.use_multi_datasets and 'dataset_wiener_losses' in locals() and dataset_wiener_losses:
            wiener_parts = []
            for dataset_name in args.dataset_names:
                if dataset_name in dataset_wiener_losses:
                    wiener_parts.append(f"{dataset_name}: {dataset_wiener_losses[dataset_name].item():.4f}")
            if wiener_parts:
                wiener_info = f" | 维纳损失 [{', '.join(wiener_parts)}] 总计: {wiener_loss.item() if hasattr(wiener_loss, 'item') else wiener_loss:.4f}"

        print(f'第 {epoch+1}/{args.num_epochs} 轮 | 训练损失: {train_loss:.4f} | 验证损失: {val_loss:.4f} {capacity_info} | '
              f'损失模式: {loss_mode}{wiener_info} | '
              f'end_th: {model.end_th.item():.4f} | initial_health: {model.initial_health.item():.4f} | '
              f'a: {model.a.item():.6f} | b: {model.b.item():.6f} | c: {model.c.item():.6f} | d: {model.d.item():.6f} | '
              f'sigma_B: {model.sigma_B.item():.6f}')
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(args.experiment_results_dir, 'models', 'best_model.pth'))
            print(f'保存最佳模型，验证损失: {val_loss:.4f}')
    
    # 加载最佳模型
    model.load_state_dict(torch.load(os.path.join(args.experiment_results_dir, 'models', 'best_model.pth'), weights_only=True))
    
    # 可视化参数的变化 - 分别绘制每个参数
    # 1. 参数a的变化
    plt.figure(figsize=(10, 6))
    plt.plot(history['a'])
    plt.xlabel('Epochs')
    plt.ylabel('Parameter a')
    plt.title('Parameter a Changes During Training')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.experiment_results_dir, 'parameters', f'parameter_a_training.{args.figure_format}'), 
                dpi=args.figure_dpi)
    plt.close()
    
    # 2. 参数b的变化
    plt.figure(figsize=(10, 6))
    plt.plot(history['b'])
    plt.xlabel('Epochs')
    plt.ylabel('Parameter b')
    plt.title('Parameter b Changes During Training')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.experiment_results_dir, 'parameters', f'parameter_b_training.{args.figure_format}'), 
                dpi=args.figure_dpi)
    plt.close()
    
    # 3. 参数c的变化
    plt.figure(figsize=(10, 6))
    plt.plot(history['c'])
    plt.xlabel('Epochs')
    plt.ylabel('Parameter c')
    plt.title('Parameter c Changes During Training')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.experiment_results_dir, 'parameters', f'parameter_c_training.{args.figure_format}'), 
                dpi=args.figure_dpi)
    plt.close()
    
    # 4. 参数d的变化
    plt.figure(figsize=(10, 6))
    plt.plot(history['d'])
    plt.xlabel('Epochs')
    plt.ylabel('Parameter d')
    plt.title('Parameter d Changes During Training')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.experiment_results_dir, 'parameters', f'parameter_d_training.{args.figure_format}'), 
                dpi=args.figure_dpi)
    plt.close()
    
    # 5. 参数sigma_B的变化
    plt.figure(figsize=(10, 6))
    plt.plot(history['sigma_B'])
    plt.xlabel('Epochs')
    plt.ylabel('Parameter sigma_B')
    plt.title('Parameter sigma_B Changes During Training')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.experiment_results_dir, 'parameters', f'parameter_sigma_B_training.{args.figure_format}'), 
                dpi=args.figure_dpi)
    plt.close()
    
    # 6. 参数initial_health的变化
    plt.figure(figsize=(10, 6))
    plt.plot(history['initial_health'])
    plt.xlabel('Epochs')
    plt.ylabel('Initial Health')
    plt.title('Initial Health Parameter Changes During Training')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.experiment_results_dir, 'parameters', f'parameter_initial_health_training.{args.figure_format}'), 
                dpi=args.figure_dpi)
    plt.close()
    
    # 7. 参数end_th的变化
    plt.figure(figsize=(10, 6))
    plt.plot(history['end_th'])
    plt.xlabel('Epochs')
    plt.ylabel('End Threshold')
    plt.title('End Threshold Parameter Changes During Training')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.experiment_results_dir, 'parameters', f'parameter_end_th_training.{args.figure_format}'), 
                dpi=args.figure_dpi)
    plt.close()
    
    # 8. 训练和验证损失
    plt.figure(figsize=(10, 6))
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.experiment_results_dir, 'parameters', f'training_validation_loss.{args.figure_format}'), 
                dpi=args.figure_dpi)
    plt.close()
    
    # 9. 容量预测损失(如果有)
    if any(l > 0 for l in history['capacity_loss']):
        plt.figure(figsize=(10, 6))
        plt.plot(history['capacity_loss'])
        plt.xlabel('Epochs')
        plt.ylabel('Capacity Loss')
        plt.title('Capacity Prediction Loss')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.experiment_results_dir, 'parameters', f'capacity_loss.{args.figure_format}'),
                    dpi=args.figure_dpi)
        plt.close()

    # 10. 多数据集维纳损失(如果有)
    if args.use_multi_datasets:
        # 绘制每个数据集的维纳损失
        plt.figure(figsize=(12, 8))
        for dataset_name in args.dataset_names:
            loss_key = f'wiener_loss_{dataset_name}'
            if loss_key in history and any(l > 0 for l in history[loss_key]):
                plt.plot(history[loss_key], label=f'{dataset_name} 维纳损失')

        # 绘制总维纳损失
        if 'total_wiener_loss' in history and any(l > 0 for l in history['total_wiener_loss']):
            plt.plot(history['total_wiener_loss'], label='总维纳损失', linewidth=2, linestyle='--')

        plt.xlabel('Epochs')
        plt.ylabel('Wiener Loss')
        plt.title('多数据集维纳损失变化')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.experiment_results_dir, 'parameters', f'multi_dataset_wiener_loss.{args.figure_format}'),
                    dpi=args.figure_dpi)
        plt.close()

    return model, history

def calculate_parameter_variance(model, data_loader, args, device='cuda'):
    """
    使用Hessian矩阵方法计算双指数维纳过程参数a、b、c、d的方差
    假设参数服从正态分布，优化后的值作为均值

    参数:
    model: 训练好的模型
    data_loader: 验证集数据加载器
    args: 超参数配置
    device: 计算设备

    返回:
    variance_results: 包含参数方差的字典
    """
    print("\n=== 开始计算参数a、b、c、d的方差 ===")

    model.eval()
    model = model.to(device)

    # 获取当前参数值（作为均值）
    a_mean = model.a.item()
    b_mean = model.b.item()
    c_mean = model.c.item()
    d_mean = model.d.item()

    print(f"参数a的均值: {a_mean:.6f}")
    print(f"参数b的均值: {b_mean:.6f}")
    print(f"参数c的均值: {c_mean:.6f}")
    print(f"参数d的均值: {d_mean:.6f}")

    # 收集所有验证集数据点用于Hessian计算
    all_features = []
    all_cycles = []
    all_labels = []

    with torch.no_grad():
        for batch in data_loader:
            # 解析批次数据，支持不同的数据组合
            batch_tensors = [b for b in batch]
            features = batch_tensors[0]
            cycles = batch_tensors[1]
            labels = batch_tensors[2] if len(batch_tensors) > 2 else None

            all_features.append(features)
            all_cycles.append(cycles)
            all_labels.append(labels)

    # 合并所有数据
    all_features = torch.cat(all_features, dim=0).to(device)
    all_cycles = torch.cat(all_cycles, dim=0).to(device)
    all_labels = torch.cat(all_labels, dim=0).to(device)

    # 定义损失函数用于Hessian计算
    def loss_function(params_a, params_b, params_c, params_d):
        """
        计算给定参数a、b、c、d时的损失函数值
        """
        with torch.no_grad():
            # 临时设置模型参数
            original_a = model.a.data.clone()
            original_b = model.b.data.clone()
            original_c = model.c.data.clone()
            original_d = model.d.data.clone()

            model.a.data = params_a
            model.b.data = params_b
            model.c.data = params_c
            model.d.data = params_d

            # 计算健康指标
            health_indicators, _ = model(all_features, all_cycles)

            # 计算预测的RUL
            predicted_ruls, _ = calculate_rul_pytorch(
                health_indicators, all_cycles, model.end_th,
                model.a, model.b, model.c, model.d, args
            )

            # 计算MSE损失
            mse_loss = torch.mean((predicted_ruls - all_labels) ** 2)

            # 恢复原始参数
            model.a.data = original_a
            model.b.data = original_b
            model.c.data = original_c
            model.d.data = original_d

            return mse_loss

    # 计算Hessian矩阵的数值近似
    def compute_hessian_numerical(a_val, b_val, c_val, d_val, eps=None):
        """
        使用数值方法计算4x4 Hessian矩阵
        """
        if eps is None:
            eps = args.hessian_eps if hasattr(args, 'hessian_eps') else 1e-5

        with torch.no_grad():
            params = [
                torch.tensor(a_val, dtype=torch.float32, device=device),
                torch.tensor(b_val, dtype=torch.float32, device=device),
                torch.tensor(c_val, dtype=torch.float32, device=device),
                torch.tensor(d_val, dtype=torch.float32, device=device)
            ]

            # 计算中心点的损失
            f_center = loss_function(*params).item()

            # 初始化4x4 Hessian矩阵
            hessian = torch.zeros(4, 4, device=device)

            # 计算对角线元素（二阶偏导数）
            for i in range(4):
                params_pos = [p.clone() for p in params]
                params_neg = [p.clone() for p in params]
                params_pos[i] += eps
                params_neg[i] -= eps

                f_pos = loss_function(*params_pos).item()
                f_neg = loss_function(*params_neg).item()

                hessian[i, i] = (f_pos - 2 * f_center + f_neg) / (eps ** 2)

            # 计算非对角线元素（混合偏导数）
            for i in range(4):
                for j in range(i+1, 4):
                    params_pp = [p.clone() for p in params]
                    params_pn = [p.clone() for p in params]
                    params_np = [p.clone() for p in params]
                    params_nn = [p.clone() for p in params]

                    params_pp[i] += eps
                    params_pp[j] += eps
                    params_pn[i] += eps
                    params_pn[j] -= eps
                    params_np[i] -= eps
                    params_np[j] += eps
                    params_nn[i] -= eps
                    params_nn[j] -= eps

                    f_pp = loss_function(*params_pp).item()
                    f_pn = loss_function(*params_pn).item()
                    f_np = loss_function(*params_np).item()
                    f_nn = loss_function(*params_nn).item()

                    mixed_derivative = (f_pp - f_pn - f_np + f_nn) / (4 * eps ** 2)
                    hessian[i, j] = mixed_derivative
                    hessian[j, i] = mixed_derivative  # 对称性

            return hessian

    # 计算Hessian矩阵
    print("正在计算4x4 Hessian矩阵...")
    hessian = compute_hessian_numerical(a_mean, b_mean, c_mean, d_mean)

    print("Hessian矩阵:")
    print(hessian.detach().cpu().numpy())

    # 计算协方差矩阵（Hessian的逆矩阵）
    try:
        # 添加小的正则化项以确保数值稳定性
        regularization = getattr(args, 'hessian_regularization', 1e-6) * torch.eye(4, device=device)
        hessian_reg = hessian + regularization

        covariance_matrix = torch.inverse(hessian_reg)

        # 提取方差（对角线元素）
        var_a = covariance_matrix[0, 0].item()
        var_b = covariance_matrix[1, 1].item()
        var_c = covariance_matrix[2, 2].item()
        var_d = covariance_matrix[3, 3].item()

        # 计算标准差
        std_a = np.sqrt(abs(var_a))
        std_b = np.sqrt(abs(var_b))
        std_c = np.sqrt(abs(var_c))
        std_d = np.sqrt(abs(var_d))

        print(f"\n协方差矩阵:")
        print(covariance_matrix.detach().cpu().numpy())

        print(f"\n参数不确定性分析结果:")
        print(f"参数a的方差: {var_a:.8f}, 标准差: {std_a:.8f}")
        print(f"参数b的方差: {var_b:.8f}, 标准差: {std_b:.8f}")
        print(f"参数c的方差: {var_c:.8f}, 标准差: {std_c:.8f}")
        print(f"参数d的方差: {var_d:.8f}, 标准差: {std_d:.8f}")

        # 计算置信区间
        confidence_level = getattr(args, 'confidence_level', 0.95)
        z_score = 1.96 if confidence_level == 0.95 else 2.576  # 95%或99%置信区间

        a_ci_lower = a_mean - z_score * std_a
        a_ci_upper = a_mean + z_score * std_a
        b_ci_lower = b_mean - z_score * std_b
        b_ci_upper = b_mean + z_score * std_b
        c_ci_lower = c_mean - z_score * std_c
        c_ci_upper = c_mean + z_score * std_c
        d_ci_lower = d_mean - z_score * std_d
        d_ci_upper = d_mean + z_score * std_d

        print(f"\n{int(confidence_level*100)}%置信区间:")
        print(f"参数a: [{a_ci_lower:.6f}, {a_ci_upper:.6f}]")
        print(f"参数b: [{b_ci_lower:.6f}, {b_ci_upper:.6f}]")
        print(f"参数c: [{c_ci_lower:.6f}, {c_ci_upper:.6f}]")
        print(f"参数d: [{d_ci_lower:.6f}, {d_ci_upper:.6f}]")

        # 保存结果
        variance_results = {
            'a_mean': a_mean, 'a_variance': var_a, 'a_std': std_a,
            'a_ci_lower': a_ci_lower, 'a_ci_upper': a_ci_upper,
            'b_mean': b_mean, 'b_variance': var_b, 'b_std': std_b,
            'b_ci_lower': b_ci_lower, 'b_ci_upper': b_ci_upper,
            'c_mean': c_mean, 'c_variance': var_c, 'c_std': std_c,
            'c_ci_lower': c_ci_lower, 'c_ci_upper': c_ci_upper,
            'd_mean': d_mean, 'd_variance': var_d, 'd_std': std_d,
            'd_ci_lower': d_ci_lower, 'd_ci_upper': d_ci_upper,
            'covariance_matrix': covariance_matrix.detach().cpu().numpy(),
            'hessian_matrix': hessian.detach().cpu().numpy()
        }

        # 保存到Excel文件
        variance_df = pd.DataFrame([
            {'Parameter': 'a', 'Mean': a_mean, 'Variance': var_a, 'Standard_Deviation': std_a,
             f'CI_Lower_{int(confidence_level*100)}%': a_ci_lower, f'CI_Upper_{int(confidence_level*100)}%': a_ci_upper},
            {'Parameter': 'b', 'Mean': b_mean, 'Variance': var_b, 'Standard_Deviation': std_b,
             f'CI_Lower_{int(confidence_level*100)}%': b_ci_lower, f'CI_Upper_{int(confidence_level*100)}%': b_ci_upper},
            {'Parameter': 'c', 'Mean': c_mean, 'Variance': var_c, 'Standard_Deviation': std_c,
             f'CI_Lower_{int(confidence_level*100)}%': c_ci_lower, f'CI_Upper_{int(confidence_level*100)}%': c_ci_upper},
            {'Parameter': 'd', 'Mean': d_mean, 'Variance': var_d, 'Standard_Deviation': std_d,
             f'CI_Lower_{int(confidence_level*100)}%': d_ci_lower, f'CI_Upper_{int(confidence_level*100)}%': d_ci_upper}
        ])

        variance_file = os.path.join(args.experiment_results_dir, 'parameters', 'parameter_variance_analysis.xlsx')

        with pd.ExcelWriter(variance_file) as writer:
            variance_df.to_excel(writer, sheet_name='Parameter_Variance', index=False)

            # 保存协方差矩阵
            cov_df = pd.DataFrame(covariance_matrix.detach().cpu().numpy(),
                                columns=['a', 'b', 'c', 'd'], index=['a', 'b', 'c', 'd'])
            cov_df.to_excel(writer, sheet_name='Covariance_Matrix')

            # 保存Hessian矩阵
            hess_df = pd.DataFrame(hessian.detach().cpu().numpy(),
                                 columns=['a', 'b', 'c', 'd'], index=['a', 'b', 'c', 'd'])
            hess_df.to_excel(writer, sheet_name='Hessian_Matrix')

        print(f"\n参数方差分析结果已保存至: {variance_file}")

        return variance_results

    except torch.linalg.LinAlgError as e:
        print(f"计算协方差矩阵时出错: {e}")
        print("Hessian矩阵可能不可逆，尝试使用伪逆")

        # 使用伪逆
        covariance_matrix = torch.pinverse(hessian)
        var_a = abs(covariance_matrix[0, 0].item())
        var_b = abs(covariance_matrix[1, 1].item())
        var_c = abs(covariance_matrix[2, 2].item())
        var_d = abs(covariance_matrix[3, 3].item())

        print(f"使用伪逆计算的结果:")
        print(f"参数a的方差: {var_a:.8f}")
        print(f"参数b的方差: {var_b:.8f}")
        print(f"参数c的方差: {var_c:.8f}")
        print(f"参数d的方差: {var_d:.8f}")

        return {
            'a_mean': a_mean, 'a_variance': var_a,
            'b_mean': b_mean, 'b_variance': var_b,
            'c_mean': c_mean, 'c_variance': var_c,
            'd_mean': d_mean, 'd_variance': var_d,
            'hessian_matrix': hessian.detach().cpu().numpy(),
            'note': 'Used pseudo-inverse due to singular Hessian matrix'
        }

# 主函数
def main(args=None):
    # 获取超参数配置
    if args is None:
        args = get_args()
    
    # 设置中文字体
    setup_chinese_font()
    
    # 设置随机种子
    set_seeds(args.seed)
    
    # 打印超参数配置
    print_args(args)
    
    # 打印特征选择信息
    print("=" * 60)
    print("特征选择配置:")
    print(f"  使用所有特征: {args.use_all_features}")
    print(f"  选定特征数量: {len(args.feature_mapping)}")
    print(f"  总可用特征数量: {len(args.all_feature_mapping)}")
    if not args.use_all_features:
        print(f"  用户选择的特征: {list(args.feature_mapping.keys())}")
    print(f"  容量预测必需特征: {args.required_capacity_features}")
    print("=" * 60)
    
    # 打印非对称损失配置信息
    print("=" * 60)
    print("非对称损失函数配置:")
    print(f"  高估惩罚权重 (预测 > 实际): {args.overestimate_weight}")
    print(f"  低估惩罚权重 (预测 < 实际): {args.underestimate_weight}")
    
    # 处理权重为0的情况
    if args.overestimate_weight == 0 and args.underestimate_weight == 0:
        print("  损失模式: 禁用非对称损失，使用传统MSE损失")
    elif args.overestimate_weight == 0:
        print("  损失模式: 仅惩罚低估，忽略高估")
    elif args.underestimate_weight == 0:
        print("  损失模式: 仅惩罚高估，忽略低估")
    else:
        print(f"  损失比例: 高估惩罚是低估惩罚的 {args.overestimate_weight/args.underestimate_weight:.1f} 倍")
        if args.overestimate_weight > args.underestimate_weight:
            print("  说明: 预测值小于实际值的情况会得到较小的惩罚")
        elif args.overestimate_weight < args.underestimate_weight:
            print("  说明: 预测值大于实际值的情况会得到较小的惩罚")
        else:
            print("  说明: 高估和低估惩罚相等，等同于传统MSE损失")
    print("=" * 60)
    
    # 保存超参数配置到文件
    save_args_to_file(args)
    
    # 使用args中的seed设置随机种子
    set_seeds(args.seed)

    # 读取训练数据 - 支持多数据集
    if args.use_multi_datasets:
        print(f"=== 多数据集训练模式 ===")
        print(f"数据集数量: {len(args.train_data_paths)}")

        all_datasets = []
        dataset_info = []

        for i, (data_path, dataset_name) in enumerate(zip(args.train_data_paths, args.dataset_names)):
            print(f"\n正在读取数据集 {i+1}/{len(args.train_data_paths)}: {dataset_name}")
            print(f"路径: {data_path}")

            try:
                dataset = pd.read_excel(data_path)
                # 添加数据集标识列
                dataset['dataset_id'] = i
                dataset['dataset_name'] = dataset_name

                all_datasets.append(dataset)
                dataset_info.append({
                    'name': dataset_name,
                    'path': data_path,
                    'rows': len(dataset),
                    'columns': dataset.columns.tolist()
                })

                print(f"数据读取成功，共 {len(dataset)} 行数据")
                print(f"列名: {dataset.columns.tolist()}")

            except Exception as e:
                print(f"数据集 {dataset_name} 读取失败: {e}")
                return

        # 合并所有数据集
        data = pd.concat(all_datasets, ignore_index=True)
        print(f"\n=== 数据集合并完成 ===")
        print(f"总数据量: {len(data)} 行")
        print(f"数据集分布:")
        for info in dataset_info:
            print(f"  {info['name']}: {info['rows']} 行")

    else:
        # 单数据集模式（向后兼容）
        train_data_path = args.train_data_paths[0]  # 使用第一个数据集路径
        print(f"正在读取训练数据: {train_data_path}")
        try:
            data = pd.read_excel(train_data_path)
            # 添加数据集标识列以保持一致性
            data['dataset_id'] = 0
            data['dataset_name'] = 'Dataset_1'
            print(f"数据读取成功，共 {len(data)} 行数据")
            print(f"列名: {data.columns.tolist()}")
        except Exception as e:
            print(f"数据读取失败: {e}")
            return
    
    # 提取用户指定的特征、循环次数和剩余寿命
    print("可用的列：", data.columns.tolist())
    
    # 根据用户选择的特征确定特征列
    feature_columns = []
    original_features = []
    
    # 获取用户选择的特征映射
    selected_feature_mapping = args.feature_mapping
    
    # 检查数据中存在的特征列
    available_original_features = []
    for col in data.columns:
        if col not in ['cycle', '放电容量(Ah)', 'SoH', 'label']:
            available_original_features.append(col)
    
    print(f"数据中可用的特征列: {available_original_features}")
    
    # 匹配用户选择的特征与数据中存在的列
    missing_features = []
    for chinese_name, english_name in selected_feature_mapping.items():
        if chinese_name in available_original_features:
            feature_columns.append(english_name)
            original_features.append(chinese_name)
        else:
            missing_features.append(chinese_name)
            print(f"警告: 数据中缺少特征 '{chinese_name}'")
    
    if missing_features:
        print(f"缺少的特征: {missing_features}")
        if len(original_features) == 0:
            print("错误: 没有可用的特征列")
            return
        print(f"将使用可用的 {len(original_features)} 个特征继续训练")
    
    print(f"最终使用的特征列 ({len(feature_columns)}个):")
    for orig, mapped in zip(original_features, feature_columns):
        print(f"  {orig} -> {mapped}")
    
    # 验证容量预测必需的特征是否都包含在内
    missing_required_features = []
    for required_feature in args.required_capacity_features:
        if required_feature not in original_features:
            missing_required_features.append(required_feature)
    
    if missing_required_features:
        print(f"警告: 缺少容量预测必需的特征: {missing_required_features}")
        print("容量预测功能可能无法正常工作")
    
    # 获取特征
    features = data[original_features].values
    
    # 获取循环次数
    if 'cycle' in data.columns:
        cycles = data['cycle'].values
        print(f"使用'cycle'列作为循环次数")
    else:
        # 如果没有循环次数，假设是顺序排列的
        cycles = np.arange(len(features))
        print(f"警告: 未找到'cycle'列，使用样本索引作为循环次数")
    
    # 获取RUL标签
    if 'label' in data.columns:
        rul_labels = data['label'].values
        print(f"使用'label'列作为RUL标签")
    elif 'rul' in data.columns:
        rul_labels = data['rul'].values
        print(f"使用'rul'列作为RUL标签")
    else:
        # 如果没有RUL标签，假设EOL是样本总数
        rul_labels = np.arange(len(features), 0, -1)
        print(f"警告: 未找到RUL标签，使用样本索引作为RUL")
    
    # 获取放电容量数据
    if '放电容量(Ah)' in data.columns:
        capacities = data['放电容量(Ah)'].values
        print(f"使用'放电容量(Ah)'列作为容量数据")
    else:
        capacities = None
        print(f"警告: 未找到'放电容量(Ah)'列，容量预测功能将不可用")

    # 获取数据集ID
    dataset_ids = data['dataset_id'].values if 'dataset_id' in data.columns else None

    # 划分训练集和测试集
    if capacities is not None and dataset_ids is not None:
        X_train, X_test, cycles_train, cycles_test, y_train, y_test, capacities_train, capacities_test, dataset_ids_train, dataset_ids_test = train_test_split(
            features, cycles, rul_labels, capacities, dataset_ids, test_size=args.test_size, random_state=args.random_state
        )
    elif capacities is not None:
        X_train, X_test, cycles_train, cycles_test, y_train, y_test, capacities_train, capacities_test = train_test_split(
            features, cycles, rul_labels, capacities, test_size=args.test_size, random_state=args.random_state
        )
        dataset_ids_train = dataset_ids_test = None
    elif dataset_ids is not None:
        X_train, X_test, cycles_train, cycles_test, y_train, y_test, dataset_ids_train, dataset_ids_test = train_test_split(
            features, cycles, rul_labels, dataset_ids, test_size=args.test_size, random_state=args.random_state
        )
        capacities_train = capacities_test = None
    else:
        X_train, X_test, cycles_train, cycles_test, y_train, y_test = train_test_split(
            features, cycles, rul_labels, test_size=args.test_size, random_state=args.random_state
        )
        capacities_train = capacities_test = None
        dataset_ids_train = dataset_ids_test = None
    
    # 特征归一化 - 只使用训练集计算归一化参数
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)  # 用训练集计算参数并转换
    X_test_scaled = scaler.transform(X_test)  # 用训练集的参数转换测试集
    
    print(f"\n训练集特征形状: {X_train.shape}")
    print(f"归一化后的训练集取值范围: [{X_train_scaled.min():.6f}, {X_train_scaled.max():.6f}]")
    print(f"归一化参数数量: {len(scaler.data_min_)} 个特征")
    
    # 创建数据集和数据加载器用于自编码器训练
    train_dataset = BatteryDataset(X_train_scaled, cycles_train, y_train, capacities_train, dataset_ids_train)
    test_dataset = BatteryDataset(X_test_scaled, cycles_test, y_test, capacities_test, dataset_ids_test)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=args.shuffle_train)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=args.shuffle_test)
    
    # 设置设备
    device = torch.device(args.device)
    print(f"使用设备: {device}")
    
    # 使用选定的特征进行训练
    X_train_selected = X_train_scaled
    X_test_selected = X_test_scaled
    selected_features = feature_columns
    
    # 使用选定的特征创建数据集
    train_dataset_selected = BatteryDataset(X_train_selected, cycles_train, y_train, capacities_train, dataset_ids_train)
    test_dataset_selected = BatteryDataset(X_test_selected, cycles_test, y_test, capacities_test, dataset_ids_test)

    train_loader_selected = DataLoader(train_dataset_selected, batch_size=args.batch_size, shuffle=args.shuffle_train)
    test_loader_selected = DataLoader(test_dataset_selected, batch_size=args.batch_size, shuffle=args.shuffle_test)
    
    # 保存归一化参数
    print("正在保存训练集的最大最小归一化参数...")
    
    # 方式1：保存完整的scaler对象（推荐）
    with open(args.scaler_file, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"MinMaxScaler对象已保存至: {args.scaler_file}")
    
    # 方式2：将归一化参数保存为Excel文件（便于查看）
    normalization_params = pd.DataFrame({
        'Feature_Index': range(len(scaler.data_min_)),
        'Feature_Name': feature_columns,
        'Original_Feature_Name': original_features,
        'Min_Value': scaler.data_min_,
        'Max_Value': scaler.data_max_,
        'Scale_': scaler.scale_,
        'Data_Range_': scaler.data_range_
    })
    normalization_params.to_excel(os.path.join(args.experiment_results_dir, 'parameters', 'normalization_params.xlsx'), index=False)
    
    # 保存特征选择信息
    feature_selection_info = pd.DataFrame({
        'Feature_Index': range(len(original_features)),
        'Chinese_Name': original_features,
        'English_Name': feature_columns,
        'Is_Selected': [True] * len(original_features),
        'Is_Required_For_Capacity': [f in args.required_capacity_features for f in original_features]
    })
    feature_selection_info.to_excel(os.path.join(args.experiment_results_dir, 'parameters', 'feature_selection_info.xlsx'), index=False)
    print(f"特征选择信息已保存至: {os.path.join(args.experiment_results_dir, 'parameters', 'feature_selection_info.xlsx')}")
    
    # 初始化Mamba模型
    print("\n=== 开始Mamba模型训练 ===")
    print(f"Mamba输入特征数量: {len(selected_features)}")
    model = BatteryMamba(input_features=len(selected_features), args=args)
    
    # 定义损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    
    # 训练模型
    trained_model, history = train_model(
        model, train_loader_selected, test_loader_selected, criterion, optimizer,
        args, device=device
    )

    # 使用最佳模型进行评估和可视化
    print(f"使用最佳模型进行评估和可视化...")

    # 在训练结束后，使用验证集进行参数估计
    print("\n=== 开始参数不确定性估计 ===")
    variance_results = calculate_parameter_variance(trained_model, test_loader_selected, args, device)

    # 评估模型
    trained_model.eval()
    with torch.no_grad():
        final_end_th = trained_model.end_th.item()
        final_a = trained_model.a.item()
        final_b = trained_model.b.item()
        final_c = trained_model.c.item()
        final_d = trained_model.d.item()
        final_sigma_B = trained_model.sigma_B.item()
        final_initial_health = trained_model.initial_health.item()
        
        print(f"最佳模型的end_th值: {final_end_th:.4f}")
        print(f"最佳模型的initial_health值: {final_initial_health:.4f}")
        print(f"最佳模型的a值: {final_a:.6f}")
        print(f"最佳模型的b值: {final_b:.6f}")
        print(f"最佳模型的c值: {final_c:.6f}")
        print(f"最佳模型的d值: {final_d:.6f}")
        print(f"最佳模型的sigma_B值: {final_sigma_B:.6f}")
        
        # 导出全部数据集的health_indicators
        print("正在计算并导出所有数据的health indicators...")
        
        # 使用训练好的scaler对全部数据进行归一化
        features_scaled = scaler.transform(features)
        features_selected = features_scaled

        # 获取数据集ID（如果有的话）
        full_dataset_ids = data['dataset_id'].values if 'dataset_id' in data.columns else None
        full_dataset = BatteryDataset(features_selected, cycles, rul_labels, dataset_ids=full_dataset_ids)
        full_loader = DataLoader(full_dataset, batch_size=args.batch_size, shuffle=False)
        
        all_cycles_list = []
        all_health_list = []
        all_velocity_list = []
        
        for batch in full_loader:
            # 解析批次数据
            if len(batch) >= 3:
                features = batch[0].to(device)
                cycles_batch = batch[1].to(device)
                # 忽略其他数据（labels, dataset_ids等）
            else:
                features = batch[0].to(device)
                cycles_batch = batch[1].to(device)
            
            # 获取模型输出的健康指标
            health_indicators, _ = trained_model(features, cycles_batch)
            
            # 计算当前衰减速率
            _, current_velocity = calculate_rul_pytorch(
                health_indicators, cycles_batch, trained_model.end_th,
                trained_model.a, trained_model.b, trained_model.c, trained_model.d, args
            )
            
            # 收集数据
            all_cycles_list.append(cycles_batch.cpu().numpy())
            all_health_list.append(health_indicators.cpu().numpy())
            all_velocity_list.append(current_velocity.cpu().numpy())
        
        # 合并所有批次的数据
        all_cycles = np.concatenate(all_cycles_list)
        all_health = np.concatenate(all_health_list)
        all_velocity = np.concatenate(all_velocity_list)
        
        # 创建DataFrame并按cycles排序
        health_df = pd.DataFrame({
            'cycles': all_cycles.flatten(),
            'health_indicators': all_health.flatten(),
            'degradation_velocity': all_velocity.flatten()
        })
        health_df = health_df.sort_values('cycles')
        
        # 保存为xlsx文件
        output_file = os.path.join(args.experiment_results_dir, 'data_outputs', 'health_indicators_output.xlsx')
        health_df.to_excel(output_file, index=False)
        print(f"健康指标已导出至: {output_file}")
        
        # 可视化训练集上的输出情况
        train_outputs = []
        train_cycles_list = []
        train_health_list = []
        train_ruls_list = []
        train_labels_list = []
        train_velocity_list = []
        
        for batch in train_loader_selected:
            # 解析批次数据，支持不同的数据组合
            batch_tensors = [b.to(device) for b in batch]
            features = batch_tensors[0]
            cycles = batch_tensors[1]
            labels = batch_tensors[2] if len(batch_tensors) > 2 else None

            # 根据批次长度确定数据类型
            has_capacity_data = False
            has_dataset_ids = False
            capacities = None
            dataset_ids = None

            if len(batch_tensors) == 3:  # features, cycles, labels
                pass
            elif len(batch_tensors) == 4:  # features, cycles, labels, capacities 或 features, cycles, labels, dataset_ids
                if args.use_multi_datasets:
                    dataset_ids = batch_tensors[3]
                    has_dataset_ids = True
                else:
                    capacities = batch_tensors[3]
                    has_capacity_data = True
            elif len(batch_tensors) == 5:  # features, cycles, labels, capacities, dataset_ids
                capacities = batch_tensors[3]
                dataset_ids = batch_tensors[4]
                has_capacity_data = True
                has_dataset_ids = True
            
            # 获取模型输出的健康指标
            health_indicators, _ = trained_model(features, cycles)
            
            # 计算预测的RUL和衰减速率
            predicted_ruls, current_velocity = calculate_rul_pytorch(
                health_indicators, cycles, trained_model.end_th,
                trained_model.a, trained_model.b, trained_model.c, trained_model.d, args
            )
            
            # 收集数据
            train_cycles_list.append(cycles.cpu().numpy())
            train_health_list.append(health_indicators.cpu().numpy())
            train_ruls_list.append(predicted_ruls.cpu().numpy())
            train_labels_list.append(labels.cpu().numpy())
            train_velocity_list.append(current_velocity.cpu().numpy())
        
        # 合并所有批次的数据
        train_cycles = np.concatenate(train_cycles_list)
        train_health = np.concatenate(train_health_list)
        train_ruls = np.concatenate(train_ruls_list)
        train_labels = np.concatenate(train_labels_list)
        train_velocity = np.concatenate(train_velocity_list)
        
        # 根据cycles进行排序
        sort_indices = np.argsort(train_cycles.flatten())
        sorted_cycles = train_cycles.flatten()[sort_indices]
        sorted_health = train_health.flatten()[sort_indices]
        sorted_ruls = train_ruls.flatten()[sort_indices]
        sorted_labels = train_labels.flatten()[sort_indices]
        sorted_velocity = train_velocity.flatten()[sort_indices]
        
        # 绘制健康指标、瞬时增长速率和预测RUL随cycles的变化 - 分别绘制
        # 1. 训练集健康指标随cycles的变化
        plt.figure(figsize=(12, 8))
        plt.scatter(sorted_cycles, sorted_health, alpha=args.plot_alpha)
        # 添加失效阈值线
        plt.axhline(y=final_end_th, color='red', linestyle='--', linewidth=2, 
                   label=f'Failure Threshold = {final_end_th:.4f}')
        plt.xlabel('Cycles')
        plt.ylabel('Health Indicator')
        plt.title('Health Indicator vs Cycles (Training Set)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.experiment_results_dir, 'visualizations', f'health_indicator_vs_cycles_train.{args.figure_format}'), 
                    dpi=args.figure_dpi)
        plt.close()
        
        # 2. 训练集瞬时衰减速率随cycles的变化
        plt.figure(figsize=(12, 8))
        plt.scatter(sorted_cycles, -sorted_velocity, alpha=args.plot_alpha)  # 负号是为了绘制正数
        plt.xlabel('Cycles')
        plt.ylabel('Degradation Rate')
        plt.title('Degradation Rate vs Cycles (Training Set)')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.experiment_results_dir, 'visualizations', f'degradation_rate_vs_cycles_train.{args.figure_format}'), 
                    dpi=args.figure_dpi)
        plt.close()
        
        # 3. 训练集预测的RUL与真实RUL对比
        plt.figure(figsize=(12, 8))
        plt.scatter(sorted_cycles, sorted_ruls, alpha=args.plot_alpha, label='Predicted RUL')
        plt.scatter(sorted_cycles, sorted_labels, alpha=args.plot_alpha, label='True RUL')
        plt.xlabel('Cycles')
        plt.ylabel('RUL')
        plt.title('Predicted RUL vs True RUL (Training Set)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.experiment_results_dir, 'visualizations', f'rul_comparison_train.{args.figure_format}'), 
                    dpi=args.figure_dpi)
        plt.close()
        
        # 在测试集上进行可视化
        print("在测试集上进行可视化...")
        test_cycles_list = []
        test_health_list = []
        test_ruls_list = []
        test_labels_list = []
        test_velocity_list = []
        
        print("==== 评估阶段 ====")
        all_ruls = []
        all_predicted_ruls = []
        all_health = []
        all_cycles = []
        all_capacities = []
        all_predicted_capacities = []
        
        # 创建全数据集的特征索引字典
        feature_indices = {}
        for i, feature_name in enumerate(args.feature_mapping.values()):
            chinese_name = list(args.feature_mapping.keys())[list(args.feature_mapping.values()).index(feature_name)]
            feature_indices[chinese_name] = torch.tensor(i, device=device)
        
        print(f"找到的特征索引: {feature_indices}")
        print(f"特征映射: {args.feature_mapping}")
        
        # 创建容量预测特征索引字典
        capacity_feature_indices = {}
        for i, (chinese_name, english_name) in enumerate(args.feature_mapping.items()):
            if chinese_name in args.capacity_feature_mapping:
                capacity_feature_indices[chinese_name] = i
        
        print(f"找到容量预测特征索引: {capacity_feature_indices}")
        
        # 为模型设置容量预测特征索引
        trained_model.set_capacity_feature_indices(capacity_feature_indices)
        
        with torch.no_grad():
            # 测试集上的预测
            all_test_ruls = []
            all_test_predicted_ruls = []
            all_test_health = []
            all_test_cycles = []
            all_test_capacities = []
            all_test_predicted_capacities = []
            
            # 训练集上的预测
            all_train_ruls = []
            all_train_predicted_ruls = []
            all_train_health = []
            all_train_cycles = []
            all_train_capacities = []
            all_train_predicted_capacities = []
            
            # 测试集上的预测
            for batch in test_loader_selected:
                # 解析批次数据，支持不同的数据组合
                batch_tensors = [b.to(device) for b in batch]
                features = batch_tensors[0]
                cycles = batch_tensors[1]
                labels = batch_tensors[2] if len(batch_tensors) > 2 else None

                # 根据批次长度确定数据类型
                has_capacity_data = False
                has_dataset_ids = False
                capacities = None
                dataset_ids = None

                if len(batch_tensors) == 3:  # features, cycles, labels
                    pass
                elif len(batch_tensors) == 4:  # features, cycles, labels, capacities 或 features, cycles, labels, dataset_ids
                    if args.use_multi_datasets:
                        dataset_ids = batch_tensors[3]
                        has_dataset_ids = True
                    else:
                        capacities = batch_tensors[3]
                        has_capacity_data = True
                elif len(batch_tensors) == 5:  # features, cycles, labels, capacities, dataset_ids
                    capacities = batch_tensors[3]
                    dataset_ids = batch_tensors[4]
                    has_capacity_data = True
                    has_dataset_ids = True
                
                # 前向传播
                if has_capacity_data:
                    health_indicators, predicted_capacity = trained_model(features, cycles, feature_indices)
                else:
                    health_indicators, _ = trained_model(features, cycles)
                
                # 计算预测的RUL
                predicted_ruls, _ = calculate_rul_pytorch(
                    health_indicators, cycles, trained_model.end_th,
                    trained_model.a, trained_model.b, trained_model.c, trained_model.d, args
                )
                
                # 收集数据
                all_test_cycles.append(cycles.cpu().numpy())
                all_test_health.append(health_indicators.cpu().numpy())
                all_test_ruls.append(labels.cpu().numpy())
                all_test_predicted_ruls.append(predicted_ruls.cpu().numpy())
                
                # 收集容量数据
                if has_capacity_data and predicted_capacity is not None:
                    all_test_capacities.append(capacities.cpu().numpy())
                    all_test_predicted_capacities.append(predicted_capacity.cpu().numpy())
                    print(f"测试集收集到容量数据，批次大小: {capacities.shape[0]}")
                elif has_capacity_data:
                    print(f"测试集有容量数据但预测容量为None")
                else:
                    print(f"测试集没有容量数据")
            
            # 训练集上的预测
            for batch in train_loader_selected:
                # 解析批次数据，支持不同的数据组合
                batch_tensors = [b.to(device) for b in batch]
                features = batch_tensors[0]
                cycles = batch_tensors[1]
                labels = batch_tensors[2] if len(batch_tensors) > 2 else None

                # 根据批次长度确定数据类型
                has_capacity_data = False
                has_dataset_ids = False
                capacities = None
                dataset_ids = None

                if len(batch_tensors) == 3:  # features, cycles, labels
                    pass
                elif len(batch_tensors) == 4:  # features, cycles, labels, capacities 或 features, cycles, labels, dataset_ids
                    if args.use_multi_datasets:
                        dataset_ids = batch_tensors[3]
                        has_dataset_ids = True
                    else:
                        capacities = batch_tensors[3]
                        has_capacity_data = True
                elif len(batch_tensors) == 5:  # features, cycles, labels, capacities, dataset_ids
                    capacities = batch_tensors[3]
                    dataset_ids = batch_tensors[4]
                    has_capacity_data = True
                    has_dataset_ids = True
                
                # 前向传播
                if has_capacity_data:
                    health_indicators, predicted_capacity = trained_model(features, cycles, feature_indices)
                else:
                    health_indicators, _ = trained_model(features, cycles)
                
                # 计算预测的RUL
                predicted_ruls, _ = calculate_rul_pytorch(
                    health_indicators, cycles, trained_model.end_th,
                    trained_model.a, trained_model.b, trained_model.c, trained_model.d, args
                )
                
                # 收集数据
                all_train_cycles.append(cycles.cpu().numpy())
                all_train_health.append(health_indicators.cpu().numpy())
                all_train_ruls.append(labels.cpu().numpy())
                all_train_predicted_ruls.append(predicted_ruls.cpu().numpy())
                
                # 收集容量数据
                if has_capacity_data and predicted_capacity is not None:
                    all_train_capacities.append(capacities.cpu().numpy())
                    all_train_predicted_capacities.append(predicted_capacity.cpu().numpy())
                    print(f"训练集收集到容量数据，批次大小: {capacities.shape[0]}")
                elif has_capacity_data:
                    print(f"训练集有容量数据但预测容量为None")
                else:
                    print(f"训练集没有容量数据")

        # 处理测试集数据
        test_cycles = np.concatenate(all_test_cycles)
        test_health = np.concatenate(all_test_health)
        test_ruls = np.concatenate(all_test_ruls)
        test_predicted_ruls = np.concatenate(all_test_predicted_ruls)
        
        # 处理训练集数据
        train_cycles = np.concatenate(all_train_cycles)
        train_health = np.concatenate(all_train_health)
        train_ruls = np.concatenate(all_train_ruls)
        train_predicted_ruls = np.concatenate(all_train_predicted_ruls)
        
        # 测试集评估和可视化
        # 根据cycles进行排序
        sort_indices = np.argsort(test_cycles.flatten())
        sorted_test_cycles = test_cycles.flatten()[sort_indices]
        sorted_test_health = test_health.flatten()[sort_indices]
        sorted_test_ruls = test_predicted_ruls.flatten()[sort_indices]
        sorted_test_labels = test_ruls.flatten()[sort_indices]
        
        # 计算测试集上的平均绝对误差
        mae = np.mean(np.abs(sorted_test_ruls - sorted_test_labels))
        rmse = np.sqrt(np.mean(np.square(sorted_test_ruls - sorted_test_labels)))
        print(f"RUL预测评估结果:")
        print(f"  MAE: {mae:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        
        # 绘制健康指标随cycles的变化 (测试集)
        plt.figure(figsize=(12, 8))
        plt.scatter(sorted_test_cycles, sorted_test_health, alpha=args.plot_alpha, color='orange')
        # 添加失效阈值线
        plt.axhline(y=trained_model.end_th.item(), color='red', linestyle='--', linewidth=2, 
                   label=f'Failure Threshold = {trained_model.end_th.item():.4f}')
        plt.xlabel('Cycles')
        plt.ylabel('Health Indicator')
        plt.title('Health Indicator vs Cycles (Test Set)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.experiment_results_dir, 'visualizations', f'health_indicator_vs_cycles_test.{args.figure_format}'), 
                    dpi=args.figure_dpi)
        plt.close()
        
        # 测试集预测的RUL与真实RUL对比
        plt.figure(figsize=(12, 8))
        plt.scatter(sorted_test_cycles, sorted_test_ruls, alpha=args.plot_alpha, label='Predicted RUL', color='orange')
        plt.scatter(sorted_test_cycles, sorted_test_labels, alpha=args.plot_alpha, label='True RUL', color='green')
        plt.xlabel('Cycles')
        plt.ylabel('RUL')
        plt.title('Predicted RUL vs True RUL (Test Set)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.experiment_results_dir, 'visualizations', f'rul_comparison_test.{args.figure_format}'), 
                    dpi=args.figure_dpi)
        plt.close()
        
        # 容量预测评估和可视化(如果有容量数据)
        print(f"检查容量数据:")
        print(f"  测试集容量数据长度: {len(all_test_capacities) if all_test_capacities else 0}")
        print(f"  测试集预测容量数据长度: {len(all_test_predicted_capacities) if all_test_predicted_capacities else 0}")
        print(f"  训练集容量数据长度: {len(all_train_capacities) if all_train_capacities else 0}")
        print(f"  训练集预测容量数据长度: {len(all_train_predicted_capacities) if all_train_predicted_capacities else 0}")
        
        if all_test_capacities and all_test_predicted_capacities and all_train_capacities and all_train_predicted_capacities:
            # 处理容量数据
            test_capacities_np = np.concatenate(all_test_capacities)
            test_predicted_capacities_np = np.concatenate(all_test_predicted_capacities)
            test_cycles_capacity = np.concatenate(all_test_cycles)

            train_capacities_np = np.concatenate(all_train_capacities)
            train_predicted_capacities_np = np.concatenate(all_train_predicted_capacities)
            train_cycles_capacity = np.concatenate(all_train_cycles)

            # 1. 测试集容量预测对比图
            plt.figure(figsize=(12, 8))
            plt.scatter(test_cycles_capacity, test_capacities_np, alpha=0.6, label='真实容量', s=30)
            plt.scatter(test_cycles_capacity, test_predicted_capacities_np, alpha=0.6, label='预测容量', s=30)
            plt.xlabel('Cycles (循环次数)')
            plt.ylabel('Capacity (Ah)')
            plt.title('测试集容量预测结果')
            plt.legend()
            plt.grid(True, alpha=0.3)

            # 计算R²评分
            r2_test = r2_score(test_capacities_np, test_predicted_capacities_np)
            plt.text(0.05, 0.95, f'R^2 = {r2_test:.4f}', transform=plt.gca().transAxes, 
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

            plt.tight_layout()
            plt.savefig(os.path.join(args.experiment_results_dir, 'visualizations', f'capacity_prediction_test.{args.figure_format}'), 
                        dpi=args.figure_dpi)
            plt.close()

            # 2. 训练集容量预测对比图
            plt.figure(figsize=(12, 8))
            plt.scatter(train_cycles_capacity, train_capacities_np, alpha=0.6, label='真实容量', s=30)
            plt.scatter(train_cycles_capacity, train_predicted_capacities_np, alpha=0.6, label='预测容量', s=30)
            plt.xlabel('Cycles (循环次数)')
            plt.ylabel('Capacity (Ah)')
            plt.title('训练集容量预测结果')
            plt.legend()
            plt.grid(True, alpha=0.3)

            # 计算R²评分
            r2_train = r2_score(train_capacities_np, train_predicted_capacities_np)
            plt.text(0.05, 0.95, f'R^2 = {r2_train:.4f}', transform=plt.gca().transAxes, 
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

            plt.tight_layout()
            plt.savefig(os.path.join(args.experiment_results_dir, 'visualizations', f'capacity_prediction_train.{args.figure_format}'), 
                        dpi=args.figure_dpi)
            plt.close()

            # 3. 合并的容量预测对比图
            plt.figure(figsize=(15, 10))
            plt.scatter(test_cycles_capacity, test_capacities_np, alpha=0.5, label='测试集-真实容量', s=25, marker='o')
            plt.scatter(test_cycles_capacity, test_predicted_capacities_np, alpha=0.5, label='测试集-预测容量', s=25, marker='x')
            plt.scatter(train_cycles_capacity, train_capacities_np, alpha=0.5, label='训练集-真实容量', s=25, marker='s')
            plt.scatter(train_cycles_capacity, train_predicted_capacities_np, alpha=0.5, label='训练集-预测容量', s=25, marker='+')
            plt.xlabel('Cycles (循环次数)')
            plt.ylabel('Capacity (Ah)')
            plt.title('训练集和测试集容量预测结果对比')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(args.experiment_results_dir, 'visualizations', f'capacity_prediction_combined.{args.figure_format}'), 
                        dpi=args.figure_dpi)
            plt.close()

            # 4. 真实容量vs预测容量散点图
            plt.figure(figsize=(10, 8))
            plt.scatter(test_capacities_np, test_predicted_capacities_np, alpha=0.6, label='测试集')
            # 绘制对角线
            min_cap = min(test_capacities_np.min(), test_predicted_capacities_np.min())
            max_cap = max(test_capacities_np.max(), test_predicted_capacities_np.max())
            plt.plot([min_cap, max_cap], [min_cap, max_cap], 'r--', alpha=0.8, label='理想预测线')
            plt.xlabel('真实容量 (Ah)')
            plt.ylabel('预测容量 (Ah)')
            plt.title('真实容量 vs 预测容量')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.text(0.05, 0.95, f'R^2 = {r2_test:.4f}', transform=plt.gca().transAxes, 
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            plt.tight_layout()
            plt.savefig(os.path.join(args.experiment_results_dir, 'visualizations', f'capacity_scatter_test.{args.figure_format}'), 
                        dpi=args.figure_dpi)
            plt.close()

            # 评估容量预测性能
            capacity_mae = np.mean(np.abs(test_capacities_np - test_predicted_capacities_np))
            capacity_rmse = np.sqrt(np.mean(np.square(test_capacities_np - test_predicted_capacities_np)))
            print(f"容量预测评估结果:")
            print(f"  MAE: {capacity_mae:.4f}")
            print(f"  RMSE: {capacity_rmse:.4f}")
            print(f"  R^2: {r2_test:.4f}")
            print(f"容量预测图表已保存到 {os.path.join(args.experiment_results_dir, 'visualizations')}")
        else:
            print("警告: 没有足够的容量数据生成容量预测图表")

        # 参数方差估计已完成，粒子滤波将在CHI.py中进行
        print(f"\n=== 参数不确定性估计完成 ===")
        print(f"参数方差分析结果已保存，可在CHI.py中使用variance_results进行粒子滤波")
        print(f"variance_results包含以下信息:")
        print(f"  - 参数a: 均值={variance_results['a_mean']:.6f}, 标准差={variance_results['a_std']:.6f}")
        print(f"  - 参数b: 均值={variance_results['b_mean']:.6f}, 标准差={variance_results['b_std']:.6f}")
        print(f"  - 参数c: 均值={variance_results['c_mean']:.6f}, 标准差={variance_results['c_std']:.6f}")
        print(f"  - 参数d: 均值={variance_results['d_mean']:.6f}, 标准差={variance_results['d_std']:.6f}")

        # 可视化参数不确定性分布
        try:
            # 生成参数分布采样点用于可视化
            n_samples = getattr(args, 'variance_samples', 1000)

            # 从多元正态分布中采样
            mean_vector = np.array([
                variance_results['a_mean'], variance_results['b_mean'],
                variance_results['c_mean'], variance_results['d_mean']
            ])
            cov_matrix = variance_results['covariance_matrix']

            try:
                samples = np.random.multivariate_normal(mean_vector, cov_matrix, n_samples)

                # 绘制参数分布
                plt.figure(figsize=(15, 10))

                param_names = ['a', 'b', 'c', 'd']
                param_colors = ['blue', 'red', 'green', 'orange']

                for i, (name, color) in enumerate(zip(param_names, param_colors)):
                    plt.subplot(2, 2, i+1)

                    # 绘制直方图
                    plt.hist(samples[:, i], bins=50, density=True, alpha=0.7, color=color)

                    # 添加均值线
                    mean_val = variance_results[f'{name}_mean']
                    plt.axvline(mean_val, color='black', linestyle='-', linewidth=2,
                               label=f'均值: {mean_val:.6f}')

                    # 添加置信区间
                    ci_lower = variance_results[f'{name}_ci_lower']
                    ci_upper = variance_results[f'{name}_ci_upper']
                    plt.axvline(ci_lower, color='red', linestyle='--', alpha=0.7,
                               label=f'95% CI')
                    plt.axvline(ci_upper, color='red', linestyle='--', alpha=0.7)

                    plt.xlabel(f'参数{name}值')
                    plt.ylabel('概率密度')
                    plt.title(f'参数{name}的不确定性分布')
                    plt.legend()
                    plt.grid(True, alpha=0.3)

                plt.tight_layout()
                param_dist_file = os.path.join(args.experiment_results_dir, 'parameters',
                                             f'parameter_distributions.{args.figure_format}')
                plt.savefig(param_dist_file, dpi=args.figure_dpi)
                plt.close()

                print(f"参数分布可视化已保存至: {param_dist_file}")

            except np.linalg.LinAlgError:
                print("警告：协方差矩阵不是正定的，跳过分布可视化")

        except Exception as e:
            print(f"参数分布可视化过程中出现错误: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()