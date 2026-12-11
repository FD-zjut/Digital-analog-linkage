import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pickle
import os
import matplotlib.pyplot as plt
import matplotlib
import sys
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def accuracy(y_true, y_pred):
    """
    计算准确率 (Accuracy) - 误差在(-13, 10]范围内的样本比例
    """
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    # 计算误差
    error = y_true - y_pred
    # 如果误差在(-10, 15]范围内则为1，否则为0
    correct_predictions = ((error > -13) & (error <= 10)).astype(int)
    # 求和除以总数
    return np.mean(correct_predictions) * 100  # 转换为百分比

def score(y_true, y_pred):

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    # 计算误差
    h = y_true - y_pred
    
    # 初始化score
    total_score = 0.0
    
    # 对每个误差值计算相应的score
    for hi in h:
        if hi < 0:
            total_score += np.exp(-hi / 10) - 1
        else:
            total_score += np.exp(hi / 13) - 1
    
    return total_score

# 添加项目根目录到Python路径，以便导入options模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 设置字体，优先使用支持更多符号的字体
matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']  # 用来正常显示中文标签
matplotlib.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
from options import get_args, print_args  # 导入超参数管理

# 设置固定种子确保结果可重现
def set_seeds(seed=42):
    """
    设置所有相关库的随机种子
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # 确保卷积操作的确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"已设置随机种子为: {seed}")

# 导入共享的数据集类和模型类
from utils import BatteryDataset, BatteryMamba

# 粒子滤波类定义
class ParticleFilter:
    def __init__(self, num_particles, initial_state_mean, initial_state_std, process_noise_std, 
                 observation_noise_std, model_params, capacity_predictor, feature_indices, device, args):
        """
        粒子滤波器初始化
        """
        self.num_particles = num_particles
        self.process_noise_std = process_noise_std
        self.observation_noise_std = observation_noise_std
        self.device = device
        self.args = args
        
        # 初始化粒子状态（健康指标）
        self.particles = np.random.normal(initial_state_mean, initial_state_std, num_particles)
        self.weights = np.ones(num_particles) / num_particles
        
        # 维纳过程参数
        self.a = model_params['a']
        self.b = model_params['b']
        self.c = model_params['c']
        self.d = model_params['d']
        self.sigma_B = model_params['sigma_B']
        self.end_th = model_params['end_th']
        
        # 容量预测器和特征索引
        self.capacity_predictor = capacity_predictor
        self.feature_indices = feature_indices
        
        # 记录历史
        self.state_history = []
        self.weight_history = []
        
    def state_transition(self, current_state, prev_cycle, current_cycle):
        """
        状态转移方程 - 将双指数维纳过程转换为递推形式
        """
        dt = current_cycle - prev_cycle
        
        # 计算理论增量
        delta_h_theoretical = (self.a * np.exp(self.b * current_cycle) + self.c * np.exp(self.d * current_cycle)) - \
                              (self.a * np.exp(self.b * prev_cycle) + self.c * np.exp(self.d * prev_cycle))
        
        # 添加过程噪声 - 根据时间间隔调整噪声标准差
        # 对于维纳过程，噪声方差 ∝ dt，因此标准差 ∝ √dt
        adjusted_noise_std = self.process_noise_std * np.sqrt(max(dt, 1e-6))  # 避免dt=0的情况
        process_noise = np.random.normal(0, adjusted_noise_std, len(current_state))
        
        # 打印噪声调整信息（用于调试）
        if dt > 1:
            print(f"    噪声调整: dt={dt:.1f}, 原始std={self.process_noise_std:.4f}, "
                  f"调整后std={adjusted_noise_std:.4f} (倍数: {adjusted_noise_std/self.process_noise_std:.3f})")
        
        # 新状态
        new_state = current_state + delta_h_theoretical + process_noise
        
        return new_state
    
    def observation_model(self, state, features, cycle):
        """
        观测方程 - 使用容量预测网络
        """
        with torch.no_grad():
            # 将状态和特征转换为torch tensor
            state_tensor = torch.FloatTensor(state).to(self.device).unsqueeze(-1)
            features_tensor = torch.FloatTensor(features).to(self.device)
            
            # 如果features是一维，扩展为粒子数量
            if features_tensor.dim() == 1:
                features_tensor = features_tensor.unsqueeze(0).repeat(len(state), 1)
            
            # 动态获取容量预测特征列表（从args配置中获取）
            if hasattr(self.args, 'capacity_features') and self.args.capacity_features:
                expected_capacity_features = self.args.capacity_features
            else:
                expected_capacity_features = self.args.required_capacity_features
            
            capacity_features = []
            
            # 按固定顺序提取特征，缺失的特征用0填充
            for feature_name in expected_capacity_features:
                if feature_name in self.feature_indices and self.feature_indices[feature_name] < features_tensor.size(1):
                    # 特征存在且索引有效
                    feature_value = features_tensor[:, self.feature_indices[feature_name]].unsqueeze(1)
                    capacity_features.append(feature_value)
                else:
                    # 特征缺失，用0填充
                    zero_feature = torch.zeros(features_tensor.size(0), 1, device=self.device)
                    capacity_features.append(zero_feature)
                    print(f"警告: 特征 '{feature_name}' 缺失，使用0填充")
            
                        # 合并状态与特征（1个健康状态 + N个容量预测特征）
            capacity_input = torch.cat([state_tensor] + capacity_features, dim=1)
            
            # 验证输入维度
            expected_dim = 1 + len(expected_capacity_features)  # 1个健康状态 + N个容量预测特征
            print(f"容量预测器输入维度: {capacity_input.size(1)}, 期望维度: {expected_dim}")
            print(f"使用的容量预测特征 ({len(expected_capacity_features)}个): {expected_capacity_features}")
            
            if capacity_input.size(1) != expected_dim:
                print(f"警告: 容量预测输入维度不匹配! 期望: {expected_dim}, 实际: {capacity_input.size(1)}")
                # 如果维度不匹配，截断或填充到正确维度
                if capacity_input.size(1) < expected_dim:
                    # 维度不足，填充0
                    padding = torch.zeros(capacity_input.size(0), expected_dim - capacity_input.size(1), device=self.device)
                    capacity_input = torch.cat([capacity_input, padding], dim=1)
                else:
                    # 维度过多，截断
                    capacity_input = capacity_input[:, :expected_dim]
            
            # 预测容量
            predicted_capacities = self.capacity_predictor(capacity_input)
            
            return predicted_capacities.cpu().numpy().flatten()
    
    def update_weights(self, observation, predicted_observations):
        """
        根据观测更新权重
        """
        # 计算似然度 - 假设观测噪声为高斯分布
        likelihoods = np.exp(-0.5 * ((observation - predicted_observations) / self.observation_noise_std)**2)
        likelihoods /= (self.observation_noise_std * np.sqrt(2 * np.pi))
        
        # 更新权重
        self.weights *= likelihoods
        
        # 归一化权重
        if np.sum(self.weights) > 0:
            self.weights /= np.sum(self.weights)
        else:
            # 如果所有权重为0，重新初始化为均匀分布
            self.weights = np.ones(self.num_particles) / self.num_particles
    
    def resample(self):
        """
        重采样 - 基于权重进行重采样
        """
        # 计算有效粒子数
        effective_particles = 1.0 / np.sum(self.weights**2)
        
        # 如果有效粒子数低于阈值，进行重采样
        if effective_particles < self.args.resampling_threshold * self.num_particles:
            # 多项式重采样
            indices = np.random.choice(self.num_particles, self.num_particles, p=self.weights)
            self.particles = self.particles[indices]
            self.weights = np.ones(self.num_particles) / self.num_particles
    
    def predict_and_update(self, observation, features, prev_cycle, current_cycle):
        """
        预测和更新步骤
        """
        # 预测步骤：状态转移
        self.particles = self.state_transition(self.particles, prev_cycle, current_cycle)
        
        # 更新步骤：基于观测更新权重
        predicted_observations = self.observation_model(self.particles, features, current_cycle)
        self.update_weights(observation, predicted_observations)
        
        # 重采样
        self.resample()
        
        # 记录历史
        self.state_history.append(self.get_state_estimate())
        self.weight_history.append(self.weights.copy())
    
    def get_state_estimate(self):
        """
        获取状态估计（加权平均）
        """
        return np.average(self.particles, weights=self.weights)
    
    def get_state_variance(self):
        """
        获取状态方差
        """
        mean_state = self.get_state_estimate()
        return np.average((self.particles - mean_state)**2, weights=self.weights)

# RUL计算函数（基于粒子滤波的状态估计）
def calculate_rul_from_state(health_indicator, current_cycle, end_th, a, b, c, d, args):
    """
    基于当前健康状态和维纳过程参数计算RUL
    """
    # 确保参数有物理意义 (b和d应为负值)
    b_abs = -abs(b)
    d_abs = -abs(d)

    # 计算当前的瞬时速度 (退化率)
    current_velocity = a * b_abs * np.exp(b_abs * current_cycle) + c * d_abs * np.exp(d_abs * current_cycle)

    # 增加一个小的值防止除零错误
    epsilon = args.rul_epsilon

    # 确保速度为负值且不为零，表示健康指标在下降
    safe_velocity = min(current_velocity, -epsilon)

    # 计算RUL
    rul_value = (health_indicator - end_th) / (-safe_velocity)

    # 将负值RUL设为0
    predicted_rul = max(min(rul_value, args.rul_max_value), args.rul_min_value)

    return predicted_rul



def calculate_outlier_filtered_corrected_rul(life_history, current_cycle, method='zscore', threshold=2.0):
    """
    使用异常值过滤计算修正RUL

    Args:
        life_history: 历史总寿命预测列表
        current_cycle: 当前循环次数
        method: 异常值检测方法 ('zscore' 或 'iqr')
        threshold: 异常值阈值

    Returns:
        corrected_rul: 修正后的RUL
    """
    if len(life_history) <= 1:
        return None

    # 获取历史数据（不包括当前步骤）
    historical_data = np.array(life_history[:-1])

    if len(historical_data) < 3:  # 数据太少，无法有效过滤
        mean_life = np.mean(historical_data)
        corrected_rul = max(mean_life - current_cycle, 0)
        return corrected_rul

    if method == 'zscore':
        # Z-score方法过滤异常值
        mean_val = np.mean(historical_data)
        std_val = np.std(historical_data)

        if std_val > 0:
            z_scores = np.abs((historical_data - mean_val) / std_val)
            filtered_data = historical_data[z_scores <= threshold]
        else:
            filtered_data = historical_data

    elif method == 'iqr':
        # IQR方法过滤异常值
        q1 = np.percentile(historical_data, 25)
        q3 = np.percentile(historical_data, 75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        filtered_data = historical_data[(historical_data >= lower_bound) &
                                      (historical_data <= upper_bound)]
    else:
        filtered_data = historical_data

    # 如果过滤后数据为空，使用原始数据
    if len(filtered_data) == 0:
        filtered_data = historical_data

    # 计算过滤后的平均值
    mean_life = np.mean(filtered_data)
    corrected_rul = max(mean_life - current_cycle, 0)

    return corrected_rul



def should_reset_mamba_smart(current_cycle, current_index, cycles, reset_interval):
    """
    智能判断是否需要进行Mamba重置

    Args:
        current_cycle: 当前循环次数
        current_index: 当前索引
        cycles: 所有循环次数数组
        reset_interval: 重置间隔

    Returns:
        should_reset: 是否需要重置
        reason: 重置原因
    """
    # 第一步总是需要重置
    if current_index == 0:
        return True, "初始化"

    # 基于索引的固定间隔重置
    if current_index % reset_interval == 0:
        return True, f"固定间隔重置 (索引={current_index})"

    # 检测cycle值的跳跃
    if current_index > 0:
        cycle_gap = current_cycle - cycles[current_index - 1]
        if cycle_gap > 1:
            return True, f"cycle跳跃检测 (跳跃={cycle_gap})"

    return False, "无需重置"

def load_model_and_scaler(args):
    """
    加载训练好的模型、归一化器和特征选择信息
    """
    device = torch.device(args.device)
    print(f"使用设备: {device}")
    
    # 使用相对路径加载归一化器
    scaler_path = args.scaler_file
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"未找到归一化器文件: {scaler_path}")
    
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    print(f"已加载归一化器: {scaler_path}")
    
    # 创建特征选择信息（使用用户选择的特征）
    feature_mapping = args.feature_mapping
    selected_features = list(feature_mapping.values())
    
    feature_selection_info = {
        'selected_features': selected_features,
        'original_features': list(feature_mapping.keys()),
        'feature_mapping': feature_mapping,
        'capacity_feature_mapping': args.capacity_feature_mapping
    }
    
    print(f"使用用户选择的特征，共 {len(selected_features)} 个")
    print(f"选定的特征: {list(feature_mapping.keys())}")
    print(f"容量预测特征，共 {len(args.capacity_feature_mapping)} 个")
    print(f"容量预测特征: {list(args.capacity_feature_mapping.keys())}")
    
    # 使用相对路径加载模型
    model_file = os.path.join(args.experiment_results_dir, 'models', 'best_model.pth')
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"未找到模型文件: {model_file}")
    
    # 使用选定的特征数量创建模型实例
    input_features = len(selected_features)
    print(f"模型输入特征数量: {input_features}")
    
    # 创建模型实例
    model = BatteryMamba(input_features=input_features, args=args)
    
    # 加载模型参数，处理维度不匹配的情况
    try:
        model.load_state_dict(torch.load(model_file, map_location=device))
        print(f"模型加载成功")
    except RuntimeError as e:
        if "size mismatch" in str(e):
            print(f"检测到模型维度不匹配: {e}")
            print("尝试使用兼容模式加载...")
            
            # 加载保存的权重
            checkpoint = torch.load(model_file, map_location=device)
            model_dict = model.state_dict()
            
            # 筛选出匹配的权重
            compatible_weights = {}
            for k, v in checkpoint.items():
                if k in model_dict:
                    if model_dict[k].shape == v.shape:
                        compatible_weights[k] = v
                        print(f"✓ 已加载: {k} {v.shape}")
                    else:
                        print(f"✗ 跳过维度不匹配的层: {k} (保存的: {v.shape}, 当前: {model_dict[k].shape})")
                else:
                    print(f"✗ 跳过不存在的层: {k}")
            
            # 更新模型权重
            model_dict.update(compatible_weights)
            model.load_state_dict(model_dict)
            print(f"模型兼容加载完成，已加载 {len(compatible_weights)}/{len(checkpoint)} 个权重")
        else:
            raise e
    model = model.to(device)
    model.eval()
    
    print(f"已加载训练好的模型: {model_file}")
    
    # 设置容量预测特征索引
    capacity_feature_indices = {}
    for i, (chinese_name, english_name) in enumerate(feature_mapping.items()):
        if chinese_name in args.capacity_feature_mapping:
            capacity_feature_indices[chinese_name] = i
    
    model.set_capacity_feature_indices(capacity_feature_indices)
    print(f"已设置容量预测特征索引: {capacity_feature_indices}")
    
    # 打印模型参数
    with torch.no_grad():
        print(f"模型参数:")
        print(f"  end_th: {model.end_th.item():.6f}")
        print(f"  initial_health: {model.initial_health.item():.6f}")
        print(f"  a: {model.a.item():.6f}")
        print(f"  b: {model.b.item():.6f}")
        print(f"  c: {model.c.item():.6f}")
        print(f"  d: {model.d.item():.6f}")
        print(f"  sigma_B: {model.sigma_B.item():.6f}")
    
    return model, scaler, feature_selection_info, device

def particle_filter_prediction_with_mamba_reset(args=None):
    """
    使用粒子滤波进行电池RUL预测 - 每步重新通过Mamba计算健康状态
    """
    if args is None:
        args = get_args()
    
    print("=== 开始改进的粒子滤波预测（每步Mamba重置） ===")
    
    # 设置随机种子
    set_seeds(args.seed)
    
    # 加载模型、归一化器和特征选择信息
    model, scaler, feature_selection_info, device = load_model_and_scaler(args)
    
    # 提取特征选择信息
    selected_features = feature_selection_info['selected_features']
    original_features = feature_selection_info['original_features']
    feature_mapping = feature_selection_info['feature_mapping']
    
    # 使用相对路径读取测试数据
    test_data_path = args.test_data_path
    print(f"正在读取测试数据: {test_data_path}")
    
    try:
        data = pd.read_excel(test_data_path)
        print(f"数据读取成功，共 {len(data)} 行数据")
        print(f"列名: {data.columns.tolist()}")
    except Exception as e:
        print(f"数据读取失败: {e}")
        return
    
    # 确定特征列 - 基于用户选择的特征
    feature_columns = []
    original_feature_names = []
    missing_features = []
    
    # 检查数据中存在的特征列
    available_columns = [col for col in data.columns if col not in ['cycle', '放电容量(Ah)', 'SoH', 'label']]
    
    # 匹配用户选择的特征与数据中存在的列
    for chinese_name, english_name in feature_mapping.items():
        if chinese_name in available_columns:
            feature_columns.append(english_name)
            original_feature_names.append(chinese_name)
        else:
            missing_features.append(chinese_name)
            print(f"警告: 测试数据中缺少特征 '{chinese_name}'")
    
    if missing_features:
        print(f"缺少的特征: {missing_features}")
        if len(original_feature_names) == 0:
            print("错误: 没有可用的特征列")
            return
        print(f"将使用可用的 {len(original_feature_names)} 个特征继续预测")
    
    print(f"使用的特征列 ({len(feature_columns)}个):")
    for orig, mapped in zip(original_feature_names, feature_columns):
        print(f"  {orig} -> {mapped}")
    
    # 获取特征
    features = data[original_feature_names].values
    
    # 获取循环次数
    if 'cycle' in data.columns:
        cycles = data['cycle'].values
        print(f"使用'cycle'列作为循环次数")
    else:
        cycles = np.arange(len(features))
        print(f"警告: 未找到'cycle'列，使用样本索引作为循环次数")
    
    # 获取真实RUL标签
    if 'label' in data.columns:
        real_rul = data['label'].values
        print(f"使用'label'列作为真实RUL")
    elif 'rul' in data.columns:
        real_rul = data['rul'].values
        print(f"使用'rul'列作为真实RUL")
    else:
        real_rul = np.arange(len(features), 0, -1)
        print(f"警告: 未找到RUL标签，使用递减序列")
    
    # 获取放电容量数据（作为观测值）
    if '放电容量(Ah)' in data.columns:
        capacities = data['放电容量(Ah)'].values
        print(f"使用'放电容量(Ah)'列作为观测值")
    else:
        print(f"错误: 未找到'放电容量(Ah)'列，粒子滤波需要容量观测数据")
        return
    
    # 使用训练时的归一化参数对特征进行归一化
    print("正在进行特征归一化...")
    features_scaled = scaler.transform(features)
    print(f"归一化后的特征取值范围: [{features_scaled.min():.6f}, {features_scaled.max():.6f}]")
    
    # 创建特征索引字典
    feature_indices = {}
    for i, (chinese_name, english_name) in enumerate(feature_mapping.items()):
        feature_indices[chinese_name] = i
    
    print(f"找到特征索引: {feature_indices}")
    
    # 创建容量预测特征索引字典  
    capacity_feature_indices = {}
    for i, (chinese_name, english_name) in enumerate(feature_mapping.items()):
        if chinese_name in feature_selection_info['capacity_feature_mapping']:
            capacity_feature_indices[chinese_name] = i
    
    print(f"找到容量预测特征索引: {capacity_feature_indices}")
    
    # 提取模型参数
    with torch.no_grad():
        model_params = {
            'a': model.a.item(),
            'b': model.b.item(),
            'c': model.c.item(),
            'd': model.d.item(),
            'sigma_B': model.sigma_B.item(),
            'end_th': model.end_th.item()
        }
        initial_health = model.initial_health.item()
    
    print(f"维纳过程参数: {model_params}")
    print(f"初始健康值: {initial_health}")
    
    # 初始化结果存储
    predicted_states = []
    predicted_ruls = []
    cnn_states = []
    prediction_details = []
    
    # 添加约束修正相关的存储
    life_history = []  # 记录每步的总寿命预测 (cycle_i + RUL_i)
    corrected_ruls = []  # 修正后的RUL预测 RUL_{i+1}(拔)
    averaged_ruls = []  # 平均RUL预测 (RUL_{i+1} + RUL_{i+1}(拔)) / 2
    outlier_filtered_corrected_ruls = []  # 异常值过滤修正RUL
    
    print("开始逐步预测...")
    
    # 对每个时间步进行预测
    for i in range(len(cycles)):
        print(f"\n=== 时间步 {i+1}/{len(cycles)}: Cycle {cycles[i]} ===")
        
        # 1. 使用Mamba重新计算当前时间步的健康状态
        with torch.no_grad():
            # 准备当前时间步的特征
            current_features = torch.FloatTensor(features_scaled[i]).unsqueeze(0).to(device)
            current_cycle = torch.FloatTensor([cycles[i]]).unsqueeze(0).to(device)
            
            # 通过Mamba计算当前健康状态 h_i
            current_health_indicator, _ = model(current_features, current_cycle, feature_indices)
            h_i = current_health_indicator.item()
            
            print(f"Mamba计算的 h_{i}: {h_i:.6f}")
            cnn_states.append(h_i)
        
        # 2. 如果不是最后一个时间步，进行状态预测和更新
        if i < len(cycles) - 1:
            # 2.1 使用维纳过程预测下一步状态 h_{i+1}
            next_cycle = cycles[i + 1]
            
            # 计算维纳过程的理论增量
            delta_h_theoretical = (model_params['a'] * np.exp(model_params['b'] * next_cycle) + 
                                 model_params['c'] * np.exp(model_params['d'] * next_cycle)) - \
                                (model_params['a'] * np.exp(model_params['b'] * cycles[i]) + 
                                 model_params['c'] * np.exp(model_params['d'] * cycles[i]))
            
            # 预测的下一步状态（不加噪声，用于粒子滤波的中心）
            h_i_plus_1_predicted = h_i + delta_h_theoretical
            
            print(f"维纳过程预测 h_{i+1}: {h_i_plus_1_predicted:.6f} (增量: {delta_h_theoretical:.6f})")
            
            # 2.2 使用粒子滤波进行状态估计和观测更新
            # 初始化粒子（围绕预测状态分布）
            num_particles = args.num_particles
            particles = np.random.normal(h_i_plus_1_predicted, args.initial_state_std, num_particles)
            weights = np.ones(num_particles) / num_particles
            
            # 观测更新：使用下一时间步的观测数据
            if i + 1 < len(cycles):
                # 使用容量预测网络计算每个粒子对应的预测容量
                predicted_capacities = []
                next_features = features_scaled[i + 1]
                
                for particle_state in particles:
                    with torch.no_grad():
                        # 将粒子状态和特征转换为torch tensor
                        state_tensor = torch.FloatTensor([particle_state]).to(device).unsqueeze(-1)
                        features_tensor = torch.FloatTensor(next_features).to(device).unsqueeze(0)
                        
                        # 动态获取容量预测特征列表（从args配置中获取）
                        if hasattr(args, 'capacity_features') and args.capacity_features:
                            expected_capacity_features = args.capacity_features
                        else:
                            expected_capacity_features = args.required_capacity_features
                        
                        capacity_features = []
                        
                        # 按固定顺序提取特征，缺失的特征用0填充
                        for feature_name in expected_capacity_features:
                            if feature_name in feature_indices and feature_indices[feature_name] < features_tensor.size(1):
                                feature_value = features_tensor[:, feature_indices[feature_name]].unsqueeze(1)
                                capacity_features.append(feature_value)
                            else:
                                # 特征缺失，用0填充
                                zero_feature = torch.zeros(features_tensor.size(0), 1, device=device)
                                capacity_features.append(zero_feature)
                        
                        # 合并状态与特征（1个健康状态 + N个容量预测特征）
                        capacity_input = torch.cat([state_tensor] + capacity_features, dim=1)
                        
                        # 预测容量
                        predicted_capacity = model.capacity_predictor(capacity_input)
                        predicted_capacities.append(predicted_capacity.item())
                
                predicted_capacities = np.array(predicted_capacities)
                
                # 更新权重（基于容量观测的似然度）
                observed_capacity = capacities[i + 1]
                likelihoods = np.exp(-0.5 * ((observed_capacity - predicted_capacities) / args.observation_noise_std)**2)
                likelihoods /= (args.observation_noise_std * np.sqrt(2 * np.pi))
                
                # 更新权重
                weights *= likelihoods
                
                # 归一化权重
                if np.sum(weights) > 0:
                    weights /= np.sum(weights)
                else:
                    weights = np.ones(num_particles) / num_particles
                
                # 重采样（如果需要）
                effective_particles = 1.0 / np.sum(weights**2)
                if effective_particles < args.resampling_threshold * num_particles:
                    indices = np.random.choice(num_particles, num_particles, p=weights)
                    particles = particles[indices]
                    weights = np.ones(num_particles) / num_particles
                
                # 获取状态估计（加权平均）
                h_i_plus_1_updated = np.average(particles, weights=weights)
                state_variance = np.average((particles - h_i_plus_1_updated)**2, weights=weights)
                
                print(f"观测更新后 h_{i+1}: {h_i_plus_1_updated:.6f} (方差: {state_variance:.6f})")
                print(f"观测容量: {observed_capacity:.4f}, 有效粒子数: {effective_particles:.0f}")
                
                # 使用更新后的状态
                final_state = h_i_plus_1_updated
            else:
                # 最后一步，没有下一步观测，直接使用预测状态
                final_state = h_i_plus_1_predicted
                state_variance = args.initial_state_std**2
        else:
            # 最后一个时间步，直接使用CNN计算的状态
            final_state = h_i
            state_variance = 0.0
        
        # 3. 计算当前时间步的RUL（使用Mamba计算的状态）
        current_rul = calculate_rul_from_state(
            h_i, cycles[i], model_params['end_th'],
            model_params['a'], model_params['b'], model_params['c'], model_params['d'], args
        )
        
        # 存储结果
        predicted_states.append(h_i)
        predicted_ruls.append(current_rul)
        
        # 计算和存储总寿命预测
        current_life = cycles[i] + current_rul
        life_history.append(current_life)
        
        # 计算约束修正的RUL（除了第一步）
        if i > 0:
            # 计算历史总寿命的平均值
            mean_life = np.mean(life_history[:-1])  # 不包括当前步骤，使用前面步骤的均值

            # 计算修正的RUL: RUL_{i}(拔) = mean_life - cycle_i
            corrected_rul = mean_life - cycles[i]
            corrected_rul = max(corrected_rul, 0)  # 确保RUL不为负值
            corrected_ruls.append(corrected_rul)

            # 计算平均RUL: (原始RUL + 修正RUL) / 2
            averaged_rul = (current_rul + corrected_rul) / 2
            averaged_ruls.append(averaged_rul)

            # 计算异常值过滤修正RUL
            outlier_filtered_rul = calculate_outlier_filtered_corrected_rul(life_history, cycles[i],
                                                                          method=args.outlier_method if hasattr(args, 'outlier_method') else 'iqr',
                                                                          threshold=args.outlier_threshold if hasattr(args, 'outlier_threshold') else 1.5)
            outlier_filtered_corrected_ruls.append(outlier_filtered_rul)

            print(f"总寿命预测: {current_life:.2f}, 历史均值: {mean_life:.2f}")
            print(f"修正RUL: {corrected_rul:.2f}, 平均RUL: {averaged_rul:.2f}")
            outlier_str = f"{outlier_filtered_rul:.2f}" if outlier_filtered_rul is not None else "N/A"
            print(f"异常值过滤修正RUL: {outlier_str}")
        else:
            # 第一步没有修正值
            corrected_ruls.append(None)
            averaged_ruls.append(None)
            outlier_filtered_corrected_ruls.append(None)
            print(f"总寿命预测: {current_life:.2f} (第一步，无修正)")
        
        # 记录详细信息
        detail_info = {
            'cycle': cycles[i],
            'cnn_health_state': h_i,
            'predicted_rul': current_rul,
            'true_rul': real_rul[i],
            'observed_capacity': capacities[i],
            'rul_error': current_rul - real_rul[i],
            'rul_error_abs': abs(current_rul - real_rul[i]),
            'rul_error_relative': abs(current_rul - real_rul[i]) / max(real_rul[i], 1) * 100,
            'total_life_predicted': current_life,
            'corrected_rul': corrected_ruls[-1],
            'averaged_rul': averaged_ruls[-1],
        }
        
        if i < len(cycles) - 1:
            detail_info.update({
                'wiener_predicted_next_state': h_i_plus_1_predicted,
                'wiener_increment': delta_h_theoretical,
                'updated_next_state': final_state if i < len(cycles) - 1 else None,
                'state_variance': state_variance,
                'effective_particles': effective_particles if i < len(cycles) - 1 else None,
            })
        
        prediction_details.append(detail_info)
        
        print(f"Mamba状态 h_{i}: {h_i:.6f}")
        print(f"预测RUL: {current_rul:.2f}, 真实RUL: {real_rul[i]:.2f}, 误差: {current_rul - real_rul[i]:+.2f}")
    
    # 转换为numpy数组
    predicted_states = np.array(predicted_states)
    predicted_ruls = np.array(predicted_ruls)
    cnn_states = np.array(cnn_states)
    life_history = np.array(life_history)
    
    # 处理修正RUL和平均RUL数组（去除None值）
    corrected_ruls_array = np.array([x if x is not None else np.nan for x in corrected_ruls])
    averaged_ruls_array = np.array([x if x is not None else np.nan for x in averaged_ruls])
    outlier_filtered_corrected_ruls_array = np.array([x if x is not None else np.nan for x in outlier_filtered_corrected_ruls])

    # 创建结果DataFrame
    results_df = pd.DataFrame({
        'cycle': cycles,
        'cnn_health_indicators': cnn_states,
        'predicted_RUL': predicted_ruls,
        'real_RUL': real_rul,
        'observed_capacity': capacities,
        'total_life_predicted': life_history,
        'corrected_RUL': corrected_ruls_array,
        'averaged_RUL': averaged_ruls_array,
        'outlier_filtered_corrected_RUL': outlier_filtered_corrected_ruls_array
    })
    
    # 使用配置化的输出路径和文件名
    output_file = os.path.join(args.experiment_results_dir, 'data_outputs', 'particle_filter_results.xlsx')
    results_df.to_excel(output_file, index=False)
    
    print(f"\n改进的粒子滤波结果已保存至: {output_file}")
    print(f"结果统计:")
    print(f"  数据点数量: {len(results_df)}")
    print(f"  Cycle范围: {results_df['cycle'].min():.0f} - {results_df['cycle'].max():.0f}")
    print(f"  健康指标范围: {results_df['cnn_health_indicators'].min():.6f} - {results_df['cnn_health_indicators'].max():.6f}")
    print(f"  预测RUL范围: {results_df['predicted_RUL'].min():.2f} - {results_df['predicted_RUL'].max():.2f}")
    print(f"  真实RUL范围: {results_df['real_RUL'].min():.2f} - {results_df['real_RUL'].max():.2f}")
    
    # 计算原始预测性能指标
    mae = mean_absolute_error(real_rul, predicted_ruls)
    mse = mean_squared_error(real_rul, predicted_ruls)
    rmse = np.sqrt(mse)
    r2 = r2_score(real_rul, predicted_ruls)
    acc = accuracy(real_rul, predicted_ruls)
    print(f"\n改进的粒子滤波RUL预测性能:")
    print(f"1. 原始粒子滤波预测:")
    print(f"  平均绝对误差 (MAE): {mae:.4f}")
    print(f"  均方误差 (MSE): {mse:.4f}")
    print(f"  均方根误差 (RMSE): {rmse:.4f}")
    print(f"  决定系数 (R^2): {r2:.4f}")
    print(f"  准确率 (Accuracy): {acc:.4f}%")
    
    # 计算约束修正RUL的性能指标（从第二步开始）
    if len(corrected_ruls) > 1:
        # 去除第一个None值和任何NaN值
        valid_indices = ~np.isnan(corrected_ruls_array[1:])
        if valid_indices.sum() > 0:
            corrected_mae = mean_absolute_error(real_rul[1:][valid_indices], corrected_ruls_array[1:][valid_indices])
            corrected_mse = mean_squared_error(real_rul[1:][valid_indices], corrected_ruls_array[1:][valid_indices])
            corrected_rmse = np.sqrt(corrected_mse)
            corrected_r2 = r2_score(real_rul[1:][valid_indices], corrected_ruls_array[1:][valid_indices])
            corrected_acc = accuracy(real_rul[1:][valid_indices], corrected_ruls_array[1:][valid_indices])
            corrected_sc = score(real_rul[1:][valid_indices], corrected_ruls_array[1:][valid_indices])
            
            print(f"\n2. 约束修正RUL预测 (RUL_拔):")
            print(f"  平均绝对误差 (MAE): {corrected_mae:.4f}")
            print(f"  均方误差 (MSE): {corrected_mse:.4f}")
            print(f"  均方根误差 (RMSE): {corrected_rmse:.4f}")
            print(f"  决定系数 (R^2): {corrected_r2:.4f}")
            print(f"  准确率 (Accuracy): {corrected_acc:.4f}%")
            print(f"  Score指标: {corrected_sc:.4f}")
        else:
            corrected_mae = corrected_mse = corrected_rmse = corrected_r2 = corrected_acc = corrected_sc = np.nan
            print(f"\n2. 约束修正RUL预测: 无有效数据")
    
    # 计算平均RUL的性能指标（从第二步开始）
    if len(averaged_ruls) > 1:
        # 去除第一个None值和任何NaN值
        valid_indices = ~np.isnan(averaged_ruls_array[1:])
        if valid_indices.sum() > 0:
            averaged_mae = mean_absolute_error(real_rul[1:][valid_indices], averaged_ruls_array[1:][valid_indices])
            averaged_mse = mean_squared_error(real_rul[1:][valid_indices], averaged_ruls_array[1:][valid_indices])
            averaged_rmse = np.sqrt(averaged_mse)
            averaged_r2 = r2_score(real_rul[1:][valid_indices], averaged_ruls_array[1:][valid_indices])
            averaged_acc = accuracy(real_rul[1:][valid_indices], averaged_ruls_array[1:][valid_indices])
            averaged_sc = score(real_rul[1:][valid_indices], averaged_ruls_array[1:][valid_indices])

            print(f"\n3. 平均RUL预测 ((原始+修正)/2):")
            print(f"  平均绝对误差 (MAE): {averaged_mae:.4f}")
            print(f"  均方误差 (MSE): {averaged_mse:.4f}")
            print(f"  均方根误差 (RMSE): {averaged_rmse:.4f}")
            print(f"  决定系数 (R^2): {averaged_r2:.4f}")
            print(f"  准确率 (Accuracy): {averaged_acc:.4f}%")
            print(f"  Score指标: {averaged_sc:.4f}")
        else:
            averaged_mae = averaged_mse = averaged_rmse = averaged_r2 = averaged_acc = averaged_sc = np.nan
            print(f"\n3. 平均RUL预测: 无有效数据")

    # 计算异常值过滤修正RUL的性能指标
    if len(outlier_filtered_corrected_ruls) > 1:
        valid_indices_outlier = ~np.isnan(outlier_filtered_corrected_ruls_array[1:])
        if valid_indices_outlier.sum() > 0:
            outlier_mae = mean_absolute_error(real_rul[1:][valid_indices_outlier], outlier_filtered_corrected_ruls_array[1:][valid_indices_outlier])
            outlier_mse = mean_squared_error(real_rul[1:][valid_indices_outlier], outlier_filtered_corrected_ruls_array[1:][valid_indices_outlier])
            outlier_rmse = np.sqrt(outlier_mse)
            outlier_r2 = r2_score(real_rul[1:][valid_indices_outlier], outlier_filtered_corrected_ruls_array[1:][valid_indices_outlier])
            outlier_acc = accuracy(real_rul[1:][valid_indices_outlier], outlier_filtered_corrected_ruls_array[1:][valid_indices_outlier])
            outlier_sc = score(real_rul[1:][valid_indices_outlier], outlier_filtered_corrected_ruls_array[1:][valid_indices_outlier])

            print(f"\n4. 异常值过滤修正RUL预测 (Outlier Filtered):")
            print(f"  平均绝对误差 (MAE): {outlier_mae:.4f}")
            print(f"  均方误差 (MSE): {outlier_mse:.4f}")
            print(f"  均方根误差 (RMSE): {outlier_rmse:.4f}")
            print(f"  决定系数 (R^2): {outlier_r2:.4f}")
            print(f"  准确率 (Accuracy): {outlier_acc:.4f}%")
            print(f"  Score指标: {outlier_sc:.4f}")
        else:
            outlier_mae = outlier_mse = outlier_rmse = outlier_r2 = outlier_acc = outlier_sc = np.nan
            print(f"\n4. 异常值过滤修正RUL预测: 无有效数据")

    # 可视化结果
    # 1. 绘制CNN健康指标随循环次数的变化
    plt.figure(figsize=(12, 8))
    plt.plot(cycles, cnn_states, 'g-o', label='CNN计算的健康指标', linewidth=2, markersize=4)
    # 添加失效阈值线
    failure_threshold = model_params['end_th']
    plt.axhline(y=failure_threshold, color='red', linestyle='--', linewidth=2, 
               label=f'失效阈值 = {failure_threshold:.4f}')
    plt.xlabel('循环次数')
    plt.ylabel('健康指标')
    plt.title('Mamba重置的健康指标演化')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存健康指标图像
    health_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'particle_filter_health_indicators.{args.figure_format}')
    plt.savefig(health_plot_file, dpi=args.figure_dpi)
    plt.close()
    print(f"健康指标图已保存至: {health_plot_file}")
    
    # 2. 分别绘制三张RUL预测对比图
    
    # 图2.1: 原始粒子滤波预测 vs 真实值
    plt.figure(figsize=(12, 8))
    plt.plot(cycles, real_rul, 'b-o', label='真实RUL', markersize=4, alpha=0.8, linewidth=2)
    plt.plot(cycles, predicted_ruls, 'r-x', label='原始粒子滤波RUL', markersize=4, alpha=0.7)
    plt.xlabel('循环次数')
    plt.ylabel('剩余使用寿命 (cycles)')
    plt.title('原始粒子滤波RUL预测对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 添加性能指标文本
    plt.text(0.02, 0.98, f'原始预测性能:\nMAE: {mae:.4f}\nRMSE: {rmse:.4f}\nR²: {r2:.4f}\nAccuracy: {acc:.4f}%', 
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # 保存原始预测图像
    original_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'particle_filter_original_rul.{args.figure_format}')
    plt.savefig(original_plot_file, dpi=args.figure_dpi)
    plt.close()
    print(f"原始RUL预测图已保存至: {original_plot_file}")
    
    # 图2.2: 约束修正RUL预测 vs 真实值
    if len(corrected_ruls) > 1:
        valid_indices = ~np.isnan(corrected_ruls_array)
        if valid_indices.sum() > 1:
            plt.figure(figsize=(12, 8))
            plt.plot(cycles, real_rul, 'b-o', label='真实RUL', markersize=4, alpha=0.8, linewidth=2)
            plt.plot(cycles[valid_indices], corrected_ruls_array[valid_indices], 
                    'g-s', label='约束修正RUL (RUL_拔)', markersize=4, alpha=0.7)
            plt.xlabel('循环次数')
            plt.ylabel('剩余使用寿命 (cycles)')
            plt.title('约束修正RUL预测对比')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # 添加性能指标文本
            plt.text(0.02, 0.98, f'约束修正预测性能:\nMAE: {corrected_mae:.4f}\nRMSE: {corrected_rmse:.4f}\nR²: {corrected_r2:.4f}\nAccuracy: {corrected_acc:.4f}%', 
                     transform=plt.gca().transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
            
            # 保存修正预测图像
            corrected_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'particle_filter_corrected_rul.{args.figure_format}')
            plt.savefig(corrected_plot_file, dpi=args.figure_dpi)
            plt.close()
            print(f"约束修正RUL预测图已保存至: {corrected_plot_file}")
    
    # 图2.3: 平均RUL预测 vs 真实值
    if len(averaged_ruls) > 1:
        valid_indices_avg = ~np.isnan(averaged_ruls_array)
        if valid_indices_avg.sum() > 1:
            plt.figure(figsize=(12, 8))
            plt.plot(cycles, real_rul, 'b-o', label='真实RUL', markersize=4, alpha=0.8, linewidth=2)
            plt.plot(cycles[valid_indices_avg], averaged_ruls_array[valid_indices_avg], 
                    'm-^', label='平均RUL ((原始+修正)/2)', markersize=4, alpha=0.7)
            plt.xlabel('循环次数')
            plt.ylabel('剩余使用寿命 (cycles)')
            plt.title('平均RUL预测对比')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # 添加性能指标文本
            plt.text(0.02, 0.98, f'平均预测性能:\nMAE: {averaged_mae:.4f}\nRMSE: {averaged_rmse:.4f}\nR²: {averaged_r2:.4f}\nAccuracy: {averaged_acc:.4f}%', 
                     transform=plt.gca().transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='plum', alpha=0.8))
            
            # 保存平均预测图像
            averaged_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'particle_filter_averaged_rul.{args.figure_format}')
            plt.savefig(averaged_plot_file, dpi=args.figure_dpi)
            plt.close()
            print(f"平均RUL预测图已保存至: {averaged_plot_file}")
    
    # 3. 绘制RUL预测散点图
    plt.figure(figsize=(10, 8))
    plt.scatter(real_rul, predicted_ruls, alpha=0.6, s=30)
    # 绘制对角线
    min_rul = min(real_rul.min(), predicted_ruls.min())
    max_rul = max(real_rul.max(), predicted_ruls.max())
    plt.plot([min_rul, max_rul], [min_rul, max_rul], 'r--', alpha=0.8, label='理想预测线')
    plt.xlabel('真实RUL')
    plt.ylabel('预测RUL')
    plt.title('Mamba重置RUL预测散点图')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.text(0.05, 0.95, f'R^2 = {r2:.4f}', transform=plt.gca().transAxes, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    plt.tight_layout()
    
    # 保存散点图
    scatter_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'particle_filter_rul_scatter.{args.figure_format}')
    plt.savefig(scatter_plot_file, dpi=args.figure_dpi)
    plt.close()
    print(f"RUL预测散点图已保存至: {scatter_plot_file}")
    
    # 4. 绘制三种方法的误差曲线图
    plt.figure(figsize=(15, 10))
    
    # 计算误差 (预测值 - 真实值)
    original_errors = predicted_ruls - real_rul
    
    # 原始预测误差
    plt.subplot(3, 1, 1)
    plt.plot(cycles, original_errors, 'r-o', label='原始粒子滤波预测误差', markersize=3, alpha=0.7)
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    plt.ylabel('误差 (cycles)')
    plt.title('原始粒子滤波预测误差曲线（每步Mamba重置）')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # 添加统计信息
    plt.text(0.02, 0.95, f'MAE: {mae:.4f}\nRMSE: {rmse:.4f}\nAccuracy: {acc:.4f}%', 
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    
    # 约束修正预测误差（从第二步开始）
    plt.subplot(3, 1, 2)
    if len(corrected_ruls) > 1:
        valid_indices = ~np.isnan(corrected_ruls_array)
        if valid_indices.sum() > 1:
            corrected_errors = corrected_ruls_array - real_rul
            plt.plot(cycles[valid_indices], corrected_errors[valid_indices], 
                    'g-s', label='约束修正预测误差', markersize=3, alpha=0.7)
            plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            
            # 添加统计信息
            plt.text(0.02, 0.95, f'MAE: {corrected_mae:.4f}\nRMSE: {corrected_rmse:.4f}\nAccuracy: {corrected_acc:.4f}%', 
                     transform=plt.gca().transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    else:
        plt.text(0.5, 0.5, '无约束修正数据', transform=plt.gca().transAxes, 
                ha='center', va='center', fontsize=12)
    
    plt.ylabel('误差 (cycles)')
    plt.title('约束修正RUL预测误差曲线')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # 平均预测误差（从第二步开始）
    plt.subplot(3, 1, 3)
    if len(averaged_ruls) > 1:
        valid_indices_avg = ~np.isnan(averaged_ruls_array)
        if valid_indices_avg.sum() > 1:
            averaged_errors = averaged_ruls_array - real_rul
            plt.plot(cycles[valid_indices_avg], averaged_errors[valid_indices_avg], 
                    'm-^', label='平均预测误差', markersize=3, alpha=0.7)
            plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            
            # 添加统计信息
            plt.text(0.02, 0.95, f'MAE: {averaged_mae:.4f}\nRMSE: {averaged_rmse:.4f}\nAccuracy: {averaged_acc:.4f}%', 
                     transform=plt.gca().transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='plum', alpha=0.7))
    else:
        plt.text(0.5, 0.5, '无平均预测数据', transform=plt.gca().transAxes, 
                ha='center', va='center', fontsize=12)
    
    plt.xlabel('循环次数')
    plt.ylabel('误差 (cycles)')
    plt.title('平均RUL预测误差曲线')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    
    # 保存误差曲线图
    error_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'particle_filter_error_curves.{args.figure_format}')
    plt.savefig(error_plot_file, dpi=args.figure_dpi)
    plt.close()
    print(f"三种方法误差曲线图已保存至: {error_plot_file}")
    
    # 保存详细预测信息
    detailed_results_df = pd.DataFrame(prediction_details)
    detailed_excel_file = os.path.join(args.experiment_results_dir, 'data_outputs', 'particle_filter_detailed_results.xlsx')
    detailed_results_df.to_excel(detailed_excel_file, index=False)
    print(f"详细预测结果已保存至: {detailed_excel_file}")
    
    # 画总寿命预测与真实总寿命对比图
    plt.figure(figsize=(12, 8))
    plt.plot(cycles, life_history, 'bo-', label='每步总寿命预测', markersize=4, alpha=0.7)
    # 真实总寿命（假设为第一个cycle + 第一个真实RUL，或最后一个cycle）
    if 'real_rul' in locals():
        real_total_life = cycles[0] + real_rul[0]  # 或 cycles[-1]
    else:
        real_total_life = life_history[-1]  # 兜底
    plt.axhline(y=real_total_life, color='red', linestyle='--', linewidth=2, label=f'真实总寿命 = {real_total_life:.2f}')
    plt.xlabel('循环次数')
    plt.ylabel('总寿命值 (cycle + RUL)')
    plt.title('每步总寿命预测与真实总寿命对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    # 保存图片
    output_file = os.path.join(args.experiment_results_dir, 'visualizations', f'total_life_vs_cycles.{args.figure_format}')
    plt.savefig(output_file, dpi=args.figure_dpi)
    plt.close()
    print(f"总寿命对比图已保存至: {output_file}")
    
    return results_df

def particle_filter_prediction_with_interval_mamba_reset(args=None):
    """
    使用间隔性Mamba重置进行电池RUL预测 - 每隔n步重新通过Mamba计算健康状态，中间步骤使用粒子滤波连续预测
    """
    if args is None:
        args = get_args()
    
    print("=== 开始智能间隔性Mamba重置的粒子滤波预测 ===")
    print(f"Mamba重置间隔: 每{args.mamba_reset_interval}步")
    print("智能重置策略: 基于cycle值 + 跳跃检测 + 索引兜底")
    
    # 设置随机种子
    set_seeds(args.seed)
    
    # 加载模型、归一化器和特征选择信息
    model, scaler, feature_selection_info, device = load_model_and_scaler(args)
    
    # 提取特征选择信息
    selected_features = feature_selection_info['selected_features']
    original_features = feature_selection_info['original_features']
    feature_mapping = feature_selection_info['feature_mapping']
    
    # 使用相对路径读取测试数据
    test_data_path = args.test_data_path
    print(f"正在读取测试数据: {test_data_path}")
    
    try:
        data = pd.read_excel(test_data_path)
        print(f"数据读取成功，共 {len(data)} 行数据")
        print(f"列名: {data.columns.tolist()}")
    except Exception as e:
        print(f"数据读取失败: {e}")
        return
    
    # 确定特征列 - 基于用户选择的特征
    feature_columns = []
    original_feature_names = []
    missing_features = []
    
    # 检查数据中存在的特征列
    available_columns = [col for col in data.columns if col not in ['cycle', '放电容量(Ah)', 'SoH', 'label']]
    
    # 匹配用户选择的特征与数据中存在的列
    for chinese_name, english_name in feature_mapping.items():
        if chinese_name in available_columns:
            feature_columns.append(english_name)
            original_feature_names.append(chinese_name)
        else:
            missing_features.append(chinese_name)
            print(f"警告: 测试数据中缺少特征 '{chinese_name}'")
    
    if missing_features:
        print(f"缺少的特征: {missing_features}")
        if len(original_feature_names) == 0:
            print("错误: 没有可用的特征列")
            return
        print(f"将使用可用的 {len(original_feature_names)} 个特征继续预测")
    
    print(f"使用的特征列 ({len(feature_columns)}个):")
    for orig, mapped in zip(original_feature_names, feature_columns):
        print(f"  {orig} -> {mapped}")
    
    # 获取特征
    features = data[original_feature_names].values
    
    # 获取循环次数
    if 'cycle' in data.columns:
        cycles = data['cycle'].values
        print(f"使用'cycle'列作为循环次数")
    else:
        cycles = np.arange(len(features))
        print(f"警告: 未找到'cycle'列，使用样本索引作为循环次数")
    
    # 获取真实RUL标签
    if 'label' in data.columns:
        real_rul = data['label'].values
        print(f"使用'label'列作为真实RUL")
    elif 'rul' in data.columns:
        real_rul = data['rul'].values
        print(f"使用'rul'列作为真实RUL")
    else:
        real_rul = np.arange(len(features), 0, -1)
        print(f"警告: 未找到RUL标签，使用递减序列")
    
    # 获取放电容量数据（作为观测值）
    if '放电容量(Ah)' in data.columns:
        capacities = data['放电容量(Ah)'].values
        print(f"使用'放电容量(Ah)'列作为观测值")
    else:
        print(f"错误: 未找到'放电容量(Ah)'列，粒子滤波需要容量观测数据")
        return
    
    # 使用训练时的归一化参数对特征进行归一化
    print("正在进行特征归一化...")
    features_scaled = scaler.transform(features)
    print(f"归一化后的特征取值范围: [{features_scaled.min():.6f}, {features_scaled.max():.6f}]")
    
    # 创建特征索引字典
    feature_indices = {}
    for i, (chinese_name, english_name) in enumerate(feature_mapping.items()):
        feature_indices[chinese_name] = i
    
    print(f"找到特征索引: {feature_indices}")
    
    # 创建容量预测特征索引字典  
    capacity_feature_indices = {}
    for i, (chinese_name, english_name) in enumerate(feature_mapping.items()):
        if chinese_name in feature_selection_info['capacity_feature_mapping']:
            capacity_feature_indices[chinese_name] = i
    
    print(f"找到容量预测特征索引: {capacity_feature_indices}")
    
    # 提取模型参数
    with torch.no_grad():
        model_params = {
            'a': model.a.item(),
            'b': model.b.item(),
            'c': model.c.item(),
            'd': model.d.item(),
            'sigma_B': model.sigma_B.item(),
            'end_th': model.end_th.item()
        }
        initial_health = model.initial_health.item()
    
    print(f"维纳过程参数: {model_params}")
    print(f"初始健康值: {initial_health}")
    
    # 初始化结果存储
    predicted_states = []
    predicted_ruls = []
    cnn_states = []
    prediction_details = []
    
    # 添加约束修正相关的存储
    life_history = []  # 记录每步的总寿命预测 (cycle_i + RUL_i)
    corrected_ruls = []  # 修正后的RUL预测 RUL_{i+1}(拔)
    averaged_ruls = []  # 平均RUL预测 (RUL_{i+1} + RUL_{i+1}(拔)) / 2
    outlier_filtered_corrected_ruls = []  # 异常值过滤修正RUL
    
    # 添加异常值过滤修正方法的存储
    outlier_filtered_corrected_ruls = []  # 异常值过滤修正RUL
    
    # 检查是否有参数方差结果，决定使用哪种粒子滤波器
    if hasattr(args, 'variance_results') and args.variance_results is not None:
        # 使用不确定性感知粒子滤波器
        from utils import UncertaintyAwareParticleFilter
        pf = UncertaintyAwareParticleFilter(
            num_particles=args.num_particles,
            initial_state_mean=initial_health,
            initial_state_std=args.initial_state_std,
            process_noise_std=args.process_noise_std,
            observation_noise_std=args.observation_noise_std,
            model_params=model_params,
            variance_results=args.variance_results,
            capacity_predictor=model.capacity_predictor,
            feature_indices=feature_indices,
            device=device,
            args=args
        )
        print("使用不确定性感知粒子滤波器 (参数会随cycles波动)")
    else:
        # 使用普通粒子滤波器
        pf = ParticleFilter(
            num_particles=args.num_particles,
            initial_state_mean=initial_health,
            initial_state_std=args.initial_state_std,
            process_noise_std=args.process_noise_std,
            observation_noise_std=args.observation_noise_std,
            model_params=model_params,
            capacity_predictor=model.capacity_predictor,
            feature_indices=feature_indices,
            device=device,
            args=args
        )
        print("使用普通粒子滤波器 (参数固定)")
    
    print("开始间隔性预测...")
    
    # 对每个时间步进行预测
    for i in range(len(cycles)):
        print(f"\n=== 时间步 {i+1}/{len(cycles)}: Cycle {cycles[i]} ===")
        
        # 判断是否需要Mamba重置 - 使用智能重置逻辑
        should_reset_mamba, reset_reason = should_reset_mamba_smart(cycles[i], i, cycles, args.mamba_reset_interval)
        
        if should_reset_mamba:
            print(f">>> Mamba重置点：第{i+1}步 - {reset_reason} <<<")
            # 使用Mamba重新计算当前时间步的健康状态
            with torch.no_grad():
                # 准备当前时间步的特征
                current_features = torch.FloatTensor(features_scaled[i]).unsqueeze(0).to(device)
                current_cycle = torch.FloatTensor([cycles[i]]).unsqueeze(0).to(device)
                
                # 通过CNN计算当前健康状态 h_i
                current_health_indicator, _ = model(current_features, current_cycle, feature_indices)
                h_i = current_health_indicator.item()
                
                print(f"CNN计算的 h_{i}: {h_i:.6f}")
                cnn_states.append(h_i)
                
                # 重置粒子滤波器的状态
                pf.particles = np.random.normal(h_i, args.initial_state_std, args.num_particles)
                pf.weights = np.ones(args.num_particles) / args.num_particles
                print(f"粒子滤波器已重置，粒子围绕CNN状态分布")
        else:
            print(f">>> 粒子滤波预测点：第{i+1}步 <<<")
            # 使用粒子滤波进行状态预测和更新
            if i > 0:
                # 进行预测和更新
                pf.predict_and_update(
                    observation=capacities[i],
                    features=features_scaled[i],
                    prev_cycle=cycles[i-1],
                    current_cycle=cycles[i]
                )
                
                # 获取粒子滤波的状态估计
                h_i = pf.get_state_estimate()
                state_variance = pf.get_state_variance()
                
                print(f"粒子滤波估计的 h_{i}: {h_i:.6f} (方差: {state_variance:.6f})")
                
                # 记录为非CNN状态
                cnn_states.append(h_i)
                
                # 计算有效粒子数
                effective_particles = 1.0 / np.sum(pf.weights**2)
                print(f"有效粒子数: {effective_particles:.0f}")

                # 显示当前时间步的参数值
                if hasattr(pf, 'parameter_history') and pf.parameter_history:
                    current_params = pf.parameter_history[-1]
                    if 'a_samples' in current_params:
                        # 计算加权平均参数值
                        a_current = np.average(current_params['a_samples'], weights=pf.weights)
                        b_current = np.average(current_params['b_samples'], weights=pf.weights)
                        c_current = np.average(current_params['c_samples'], weights=pf.weights)
                        d_current = np.average(current_params['d_samples'], weights=pf.weights)

                        print(f"当前参数值 (加权平均):")
                        print(f"  a = {a_current:.8f}")
                        print(f"  b = {b_current:.8f}")
                        print(f"  c = {c_current:.8f}")
                        print(f"  d = {d_current:.8f}")

                        # 显示参数的变化范围
                        a_std = np.sqrt(np.average((current_params['a_samples'] - a_current)**2, weights=pf.weights))
                        b_std = np.sqrt(np.average((current_params['b_samples'] - b_current)**2, weights=pf.weights))
                        c_std = np.sqrt(np.average((current_params['c_samples'] - c_current)**2, weights=pf.weights))
                        d_std = np.sqrt(np.average((current_params['d_samples'] - d_current)**2, weights=pf.weights))

                        print(f"参数不确定性 (标准差):")
                        print(f"  σ_a = {a_std:.8f}")
                        print(f"  σ_b = {b_std:.8f}")
                        print(f"  σ_c = {c_std:.8f}")
                        print(f"  σ_d = {d_std:.8f}")
                else:
                    # 如果没有参数历史，显示基础模型参数
                    print(f"基础模型参数:")
                    print(f"  a = {model_params['a']:.8f}")
                    print(f"  b = {model_params['b']:.8f}")
                    print(f"  c = {model_params['c']:.8f}")
                    print(f"  d = {model_params['d']:.8f}")
            else:
                # 第一步，必须使用CNN
                with torch.no_grad():
                    current_features = torch.FloatTensor(features_scaled[i]).unsqueeze(0).to(device)
                    current_cycle = torch.FloatTensor([cycles[i]]).unsqueeze(0).to(device)
                    current_health_indicator, _ = model(current_features, current_cycle, feature_indices)
                    h_i = current_health_indicator.item()
                    
                    print(f"初始CNN计算的 h_{i}: {h_i:.6f}")
                    cnn_states.append(h_i)
                    
                    # 初始化粒子滤波器
                    pf.particles = np.random.normal(h_i, args.initial_state_std, args.num_particles)
                    pf.weights = np.ones(args.num_particles) / args.num_particles
        
        # 计算当前时间步的RUL（使用当前健康状态和加权平均参数）
        # 检查是否有当前时间步的参数采样
        if (hasattr(pf, 'parameter_history') and pf.parameter_history and
            'a_samples' in pf.parameter_history[-1]):
            # 使用加权平均的参数值
            current_params = pf.parameter_history[-1]
            a_current = np.average(current_params['a_samples'], weights=pf.weights)
            b_current = np.average(current_params['b_samples'], weights=pf.weights)
            c_current = np.average(current_params['c_samples'], weights=pf.weights)
            d_current = np.average(current_params['d_samples'], weights=pf.weights)

            current_rul = calculate_rul_from_state(
                h_i, cycles[i], model_params['end_th'],
                a_current, b_current, c_current, d_current, args
            )
            print(f"RUL计算使用加权平均参数: a={a_current:.8f}, b={b_current:.8f}, c={c_current:.8f}, d={d_current:.8f}")
        else:
            # 使用基础模型参数
            current_rul = calculate_rul_from_state(
                h_i, cycles[i], model_params['end_th'],
                model_params['a'], model_params['b'], model_params['c'], model_params['d'], args
            )
            print(f"RUL计算使用基础模型参数")
        
        # 存储结果
        predicted_states.append(h_i)
        predicted_ruls.append(current_rul)
        
        # 计算和存储总寿命预测
        current_life = cycles[i] + current_rul
        life_history.append(current_life)
        
        # 计算约束修正的RUL（除了第一步）
        if i > 0:
            # 计算历史总寿命的平均值
            mean_life = np.mean(life_history[:-1])  # 不包括当前步骤，使用前面步骤的均值

            # 计算修正的RUL: RUL_{i}(拔) = mean_life - cycle_i
            corrected_rul = mean_life - cycles[i]
            corrected_rul = max(corrected_rul, 0)  # 确保RUL不为负值
            corrected_ruls.append(corrected_rul)

            # 计算平均RUL: (原始RUL + 修正RUL) / 2
            averaged_rul = (current_rul + corrected_rul) / 2
            averaged_ruls.append(averaged_rul)

            # 计算异常值过滤修正RUL
            outlier_filtered_rul = calculate_outlier_filtered_corrected_rul(life_history, cycles[i],
                                                                          method=args.outlier_method if hasattr(args, 'outlier_method') else 'zscore',
                                                                          threshold=args.outlier_threshold if hasattr(args, 'outlier_threshold') else 2.0)
            outlier_filtered_corrected_ruls.append(outlier_filtered_rul)

            print(f"总寿命预测: {current_life:.2f}, 历史均值: {mean_life:.2f}")
            print(f"修正RUL: {corrected_rul:.2f}, 平均RUL: {averaged_rul:.2f}")
        else:
            # 第一步没有修正值
            corrected_ruls.append(None)
            averaged_ruls.append(None)
            outlier_filtered_corrected_ruls.append(None)
            print(f"总寿命预测: {current_life:.2f} (第一步，无修正)")
        
        # 记录详细信息
        detail_info = {
            'cycle': cycles[i],
            'health_state': h_i,
            'predicted_rul': current_rul,
            'true_rul': real_rul[i],
            'observed_capacity': capacities[i],
            'rul_error': current_rul - real_rul[i],
            'rul_error_abs': abs(current_rul - real_rul[i]),
            'rul_error_relative': abs(current_rul - real_rul[i]) / max(real_rul[i], 1) * 100,
            'is_mamba_reset': should_reset_mamba,
            'prediction_method': 'Mamba' if should_reset_mamba or i == 0 else 'ParticleFilter',
            'total_life_predicted': current_life,
            'corrected_rul': corrected_ruls[-1],
            'averaged_rul': averaged_ruls[-1],
            'reset_reason': reset_reason,
        }
        
        # 添加粒子滤波特有信息
        if not should_reset_mamba and i > 0:
            detail_info.update({
                'state_variance': pf.get_state_variance(),
                'effective_particles': 1.0 / np.sum(pf.weights**2),
            })
        
        prediction_details.append(detail_info)
        
        print(f"健康状态 h_{i}: {h_i:.6f}")
        print(f"预测RUL: {current_rul:.2f}, 真实RUL: {real_rul[i]:.2f}, 误差: {current_rul - real_rul[i]:+.2f}")
        print(f"预测方法: {'Mamba重置' if should_reset_mamba or i == 0 else '粒子滤波'}")
    
    # 转换为numpy数组
    predicted_states = np.array(predicted_states)
    predicted_ruls = np.array(predicted_ruls)
    cnn_states = np.array(cnn_states)
    life_history = np.array(life_history)
    
    # 处理修正RUL和平均RUL数组（去除None值）
    corrected_ruls_array = np.array([x if x is not None else np.nan for x in corrected_ruls])
    averaged_ruls_array = np.array([x if x is not None else np.nan for x in averaged_ruls])
    outlier_filtered_corrected_ruls_array = np.array([x if x is not None else np.nan for x in outlier_filtered_corrected_ruls])

    # 创建结果DataFrame
    results_df = pd.DataFrame({
        'cycle': cycles,
        'health_indicators': cnn_states,
        'predicted_RUL': predicted_ruls,
        'real_RUL': real_rul,
        'observed_capacity': capacities,
        'total_life_predicted': life_history,
        'corrected_RUL': corrected_ruls_array,
        'averaged_RUL': averaged_ruls_array,
        'outlier_filtered_corrected_RUL': outlier_filtered_corrected_ruls_array
    })
    
    # 使用配置化的输出路径和文件名
    output_file = os.path.join(args.experiment_results_dir, 'data_outputs', 'interval_cnn_particle_filter_results.xlsx')
    results_df.to_excel(output_file, index=False)
    
    print(f"\n间隔性Mamba重置粒子滤波结果已保存至: {output_file}")
    print(f"结果统计:")
    print(f"  数据点数量: {len(results_df)}")
    print(f"  Mamba重置间隔: {args.mamba_reset_interval}步")
    
    # 统计重置原因
    reset_reasons = [d['reset_reason'] for d in prediction_details if d['is_mamba_reset']]
    reset_count = len(reset_reasons)
    print(f"  Mamba重置次数: {reset_count}")
    
    # 按重置原因分类统计
    reset_type_counts = {}
    for reason in reset_reasons:
        reset_type = reason.split('(')[0].strip()  # 提取重置类型
        reset_type_counts[reset_type] = reset_type_counts.get(reset_type, 0) + 1
    
    print(f"  重置原因统计:")
    for reset_type, count in reset_type_counts.items():
        print(f"    {reset_type}: {count}次")
    
    print(f"  粒子滤波预测次数: {len([d for d in prediction_details if not d['is_mamba_reset'] and d['prediction_method'] == 'ParticleFilter'])}")
    
    # 检测数据跳跃
    cycle_gaps = [cycles[i] - cycles[i-1] for i in range(1, len(cycles))]
    max_gap = max(cycle_gaps)
    gaps_gt_1 = sum(1 for gap in cycle_gaps if gap > 1)
    
    print(f"  Cycle范围: {results_df['cycle'].min():.0f} - {results_df['cycle'].max():.0f}")
    print(f"  数据连续性: 最大跳跃={max_gap}, 跳跃次数={gaps_gt_1}")
    print(f"  健康指标范围: {results_df['health_indicators'].min():.6f} - {results_df['health_indicators'].max():.6f}")
    print(f"  预测RUL范围: {results_df['predicted_RUL'].min():.2f} - {results_df['predicted_RUL'].max():.2f}")
    print(f"  真实RUL范围: {results_df['real_RUL'].min():.2f} - {results_df['real_RUL'].max():.2f}")
    
    # 计算原始预测性能指标
    mae = mean_absolute_error(real_rul, predicted_ruls)
    mse = mean_squared_error(real_rul, predicted_ruls)
    rmse = np.sqrt(mse)
    r2 = r2_score(real_rul, predicted_ruls)
    acc = accuracy(real_rul, predicted_ruls)
    sc = score(real_rul, predicted_ruls)
    print(f"\n间隔性Mamba重置粒子滤波RUL预测性能:")
    print(f"1. 原始预测:")
    print(f"  平均绝对误差 (MAE): {mae:.4f}")
    print(f"  均方误差 (MSE): {mse:.4f}")
    print(f"  均方根误差 (RMSE): {rmse:.4f}")
    print(f"  决定系数 (R^2): {r2:.4f}")
    print(f"  准确率 (Accuracy): {acc:.4f}%")
    print(f"  Score指标: {sc:.4f}")
    
    # 计算约束修正RUL的性能指标（从第二步开始）
    if len(corrected_ruls) > 1:
        # 去除第一个None值和任何NaN值
        valid_indices = ~np.isnan(corrected_ruls_array[1:])
        if valid_indices.sum() > 0:
            corrected_mae = mean_absolute_error(real_rul[1:][valid_indices], corrected_ruls_array[1:][valid_indices])
            corrected_mse = mean_squared_error(real_rul[1:][valid_indices], corrected_ruls_array[1:][valid_indices])
            corrected_rmse = np.sqrt(corrected_mse)
            corrected_r2 = r2_score(real_rul[1:][valid_indices], corrected_ruls_array[1:][valid_indices])
            corrected_acc = accuracy(real_rul[1:][valid_indices], corrected_ruls_array[1:][valid_indices])
            corrected_sc = score(real_rul[1:][valid_indices], corrected_ruls_array[1:][valid_indices])
            
            print(f"\n2. 约束修正RUL预测 (RUL_拔):")
            print(f"  平均绝对误差 (MAE): {corrected_mae:.4f}")
            print(f"  均方误差 (MSE): {corrected_mse:.4f}")
            print(f"  均方根误差 (RMSE): {corrected_rmse:.4f}")
            print(f"  决定系数 (R^2): {corrected_r2:.4f}")
            print(f"  准确率 (Accuracy): {corrected_acc:.4f}%")
            print(f"  Score指标: {corrected_sc:.4f}")
        else:
            corrected_mae = corrected_mse = corrected_rmse = corrected_r2 = corrected_acc = corrected_sc = np.nan
            print(f"\n2. 约束修正RUL预测: 无有效数据")
    
    # 计算平均RUL的性能指标（从第二步开始）
    if len(averaged_ruls) > 1:
        # 去除第一个None值和任何NaN值
        valid_indices = ~np.isnan(averaged_ruls_array[1:])
        if valid_indices.sum() > 0:
            averaged_mae = mean_absolute_error(real_rul[1:][valid_indices], averaged_ruls_array[1:][valid_indices])
            averaged_mse = mean_squared_error(real_rul[1:][valid_indices], averaged_ruls_array[1:][valid_indices])
            averaged_rmse = np.sqrt(averaged_mse)
            averaged_r2 = r2_score(real_rul[1:][valid_indices], averaged_ruls_array[1:][valid_indices])
            averaged_acc = accuracy(real_rul[1:][valid_indices], averaged_ruls_array[1:][valid_indices])
            averaged_sc = score(real_rul[1:][valid_indices], averaged_ruls_array[1:][valid_indices])

            print(f"\n3. 平均RUL预测 ((原始+修正)/2):")
            print(f"  平均绝对误差 (MAE): {averaged_mae:.4f}")
            print(f"  均方误差 (MSE): {averaged_mse:.4f}")
            print(f"  均方根误差 (RMSE): {averaged_rmse:.4f}")
            print(f"  决定系数 (R^2): {averaged_r2:.4f}")
            print(f"  准确率 (Accuracy): {averaged_acc:.4f}%")
            print(f"  Score指标: {averaged_sc:.4f}")
        else:
            averaged_mae = averaged_mse = averaged_rmse = averaged_r2 = averaged_acc = averaged_sc = np.nan
            print(f"\n3. 平均RUL预测: 无有效数据")

    # 计算异常值过滤修正RUL的性能指标
    if len(outlier_filtered_corrected_ruls) > 1:
        valid_indices_outlier = ~np.isnan(outlier_filtered_corrected_ruls_array[1:])
        if valid_indices_outlier.sum() > 0:
            outlier_mae = mean_absolute_error(real_rul[1:][valid_indices_outlier], outlier_filtered_corrected_ruls_array[1:][valid_indices_outlier])
            outlier_mse = mean_squared_error(real_rul[1:][valid_indices_outlier], outlier_filtered_corrected_ruls_array[1:][valid_indices_outlier])
            outlier_rmse = np.sqrt(outlier_mse)
            outlier_r2 = r2_score(real_rul[1:][valid_indices_outlier], outlier_filtered_corrected_ruls_array[1:][valid_indices_outlier])
            outlier_acc = accuracy(real_rul[1:][valid_indices_outlier], outlier_filtered_corrected_ruls_array[1:][valid_indices_outlier])
            outlier_sc = score(real_rul[1:][valid_indices_outlier], outlier_filtered_corrected_ruls_array[1:][valid_indices_outlier])

            print(f"\n4. 异常值过滤修正RUL预测 (Outlier Filtered):")
            print(f"  平均绝对误差 (MAE): {outlier_mae:.4f}")
            print(f"  均方误差 (MSE): {outlier_mse:.4f}")
            print(f"  均方根误差 (RMSE): {outlier_rmse:.4f}")
            print(f"  决定系数 (R^2): {outlier_r2:.4f}")
            print(f"  准确率 (Accuracy): {outlier_acc:.4f}%")
            print(f"  Score指标: {outlier_sc:.4f}")
        else:
            outlier_mae = outlier_mse = outlier_rmse = outlier_r2 = outlier_acc = outlier_sc = np.nan
            print(f"\n4. 异常值过滤修正RUL预测: 无有效数据")

    # 可视化结果
    # 1. 绘制健康指标随循环次数的变化，区分CNN和粒子滤波预测点
    plt.figure(figsize=(15, 8))
    
    # 分离Mamba和粒子滤波的预测点
    mamba_indices = [i for i, d in enumerate(prediction_details) if d['is_mamba_reset'] or i == 0]
    pf_indices = [i for i, d in enumerate(prediction_details) if not (d['is_mamba_reset'] or i == 0)]
    
    # 绘制Mamba预测点
    if mamba_indices:
        plt.scatter(cycles[mamba_indices], cnn_states[mamba_indices], 
                   color='red', s=60, marker='o', label='Mamba重置点', zorder=3)
    
    # 绘制粒子滤波预测点
    if pf_indices:
        plt.scatter(cycles[pf_indices], cnn_states[pf_indices], 
                   color='blue', s=40, marker='x', label='粒子滤波预测点', zorder=3)
    
    # 绘制连接线
    plt.plot(cycles, cnn_states, 'g-', linewidth=2, alpha=0.7, label='健康指标演化', zorder=2)
    
    # 添加失效阈值线
    failure_threshold = model_params['end_th']
    plt.axhline(y=failure_threshold, color='red', linestyle='--', linewidth=2, 
               label=f'失效阈值 = {failure_threshold:.4f}')
    
    # 添加Mamba重置间隔的垂直线
    for reset_idx in mamba_indices[1:]:  # 跳过第一个点
        plt.axvline(x=cycles[reset_idx], color='orange', linestyle=':', alpha=0.5)
    
    plt.xlabel('循环次数')
    plt.ylabel('健康指标')
    plt.title(f'间隔性Mamba重置的健康指标演化 (间隔={args.mamba_reset_interval}步)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存健康指标图像
    health_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'interval_cnn_health_indicators.{args.figure_format}')
    plt.savefig(health_plot_file, dpi=args.figure_dpi)
    plt.close()
    print(f"健康指标图已保存至: {health_plot_file}")
    
    # 2. 分别绘制三张RUL预测对比图
    
    # 图2.1: 原始间隔性CNN预测 vs 真实值
    plt.figure(figsize=(12, 8))
    plt.plot(cycles, real_rul, 'b-o', label='真实RUL', markersize=4, alpha=0.8, linewidth=2)
    plt.plot(cycles, predicted_ruls, 'r-x', label='原始间隔Mamba预测RUL', markersize=4, alpha=0.7)
    
    # 标记Mamba重置点
    if mamba_indices:
        plt.scatter(cycles[mamba_indices], predicted_ruls[mamba_indices], 
                   color='red', s=80, marker='s', label='Mamba重置点', zorder=3, alpha=0.8)
    
    plt.xlabel('循环次数')
    plt.ylabel('剩余使用寿命 (cycles)')
    plt.title(f'原始间隔性Mamba重置RUL预测对比（间隔={args.mamba_reset_interval}步）')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 添加性能指标文本
    plt.text(0.02, 0.98, f'原始预测性能:\nMAE: {mae:.4f}\nRMSE: {rmse:.4f}\nR²: {r2:.4f}\nMamba重置间隔: {args.mamba_reset_interval}步\nAccuracy: {acc:.4f}%', 
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # 保存原始预测图像
    original_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'interval_cnn_original_rul.{args.figure_format}')
    plt.savefig(original_plot_file, dpi=args.figure_dpi)
    plt.close()
    print(f"原始间隔CNN预测图已保存至: {original_plot_file}")
    
    # 图2.2: 约束修正RUL预测 vs 真实值
    if len(corrected_ruls) > 1:
        valid_indices = ~np.isnan(corrected_ruls_array)
        if valid_indices.sum() > 1:
            plt.figure(figsize=(12, 8))
            plt.plot(cycles, real_rul, 'b-o', label='真实RUL', markersize=4, alpha=0.8, linewidth=2)
            plt.plot(cycles[valid_indices], corrected_ruls_array[valid_indices], 
                    'g-s', label='约束修正RUL (RUL_拔)', markersize=4, alpha=0.7)
            
            # 标记Mamba重置点对应的修正值
            mamba_corrected_indices = [i for i in mamba_indices if i < len(corrected_ruls_array) and not np.isnan(corrected_ruls_array[i])]
            if mamba_corrected_indices:
                plt.scatter(cycles[mamba_corrected_indices], corrected_ruls_array[mamba_corrected_indices], 
                           color='red', s=80, marker='s', label='Mamba重置点', zorder=3, alpha=0.8)
            
            plt.xlabel('循环次数')
            plt.ylabel('剩余使用寿命 (cycles)')
            plt.title(f'约束修正RUL预测对比（间隔={args.mamba_reset_interval}步）')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # 添加性能指标文本
            plt.text(0.02, 0.98, f'约束修正预测性能:\nMAE: {corrected_mae:.4f}\nRMSE: {corrected_rmse:.4f}\nR²: {corrected_r2:.4f}\nMamba重置间隔: {args.mamba_reset_interval}步\nAccuracy: {corrected_acc:.4f}%', 
                     transform=plt.gca().transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
            
            # 保存修正预测图像
            corrected_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'interval_cnn_corrected_rul.{args.figure_format}')
            plt.savefig(corrected_plot_file, dpi=args.figure_dpi)
            plt.close()
            print(f"约束修正间隔CNN预测图已保存至: {corrected_plot_file}")
    
    # 图2.3: 平均RUL预测 vs 真实值
    if len(averaged_ruls) > 1:
        valid_indices_avg = ~np.isnan(averaged_ruls_array)
        if valid_indices_avg.sum() > 1:
            plt.figure(figsize=(12, 8))
            plt.plot(cycles, real_rul, 'b-o', label='真实RUL', markersize=4, alpha=0.8, linewidth=2)
            plt.plot(cycles[valid_indices_avg], averaged_ruls_array[valid_indices_avg], 
                    'm-^', label='平均RUL ((原始+修正)/2)', markersize=4, alpha=0.7)
            
            # 标记Mamba重置点对应的平均值
            mamba_averaged_indices = [i for i in mamba_indices if i < len(averaged_ruls_array) and not np.isnan(averaged_ruls_array[i])]
            if mamba_averaged_indices:
                plt.scatter(cycles[mamba_averaged_indices], averaged_ruls_array[mamba_averaged_indices], 
                           color='red', s=80, marker='s', label='Mamba重置点', zorder=3, alpha=0.8)
            
            plt.xlabel('循环次数')
            plt.ylabel('剩余使用寿命 (cycles)')
            plt.title(f'平均RUL预测对比（间隔={args.mamba_reset_interval}步）')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # 添加性能指标文本
            plt.text(0.02, 0.98, f'平均预测性能:\nMAE: {averaged_mae:.4f}\nRMSE: {averaged_rmse:.4f}\nR²: {averaged_r2:.4f}\nMamba重置间隔: {args.mamba_reset_interval}步\nAccuracy: {averaged_acc:.4f}%', 
                     transform=plt.gca().transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='plum', alpha=0.8))
            
            # 保存平均预测图像
            averaged_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'interval_cnn_averaged_rul.{args.figure_format}')
            plt.savefig(averaged_plot_file, dpi=args.figure_dpi)
            plt.close()
            print(f"平均间隔CNN预测图已保存至: {averaged_plot_file}")
    
    # 3. 绘制RUL预测散点图
    plt.figure(figsize=(10, 8))
    plt.scatter(real_rul, predicted_ruls, alpha=0.6, s=30)
    # 绘制对角线
    min_rul = min(real_rul.min(), predicted_ruls.min())
    max_rul = max(real_rul.max(), predicted_ruls.max())
    plt.plot([min_rul, max_rul], [min_rul, max_rul], 'r--', alpha=0.8, label='理想预测线')
    plt.xlabel('真实RUL')
    plt.ylabel('预测RUL')
    plt.title(f'间隔性Mamba重置RUL预测散点图 (间隔={args.mamba_reset_interval}步)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.text(0.05, 0.95, f'R^2 = {r2:.4f}', transform=plt.gca().transAxes, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    plt.tight_layout()
    
    # 保存散点图
    scatter_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'interval_cnn_rul_scatter.{args.figure_format}')
    plt.savefig(scatter_plot_file, dpi=args.figure_dpi)
    plt.close()
    print(f"RUL预测散点图已保存至: {scatter_plot_file}")
    
    # 4. 绘制三种方法的误差曲线图
    plt.figure(figsize=(15, 10))
    
    # 计算误差 (预测值 - 真实值)
    original_errors = predicted_ruls - real_rul
    
    # 原始预测误差
    plt.subplot(3, 1, 1)
    plt.plot(cycles, original_errors, 'r-o', label='原始预测误差', markersize=3, alpha=0.7)
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    plt.ylabel('误差 (cycles)')
    plt.title('原始间隔性Mamba重置预测误差曲线')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # 标记Mamba重置点
    if mamba_indices:
        plt.scatter(cycles[mamba_indices], original_errors[mamba_indices], 
                   color='red', s=60, marker='s', alpha=0.8, zorder=3)
    
    # 添加统计信息
    plt.text(0.02, 0.95, f'MAE: {mae:.4f}\nRMSE: {rmse:.4f}\nAccuracy: {acc:.4f}%', 
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    
    # 约束修正预测误差（从第二步开始）
    plt.subplot(3, 1, 2)
    if len(corrected_ruls) > 1:
        valid_indices = ~np.isnan(corrected_ruls_array)
        if valid_indices.sum() > 1:
            corrected_errors = corrected_ruls_array - real_rul
            plt.plot(cycles[valid_indices], corrected_errors[valid_indices], 
                    'g-s', label='约束修正预测误差', markersize=3, alpha=0.7)
            plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            
            # 标记Mamba重置点对应的修正误差
            mamba_corrected_indices = [i for i in mamba_indices if i < len(corrected_ruls_array) and not np.isnan(corrected_ruls_array[i])]
            if mamba_corrected_indices:
                plt.scatter(cycles[mamba_corrected_indices], corrected_errors[mamba_corrected_indices], 
                           color='red', s=60, marker='s', alpha=0.8, zorder=3)
            
            # 添加统计信息
            plt.text(0.02, 0.95, f'MAE: {corrected_mae:.4f}\nRMSE: {corrected_rmse:.4f}\nAccuracy: {corrected_acc:.4f}%', 
                     transform=plt.gca().transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    else:
        plt.text(0.5, 0.5, '无约束修正数据', transform=plt.gca().transAxes, 
                ha='center', va='center', fontsize=12)
    
    plt.ylabel('误差 (cycles)')
    plt.title('约束修正RUL预测误差曲线')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # 平均预测误差（从第二步开始）
    plt.subplot(3, 1, 3)
    if len(averaged_ruls) > 1:
        valid_indices_avg = ~np.isnan(averaged_ruls_array)
        if valid_indices_avg.sum() > 1:
            averaged_errors = averaged_ruls_array - real_rul
            plt.plot(cycles[valid_indices_avg], averaged_errors[valid_indices_avg], 
                    'm-^', label='平均预测误差', markersize=3, alpha=0.7)
            plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            
            # 标记Mamba重置点对应的平均误差
            mamba_averaged_indices = [i for i in mamba_indices if i < len(averaged_ruls_array) and not np.isnan(averaged_ruls_array[i])]
            if mamba_averaged_indices:
                plt.scatter(cycles[mamba_averaged_indices], averaged_errors[mamba_averaged_indices], 
                           color='red', s=60, marker='s', alpha=0.8, zorder=3)
            
            # 添加统计信息
            plt.text(0.02, 0.95, f'MAE: {averaged_mae:.4f}\nRMSE: {averaged_rmse:.4f}\nAccuracy: {averaged_acc:.4f}%', 
                     transform=plt.gca().transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='plum', alpha=0.7))
    else:
        plt.text(0.5, 0.5, '无平均预测数据', transform=plt.gca().transAxes, 
                ha='center', va='center', fontsize=12)
    
    plt.xlabel('循环次数')
    plt.ylabel('误差 (cycles)')
    plt.title('平均RUL预测误差曲线')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    
    # 保存误差曲线图
    error_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'interval_cnn_error_curves.{args.figure_format}')
    plt.savefig(error_plot_file, dpi=args.figure_dpi)
    plt.close()
    print(f"三种方法误差曲线图已保存至: {error_plot_file}")
    
    # 保存详细预测信息
    detailed_results_df = pd.DataFrame(prediction_details)
    detailed_excel_file = os.path.join(args.experiment_results_dir, 'data_outputs', 'interval_cnn_detailed_results.xlsx')
    detailed_results_df.to_excel(detailed_excel_file, index=False)
    print(f"详细预测结果已保存至: {detailed_excel_file}")
    
    return results_df

def windowed_robust_correction(life_history, window_size=5, z_threshold=2.0):
    """
    滑动窗口 + 异常值过滤修正方法
    
    Args:
        life_history: 历史总寿命预测列表
        window_size: 滑动窗口大小
        z_threshold: Z-score阈值，用于异常值检测
    
    Returns:
        corrected_life: 修正后的总寿命预测
    """
    if len(life_history) <= 1:
        return np.mean(life_history) if life_history else 0
    
    # 使用最近window_size个值，不包括当前值
    recent_lives = life_history[max(0, len(life_history) - window_size - 1):-1]
    
    if len(recent_lives) <= 1:
        return np.mean(recent_lives) if recent_lives else 0
    
    # 去除异常值 (Z-score方法)
    mean_life = np.mean(recent_lives)
    std_life = np.std(recent_lives)
    
    filtered_lives = []
    for life in recent_lives:
        if std_life > 1e-6:  # 避免除零
            z_score = abs((life - mean_life) / std_life)
            if z_score <= z_threshold:
                filtered_lives.append(life)
        else:
            filtered_lives.append(life)
    
    return np.mean(filtered_lives) if filtered_lives else mean_life

def advanced_windowed_correction(life_history, window_size=8, outlier_method='iqr', alpha=0.3):
    """
    高级滑动窗口修正方法：指数加权 + IQR异常值过滤
    
    Args:
        life_history: 历史总寿命预测列表
        window_size: 滑动窗口大小
        outlier_method: 异常值检测方法 ('iqr' 或 'z_score')
        alpha: 指数加权移动平均的衰减因子
    
    Returns:
        corrected_life: 修正后的总寿命预测
    """
    if len(life_history) <= 1:
        return np.mean(life_history) if life_history else 0
    
    # 使用最近window_size个值，不包括当前值
    recent_lives = life_history[max(0, len(life_history) - window_size - 1):-1]
    
    if len(recent_lives) <= 1:
        return np.mean(recent_lives) if recent_lives else 0
    
    recent_lives = np.array(recent_lives)
    
    # 异常值过滤
    if outlier_method == 'iqr':
        # 使用IQR方法检测异常值
        Q1 = np.percentile(recent_lives, 25)
        Q3 = np.percentile(recent_lives, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        filtered_lives = recent_lives[(recent_lives >= lower_bound) & (recent_lives <= upper_bound)]
    else:
        # 使用Z-score方法
        mean_life = np.mean(recent_lives)
        std_life = np.std(recent_lives)
        
        filtered_lives = []
        for life in recent_lives:
            if std_life > 1e-6:
                z_score = abs((life - mean_life) / std_life)
                if z_score <= 2.0:
                    filtered_lives.append(life)
            else:
                filtered_lives.append(life)
        filtered_lives = np.array(filtered_lives)
    
    if len(filtered_lives) == 0:
        return np.mean(recent_lives)
    
    # 指数加权移动平均
    weights = np.array([alpha * (1-alpha)**i for i in range(len(filtered_lives))][::-1])
    weights = weights / weights.sum()
    
    weighted_life = np.sum(filtered_lives * weights)
    return weighted_life

def should_reset_mamba_smart(current_cycle, current_index, cycles, reset_interval):
    """
    智能判断是否需要进行Mamba重置

    Args:
        current_cycle: 当前循环次数
        current_index: 当前索引
        cycles: 所有循环次数数组
        reset_interval: 重置间隔

    Returns:
        should_reset: 是否需要重置
        reason: 重置原因
    """
    # 第一步总是需要重置
    if current_index == 0:
        return True, "初始化"

    # 基于索引的固定间隔重置
    if current_index % reset_interval == 0:
        return True, f"固定间隔重置 (索引={current_index})"

    # 检测cycle值的跳跃
    if current_index > 0:
        cycle_gap = current_cycle - cycles[current_index - 1]
        if cycle_gap > 1:
            return True, f"cycle跳跃检测 (跳跃={cycle_gap})"

    return False, "无需重置"

def test_smart_reset_logic():
    """
    测试智能重置逻辑的函数 - 只基于cycle值重置
    """
    print("\n=== 测试智能重置逻辑（只基于cycle值） ===")
    
    # 测试场景1：正常连续数据
    print("\n场景1: 正常连续数据 [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112]")
    cycles1 = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112]
    reset_interval = 10
    
    for i, cycle in enumerate(cycles1):
        should_reset, reason = should_reset_mamba_smart(cycle, i, cycles1, reset_interval)
        print(f"  i={i}, cycle={cycle}: {'重置' if should_reset else '不重置'} - {reason}")
    
    # 测试场景2：缺失数据 [100, 101, 103, 104, 105, 108, 109, 110, 111, 112]
    print(f"\n场景2: 缺失数据 [100, 101, 103, 104, 105, 108, 109, 110, 111, 112] (缺失102, 106, 107)")
    cycles2 = [100, 101, 103, 104, 105, 108, 109, 110, 111, 112]
    
    for i, cycle in enumerate(cycles2):
        should_reset, reason = should_reset_mamba_smart(cycle, i, cycles2, reset_interval)
        print(f"  i={i}, cycle={cycle}: {'重置' if should_reset else '不重置'} - {reason}")
    
    # 测试场景3：大跳跃数据 [100, 101, 105, 106, 107, 110, 115, 118, 120, 125]
    print(f"\n场景3: 大跳跃数据 [100, 101, 105, 106, 107, 110, 115, 118, 120, 125]")
    cycles3 = [100, 101, 105, 106, 107, 110, 115, 118, 120, 125]
    
    for i, cycle in enumerate(cycles3):
        should_reset, reason = should_reset_mamba_smart(cycle, i, cycles3, reset_interval)
        print(f"  i={i}, cycle={cycle}: {'重置' if should_reset else '不重置'} - {reason}")
    
    # 测试场景4：您的实际数据例子 (初始cycle=4, 间隔=10)
    print(f"\n场景4: 实际数据例子 (初始cycle=4, 间隔=10)")
    cycles4 = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
    reset_interval = 10
    
    for i, cycle in enumerate(cycles4):
        should_reset, reason = should_reset_mamba_smart(cycle, i, cycles4, reset_interval)
        print(f"  i={i}, cycle={cycle}: {'重置' if should_reset else '不重置'} - {reason}")
    
    print("=== 测试完成 ===\n")
    print("重置规律总结：")
    print("- 第一步 (index=0) 总是重置")
    print("- 之后只在 (current_cycle - initial_cycle) % reset_interval == 0 时重置")
    print("- 不再受索引位置和数据跳跃影响")
    print("- 重置完全基于实际的cycle值，更加可预测")

def particle_filter_prediction_with_robust_interval_reset(args=None):
    """
    使用间隔性Mamba重置进行电池RUL预测 - 每隔n步重新通过Mamba计算健康状态，中间步骤使用粒子滤波连续预测
    """
    if args is None:
        args = get_args()
    
    print("=== 开始间隔性Mamba重置的粒子滤波预测 ===")
    print(f"Mamba重置间隔: 每{args.mamba_reset_interval}步")
    
    # 设置随机种子
    set_seeds(args.seed)
    
    # 加载模型、归一化器和特征选择信息
    model, scaler, feature_selection_info, device = load_model_and_scaler(args)
    
    # 提取特征选择信息
    selected_features = feature_selection_info['selected_features']
    original_features = feature_selection_info['original_features']
    feature_mapping = feature_selection_info['feature_mapping']
    
    # 使用相对路径读取测试数据
    test_data_path = args.test_data_path
    print(f"正在读取测试数据: {test_data_path}")
    
    try:
        data = pd.read_excel(test_data_path)
        print(f"数据读取成功，共 {len(data)} 行数据")
        print(f"列名: {data.columns.tolist()}")
    except Exception as e:
        print(f"数据读取失败: {e}")
        return
    
    # 确定特征列 - 基于用户选择的特征
    feature_columns = []
    original_feature_names = []
    missing_features = []
    
    # 检查数据中存在的特征列
    available_columns = [col for col in data.columns if col not in ['cycle', '放电容量(Ah)', 'SoH', 'label']]
    
    # 匹配用户选择的特征与数据中存在的列
    for chinese_name, english_name in feature_mapping.items():
        if chinese_name in available_columns:
            feature_columns.append(english_name)
            original_feature_names.append(chinese_name)
        else:
            missing_features.append(chinese_name)
            print(f"警告: 测试数据中缺少特征 '{chinese_name}'")
    
    if missing_features:
        print(f"缺少的特征: {missing_features}")
        if len(original_feature_names) == 0:
            print("错误: 没有可用的特征列")
            return
        print(f"将使用可用的 {len(original_feature_names)} 个特征继续预测")
    
    print(f"使用的特征列 ({len(feature_columns)}个):")
    for orig, mapped in zip(original_feature_names, feature_columns):
        print(f"  {orig} -> {mapped}")
    
    # 获取特征
    features = data[original_feature_names].values
    
    # 获取循环次数
    if 'cycle' in data.columns:
        cycles = data['cycle'].values
        print(f"使用'cycle'列作为循环次数")
    else:
        cycles = np.arange(len(features))
        print(f"警告: 未找到'cycle'列，使用样本索引作为循环次数")
    
    # 获取真实RUL标签
    if 'label' in data.columns:
        real_rul = data['label'].values
        print(f"使用'label'列作为真实RUL")
    elif 'rul' in data.columns:
        real_rul = data['rul'].values
        print(f"使用'rul'列作为真实RUL")
    else:
        real_rul = np.arange(len(features), 0, -1)
        print(f"警告: 未找到RUL标签，使用递减序列")
    
    # 获取放电容量数据（作为观测值）
    if '放电容量(Ah)' in data.columns:
        capacities = data['放电容量(Ah)'].values
        print(f"使用'放电容量(Ah)'列作为观测值")
    else:
        print(f"错误: 未找到'放电容量(Ah)'列，粒子滤波需要容量观测数据")
        return
    
    # 使用训练时的归一化参数对特征进行归一化
    print("正在进行特征归一化...")
    features_scaled = scaler.transform(features)
    print(f"归一化后的特征取值范围: [{features_scaled.min():.6f}, {features_scaled.max():.6f}]")
    
    # 创建特征索引字典
    feature_indices = {}
    for i, (chinese_name, english_name) in enumerate(feature_mapping.items()):
        feature_indices[chinese_name] = i
    
    print(f"找到特征索引: {feature_indices}")
    
    # 创建容量预测特征索引字典  
    capacity_feature_indices = {}
    for i, (chinese_name, english_name) in enumerate(feature_mapping.items()):
        if chinese_name in feature_selection_info['capacity_feature_mapping']:
            capacity_feature_indices[chinese_name] = i
    
    print(f"找到容量预测特征索引: {capacity_feature_indices}")
    
    # 提取模型参数
    with torch.no_grad():
        model_params = {
            'a': model.a.item(),
            'b': model.b.item(),
            'c': model.c.item(),
            'd': model.d.item(),
            'sigma_B': model.sigma_B.item(),
            'end_th': model.end_th.item()
        }
        initial_health = model.initial_health.item()
    
    print(f"维纳过程参数: {model_params}")
    print(f"初始健康值: {initial_health}")
    
    # 初始化结果存储
    predicted_states = []
    predicted_ruls = []
    cnn_states = []
    prediction_details = []
    
    # 添加约束修正相关的存储
    life_history = []  # 记录每步的总寿命预测 (cycle_i + RUL_i)
    corrected_ruls = []  # 修正后的RUL预测 RUL_{i+1}(拔) - 简单平均
    averaged_ruls = []  # 平均RUL预测 (RUL_{i+1} + RUL_{i+1}(拔)) / 2
    windowed_ruls = []  # 滑动窗口修正RUL预测
    robust_windowed_ruls = []  # 高级滑动窗口修正RUL预测
    
    # 检查是否有参数方差结果，决定使用哪种粒子滤波器
    if hasattr(args, 'variance_results') and args.variance_results is not None:
        # 使用不确定性感知粒子滤波器
        from utils import UncertaintyAwareParticleFilter
        pf = UncertaintyAwareParticleFilter(
            num_particles=args.num_particles,
            initial_state_mean=initial_health,
            initial_state_std=args.initial_state_std,
            process_noise_std=args.process_noise_std,
            observation_noise_std=args.observation_noise_std,
            model_params=model_params,
            variance_results=args.variance_results,
            capacity_predictor=model.capacity_predictor,
            feature_indices=feature_indices,
            device=device,
            args=args
        )
        print("使用不确定性感知粒子滤波器 (参数会随cycles波动)")
    else:
        # 使用普通粒子滤波器
        pf = ParticleFilter(
            num_particles=args.num_particles,
            initial_state_mean=initial_health,
            initial_state_std=args.initial_state_std,
            process_noise_std=args.process_noise_std,
            observation_noise_std=args.observation_noise_std,
            model_params=model_params,
            capacity_predictor=model.capacity_predictor,
            feature_indices=feature_indices,
            device=device,
            args=args
        )
        print("使用普通粒子滤波器 (参数固定)")
    
    print("开始间隔性预测...")
    
    # 对每个时间步进行预测
    for i in range(len(cycles)):
        print(f"\n=== 时间步 {i+1}/{len(cycles)}: Cycle {cycles[i]} ===")
        
        # 判断是否需要Mamba重置
        should_reset_mamba, reset_reason = should_reset_mamba_smart(cycles[i], i, cycles, args.mamba_reset_interval)
        
        if should_reset_mamba:
            print(f">>> Mamba重置点：第{i+1}步 <<<")
            # 使用Mamba重新计算当前时间步的健康状态
            with torch.no_grad():
                # 准备当前时间步的特征
                current_features = torch.FloatTensor(features_scaled[i]).unsqueeze(0).to(device)
                current_cycle = torch.FloatTensor([cycles[i]]).unsqueeze(0).to(device)
                
                # 通过CNN计算当前健康状态 h_i
                current_health_indicator, _ = model(current_features, current_cycle, feature_indices)
                h_i = current_health_indicator.item()
                
                print(f"CNN计算的 h_{i}: {h_i:.6f}")
                cnn_states.append(h_i)
                
                # 重置粒子滤波器的状态
                pf.particles = np.random.normal(h_i, args.initial_state_std, args.num_particles)
                pf.weights = np.ones(args.num_particles) / args.num_particles
                print(f"粒子滤波器已重置，粒子围绕CNN状态分布")
        else:
            print(f">>> 粒子滤波预测点：第{i+1}步 <<<")
            # 使用粒子滤波进行状态预测和更新
            if i > 0:
                # 进行预测和更新
                pf.predict_and_update(
                    observation=capacities[i],
                    features=features_scaled[i],
                    prev_cycle=cycles[i-1],
                    current_cycle=cycles[i]
                )
                
                # 获取粒子滤波的状态估计
                h_i = pf.get_state_estimate()
                state_variance = pf.get_state_variance()
                
                print(f"粒子滤波估计的 h_{i}: {h_i:.6f} (方差: {state_variance:.6f})")
                
                # 记录为非CNN状态
                cnn_states.append(h_i)
                
                # 计算有效粒子数
                effective_particles = 1.0 / np.sum(pf.weights**2)
                print(f"有效粒子数: {effective_particles:.0f}")

                # 显示当前时间步的参数值
                if hasattr(pf, 'parameter_history') and pf.parameter_history:
                    current_params = pf.parameter_history[-1]
                    if 'a_samples' in current_params:
                        # 计算加权平均参数值
                        a_current = np.average(current_params['a_samples'], weights=pf.weights)
                        b_current = np.average(current_params['b_samples'], weights=pf.weights)
                        c_current = np.average(current_params['c_samples'], weights=pf.weights)
                        d_current = np.average(current_params['d_samples'], weights=pf.weights)

                        print(f"当前参数值 (加权平均):")
                        print(f"  a = {a_current:.8f}")
                        print(f"  b = {b_current:.8f}")
                        print(f"  c = {c_current:.8f}")
                        print(f"  d = {d_current:.8f}")

                        # 显示参数的变化范围
                        a_std = np.sqrt(np.average((current_params['a_samples'] - a_current)**2, weights=pf.weights))
                        b_std = np.sqrt(np.average((current_params['b_samples'] - b_current)**2, weights=pf.weights))
                        c_std = np.sqrt(np.average((current_params['c_samples'] - c_current)**2, weights=pf.weights))
                        d_std = np.sqrt(np.average((current_params['d_samples'] - d_current)**2, weights=pf.weights))

                        print(f"参数不确定性 (标准差):")
                        print(f"  σ_a = {a_std:.8f}")
                        print(f"  σ_b = {b_std:.8f}")
                        print(f"  σ_c = {c_std:.8f}")
                        print(f"  σ_d = {d_std:.8f}")
                else:
                    # 如果没有参数历史，显示基础模型参数
                    print(f"基础模型参数:")
                    print(f"  a = {model_params['a']:.8f}")
                    print(f"  b = {model_params['b']:.8f}")
                    print(f"  c = {model_params['c']:.8f}")
                    print(f"  d = {model_params['d']:.8f}")
            else:
                # 第一步，必须使用CNN
                with torch.no_grad():
                    current_features = torch.FloatTensor(features_scaled[i]).unsqueeze(0).to(device)
                    current_cycle = torch.FloatTensor([cycles[i]]).unsqueeze(0).to(device)
                    current_health_indicator, _ = model(current_features, current_cycle, feature_indices)
                    h_i = current_health_indicator.item()
                    
                    print(f"初始CNN计算的 h_{i}: {h_i:.6f}")
                    cnn_states.append(h_i)
                    
                    # 初始化粒子滤波器
                    pf.particles = np.random.normal(h_i, args.initial_state_std, args.num_particles)
                    pf.weights = np.ones(args.num_particles) / args.num_particles
        
        # 计算当前时间步的RUL（使用当前健康状态和加权平均参数）
        # 检查是否有当前时间步的参数采样
        if (hasattr(pf, 'parameter_history') and pf.parameter_history and
            'a_samples' in pf.parameter_history[-1]):
            # 使用加权平均的参数值
            current_params = pf.parameter_history[-1]
            a_current = np.average(current_params['a_samples'], weights=pf.weights)
            b_current = np.average(current_params['b_samples'], weights=pf.weights)
            c_current = np.average(current_params['c_samples'], weights=pf.weights)
            d_current = np.average(current_params['d_samples'], weights=pf.weights)

            current_rul = calculate_rul_from_state(
                h_i, cycles[i], model_params['end_th'],
                a_current, b_current, c_current, d_current, args
            )
            print(f"RUL计算使用加权平均参数: a={a_current:.8f}, b={b_current:.8f}, c={c_current:.8f}, d={d_current:.8f}")
        else:
            # 使用基础模型参数
            current_rul = calculate_rul_from_state(
                h_i, cycles[i], model_params['end_th'],
                model_params['a'], model_params['b'], model_params['c'], model_params['d'], args
            )
            print(f"RUL计算使用基础模型参数")
        
        # 存储结果
        predicted_states.append(h_i)
        predicted_ruls.append(current_rul)
        
        # 计算和存储总寿命预测
        current_life = cycles[i] + current_rul
        life_history.append(current_life)
        
        # 计算约束修正的RUL（除了第一步）
        if i > 0:
            # 计算历史总寿命的平均值
            mean_life = np.mean(life_history[:-1])  # 不包括当前步骤，使用前面步骤的均值
            
            # 计算修正的RUL: RUL_{i}(拔) = mean_life - cycle_i
            corrected_rul = mean_life - cycles[i]
            corrected_rul = max(corrected_rul, 0)  # 确保RUL不为负值
            corrected_ruls.append(corrected_rul)
            
            # 计算平均RUL: (原始RUL + 修正RUL) / 2
            averaged_rul = (current_rul + corrected_rul) / 2
            averaged_ruls.append(averaged_rul)
            
            print(f"总寿命预测: {current_life:.2f}, 历史均值: {mean_life:.2f}")
            print(f"修正RUL: {corrected_rul:.2f}, 平均RUL: {averaged_rul:.2f}")
        else:
            # 第一步没有修正值
            corrected_ruls.append(None)
            averaged_ruls.append(None)
            print(f"总寿命预测: {current_life:.2f} (第一步，无修正)")
        
        # 记录详细信息
        detail_info = {
            'cycle': cycles[i],
            'health_state': h_i,
            'predicted_rul': current_rul,
            'true_rul': real_rul[i],
            'observed_capacity': capacities[i],
            'rul_error': current_rul - real_rul[i],
            'rul_error_abs': abs(current_rul - real_rul[i]),
            'rul_error_relative': abs(current_rul - real_rul[i]) / max(real_rul[i], 1) * 100,
            'is_mamba_reset': should_reset_mamba,
            'prediction_method': 'Mamba' if should_reset_mamba or i == 0 else 'ParticleFilter',
            'total_life_predicted': current_life,
            'corrected_rul': corrected_ruls[-1],
            'averaged_rul': averaged_ruls[-1],
            'reset_reason': reset_reason,
        }
        
        # 添加粒子滤波特有信息
        if not should_reset_mamba and i > 0:
            detail_info.update({
                'state_variance': pf.get_state_variance(),
                'effective_particles': 1.0 / np.sum(pf.weights**2),
            })
        
        prediction_details.append(detail_info)
        
        print(f"健康状态 h_{i}: {h_i:.6f}")
        print(f"预测RUL: {current_rul:.2f}, 真实RUL: {real_rul[i]:.2f}, 误差: {current_rul - real_rul[i]:+.2f}")
        print(f"预测方法: {'Mamba重置' if should_reset_mamba or i == 0 else '粒子滤波'}")
    
    # 转换为numpy数组
    predicted_states = np.array(predicted_states)
    predicted_ruls = np.array(predicted_ruls)
    cnn_states = np.array(cnn_states)
    life_history = np.array(life_history)
    
    # 处理修正RUL和平均RUL数组（去除None值）
    corrected_ruls_array = np.array([x if x is not None else np.nan for x in corrected_ruls])
    averaged_ruls_array = np.array([x if x is not None else np.nan for x in averaged_ruls])
    
    # 创建结果DataFrame
    results_df = pd.DataFrame({
        'cycle': cycles,
        'health_indicators': cnn_states,
        'predicted_RUL': predicted_ruls,
        'real_RUL': real_rul,
        'observed_capacity': capacities,
        'total_life_predicted': life_history,
        'corrected_RUL': corrected_ruls_array,
        'averaged_RUL': averaged_ruls_array
    })
    
    # 使用配置化的输出路径和文件名
    output_file = os.path.join(args.experiment_results_dir, 'data_outputs', 'robust_interval_cnn_particle_filter_results.xlsx')
    results_df.to_excel(output_file, index=False)
    
    print(f"\n间隔性Mamba重置粒子滤波结果已保存至: {output_file}")
    print(f"结果统计:")
    print(f"  数据点数量: {len(results_df)}")
    print(f"  Mamba重置间隔: {args.mamba_reset_interval}步")
    print(f"  Mamba重置次数: {len([d for d in prediction_details if d['is_mamba_reset']]) + 1}")
    print(f"  粒子滤波预测次数: {len([d for d in prediction_details if not d['is_mamba_reset'] and d['prediction_method'] == 'ParticleFilter'])}")
    print(f"  Cycle范围: {results_df['cycle'].min():.0f} - {results_df['cycle'].max():.0f}")
    print(f"  健康指标范围: {results_df['health_indicators'].min():.6f} - {results_df['health_indicators'].max():.6f}")
    print(f"  预测RUL范围: {results_df['predicted_RUL'].min():.2f} - {results_df['predicted_RUL'].max():.2f}")
    print(f"  真实RUL范围: {results_df['real_RUL'].min():.2f} - {results_df['real_RUL'].max():.2f}")
    
    # 计算原始预测性能指标
    mae = mean_absolute_error(real_rul, predicted_ruls)
    mse = mean_squared_error(real_rul, predicted_ruls)
    rmse = np.sqrt(mse)
    r2 = r2_score(real_rul, predicted_ruls)
    acc = accuracy(real_rul, predicted_ruls)
    sc = score(real_rul, predicted_ruls)
    print(f"\n间隔性Mamba重置粒子滤波RUL预测性能:")
    print(f"1. 原始预测:")
    print(f"  平均绝对误差 (MAE): {mae:.4f}")
    print(f"  均方误差 (MSE): {mse:.4f}")
    print(f"  均方根误差 (RMSE): {rmse:.4f}")
    print(f"  决定系数 (R^2): {r2:.4f}")
    print(f"  准确率 (Accuracy): {acc:.4f}%")
    print(f"  Score指标: {sc:.4f}")
    
    # 计算约束修正RUL的性能指标（从第二步开始）
    if len(corrected_ruls) > 1:
        # 去除第一个None值和任何NaN值
        valid_indices = ~np.isnan(corrected_ruls_array[1:])
        if valid_indices.sum() > 0:
            corrected_mae = mean_absolute_error(real_rul[1:][valid_indices], corrected_ruls_array[1:][valid_indices])
            corrected_mse = mean_squared_error(real_rul[1:][valid_indices], corrected_ruls_array[1:][valid_indices])
            corrected_rmse = np.sqrt(corrected_mse)
            corrected_r2 = r2_score(real_rul[1:][valid_indices], corrected_ruls_array[1:][valid_indices])
            corrected_acc = accuracy(real_rul[1:][valid_indices], corrected_ruls_array[1:][valid_indices])
            corrected_sc = score(real_rul[1:][valid_indices], corrected_ruls_array[1:][valid_indices])
            
            print(f"\n2. 约束修正RUL预测 (RUL_拔):")
            print(f"  平均绝对误差 (MAE): {corrected_mae:.4f}")
            print(f"  均方误差 (MSE): {corrected_mse:.4f}")
            print(f"  均方根误差 (RMSE): {corrected_rmse:.4f}")
            print(f"  决定系数 (R^2): {corrected_r2:.4f}")
            print(f"  准确率 (Accuracy): {corrected_acc:.4f}%")
            print(f"  Score指标: {corrected_sc:.4f}")
        else:
            corrected_mae = corrected_mse = corrected_rmse = corrected_r2 = corrected_acc = corrected_sc = np.nan
            print(f"\n2. 约束修正RUL预测: 无有效数据")
    
    # 计算平均RUL的性能指标（从第二步开始）
    if len(averaged_ruls) > 1:
        # 去除第一个None值和任何NaN值
        valid_indices = ~np.isnan(averaged_ruls_array[1:])
        if valid_indices.sum() > 0:
            averaged_mae = mean_absolute_error(real_rul[1:][valid_indices], averaged_ruls_array[1:][valid_indices])
            averaged_mse = mean_squared_error(real_rul[1:][valid_indices], averaged_ruls_array[1:][valid_indices])
            averaged_rmse = np.sqrt(averaged_mse)
            averaged_r2 = r2_score(real_rul[1:][valid_indices], averaged_ruls_array[1:][valid_indices])
            averaged_acc = accuracy(real_rul[1:][valid_indices], averaged_ruls_array[1:][valid_indices])
            averaged_sc = score(real_rul[1:][valid_indices], averaged_ruls_array[1:][valid_indices])
            
            print(f"\n3. 平均RUL预测 ((原始+修正)/2):")
            print(f"  平均绝对误差 (MAE): {averaged_mae:.4f}")
            print(f"  均方误差 (MSE): {averaged_mse:.4f}")
            print(f"  均方根误差 (RMSE): {averaged_rmse:.4f}")
            print(f"  决定系数 (R^2): {averaged_r2:.4f}")
            print(f"  准确率 (Accuracy): {averaged_acc:.4f}%")
            print(f"  Score指标: {averaged_sc:.4f}")
        else:
            averaged_mae = averaged_mse = averaged_rmse = averaged_r2 = averaged_acc = averaged_sc = np.nan
            print(f"\n3. 平均RUL预测: 无有效数据")
    
    # 可视化结果
    # 1. 绘制健康指标随循环次数的变化，区分CNN和粒子滤波预测点
    plt.figure(figsize=(15, 8))
    
    # 分离Mamba和粒子滤波的预测点
    mamba_indices = [i for i, d in enumerate(prediction_details) if d['is_mamba_reset'] or i == 0]
    pf_indices = [i for i, d in enumerate(prediction_details) if not (d['is_mamba_reset'] or i == 0)]
    
    # 绘制Mamba预测点
    if mamba_indices:
        plt.scatter(cycles[mamba_indices], cnn_states[mamba_indices], 
                   color='red', s=60, marker='o', label='Mamba重置点', zorder=3)
    
    # 绘制粒子滤波预测点
    if pf_indices:
        plt.scatter(cycles[pf_indices], cnn_states[pf_indices], 
                   color='blue', s=40, marker='x', label='粒子滤波预测点', zorder=3)
    
    # 绘制连接线
    plt.plot(cycles, cnn_states, 'g-', linewidth=2, alpha=0.7, label='健康指标演化', zorder=2)
    
    # 添加失效阈值线
    failure_threshold = model_params['end_th']
    plt.axhline(y=failure_threshold, color='red', linestyle='--', linewidth=2, 
               label=f'失效阈值 = {failure_threshold:.4f}')
    
    # 添加Mamba重置间隔的垂直线
    for reset_idx in mamba_indices[1:]:  # 跳过第一个点
        plt.axvline(x=cycles[reset_idx], color='orange', linestyle=':', alpha=0.5)
    
    plt.xlabel('循环次数')
    plt.ylabel('健康指标')
    plt.title(f'间隔性Mamba重置的健康指标演化 (间隔={args.mamba_reset_interval}步)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存健康指标图像
    health_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'robust_interval_cnn_health_indicators.{args.figure_format}')
    plt.savefig(health_plot_file, dpi=args.figure_dpi)
    plt.close()
    print(f"健康指标图已保存至: {health_plot_file}")
    
    # 2. 分别绘制三张RUL预测对比图
    
    # 图2.1: 原始间隔性CNN预测 vs 真实值
    plt.figure(figsize=(12, 8))
    plt.plot(cycles, real_rul, 'b-o', label='真实RUL', markersize=4, alpha=0.8, linewidth=2)
    plt.plot(cycles, predicted_ruls, 'r-x', label='原始间隔Mamba预测RUL', markersize=4, alpha=0.7)
    
    # 标记Mamba重置点
    if mamba_indices:
        plt.scatter(cycles[mamba_indices], predicted_ruls[mamba_indices], 
                   color='red', s=80, marker='s', label='Mamba重置点', zorder=3, alpha=0.8)
    
    plt.xlabel('循环次数')
    plt.ylabel('剩余使用寿命 (cycles)')
    plt.title(f'原始间隔性Mamba重置RUL预测对比（间隔={args.mamba_reset_interval}步）')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 添加性能指标文本
    plt.text(0.02, 0.98, f'原始预测性能:\nMAE: {mae:.4f}\nRMSE: {rmse:.4f}\nR²: {r2:.4f}\nMamba重置间隔: {args.mamba_reset_interval}步\nAccuracy: {acc:.4f}%', 
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # 保存原始预测图像
    original_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'robust_interval_cnn_original_rul.{args.figure_format}')
    plt.savefig(original_plot_file, dpi=args.figure_dpi)
    plt.close()
    print(f"原始间隔CNN预测图已保存至: {original_plot_file}")
    
    # 图2.2: 约束修正RUL预测 vs 真实值
    if len(corrected_ruls) > 1:
        valid_indices = ~np.isnan(corrected_ruls_array)
        if valid_indices.sum() > 1:
            plt.figure(figsize=(12, 8))
            plt.plot(cycles, real_rul, 'b-o', label='真实RUL', markersize=4, alpha=0.8, linewidth=2)
            plt.plot(cycles[valid_indices], corrected_ruls_array[valid_indices], 
                    'g-s', label='约束修正RUL (RUL_拔)', markersize=4, alpha=0.7)
            
            # 标记Mamba重置点对应的修正值
            mamba_corrected_indices = [i for i in mamba_indices if i < len(corrected_ruls_array) and not np.isnan(corrected_ruls_array[i])]
            if mamba_corrected_indices:
                plt.scatter(cycles[mamba_corrected_indices], corrected_ruls_array[mamba_corrected_indices], 
                           color='red', s=80, marker='s', label='Mamba重置点', zorder=3, alpha=0.8)
            
            plt.xlabel('循环次数')
            plt.ylabel('剩余使用寿命 (cycles)')
            plt.title(f'约束修正RUL预测对比（间隔={args.mamba_reset_interval}步）')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # 添加性能指标文本
            plt.text(0.02, 0.98, f'约束修正预测性能:\nMAE: {corrected_mae:.4f}\nRMSE: {corrected_rmse:.4f}\nR²: {corrected_r2:.4f}\nMamba重置间隔: {args.mamba_reset_interval}步\nAccuracy: {corrected_acc:.4f}%', 
                     transform=plt.gca().transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
            
            # 保存修正预测图像
            corrected_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'robust_interval_cnn_corrected_rul.{args.figure_format}')
            plt.savefig(corrected_plot_file, dpi=args.figure_dpi)
            plt.close()
            print(f"约束修正间隔CNN预测图已保存至: {corrected_plot_file}")
    
    # 图2.3: 平均RUL预测 vs 真实值
    if len(averaged_ruls) > 1:
        valid_indices_avg = ~np.isnan(averaged_ruls_array)
        if valid_indices_avg.sum() > 1:
            plt.figure(figsize=(12, 8))
            plt.plot(cycles, real_rul, 'b-o', label='真实RUL', markersize=4, alpha=0.8, linewidth=2)
            plt.plot(cycles[valid_indices_avg], averaged_ruls_array[valid_indices_avg], 
                    'm-^', label='平均RUL ((原始+修正)/2)', markersize=4, alpha=0.7)
            
            # 标记Mamba重置点对应的平均值
            mamba_averaged_indices = [i for i in mamba_indices if i < len(averaged_ruls_array) and not np.isnan(averaged_ruls_array[i])]
            if mamba_averaged_indices:
                plt.scatter(cycles[mamba_averaged_indices], averaged_ruls_array[mamba_averaged_indices], 
                           color='red', s=80, marker='s', label='Mamba重置点', zorder=3, alpha=0.8)
            
            plt.xlabel('循环次数')
            plt.ylabel('剩余使用寿命 (cycles)')
            plt.title(f'平均RUL预测对比（间隔={args.mamba_reset_interval}步）')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # 添加性能指标文本
            plt.text(0.02, 0.98, f'平均预测性能:\nMAE: {averaged_mae:.4f}\nRMSE: {averaged_rmse:.4f}\nR²: {averaged_r2:.4f}\nMamba重置间隔: {args.mamba_reset_interval}步\nAccuracy: {averaged_acc:.4f}%', 
                     transform=plt.gca().transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='plum', alpha=0.8))
            
            # 保存平均预测图像
            averaged_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'robust_interval_cnn_averaged_rul.{args.figure_format}')
            plt.savefig(averaged_plot_file, dpi=args.figure_dpi)
            plt.close()
            print(f"平均间隔CNN预测图已保存至: {averaged_plot_file}")
    
    # 3. 绘制RUL预测散点图
    plt.figure(figsize=(10, 8))
    plt.scatter(real_rul, predicted_ruls, alpha=0.6, s=30)
    # 绘制对角线
    min_rul = min(real_rul.min(), predicted_ruls.min())
    max_rul = max(real_rul.max(), predicted_ruls.max())
    plt.plot([min_rul, max_rul], [min_rul, max_rul], 'r--', alpha=0.8, label='理想预测线')
    plt.xlabel('真实RUL')
    plt.ylabel('预测RUL')
    plt.title(f'间隔性Mamba重置RUL预测散点图 (间隔={args.mamba_reset_interval}步)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.text(0.05, 0.95, f'R^2 = {r2:.4f}', transform=plt.gca().transAxes, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    plt.tight_layout()
    
    # 保存散点图
    scatter_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'robust_interval_cnn_rul_scatter.{args.figure_format}')
    plt.savefig(scatter_plot_file, dpi=args.figure_dpi)
    plt.close()
    print(f"RUL预测散点图已保存至: {scatter_plot_file}")
    
    # 4. 绘制三种方法的误差曲线图
    plt.figure(figsize=(15, 10))
    
    # 计算误差 (预测值 - 真实值)
    original_errors = predicted_ruls - real_rul
    
    # 原始预测误差
    plt.subplot(3, 1, 1)
    plt.plot(cycles, original_errors, 'r-o', label='原始预测误差', markersize=3, alpha=0.7)
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    plt.ylabel('误差 (cycles)')
    plt.title('原始间隔性Mamba重置预测误差曲线')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # 标记Mamba重置点
    if mamba_indices:
        plt.scatter(cycles[mamba_indices], original_errors[mamba_indices], 
                   color='red', s=60, marker='s', alpha=0.8, zorder=3)
    
    # 添加统计信息
    plt.text(0.02, 0.95, f'MAE: {mae:.4f}\nRMSE: {rmse:.4f}\nAccuracy: {acc:.4f}%', 
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    
    # 约束修正预测误差（从第二步开始）
    plt.subplot(3, 1, 2)
    if len(corrected_ruls) > 1:
        valid_indices = ~np.isnan(corrected_ruls_array)
        if valid_indices.sum() > 1:
            corrected_errors = corrected_ruls_array - real_rul
            plt.plot(cycles[valid_indices], corrected_errors[valid_indices], 
                    'g-s', label='约束修正预测误差', markersize=3, alpha=0.7)
            plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            
            # 标记Mamba重置点对应的修正误差
            mamba_corrected_indices = [i for i in mamba_indices if i < len(corrected_ruls_array) and not np.isnan(corrected_ruls_array[i])]
            if mamba_corrected_indices:
                plt.scatter(cycles[mamba_corrected_indices], corrected_errors[mamba_corrected_indices], 
                           color='red', s=60, marker='s', alpha=0.8, zorder=3)
            
            # 添加统计信息
            plt.text(0.02, 0.95, f'MAE: {corrected_mae:.4f}\nRMSE: {corrected_rmse:.4f}\nAccuracy: {corrected_acc:.4f}%', 
                     transform=plt.gca().transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    else:
        plt.text(0.5, 0.5, '无约束修正数据', transform=plt.gca().transAxes, 
                ha='center', va='center', fontsize=12)
    
    plt.ylabel('误差 (cycles)')
    plt.title('约束修正RUL预测误差曲线')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # 平均预测误差（从第二步开始）
    plt.subplot(3, 1, 3)
    if len(averaged_ruls) > 1:
        valid_indices_avg = ~np.isnan(averaged_ruls_array)
        if valid_indices_avg.sum() > 1:
            averaged_errors = averaged_ruls_array - real_rul
            plt.plot(cycles[valid_indices_avg], averaged_errors[valid_indices_avg], 
                    'm-^', label='平均预测误差', markersize=3, alpha=0.7)
            plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            
            # 标记Mamba重置点对应的平均误差
            mamba_averaged_indices = [i for i in mamba_indices if i < len(averaged_ruls_array) and not np.isnan(averaged_ruls_array[i])]
            if mamba_averaged_indices:
                plt.scatter(cycles[mamba_averaged_indices], averaged_errors[mamba_averaged_indices], 
                           color='red', s=60, marker='s', alpha=0.8, zorder=3)
            
            # 添加统计信息
            plt.text(0.02, 0.95, f'MAE: {averaged_mae:.4f}\nRMSE: {averaged_rmse:.4f}\nAccuracy: {averaged_acc:.4f}%', 
                     transform=plt.gca().transAxes, verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='plum', alpha=0.7))
    else:
        plt.text(0.5, 0.5, '无平均预测数据', transform=plt.gca().transAxes, 
                ha='center', va='center', fontsize=12)
    
    plt.xlabel('循环次数')
    plt.ylabel('误差 (cycles)')
    plt.title('平均RUL预测误差曲线')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    
    # 保存误差曲线图
    error_plot_file = os.path.join(args.experiment_results_dir, 'visualizations', f'robust_interval_cnn_error_curves.{args.figure_format}')
    plt.savefig(error_plot_file, dpi=args.figure_dpi)
    plt.close()
    print(f"三种方法误差曲线图已保存至: {error_plot_file}")
    
    # 保存详细预测信息
    detailed_results_df = pd.DataFrame(prediction_details)
    detailed_excel_file = os.path.join(args.experiment_results_dir, 'data_outputs', 'robust_interval_cnn_detailed_results.xlsx')
    detailed_results_df.to_excel(detailed_excel_file, index=False)
    print(f"详细预测结果已保存至: {detailed_excel_file}")
    
    return results_df



if __name__ == "__main__":
    try:
        # 获取超参数配置
        args = get_args()

        # 尝试加载参数方差结果
        try:
            variance_file = os.path.join(args.experiment_results_dir, 'parameters', 'parameter_variance_analysis.xlsx')
            if os.path.exists(variance_file):
                print(f"找到参数方差分析文件: {variance_file}")

                # 读取参数方差分析结果
                variance_df = pd.read_excel(variance_file, sheet_name='Parameter_Variance')

                # 构建variance_results字典
                variance_results = {}
                for _, row in variance_df.iterrows():
                    param = row['Parameter']
                    variance_results[f'{param}_mean'] = row['Mean']
                    variance_results[f'{param}_variance'] = row['Variance']
                    variance_results[f'{param}_std'] = row['Standard_Deviation']
                    variance_results[f'{param}_ci_lower'] = row['CI_Lower_95%']
                    variance_results[f'{param}_ci_upper'] = row['CI_Upper_95%']

                # 尝试读取协方差矩阵
                try:
                    cov_df = pd.read_excel(variance_file, sheet_name='Covariance_Matrix', index_col=0)
                    variance_results['covariance_matrix'] = cov_df.values
                    print("成功加载协方差矩阵")
                except:
                    # 如果没有协方差矩阵，使用对角矩阵
                    stds = [variance_results[f'{p}_std'] for p in ['a', 'b', 'c', 'd']]
                    variance_results['covariance_matrix'] = np.diag([s**2 for s in stds])
                    print("使用对角协方差矩阵")

                # 将variance_results添加到args中
                args.variance_results = variance_results

                print("成功加载参数不确定性信息:")
                print(f"  a: 均值={variance_results['a_mean']:.6f}, 标准差={variance_results['a_std']:.6f}")
                print(f"  b: 均值={variance_results['b_mean']:.6f}, 标准差={variance_results['b_std']:.6f}")
                print(f"  c: 均值={variance_results['c_mean']:.6f}, 标准差={variance_results['c_std']:.6f}")
                print(f"  d: 均值={variance_results['d_mean']:.6f}, 标准差={variance_results['d_std']:.6f}")

            else:
                print(f"未找到参数方差分析文件: {variance_file}")
                print("将使用普通粒子滤波器（参数固定）")
                args.variance_results = None

        except Exception as e:
            print(f"加载参数方差结果时出错: {e}")
            print("将使用普通粒子滤波器（参数固定）")
            args.variance_results = None

        # 打印超参数配置
        print_args(args)

        # 测试智能重置逻辑
        test_smart_reset_logic()

        # 进行间隔性Mamba重置的粒子滤波预测
        results = particle_filter_prediction_with_interval_mamba_reset(args)
        print("\n=== 智能间隔性Mamba重置粒子滤波预测完成 ===")

    except Exception as e:
        print(f"粒子滤波预测过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

def uncertainty_aware_particle_filter_prediction(model, features_scaled, cycles, capacities,
                                                variance_results, feature_indices, device, args):
    """
    使用不确定性感知的粒子滤波器进行预测
    在状态空间方程中加入a、b、c、d随cycles的波动以量化不确定性

    参数:
    model: 训练好的模型
    features_scaled: 归一化后的特征
    cycles: 循环次数
    capacities: 容量数据
    variance_results: 参数方差分析结果
    feature_indices: 特征索引
    device: 计算设备
    args: 参数配置

    返回:
    prediction_results: 预测结果字典
    """
    print("\n=== 开始不确定性感知粒子滤波预测 ===")

    # 导入不确定性感知粒子滤波器
    from utils import UncertaintyAwareParticleFilter

    model.eval()

    # 获取模型参数
    with torch.no_grad():
        initial_health = model.initial_health.item()
        model_params = {
            'a': model.a.item(),
            'b': model.b.item(),
            'c': model.c.item(),
            'd': model.d.item(),
            'sigma_B': model.sigma_B.item(),
            'end_th': model.end_th.item()
        }

    print(f"模型参数: {model_params}")
    print(f"初始健康状态: {initial_health}")

    # 初始化不确定性感知粒子滤波器
    pf = UncertaintyAwareParticleFilter(
        num_particles=args.num_particles,
        initial_state_mean=initial_health,
        initial_state_std=args.initial_state_std,
        process_noise_std=args.process_noise_std,
        observation_noise_std=args.observation_noise_std,
        model_params=model_params,
        variance_results=variance_results,
        capacity_predictor=model.capacity_predictor,
        feature_indices=feature_indices,
        device=device,
        args=args
    )

    print("开始不确定性感知预测...")

    # 存储预测结果
    predicted_states = []
    state_variances = []
    parameter_stats_history = []

    # 对每个时间步进行预测
    for i in range(len(cycles)):
        print(f"\n=== 时间步 {i+1}/{len(cycles)}: Cycle {cycles[i]} ===")

        if i == 0:
            # 第一步，使用模型计算初始状态
            with torch.no_grad():
                current_features = torch.FloatTensor(features_scaled[i]).unsqueeze(0).to(device)
                current_cycle = torch.FloatTensor([cycles[i]]).unsqueeze(0).to(device)
                current_health_indicator, _ = model(current_features, current_cycle, feature_indices)
                h_i = current_health_indicator.item()

                print(f"初始模型计算的 h_{i}: {h_i:.6f}")

                # 初始化粒子滤波器
                pf.particles = np.random.normal(h_i, args.initial_state_std, args.num_particles)
                pf.weights = np.ones(args.num_particles) / args.num_particles

                predicted_states.append(h_i)
                state_variances.append(args.initial_state_std**2)
                parameter_stats_history.append(None)  # 第一步没有参数统计
        else:
            # 使用不确定性感知粒子滤波进行预测和更新
            pf.predict_and_update(
                observation=capacities[i],
                features=features_scaled[i],
                prev_cycle=cycles[i-1],
                current_cycle=cycles[i]
            )

            # 获取状态估计和方差
            h_i = pf.get_state_estimate()
            state_variance = pf.get_state_variance()

            print(f"粒子滤波估计的 h_{i}: {h_i:.6f} (方差: {state_variance:.6f})")

            predicted_states.append(h_i)
            state_variances.append(state_variance)

            # 获取参数统计信息
            param_stats = pf.get_parameter_statistics()
            parameter_stats_history.append(param_stats)

            if param_stats:
                print(f"参数统计:")
                for param_name, stats in param_stats.items():
                    print(f"  {param_name}: 均值={stats['mean']:.6f}, 标准差={stats['std']:.6f}")

            # 显示当前时间步的详细参数值
            if hasattr(pf, 'parameter_history') and pf.parameter_history:
                current_params = pf.parameter_history[-1]
                if 'a_samples' in current_params:
                    # 计算加权平均参数值
                    a_current = np.average(current_params['a_samples'], weights=pf.weights)
                    b_current = np.average(current_params['b_samples'], weights=pf.weights)
                    c_current = np.average(current_params['c_samples'], weights=pf.weights)
                    d_current = np.average(current_params['d_samples'], weights=pf.weights)

                    print(f"当前参数值 (加权平均):")
                    print(f"  a = {a_current:.8f}")
                    print(f"  b = {b_current:.8f}")
                    print(f"  c = {c_current:.8f}")
                    print(f"  d = {d_current:.8f}")

                    # 显示参数的变化范围
                    a_std = np.sqrt(np.average((current_params['a_samples'] - a_current)**2, weights=pf.weights))
                    b_std = np.sqrt(np.average((current_params['b_samples'] - b_current)**2, weights=pf.weights))
                    c_std = np.sqrt(np.average((current_params['c_samples'] - c_current)**2, weights=pf.weights))
                    d_std = np.sqrt(np.average((current_params['d_samples'] - d_current)**2, weights=pf.weights))

                    print(f"参数不确定性 (标准差):")
                    print(f"  σ_a = {a_std:.8f}")
                    print(f"  σ_b = {b_std:.8f}")
                    print(f"  σ_c = {c_std:.8f}")
                    print(f"  σ_d = {d_std:.8f}")

            # 计算有效粒子数
            effective_particles = 1.0 / np.sum(pf.weights**2)
            print(f"有效粒子数: {effective_particles:.0f}")

    # 计算RUL预测
    predicted_ruls = []
    rul_variances = []

    print("\n计算RUL预测...")
    for i, (h_i, cycle) in enumerate(zip(predicted_states, cycles)):
        # 使用当前参数统计计算RUL
        if parameter_stats_history[i] is not None:
            param_stats = parameter_stats_history[i]
            a_mean = param_stats['a']['mean']
            b_mean = param_stats['b']['mean']
            c_mean = param_stats['c']['mean']
            d_mean = param_stats['d']['mean']
        else:
            # 使用模型参数
            a_mean = model_params['a']
            b_mean = model_params['b']
            c_mean = model_params['c']
            d_mean = model_params['d']

        # 计算RUL（简化版本，使用均值参数）
        # 这里可以进一步改进，考虑参数不确定性对RUL的影响
        end_th = model_params['end_th']

        # 计算当前的瞬时速度
        b_abs = -abs(b_mean)
        d_abs = -abs(d_mean)
        current_velocity = a_mean * b_abs * np.exp(b_abs * cycle) + c_mean * d_abs * np.exp(d_abs * cycle)

        # 计算RUL
        epsilon = getattr(args, 'rul_epsilon', 1e-6)
        safe_velocity = min(current_velocity, -epsilon)
        rul = (h_i - end_th) / (-safe_velocity)
        rul = max(0, min(rul, getattr(args, 'rul_max_value', 1000)))

        predicted_ruls.append(rul)

        # RUL方差的简化估计（基于状态方差）
        rul_variance = state_variances[i] / (safe_velocity**2) if safe_velocity != 0 else 0
        rul_variances.append(rul_variance)

    # 整理预测结果
    prediction_results = {
        'cycles': cycles,
        'predicted_states': np.array(predicted_states),
        'state_variances': np.array(state_variances),
        'predicted_ruls': np.array(predicted_ruls),
        'rul_variances': np.array(rul_variances),
        'parameter_stats_history': parameter_stats_history,
        'particle_filter': pf,
        'model_params': model_params,
        'variance_results': variance_results
    }

    print(f"\n不确定性感知粒子滤波预测完成")
    print(f"预测了 {len(cycles)} 个时间步")
    print(f"最终健康状态: {predicted_states[-1]:.6f} ± {np.sqrt(state_variances[-1]):.6f}")
    print(f"最终RUL预测: {predicted_ruls[-1]:.2f} ± {np.sqrt(rul_variances[-1]):.2f}")

    return prediction_results