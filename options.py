import argparse
import os
import torch
import numpy as np

def get_args():
    """
    统一的超参数管理函数
    返回包含所有超参数的args对象
    """
    parser = argparse.ArgumentParser(description='电池剩余寿命预测系统超参数配置')
    
    # ==================== 基础配置 ====================
    parser.add_argument('--seed', type=int, default=427,
                       help='随机种子，确保结果可重现')
    parser.add_argument('--random_state', type=int, default=960,
                       help='数据划分随机种子')
    parser.add_argument('--learning_rate', type=float, default=0.0001,
                       help='学习率')
    parser.add_argument('--device', type=str, default='auto', 
                       help='计算设备 (auto/cuda/cpu)')
    
    # ==================== 数据路径配置 ====================
    parser.add_argument('--train_data_paths', type=str, nargs='*',
                       default=[
                                'data_processing/2C_battery-1_features_labeled.xlsx',
                                'data_processing/2C_battery-2_features_labeled.xlsx',
                                'data_processing/2C_battery-4_features_labeled.xlsx',
                                ],
                       help='训练数据文件路径列表，支持多个数据集')
    parser.add_argument('--train_data_path', type=str,
                       default='data_processing/2C_battery-1_features_labeled.xlsx',
                       help='单个训练数据文件路径（向后兼容）')
    parser.add_argument('--test_data_path', type=str,
                       default='data_processing/2C_battery-5_features_labeled.xlsx',
                       help='测试数据文件路径')
    parser.add_argument('--experiment_results_dir', type=str,
                       default='experiment_results',
                       help='实验结果保存目录')
    parser.add_argument('--scaler_file', type=str,
                       default='experiment_results/parameters/minmax_scaler.pkl',
                       help='归一化器保存文件')
    parser.add_argument('--use_multi_datasets', action='store_true', default=True,
                       help='是否使用多数据集训练模式')
    parser.add_argument('--dataset_names', type=str, nargs='*',
                       default=None,
                       help='数据集名称列表，用于标识不同数据集')

    # ==================== Mamba网络结构配置 ====================
    parser.add_argument('--mamba_d_model', type=int, default=32,
                       help='Mamba模型维度 (D)')
    parser.add_argument('--mamba_n_layer', type=int, default=16,
                       help='Mamba-2 层的数量')
    parser.add_argument('--mamba_d_state', type=int, default=16,
                       help='状态维度 (N)')
    parser.add_argument('--mamba_d_conv', type=int, default=4,
                       help='卷积核大小')
    parser.add_argument('--mamba_expand', type=int, default=2,
                       help='扩展因子 (E)')
    parser.add_argument('--mamba_headdim', type=int, default=16,
                       help='头维度 (P)')
    parser.add_argument('--mamba_chunk_size', type=int, default=16,
                       help='矩阵分块大小 (Q)')
    parser.add_argument('--max_cycle', type=int, default=1000,
                       help='最大循环次数，用于时序位置编码的范围设定')
    parser.add_argument('--health_fc1_dim', type=int, default=32,
                       help='健康偏差预测第一个全连接层维度')
    parser.add_argument('--health_fc2_dim', type=int, default=16,
                       help='健康偏差预测第二个全连接层维度')
    
    # ==================== 容量预测网络配置 ====================
    parser.add_argument('--capacity_embed_dims', type=int, default=64,
                       help='容量预测网络的嵌入维度')
    parser.add_argument('--capacity_ffn_ratio', type=float, default=4.0,
                       help='容量预测网络FFN的隐藏层倍率')
    parser.add_argument('--capacity_kernel_size', type=int, default=3,
                       help='容量预测网络深度卷积核大小')
    parser.add_argument('--capacity_ffn_drop', type=float, default=0.0,
                       help='容量预测网络FFN的Dropout概率(设为0因为已有批归一化)')
    parser.add_argument('--capacity_feature_map_size', type=int, default=4,
                       help='容量预测网络特征图大小(H=W)')
    parser.add_argument('--capacity_num_layers', type=int, default=1,
                       help='容量预测网络ChannelAggregationFFN层数')
    parser.add_argument('--capacity_fc1_dim', type=int, default=32,
                       help='容量预测网络第一个全连接层维度')
    parser.add_argument('--capacity_fc2_dim', type=int, default=16,
                       help='容量预测网络第二个全连接层维度')
    
    # ==================== 双指数维纳过程参数初始化 ====================
    parser.add_argument('--init_end_th', type=float, default=-0.25,
                       help='健康状态最低阈值初始值')
    parser.add_argument('--init_a', type=float, default=0.01,
                       help='双指数过程参数a初始值')
    parser.add_argument('--init_b', type=float, default=-0.005,
                       help='双指数过程参数b初始值(负值)')
    parser.add_argument('--init_c', type=float, default=0.005,
                       help='双指数过程参数c初始值')
    parser.add_argument('--init_d', type=float, default=-0.002,
                       help='双指数过程参数d初始值(负值)')
    parser.add_argument('--init_sigma_B', type=float, default=0.001,
                       help='扩散系数初始值')
    parser.add_argument('--init_initial_health', type=float, default=0.15,
                       help='初始健康值')
    
    # ==================== 参数约束配置 ====================
    parser.add_argument('--min_end_th', type=float, default=-0.3,
                       help='健康阈值最小值')
    parser.add_argument('--max_end_th', type=float, default=0,
                       help='健康阈值最大值')
    parser.add_argument('--min_initial_health', type=float, default=0.1,
                       help='初始健康值最小值')
    parser.add_argument('--max_initial_health', type=float, default=0.2,
                       help='初始健康值最大值')
    
    # ==================== 训练配置 ====================
    parser.add_argument('--num_epochs', type=int, default=400,
                       help='训练轮数')
    parser.add_argument('--weight_decay', type=float, default=1e-3,
                       help='权重衰减')
    parser.add_argument('--wiener_loss_weight', type=float, default=0.5,
                       help='维纳过程损失权重')
    parser.add_argument('--decay_loss_weight', type=float, default=0.05,
                       help='衰减形状正则化损失权重')
    parser.add_argument('--capacity_loss_weight', type=float, default=0.1,
                       help='容量预测损失权重')
    parser.add_argument('--overestimate_weight', type=float, default=0,
                       help='高估惩罚权重（预测大于实际），设为0禁用高估惩罚')
    parser.add_argument('--underestimate_weight', type=float, default=0,
                       help='低估惩罚权重（预测小于实际），设为0禁用低估惩罚')
    parser.add_argument('--test_size', type=float, default=0.3,
                       help='测试集比例')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='批次大小')
    parser.add_argument('--shuffle_train', type=bool, default=True,
                       help='是否打乱训练数据')
    parser.add_argument('--shuffle_test', type=bool, default=False,
                       help='是否打乱测试数据')
    
    # ==================== RUL计算配置 ====================
    parser.add_argument('--rul_epsilon', type=float, default=1e-6,
                       help='RUL计算中防止除零的小值')
    parser.add_argument('--rul_min_value', type=float, default=0,
                       help='RUL最小值')
    parser.add_argument('--rul_max_value', type=float, default=1000,
                       help='RUL最大值')
    
    # ==================== 粒子滤波配置 ====================
    parser.add_argument('--num_particles', type=int, default=1000,
                       help='粒子滤波粒子数量')
    parser.add_argument('--process_noise_std', type=float, default=0.01,
                       help='过程噪声标准差')
    parser.add_argument('--observation_noise_std', type=float, default=0.05,
                       help='观测噪声标准差')
    parser.add_argument('--resampling_threshold', type=float, default=0.5,
                       help='重采样阈值')
    parser.add_argument('--initial_state_std', type=float, default=0.02,
                       help='初始状态分布标准差')
    parser.add_argument('--mamba_reset_interval', type=int, default=6,
                       help='Mamba重置间隔步数，每隔n步重新用Mamba计算健康状态')

    # ==================== 参数不确定性配置 ====================
    parser.add_argument('--hessian_eps', type=float, default=1e-5,
                       help='Hessian矩阵数值计算的步长')
    parser.add_argument('--hessian_regularization', type=float, default=1e-6,
                       help='Hessian矩阵正则化项')
    parser.add_argument('--confidence_level', type=float, default=0.95,
                       help='置信区间水平 (0.95 或 0.99)')
    parser.add_argument('--parameter_cycle_factor', type=float, default=0.1,
                       help='参数随cycles波动的强度因子')
    parser.add_argument('--parameter_cycle_frequency', type=float, default=0.01,
                       help='参数随cycles波动的频率')
    parser.add_argument('--variance_samples', type=int, default=1000,
                       help='参数方差可视化的采样数量')

    # ==================== 异常值过滤修正RUL配置 ====================
    parser.add_argument('--outlier_method', type=str, default='iqr',
                       help='异常值检测方法 (iqr/zscore)')
    parser.add_argument('--outlier_threshold', type=float, default=2,
                       help='异常值检测阈值 (IQR方法使用1.5倍IQR，Z-score方法使用2.0倍标准差)')
    
    # ==================== 可视化配置 ====================
    parser.add_argument('--figure_dpi', type=int, default=300,
                       help='图像保存DPI')
    parser.add_argument('--figure_format', type=str, default='png',
                       help='图像保存格式')
    parser.add_argument('--plot_alpha', type=float, default=0.7,
                       help='图像透明度')
    
    # ==================== 特征选择配置 ====================
    parser.add_argument('--selected_features', type=str, nargs='*', 
                       default=['CCCT', 'CVCT', '恒流放电时间', '恒压充电_频谱熵','恒流充电_频谱熵', '恒流放电_频谱熵','恒压充电_希尔伯特谱能量','恒流充电_希尔伯特谱能量', '恒流放电_希尔伯特谱能量','恒压充电_均方根值','恒流充电_均方根值', '恒流放电_均方根值'],
                       help='用户选择的特征列表，使用中文名称，如：--selected_features CCCT CVCT 恒流放电时间 恒流放电_频谱熵')
    parser.add_argument('--use_all_features', action='store_true', default=True, 
                       help='是否使用所有可用特征（默认）')
    parser.add_argument('--required_capacity_features', type=str, nargs='*',
                       default=['CCCT', 'CVCT', '恒流放电时间','恒压充电_频谱熵','恒压充电_希尔伯特谱能量','恒压充电_均方根值'],
                       help='容量预测必需的特征列表')
    parser.add_argument('--capacity_features', type=str, nargs='*',
                       default=None,
                       help='用户指定的容量预测特征列表，如：--capacity_features CCCT CVCT 恒流放电时间 恒流放电_频谱熵。如果不指定，将使用required_capacity_features')
    parser.add_argument('--use_all_capacity_features', action='store_true', default=False,
                       help='是否使用所有可用特征进行容量预测')
    
    # ==================== 特征映射配置 ====================
    # 定义所有可用特征名称映射 - 与feature.py中实际提取的特征完全匹配
    all_feature_mapping = {
        # 基础时间特征
        'CCCT': 'CCCT',  # 恒流充电时间
        'CVCT': 'CVCT',  # 恒压充电时间
        '恒流放电时间': 'CD_Duration',  # 恒流放电时间
        
        # 统计特征
        '恒流充电电压均值': 'CC_Voltage_Mean',  # 恒流充电电压均值
        '恒压充电电流均值': 'CV_Current_Mean',  # 恒压充电电流均值
        '恒流放电电压均值': 'CD_Voltage_Mean',  # 恒流放电电压均值
        
        # 恒流充电高级特征（基于电压）
        '恒流充电_均方根值': 'CC_Voltage_RMS',  # 恒流充电电压均方根值
        '恒流充电_电压的一阶差分均值': 'CC_Voltage_First_Diff_Mean',  # 恒流充电电压一阶差分均值
        '恒流充电_频谱熵': 'CC_Spectral_Entropy',  # 恒流充电频谱熵
        '恒流充电_小波熵': 'CC_Wavelet_Entropy',  # 恒流充电小波熵
        '恒流充电_希尔伯特谱能量': 'CC_Hilbert_Energy',  # 恒流充电希尔伯特谱能量
        
        # 恒压充电高级特征（基于电流）
        '恒压充电_均方根值': 'CV_RMS',  # 恒压充电电流均方根值
        '恒压充电_一阶差分均值': 'CV_First_Diff_Mean',  # 恒压充电电流一阶差分均值
        '恒压充电_频谱熵': 'CV_Spectral_Entropy',  # 恒压充电频谱熵
        '恒压充电_小波熵': 'CV_Wavelet_Entropy',  # 恒压充电小波熵
        '恒压充电_希尔伯特谱能量': 'CV_Hilbert_Energy',  # 恒压充电希尔伯特谱能量
        
        # 恒流放电高级特征（基于电压）
        '恒流放电_均方根值': 'CD_Voltage_RMS',  # 恒流放电电压均方根值
        '恒流放电_电压的一阶差分均值': 'CD_Voltage_First_Diff_Mean',  # 恒流放电电压一阶差分均值
        '恒流放电_频谱熵': 'CD_Spectral_Entropy',  # 恒流放电电压频谱熵
        '恒流放电_小波熵': 'CD_Wavelet_Entropy',  # 恒流放电电压小波熵
        '恒流放电_希尔伯特谱能量': 'CD_Hilbert_Energy',  # 恒流放电电压希尔伯特谱能量
    }
    
    # 解析参数
    args = parser.parse_args()

    # 处理多数据集配置
    if args.use_multi_datasets:
        # 如果启用多数据集模式，使用train_data_paths
        if len(args.train_data_paths) == 1 and args.train_data_paths[0] == args.train_data_path:
            # 如果只有默认值，提示用户设置多个路径
            print("警告: 启用了多数据集模式但只提供了一个数据集路径")
            print("请使用 --train_data_paths 参数指定多个数据集路径")

        # 设置数据集名称
        if args.dataset_names is None or len(args.dataset_names) != len(args.train_data_paths):
            # 自动生成数据集名称
            args.dataset_names = [f"Dataset_{i+1}" for i in range(len(args.train_data_paths))]
            print(f"自动生成数据集名称: {args.dataset_names}")

        print(f"多数据集训练模式:")
        for i, (path, name) in enumerate(zip(args.train_data_paths, args.dataset_names)):
            print(f"  {name}: {path}")
    else:
        # 单数据集模式，确保向后兼容
        args.train_data_paths = [args.train_data_path]
        args.dataset_names = ["Dataset_1"]

    # 处理特征选择逻辑
    if args.selected_features is not None and len(args.selected_features) > 0:
        # 用户指定了特征
        args.use_all_features = False
        selected_chinese_features = args.selected_features
        print(f"用户选择使用特征: {selected_chinese_features}")
        
        # 验证选择的特征是否有效
        invalid_features = [f for f in selected_chinese_features if f not in all_feature_mapping]
        if invalid_features:
            print(f"警告: 以下特征名称无效: {invalid_features}")
            print(f"可用的特征名称: {list(all_feature_mapping.keys())}")
            selected_chinese_features = [f for f in selected_chinese_features if f in all_feature_mapping]
        
        # 确保容量预测必需的特征包含在选择中
        for required_feature in args.required_capacity_features:
            if required_feature not in selected_chinese_features:
                print(f"自动添加容量预测必需特征: {required_feature}")
                selected_chinese_features.append(required_feature)
        
        # 创建选定特征的映射
        feature_mapping = {chinese: all_feature_mapping[chinese] 
                          for chinese in selected_chinese_features 
                          if chinese in all_feature_mapping}
    else:
        # 使用所有特征
        args.use_all_features = True
        feature_mapping = all_feature_mapping
        print("使用所有可用特征")
    
    # 处理容量预测特征选择逻辑
    if args.use_all_capacity_features:
        # 使用所有可用特征进行容量预测
        capacity_feature_mapping = feature_mapping
        print("容量预测使用所有选定的特征")
    elif args.capacity_features is not None and len(args.capacity_features) > 0:
        # 用户指定了容量预测特征
        selected_capacity_features = args.capacity_features
        print(f"用户选择容量预测特征: {selected_capacity_features}")
        
        # 验证选择的容量预测特征是否有效
        invalid_capacity_features = [f for f in selected_capacity_features if f not in all_feature_mapping]
        if invalid_capacity_features:
            print(f"警告: 以下容量预测特征名称无效: {invalid_capacity_features}")
            selected_capacity_features = [f for f in selected_capacity_features if f in all_feature_mapping]
        
        # 验证选择的容量预测特征是否在主特征列表中
        missing_capacity_features = [f for f in selected_capacity_features if f not in feature_mapping]
        if missing_capacity_features:
            print(f"警告: 以下容量预测特征不在主特征选择中，将自动添加到主特征: {missing_capacity_features}")
            for f in missing_capacity_features:
                if f in all_feature_mapping:
                    feature_mapping[f] = all_feature_mapping[f]
        
        # 创建容量预测特征映射
        capacity_feature_mapping = {chinese: all_feature_mapping[chinese] 
                                  for chinese in selected_capacity_features 
                                  if chinese in all_feature_mapping}
    else:
        # 使用默认的必需特征
        capacity_feature_mapping = {chinese: all_feature_mapping[chinese] 
                                  for chinese in args.required_capacity_features 
                                  if chinese in all_feature_mapping}
        print(f"容量预测使用默认必需特征: {list(capacity_feature_mapping.keys())}")
    
    # 添加特征映射到args
    args.feature_mapping = feature_mapping
    args.all_feature_mapping = all_feature_mapping
    args.capacity_feature_mapping = capacity_feature_mapping
    
    # 自动设置设备
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 创建必要的目录
    create_directories(args)
    
    return args

def create_directories(args):
    """
    根据配置创建必要的目录结构
    """
    # 创建主实验结果文件夹
    if not os.path.exists(args.experiment_results_dir):
        os.makedirs(args.experiment_results_dir)
    
    # 创建子文件夹
    subfolders = ['models', 'visualizations', 'data_outputs', 'parameters', 'feature_analysis']
    for folder in subfolders:
        folder_path = os.path.join(args.experiment_results_dir, folder)
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
    
    print(f"实验结果文件夹结构已创建: {args.experiment_results_dir}")

def print_args(args):
    """
    打印所有超参数配置
    """
    print("=" * 60)
    print("超参数配置:")
    print("=" * 60)
    
    # 按类别打印参数
    categories = {
        '基础配置': ['seed', 'device'],
        '数据路径': ['train_data_path', 'test_data_path', 'experiment_results_dir', 
                   'scaler_file'],
        '数据处理': ['test_size', 'random_state', 'batch_size', 'shuffle_train', 'shuffle_test'],
        'Mamba网络结构': ['mamba_d_model', 'mamba_n_layer', 'mamba_d_state', 'mamba_d_conv',
                       'mamba_expand', 'mamba_headdim', 'mamba_chunk_size', 'health_fc1_dim', 'health_fc2_dim'],
        '容量预测网络': ['capacity_embed_dims', 'capacity_ffn_ratio', 'capacity_kernel_size', 'capacity_ffn_drop', 'capacity_feature_map_size', 'capacity_num_layers', 'capacity_fc1_dim', 'capacity_fc2_dim'],
        '维纳过程参数': ['init_end_th', 'init_a', 'init_b', 'init_c', 'init_d', 
                      'init_sigma_B', 'init_initial_health'],
        '参数约束': ['min_end_th', 'max_end_th', 'min_initial_health', 'max_initial_health'],
        '训练配置': ['num_epochs', 'learning_rate', 'weight_decay', 'wiener_loss_weight', 'decay_loss_weight', 'capacity_loss_weight', 'overestimate_weight', 'underestimate_weight'],
        'RUL计算': ['rul_epsilon', 'rul_min_value', 'rul_max_value'],
        '粒子滤波': ['num_particles', 'process_noise_std', 'observation_noise_std', 'resampling_threshold', 'initial_state_std', 'mamba_reset_interval'],
        '异常值过滤修正RUL': ['outlier_method', 'outlier_threshold'],
        '可视化': ['figure_dpi', 'figure_format', 'plot_alpha'],
        '特征选择': ['use_all_features', 'selected_features', 'use_all_capacity_features', 'capacity_features']
    }
    
    for category, params in categories.items():
        print(f"\n{category}:")
        for param in params:
            if hasattr(args, param):
                value = getattr(args, param)
                print(f"  {param}: {value}")
    
    # 打印特征映射信息
    print(f"\n特征使用情况:")
    print(f"  使用所有特征: {args.use_all_features}")
    print(f"  选定特征数量: {len(args.feature_mapping)}")
    print(f"  总可用特征数量: {len(args.all_feature_mapping)}")
    
    print(f"\n选定的特征映射:")
    for chinese, english in args.feature_mapping.items():
        print(f"  {chinese} -> {english}")
    
    print(f"\n容量预测特征使用情况:")
    print(f"  使用所有容量预测特征: {args.use_all_capacity_features}")
    print(f"  容量预测特征数量: {len(args.capacity_feature_mapping)}")
    print(f"\n容量预测特征映射:")
    for chinese, english in args.capacity_feature_mapping.items():
        print(f"  {chinese} -> {english}")
    
    print("=" * 60)

def save_args_to_file(args, filename=None):
    """
    将超参数配置保存到文件
    """
    if filename is None:
        filename = os.path.join(args.experiment_results_dir, 'parameters', 'hyperparameters.txt')
    
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("超参数配置\n")
        f.write("=" * 60 + "\n")
        
        # 获取所有参数
        args_dict = vars(args)
        
        # 按字母顺序排序并写入文件
        for key in sorted(args_dict.keys()):
            if key not in ['feature_mapping', 'all_feature_mapping']:  # 特征映射单独处理
                f.write(f"{key}: {args_dict[key]}\n")
        
        # 写入特征选择信息
        f.write(f"\n特征使用情况:\n")
        f.write(f"使用所有特征: {args.use_all_features}\n")
        f.write(f"选定特征数量: {len(args.feature_mapping)}\n")
        f.write(f"总可用特征数量: {len(args.all_feature_mapping)}\n")
        
        # 写入选定的特征映射
        f.write(f"\n选定的特征映射:\n")
        for chinese, english in args.feature_mapping.items():
            f.write(f"  {chinese} -> {english}\n")
        
        # 写入所有可用特征映射
        f.write(f"\n所有可用特征映射:\n")
        for chinese, english in args.all_feature_mapping.items():
            marker = "✓" if chinese in args.feature_mapping else "✗"
            f.write(f"  {marker} {chinese} -> {english}\n")
    
    print(f"超参数配置已保存至: {filename}")

def get_available_features():
    """
    返回所有可用特征的列表，用于用户参考
    """
    feature_mapping = {
        # 基础时间特征
        'CCCT': 'CCCT',  # 恒流充电时间
        'CVCT': 'CVCT',  # 恒压充电时间
        '恒流放电时间': 'CD_Duration',  # 恒流放电时间
        
        # 统计特征
        '恒流充电电压均值': 'CC_Voltage_Mean',  # 恒流充电电压均值
        '恒压充电电流均值': 'CV_Current_Mean',  # 恒压充电电流均值
        '恒流放电电压均值': 'CD_Voltage_Mean',  # 恒流放电电压均值
        
        # 恒流充电高级特征（基于电压）
        '恒流充电_均方根值': 'CC_Voltage_RMS',  # 恒流充电电压均方根值
        '恒流充电_电压的一阶差分均值': 'CC_Voltage_First_Diff_Mean',  # 恒流充电电压一阶差分均值
        '恒流充电_频谱熵': 'CC_Spectral_Entropy',  # 恒流充电频谱熵
        '恒流充电_小波熵': 'CC_Wavelet_Entropy',  # 恒流充电小波熵
        '恒流充电_希尔伯特谱能量': 'CC_Hilbert_Energy',  # 恒流充电希尔伯特谱能量
        
        # 恒压充电高级特征（基于电流）
        '恒压充电_均方根值': 'CV_RMS',  # 恒压充电电流均方根值
        '恒压充电_一阶差分均值': 'CV_First_Diff_Mean',  # 恒压充电电流一阶差分均值
        '恒压充电_频谱熵': 'CV_Spectral_Entropy',  # 恒压充电频谱熵
        '恒压充电_小波熵': 'CV_Wavelet_Entropy',  # 恒压充电小波熵
        '恒压充电_希尔伯特谱能量': 'CV_Hilbert_Energy',  # 恒压充电希尔伯特谱能量
        
        # 恒流放电高级特征（基于电压）
        '恒流放电_均方根值': 'CD_Voltage_RMS',  # 恒流放电电压均方根值
        '恒流放电_电压的一阶差分均值': 'CD_Voltage_First_Diff_Mean',  # 恒流放电电压一阶差分均值
        '恒流放电_频谱熵': 'CD_Spectral_Entropy',  # 恒流放电电压频谱熵
        '恒流放电_小波熵': 'CD_Wavelet_Entropy',  # 恒流放电电压小波熵
        '恒流放电_希尔伯特谱能量': 'CD_Hilbert_Energy',  # 恒流放电电压希尔伯特谱能量
    }
    return feature_mapping

def print_available_features():
    """
    打印所有可用特征，供用户参考
    """
    features = get_available_features()
    print("=" * 60)
    print("所有可用特征列表:")
    print("=" * 60)
    print("基础时间特征:")
    basic_features = ['CCCT', 'CVCT', '恒流放电时间']
    for feature in basic_features:
        if feature in features:
            print(f"  {feature} -> {features[feature]}")
    
    print("\n统计特征:")
    stat_features = ['恒流充电电压均值', '恒压充电电流均值', '恒流放电电压均值']
    for feature in stat_features:
        if feature in features:
            print(f"  {feature} -> {features[feature]}")
    
    print("\n恒流充电高级特征（基于电压）:")
    cc_features = ['恒流充电_均方根值', '恒流充电_电压的一阶差分均值', '恒流充电_频谱熵', '恒流充电_小波熵', '恒流充电_希尔伯特谱能量']
    for feature in cc_features:
        if feature in features:
            print(f"  {feature} -> {features[feature]}")
    
    print("\n恒压充电高级特征（基于电流）:")
    cv_features = ['恒压充电_均方根值', '恒压充电_一阶差分均值', '恒压充电_频谱熵', '恒压充电_小波熵', '恒压充电_希尔伯特谱能量']
    for feature in cv_features:
        if feature in features:
            print(f"  {feature} -> {features[feature]}")
    
    print("\n恒流放电高级特征（基于电压）:")
    cd_features = ['恒流放电_均方根值', '恒流放电_电压的一阶差分均值', '恒流放电_频谱熵', '恒流放电_小波熵', '恒流放电_希尔伯特谱能量']
    for feature in cd_features:
        if feature in features:
            print(f"  {feature} -> {features[feature]}")
    
    print("=" * 60)
    print("使用示例:")
    print("python main.py --selected_features CCCT CVCT 恒流放电时间 恒流放电_频谱熵")
    print("python main.py --selected_features 恒压充电_频谱熵 恒流充电_频谱熵 恒流放电_频谱熵")
    print("python main.py --use_all_features  # 使用所有特征")
    print("python main.py --capacity_features CCCT CVCT 恒压充电电流均值 恒流放电电压均值  # 指定容量预测特征")
    print("=" * 60)

if __name__ == "__main__":
    print_available_features()

