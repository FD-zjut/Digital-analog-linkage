import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch import Tensor
from torch.nn import functional as F
from abc import abstractmethod
import numpy as np
import random
import os
import sys

# 直接定义ElementScale和ChannelAggregationFFN类，避免导入问题
class ElementScale(nn.Module):
    """
        `ElementScale` 类定义了一个可学习的逐元素缩放器。
        类似于自注意力机制中的权重分配，通过学习合适的缩放参数给不同的元素分配不同的权重，自动决定哪些特征应该被放大或者抑制。
    """

    def __init__(self, embed_dims, init_value=0., requires_grad=True):
        super(ElementScale, self).__init__()  # 调用父类初始化方法

        # 创建一个可学习的缩放因子self.scale，它将在前向传播时与输入张量逐元素相乘，从而实现对输入张量的逐元素缩放。
        self.scale = nn.Parameter(
            init_value * torch.ones((1, embed_dims, 1, 1)),  # 初始缩放值
            requires_grad=requires_grad  # 指定是否需要计算梯度
        )

    def forward(self, x):
        return x * self.scale  # 返回输入张量与缩放因子相乘的结果

class ChannelAggregationFFN(nn.Module):  # 定义通道聚合前馈网络类
    """An implementation of FFN with Channel Aggregation.

    Args:
        embed_dims (int): 特征维度。
        ffn_ratio : 提升隐藏层维度的倍率
        kernel_size (int): 深度卷积核大小。默认为3。
        ffn_drop (float, optional): 在前馈网络中元素被置零的概率。默认为0.0。
    """

    def __init__(self,
                 embed_dims,
                 ffn_ratio=4.,
                 kernel_size=3,
                 ffn_drop=0.):
        super(ChannelAggregationFFN, self).__init__()  # 调用父类初始化方法

        self.embed_dims = embed_dims  # 设置特征维度

        # 计算前馈网络的隐藏层维度
        feedforward_channels = int(embed_dims * ffn_ratio)
        self.feedforward_channels = feedforward_channels  # 设置隐藏层维度

        # 定义第一个线性变换（卷积操作）
        self.fc1 = nn.Conv2d(
            in_channels=embed_dims,  # 输入通道数
            out_channels=self.feedforward_channels,  # 输出通道数
            kernel_size=1        # 卷积核大小
        )

        # 定义深度卷积
        # 对于偶数大小的卷积核，需要特殊处理填充以保持空间维度不变
        if kernel_size % 2 == 0:
            # 偶数卷积核：使用较小的填充值
            padding = kernel_size // 2 - 1
        else:
            # 奇数卷积核：使用标准填充
            padding = kernel_size // 2
            
        self.dwconv = nn.Conv2d(
            in_channels=self.feedforward_channels,  # 输入通道数
            out_channels=self.feedforward_channels,  # 输出通道数
            kernel_size=kernel_size,  # 卷积核大小
            stride=1,  # 步长
            padding=padding,  # 填充
            bias=True,  # 使用偏置
            groups=self.feedforward_channels  # 分组数，实现深度卷积
        )

        self.act = nn.GELU()  # 定义激活函数

        # 定义第二个线性变换（卷积操作）
        self.fc2 = nn.Conv2d(
            in_channels=feedforward_channels,  # 输入通道数
            out_channels=embed_dims,  # 输出通道数
            kernel_size=1  # 卷积核大小
        )

        self.drop = nn.Dropout(ffn_drop)  # 定义Dropout层

        # 定义分解卷积，将C个通道降维到1个通道
        self.decompose = nn.Conv2d(
            in_channels=self.feedforward_channels,  # C -> 1
            out_channels=1,  # 输出通道数
            kernel_size=1  # 卷积核大小
        )

        # 定义ElementScale实例，用于特征分解时的缩放
        self.sigma = ElementScale(
            self.feedforward_channels,  # 通道数
            init_value=1e-5,  # 初始值
            requires_grad=True  # 是否需要计算梯度
        )

        self.decompose_act = nn.GELU()  # 定义分解后的激活函数

    # 关键
    def feat_decompose(self, x):
        Temp = self.decompose(x)            # [B, C, H, W] -> [B, 1, H, W] ：从多通道特征图中提取出一个单一通道的表示
        Temp = self.decompose_act(Temp)     # 对得到的单通道特征图 Temp 应用 GELU 激活函数
        Temp = x - Temp                     # 原始特征图x减去经过上述两步处理后的特征图Temp，这里会通过广播机制处理
        Temp = self.sigma(Temp)             # self.sigma 本身是一个可学习的参数，可以根据训练过程中学到的信息来调整不同位置的缩放比例
        x = x + Temp                        # 将原始特征图 x 与适当缩放的特定信息相加
        return x

    def forward(self, x):
        # 第一次投影
        x = self.fc1(x)  # 应用第一个线性变换
        x = self.dwconv(x)  # 应用深度卷积
        x = self.act(x)  # 应用激活函数
        x = self.drop(x)  # 应用Dropout

        # 特征分解
        x = self.feat_decompose(x)  # 应用特征分解

        # 第二次投影
        x = self.fc2(x)  # 应用第二个线性变换
        x = self.drop(x)  # 再次应用Dropout
        return x  # 返回最终输出

# 创建适配的容量预测网络类
class CapacityPredictionNetwork(nn.Module):
    """
    使用ChannelAggregationFFN的容量预测网络
    将1D输入转换为2D特征图，使用ChannelAggregationFFN处理，然后输出1D结果
    """
    def __init__(self, input_dim, args):
        super(CapacityPredictionNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.embed_dims = args.capacity_embed_dims
        self.feature_map_size = args.capacity_feature_map_size
        self.num_layers = args.capacity_num_layers
        
        # 输入投影层：将1D输入转换为2D特征图
        self.input_projection = nn.Linear(input_dim, self.embed_dims * self.feature_map_size * self.feature_map_size)
        
        # 多层ChannelAggregationFFN
        self.ffn_layers = nn.ModuleList([
            ChannelAggregationFFN(
                embed_dims=self.embed_dims,
                ffn_ratio=args.capacity_ffn_ratio,
                kernel_size=args.capacity_kernel_size,
                ffn_drop=args.capacity_ffn_drop
            ) for _ in range(self.num_layers)
        ])
        
        # 层归一化
        self.layer_norms = nn.ModuleList([
            nn.GroupNorm(num_groups=1, num_channels=self.embed_dims)
            for _ in range(self.num_layers)
        ])
        
        # 全局平均池化
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # 输出投影层：使用自定义的全连接层维度
        self.output_projection = nn.Sequential(
            nn.Linear(self.embed_dims, args.capacity_fc1_dim),
            nn.ReLU(),
            nn.Linear(args.capacity_fc1_dim, args.capacity_fc2_dim),
            nn.ReLU(),
            nn.Linear(args.capacity_fc2_dim, 1)
        )
        
    def forward(self, x):
        # x shape: [batch_size, input_dim]
        batch_size = x.size(0)
        
        # 投影到2D特征图
        x = self.input_projection(x)  # [batch_size, embed_dims * H * W]
        x = x.view(batch_size, self.embed_dims, self.feature_map_size, self.feature_map_size)
        
        # 通过多层ChannelAggregationFFN
        for i, (ffn_layer, norm_layer) in enumerate(zip(self.ffn_layers, self.layer_norms)):
            residual = x
            x = norm_layer(x)
            x = ffn_layer(x)
            x = x + residual  # 残差连接
        
        # 全局平均池化
        x = self.global_avg_pool(x)  # [batch_size, embed_dims, 1, 1]
        x = x.view(batch_size, self.embed_dims)  # [batch_size, embed_dims]
        
        # 输出投影
        x = self.output_projection(x)  # [batch_size, 1]
        
        return x

def set_seeds(seed=42):
    """
    设置所有相关库的随机种子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # 确保卷积操作的确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"已设置随机种子为: {seed}")

def silu(x):
    # 定义 SiLU 激活函数
    return x * F.sigmoid(x)

class RMSNorm(nn.Module):
    """
        Gated Root Mean Square Layer Normalization
        论文链接: https://arxiv.org/abs/1910.07467
    """
    def __init__(self, d: int, eps: float = 1e-5):
        # 初始化 RMSNorm 类
        super().__init__()
        self.eps = eps  # 设置 epsilon 值以防止除零
        self.weight = nn.Parameter(torch.ones(d))  # 初始化可学习参数

    def forward(self, x, z):
        # 前向传播函数
        x = x * silu(z)  # 应用 SiLU 激活函数
        # 计算归一化值并返回
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

class Mamba2(nn.Module):
    def __init__(self, d_model: int,  # 模型维度 (D)
                 n_layer: int = 24,  # Mamba-2 层的数量
                 d_state: int = 128,  # 状态维度 (N)
                 d_conv: int = 4,  # 卷积核大小
                 expand: int = 2,  # 扩展因子 (E)
                 headdim: int = 64,  # 头维度 (P)
                 chunk_size: int = 64,  # 矩阵分块大小 (Q)
                 ):
        super().__init__()
        self.n_layer = n_layer  # 保存层数
        self.d_state = d_state  # 保存状态维度
        self.headdim = headdim  # 保存头维度
        self.chunk_size = chunk_size  # 保存分块大小

        self.d_inner = expand * d_model  # 计算扩展后的内部维度
        assert self.d_inner % self.headdim == 0, "self.d_inner 必须能被 self.headdim 整除"
        self.nheads = self.d_inner // self.headdim  # 计算头数

        d_in_proj = 2 * self.d_inner + 2 * self.d_state + self.nheads  # 输入投影维度
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False)  # 定义线性投影层

        conv_dim = self.d_inner + 2 * d_state  # 卷积维度
        # 定义一维卷积层
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, d_conv, groups=conv_dim, padding=d_conv - 1)
        self.dt_bias = nn.Parameter(torch.empty(self.nheads, ))  # 定义偏置参数
        self.A_log = nn.Parameter(torch.empty(self.nheads, ))  # 定义 A_log 参数
        self.D = nn.Parameter(torch.empty(self.nheads, ))  # 定义 D 参数
        self.norm = RMSNorm(self.d_inner)  # 定义 RMSNorm 层
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)  # 定义输出投影层

    def forward(self, u: Tensor):
        # 计算负指数的 A_log，用于参数化的状态空间模型
        A = -torch.exp(self.A_log)  # (nheads,)

        # 输入投影，将输入 u 映射到更高维度的特征空间
        zxbcdt = self.in_proj(u)  # (batch, seqlen, d_in_proj)

        """
            局部特征提取
        """
        # 将投影结果分割为 z, xBC 和 dt
        z, xBC, dt = torch.split(
            zxbcdt,
            [
                self.d_inner,
                self.d_inner + 2 * self.d_state,
                self.nheads,
            ],
            dim=-1,
        )

        # 通过 softplus 激活函数处理 dt，并加上偏置
        dt = F.softplus(dt + self.dt_bias)  # (batch, seqlen, nheads)

        # 通过一维卷积处理 xBC，捕获局部上下文信息
        xBC = silu(
            self.conv1d(xBC.transpose(1, 2)).transpose(1, 2)[:, : u.shape[1], :]
        )  # (batch, seqlen, d_inner + 2 * d_state)

        # 将卷积结果分割为 x, B, C
        x, B, C = torch.split(
            xBC, [self.d_inner, self.d_state, self.d_state], dim=-1
        )

        """
            多头机制
            重塑 x 的形状以适应多头机制
        """
        _b, _l, _hp = x.shape
        _h = _hp // self.headdim
        _p = self.headdim
        x = x.reshape(_b, _l, _h, _p)

        """
            使用 ssd 函数进行复杂的序列状态计算
            函数用于处理复杂的序列状态更新，结合参数化的状态空间模型，捕获长序列中的依赖关系。
        """
        y = self.ssd(x * dt.unsqueeze(-1),
                     A * dt,
                     B.unsqueeze(2),
                     C.unsqueeze(2))

        # 将计算结果与输入 x 结合，应用可学习参数 D
        y = y + x * self.D.unsqueeze(-1)

        # 将 y 重塑回原始形状
        _b, _l, _h, _p = y.shape
        y = y.reshape(_b, _l, _h * _p)

        # 应用 RMSNorm 进行归一化，并使用 z 进行缩放
        y = self.norm(y, z)

        # 通过输出投影层将特征维度调整回输入维度
        y = self.out_proj(y)

        return y

    def segsum(self, x: Tensor) -> Tensor:
        # 计算分段和
        T = x.size(-1)
        device = x.device
        x = x[..., None].repeat(1, 1, 1, 1, T)
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=-1)
        x = x.masked_fill(~mask, 0)
        x_segsum = torch.cumsum(x, dim=-2)
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=0)
        x_segsum = x_segsum.masked_fill(~mask, -torch.inf)
        return x_segsum

    def ssd(self, x, A, B, C):
        # 计算复杂的序列状态
        chunk_size = self.chunk_size
        x = x.reshape(x.shape[0], x.shape[1] // chunk_size, chunk_size, x.shape[2], x.shape[3])
        B = B.reshape(B.shape[0], B.shape[1] // chunk_size, chunk_size, B.shape[2], B.shape[3])
        C = C.reshape(C.shape[0], C.shape[1] // chunk_size, chunk_size, C.shape[2], C.shape[3])
        A = A.reshape(A.shape[0], A.shape[1] // chunk_size, chunk_size, A.shape[2])
        A = A.permute(0, 3, 1, 2)
        A_cumsum = torch.cumsum(A, dim=-1)

        # 1. 计算每个块内的输出 (对角块)
        L = torch.exp(self.segsum(A))
        Y_diag = torch.einsum("bclhn, bcshn, bhcls, bcshp -> bclhp", C, B, L, x)

        # 2. 计算每个块内的状态
        decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
        states = torch.einsum("bclhn, bhcl, bclhp -> bchpn", B, decay_states, x)

        # 3. 计算块间的 SSM 递归
        initial_states = torch.zeros_like(states[:, :1])
        states = torch.cat([initial_states, states], dim=1)

        decay_chunk = torch.exp(self.segsum(F.pad(A_cumsum[:, :, :, -1], (1, 0))))[0]
        new_states = torch.einsum("bhzc, bchpn -> bzhpn", decay_chunk, states)
        states = new_states[:, :-1]

        # 4. 计算状态到输出的转换
        state_decay_out = torch.exp(A_cumsum)
        Y_off = torch.einsum("bclhn, bchpn, bhcl -> bclhp", C, states, state_decay_out)

        # 合并块内和块间的输出
        Y = Y_diag + Y_off
        Y = Y.reshape(Y.shape[0], Y.shape[1] * Y.shape[2], Y.shape[3], Y.shape[4])

        return Y

class PositionalEncoding(nn.Module):
    """
    时序位置编码模块，专门为电池退化过程设计的时序编码
    结合正弦余弦编码和可学习的时序特征，更好地捕获电池退化的时序性
    """
    def __init__(self, d_model, max_cycle=2000):
        super(PositionalEncoding, self).__init__()
        self.d_model = d_model
        self.max_cycle = max_cycle
        
        # 创建基础的正弦余弦位置编码表
        pe = torch.zeros(max_cycle, d_model)
        position = torch.arange(0, max_cycle, dtype=torch.float).unsqueeze(1)
        
        # 使用不同的频率进行编码，适应电池退化的非线性特性
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 注册为buffer，不参与梯度更新
        self.register_buffer('pe', pe)
        
        # 添加可学习的时序权重，用于自适应地调整时序编码的重要性
        self.temporal_weight = nn.Parameter(torch.ones(1))
        
        # 添加循环次数的非线性变换，捕获电池退化的非线性时序特性
        self.cycle_transform = nn.Sequential(
            nn.Linear(1, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, d_model),
            nn.Tanh()  # 限制输出范围
        )
        
    def forward(self, x, cycles):
        """
        Args:
            x: 输入特征 [batch_size, seq_len, d_model]
            cycles: 循环次数 [batch_size, 1] 或 [batch_size]
        Returns:
            编码后的特征 [batch_size, seq_len, d_model]
        """
        batch_size, seq_len, d_model = x.shape
        
        # 确保cycles是正确的形状
        if cycles.dim() == 2:
            cycles = cycles.squeeze(-1)  # [batch_size]
        
        # 归一化cycles到[0, 1]范围，适应不同电池的循环次数范围
        normalized_cycles = cycles.float() / self.max_cycle
        normalized_cycles = torch.clamp(normalized_cycles, 0, 1)
        
        # 方法1: 传统的正弦余弦位置编码
        cycle_indices = torch.clamp(cycles.long(), 0, self.max_cycle - 1)
        sincos_encoding = self.pe[cycle_indices]  # [batch_size, d_model]
        
        # 方法2: 基于神经网络的非线性时序变换
        cycle_input = normalized_cycles.unsqueeze(-1)  # [batch_size, 1]
        nonlinear_encoding = self.cycle_transform(cycle_input)  # [batch_size, d_model]
        
        # 组合两种编码方式
        combined_encoding = sincos_encoding + nonlinear_encoding * self.temporal_weight
        
        # 扩展到序列长度维度并添加到输入特征
        combined_encoding = combined_encoding.unsqueeze(1).expand(-1, seq_len, -1)  # [batch_size, seq_len, d_model]
        
        return x + combined_encoding

class _UniMamba2(nn.Module):
    """
    单向Mamba网络基类，包含时序编码功能
    
    时序性体现：
    1. 单向处理：只从前向后处理序列，保持时间的因果性
    2. 时序编码：将cycle信息编码到特征中，让网络理解时间位置
    3. 状态记忆：Mamba的状态空间模型能够记住历史信息
    """
    def __init__(self,
                 cin: int,
                 cout: int,
                 d_model: int,  # 模型维度 (D)
                 n_layer: int = 24,  # Mamba-2 层的数量
                 d_state: int = 128,  # 状态维度 (N)
                 d_conv: int = 4,  # 卷积核大小
                 expand: int = 2,  # 扩展因子 (E)
                 headdim: int = 64,  # 头维度 (P)
                 chunk_size: int = 64,  # 矩阵分块大小 (Q)
                 max_cycle: int = 2000,  # 最大循环次数
                 ):
        super().__init__()
        self.fc_in = nn.Linear(cin, d_model, bias=False)  # 调整通道数到 d_model
        # 单向Mamba2，保持时序的因果性，只从过去预测未来
        self.mamba2 = Mamba2(d_model, n_layer, d_state, d_conv, expand, headdim, chunk_size)
        self.fc_out = nn.Linear(d_model, cout, bias=False)  # 调整通道数到 cout
        self.chunk_size = chunk_size  # 保存分块大小
        
        # 添加时序位置编码，让网络理解当前时间点在整个退化过程中的位置
        self.pos_encoding = PositionalEncoding(d_model, max_cycle)

    @abstractmethod
    def forward(self, x, cycles=None):
        # 定义抽象的前向传播方法
        pass

class UniMamba2_1D(_UniMamba2):
    """
    单向Mamba网络1D版本，支持时序编码
    
    时序性的关键特性：
    1. 因果性：只能看到当前和过去的信息，不能看到未来
    2. 时序感知：通过位置编码理解当前时间点的相对位置
    3. 状态传递：通过状态空间模型在时间维度上传递信息
    4. 退化建模：特别适合建模电池的单向退化过程
    """
    def __init__(self, cin, cout, d_model, **mamba2_args):
        super().__init__(cin, cout, d_model, **mamba2_args)

    def forward(self, x, cycles=None):
        """
        Args:
            x: 输入特征 [batch_size, cin, seq_len]
            cycles: 循环次数 [batch_size, 1] 或 [batch_size] (可选)
        Returns:
            输出特征 [batch_size, cout, seq_len]
        """
        l = x.shape[2]
        x = F.pad(x, (0, (64 - x.shape[2] % 64) % 64))  # 将 l pad到64的倍数
        x = x.transpose(1, 2)  # 转成 1d 信号 [batch_size, seq_len, cin]
        x = self.fc_in(x)  # 调整通道数为d_model [batch_size, seq_len, d_model]

        # 关键：添加时序位置编码，让网络理解时间信息
        # 这使得即使是相同的特征值，在不同时间点也会有不同的表示
        if cycles is not None:
            x = self.pos_encoding(x, cycles)

        # 通过单向Mamba处理，保持时序的因果性
        # Mamba的状态空间模型能够：
        # 1. 捕获长期依赖关系
        # 2. 保持计算效率
        # 3. 适应变长序列
        x = self.mamba2(x)  # [batch_size, seq_len, d_model]

        x = self.fc_out(x)  # 调整通道数为cout [batch_size, seq_len, cout]
        x = x.transpose(1, 2)  # 转回 [batch_size, cout, seq_len]
        x = x[:, :, :l]  # 截取原图大小
        return x

# 注意：双向Mamba代码已删除，现在只使用单向UniMamba2_1D网络

# 数据集类定义
class BatteryDataset(Dataset):
    def __init__(self, features, cycles, labels=None, capacities=None, dataset_ids=None):
        """
        电池数据集类

        参数:
        features: 形状为[num_samples, num_features]的特征数组
        cycles: 每个样本对应的cycle时间戳
        labels: 如果有标签，则为每个样本的剩余寿命
        capacities: 放电容量(Ah)数据
        dataset_ids: 数据集ID，用于多数据集训练
        """
        self.features = torch.FloatTensor(features)
        self.cycles = torch.FloatTensor(cycles).reshape(-1, 1)

        if labels is not None:
            self.labels = torch.FloatTensor(labels).reshape(-1, 1)
        else:
            self.labels = None

        if capacities is not None:
            self.capacities = torch.FloatTensor(capacities).reshape(-1, 1)
        else:
            self.capacities = None

        if dataset_ids is not None:
            self.dataset_ids = torch.LongTensor(dataset_ids).reshape(-1, 1)
        else:
            self.dataset_ids = None

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        result = [self.features[idx], self.cycles[idx]]

        if self.labels is not None:
            result.append(self.labels[idx])

        if self.capacities is not None:
            result.append(self.capacities[idx])

        if self.dataset_ids is not None:
            result.append(self.dataset_ids[idx])

        return tuple(result)

# Mamba模型定义 - 替换CNN，使用单向Mamba网络
class BatteryMamba(nn.Module):
    """
    基于单向Mamba的电池健康预测模型
    
    时序性的体现和作用：
    1. 时序编码的作用：
       - 让相同的特征值在不同cycle时间点有不同的表示
       - 帮助网络理解电池退化的时间进程
       - 结合正弦余弦编码和可学习变换，适应非线性退化过程
    
    2. 单向Mamba的优势：
       - 因果性：只能看到过去和当前信息，符合实际预测场景
       - 状态记忆：通过状态空间模型记住历史退化信息
       - 效率：相比Transformer，在长序列上更高效
    
    3. 电池退化的时序特性：
       - 不可逆性：电池容量只会衰减，不会恢复
       - 非线性：退化速度会随时间变化
       - 累积性：当前状态受历史所有状态影响
    """
    def __init__(self, input_features, args):
        super(BatteryMamba, self).__init__()
        
        # 保存输入特征数量
        self.input_features = input_features
        
        # 使用单向UniMamba2_1D网络，支持时序编码
        self.mamba_network = UniMamba2_1D(
            cin=input_features,
            cout=input_features,  # 保持输出维度与输入相同
            d_model=args.mamba_d_model,
            n_layer=args.mamba_n_layer,
            d_state=args.mamba_d_state,
            d_conv=args.mamba_d_conv,
            expand=args.mamba_expand,
            headdim=args.mamba_headdim,
            chunk_size=args.mamba_chunk_size,
            max_cycle=getattr(args, 'max_cycle', 2000)  # 最大循环次数，用于时序编码
        )
        
        # 特征融合层：将Mamba输出转换为固定维度
        self.feature_fusion = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),  # 全局平均池化，输出 [batch_size, input_features, 1]
            nn.Flatten(),  # 展平为 [batch_size, input_features]
        )
        
        # 全连接层用于最终的健康偏差输出
        self.fc = nn.Sequential(
            nn.Linear(input_features, args.health_fc1_dim),
            nn.ReLU(),
            nn.Linear(args.health_fc1_dim, args.health_fc2_dim),
            nn.ReLU(),
            nn.Linear(args.health_fc2_dim, 1)
        )
        
        # 容量预测网络 - 使用健康状态和用户选择的特征预测容量
        # 动态确定容量预测网络的输入维度
        self.capacity_features_count = len(args.capacity_feature_mapping) if hasattr(args, 'capacity_feature_mapping') else 7
        capacity_input_dim = 1 + self.capacity_features_count  # health_deviation + 选择的特征数量
        
        self.capacity_predictor = CapacityPredictionNetwork(capacity_input_dim, args)
        
        # 维纳过程的参数
        self.end_th = nn.Parameter(torch.FloatTensor(1), requires_grad=True)
        
        # 双指数型维纳过程的参数
        self.a = nn.Parameter(torch.FloatTensor(1), requires_grad=True)
        self.b = nn.Parameter(torch.FloatTensor(1), requires_grad=True)
        self.c = nn.Parameter(torch.FloatTensor(1), requires_grad=True)
        self.d = nn.Parameter(torch.FloatTensor(1), requires_grad=True)
        self.sigma_B = nn.Parameter(torch.FloatTensor(1), requires_grad=True)
        
        # 健康指标初始值参数
        self.initial_health = nn.Parameter(torch.FloatTensor(1), requires_grad=True)
        
        self.reset_parameters(args)
        
        # 初始化容量预测特征索引为None
        self.capacity_feature_indices = None

    def set_capacity_feature_indices(self, capacity_feature_indices):
        """
        设置容量预测特征索引
        
        参数:
        capacity_feature_indices: 字典，键为特征中文名，值为特征在输入向量中的索引
        """
        self.capacity_feature_indices = capacity_feature_indices
        print(f"设置容量预测特征索引: {capacity_feature_indices}")

    def reset_parameters(self, args):
        # 使用args中的初始化参数
        self.end_th.data.fill_(args.init_end_th)
        self.a.data.fill_(args.init_a)
        self.b.data.fill_(args.init_b)
        self.c.data.fill_(args.init_c)
        self.d.data.fill_(args.init_d)
        self.sigma_B.data.fill_(args.init_sigma_B)
        self.initial_health.data.fill_(args.init_initial_health)

    def forward(self, x, cycles=None, feature_indices=None):
        # 保存原始特征用于容量预测
        original_features = x.clone()
        batch_size = x.size(0)
        
        # 调整输入维度以适应UniMamba2_1D
        # UniMamba2_1D 期望输入形状为 [batch_size, channels, length]
        # 我们将特征作为通道，设置序列长度为1: [batch_size, input_features, 1]
        x = x.unsqueeze(-1)  # [batch_size, input_features, 1]
        
        # 关键步骤：通过单向Mamba网络，传递cycle信息进行时序编码
        # 时序编码的作用：
        # 1. 将cycles转换为位置编码，让网络理解当前时间点
        # 2. 使相同特征在不同时间点有不同的表示
        # 3. 帮助网络学习电池退化的时序模式
        x = self.mamba_network(x, cycles)  # 传递cycles参数用于时序编码
        
        # Mamba网络输出形状为 [batch_size, input_features, 1]
        # 通过特征融合层转换为固定维度
        x = self.feature_fusion(x)  # 输出 [batch_size, input_features]
        
        # 通过全连接层获取健康偏差
        health_deviation = self.fc(x)
        
        # 如果有循环次数信息，应用双指数维纳退化过程
        if cycles is not None:
            # 双指数维纳过程公式，结合时序信息
            # 现在health_deviation已经包含了时序编码的信息，能够更好地反映退化趋势
            exponential_term1 = self.a * (torch.exp(self.b * cycles) - 1.0)
            exponential_term2 = self.c * (torch.exp(self.d * cycles) - 1.0)
            
            # 健康指标，现在已经包含了时序编码的信息
            # 这使得模型能够：
            # 1. 理解当前时间点在整个电池生命周期中的位置
            # 2. 捕获不同时间阶段的退化模式
            # 3. 更准确地预测剩余寿命
            health_indicators = self.initial_health + health_deviation + exponential_term1 + exponential_term2
        else:
            health_indicators = self.initial_health + health_deviation
        
        # 容量预测 - 使用动态选择的特征
        predicted_capacity = None
        if hasattr(self, 'capacity_feature_indices') and self.capacity_feature_indices is not None:
            # 使用存储的容量预测特征索引
            capacity_features = []
            for feature_name, index in self.capacity_feature_indices.items():
                feature_value = original_features[:, index].unsqueeze(1)
                capacity_features.append(feature_value)
            
            # 合并健康偏差与选择的特征
            if capacity_features:
                capacity_input = torch.cat([health_deviation] + capacity_features, dim=1)
                # 预测容量
                predicted_capacity = self.capacity_predictor(capacity_input)
        elif feature_indices is not None and len(feature_indices) > 0:
            # 向后兼容：如果没有专门的容量特征索引，尝试使用传统的特征索引
            # 获取可用的特征
            available_features = []
            feature_names = ['内阻', 'CCCT', 'CVCT', '恒压充电总频谱能量', '恒压充电平均斜率', '恒流放电总频谱能量', '恒流放电平均斜率']
            
            for feature_name in feature_names:
                if feature_name in feature_indices:
                    feature_value = original_features[:, feature_indices[feature_name]].unsqueeze(1)
                    available_features.append(feature_value)
            
            # 合并健康偏差与可用特征
            if available_features:
                capacity_input = torch.cat([health_deviation] + available_features, dim=1)
                # 预测容量
                predicted_capacity = self.capacity_predictor(capacity_input)
        
        return health_indicators, predicted_capacity

def calculate_rul_pytorch(health_indicators, cycles, end_th, a, b, c, d, args):
    """
    基于双指数型维纳过程的RUL计算函数
    """
    batch_size = health_indicators.size(0)
    device = health_indicators.device
    
    # 确保参数有物理意义 (b和d应为负值)
    b_abs = -torch.abs(b)
    d_abs = -torch.abs(d)
    
    # 计算当前的瞬时速度 (退化率)
    current_velocity = a * b_abs * torch.exp(b_abs * cycles) + c * d_abs * torch.exp(d_abs * cycles)
    
    # 增加一个小的值防止除零错误
    epsilon = args.rul_epsilon
    
    # 确保速度为负值且不为零，表示健康指标在下降
    safe_velocity = torch.clamp(current_velocity, max=-epsilon)
    
    # 计算RUL
    rul_values = (health_indicators - end_th) / (-safe_velocity)
    
    # 将负值RUL设为0
    predicted_ruls = torch.clamp(rul_values, min=args.rul_min_value, max=args.rul_max_value)
    
    return predicted_ruls, current_velocity

class UncertaintyAwareParticleFilter:
    """
    考虑参数不确定性的粒子滤波器
    在状态空间方程中加入a、b、c、d随cycles的波动以量化不确定性
    """
    def __init__(self, num_particles, initial_state_mean, initial_state_std,
                 process_noise_std, observation_noise_std, model_params,
                 variance_results, capacity_predictor, feature_indices, device, args):
        """
        初始化不确定性感知的粒子滤波器

        参数:
        num_particles: 粒子数量
        initial_state_mean: 初始状态均值
        initial_state_std: 初始状态标准差
        process_noise_std: 过程噪声标准差
        observation_noise_std: 观测噪声标准差
        model_params: 模型参数字典
        variance_results: 参数方差分析结果
        capacity_predictor: 容量预测器
        feature_indices: 特征索引
        device: 计算设备
        args: 参数配置
        """
        self.num_particles = num_particles
        self.process_noise_std = process_noise_std
        self.observation_noise_std = observation_noise_std
        self.device = device
        self.args = args

        # 初始化粒子状态（健康指标）
        self.particles = np.random.normal(initial_state_mean, initial_state_std, num_particles)
        self.weights = np.ones(num_particles) / num_particles

        # 维纳过程参数的均值
        self.a_mean = model_params['a']
        self.b_mean = model_params['b']
        self.c_mean = model_params['c']
        self.d_mean = model_params['d']
        self.sigma_B = model_params['sigma_B']
        self.end_th = model_params['end_th']

        # 参数的不确定性信息
        self.variance_results = variance_results
        self.a_std = variance_results.get('a_std', 0.0)
        self.b_std = variance_results.get('b_std', 0.0)
        self.c_std = variance_results.get('c_std', 0.0)
        self.d_std = variance_results.get('d_std', 0.0)

        # 协方差矩阵（用于多元正态分布采样）
        self.covariance_matrix = variance_results.get('covariance_matrix', np.eye(4))

        # 容量预测器和特征索引
        self.capacity_predictor = capacity_predictor
        self.feature_indices = feature_indices

        # 历史记录
        self.state_history = []
        self.weight_history = []
        self.parameter_history = []  # 记录每个时间步的参数采样

        print(f"初始化不确定性感知粒子滤波器:")
        print(f"  粒子数量: {num_particles}")
        print(f"  参数不确定性 - a_std: {self.a_std:.6f}, b_std: {self.b_std:.6f}")
        print(f"  参数不确定性 - c_std: {self.c_std:.6f}, d_std: {self.d_std:.6f}")

    def sample_parameters_with_uncertainty(self, cycle):
        """
        根据参数的不确定性和当前cycle采样参数
        参数随cycles的波动以量化不确定性
        """
        # 基础参数不确定性采样
        if self.covariance_matrix.shape[0] == 4:
            # 从多元正态分布中采样参数
            mean_vector = np.array([self.a_mean, self.b_mean, self.c_mean, self.d_mean])
            try:
                sampled_params = np.random.multivariate_normal(mean_vector, self.covariance_matrix, self.num_particles)
            except np.linalg.LinAlgError:
                # 如果协方差矩阵有问题，使用独立采样
                sampled_params = np.column_stack([
                    np.random.normal(self.a_mean, self.a_std, self.num_particles),
                    np.random.normal(self.b_mean, self.b_std, self.num_particles),
                    np.random.normal(self.c_mean, self.c_std, self.num_particles),
                    np.random.normal(self.d_mean, self.d_std, self.num_particles)
                ])
        else:
            # 独立采样
            sampled_params = np.column_stack([
                np.random.normal(self.a_mean, self.a_std, self.num_particles),
                np.random.normal(self.b_mean, self.b_std, self.num_particles),
                np.random.normal(self.c_mean, self.c_std, self.num_particles),
                np.random.normal(self.d_mean, self.d_std, self.num_particles)
            ])

        # 添加随cycles的波动
        # 使用正弦波动模拟参数随时间的变化
        cycle_factor = getattr(self.args, 'parameter_cycle_factor', 0.1)  # 波动强度
        cycle_frequency = getattr(self.args, 'parameter_cycle_frequency', 0.01)  # 波动频率

        # 为每个参数添加周期性波动
        cycle_variation = cycle_factor * np.sin(cycle_frequency * cycle)

        # 添加随机波动
        random_variation = np.random.normal(0, cycle_factor * 0.5, (self.num_particles, 4))

        # 应用波动
        sampled_params[:, 0] += cycle_variation * self.a_std + random_variation[:, 0] * self.a_std  # a参数
        sampled_params[:, 1] += cycle_variation * self.b_std + random_variation[:, 1] * self.b_std  # b参数
        sampled_params[:, 2] += cycle_variation * self.c_std + random_variation[:, 2] * self.c_std  # c参数
        sampled_params[:, 3] += cycle_variation * self.d_std + random_variation[:, 3] * self.d_std  # d参数

        # 确保b和d为负值（物理约束）
        sampled_params[:, 1] = -np.abs(sampled_params[:, 1])  # b必须为负
        sampled_params[:, 3] = -np.abs(sampled_params[:, 3])  # d必须为负

        return sampled_params

    def state_transition_with_uncertainty(self, current_state, prev_cycle, current_cycle):
        """
        考虑参数不确定性的状态转移方程
        """
        dt = current_cycle - prev_cycle

        # 为每个粒子采样不同的参数
        sampled_params = self.sample_parameters_with_uncertainty(current_cycle)

        # 记录参数采样历史
        self.parameter_history.append({
            'cycle': current_cycle,
            'a_samples': sampled_params[:, 0],
            'b_samples': sampled_params[:, 1],
            'c_samples': sampled_params[:, 2],
            'd_samples': sampled_params[:, 3]
        })

        # 为每个粒子计算状态转移
        new_states = np.zeros_like(current_state)

        for i in range(self.num_particles):
            a_i, b_i, c_i, d_i = sampled_params[i]

            # 计算理论增量（使用粒子特定的参数）
            delta_h_theoretical = (a_i * np.exp(b_i * current_cycle) + c_i * np.exp(d_i * current_cycle)) - \
                                  (a_i * np.exp(b_i * prev_cycle) + c_i * np.exp(d_i * prev_cycle))

            # 添加过程噪声
            adjusted_noise_std = self.process_noise_std * np.sqrt(max(dt, 1e-6))
            process_noise = np.random.normal(0, adjusted_noise_std)

            # 新状态
            new_states[i] = current_state[i] + delta_h_theoretical + process_noise

        return new_states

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

            # 动态获取容量预测特征列表
            if hasattr(self.args, 'capacity_features') and self.args.capacity_features:
                expected_capacity_features = self.args.capacity_features
            else:
                expected_capacity_features = self.args.required_capacity_features

            # 构建容量预测输入
            capacity_input_list = []

            # 添加健康指标
            capacity_input_list.append(state_tensor)

            # 添加所需的特征
            for feature_name in expected_capacity_features:
                if feature_name in self.feature_indices:
                    feature_idx = self.feature_indices[feature_name]
                    feature_values = features_tensor[:, feature_idx].unsqueeze(-1)
                    capacity_input_list.append(feature_values)
                else:
                    print(f"警告: 特征 '{feature_name}' 未在feature_indices中找到")
                    # 使用零填充
                    zero_feature = torch.zeros_like(state_tensor)
                    capacity_input_list.append(zero_feature)

            # 合并所有输入
            capacity_input = torch.cat(capacity_input_list, dim=-1)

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
        resampling_threshold = getattr(self.args, 'resampling_threshold', 0.5)
        if effective_particles < resampling_threshold * self.num_particles:
            # 多项式重采样
            indices = np.random.choice(self.num_particles, self.num_particles, p=self.weights)
            self.particles = self.particles[indices]
            self.weights = np.ones(self.num_particles) / self.num_particles

            # 同时重采样参数历史（如果有的话）
            if self.parameter_history:
                last_params = self.parameter_history[-1]
                for key in ['a_samples', 'b_samples', 'c_samples', 'd_samples']:
                    if key in last_params:
                        last_params[key] = last_params[key][indices]

    def predict_and_update(self, observation, features, prev_cycle, current_cycle):
        """
        预测和更新步骤
        """
        # 预测步骤：状态转移（考虑参数不确定性）
        self.particles = self.state_transition_with_uncertainty(self.particles, prev_cycle, current_cycle)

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

    def get_parameter_statistics(self):
        """
        获取当前时间步参数的统计信息
        """
        if not self.parameter_history:
            return None

        last_params = self.parameter_history[-1]
        stats = {}

        for param_name in ['a', 'b', 'c', 'd']:
            samples_key = f'{param_name}_samples'
            if samples_key in last_params:
                samples = last_params[samples_key]
                stats[param_name] = {
                    'mean': np.average(samples, weights=self.weights),
                    'std': np.sqrt(np.average((samples - np.average(samples, weights=self.weights))**2, weights=self.weights)),
                    'min': np.min(samples),
                    'max': np.max(samples)
                }

        return stats