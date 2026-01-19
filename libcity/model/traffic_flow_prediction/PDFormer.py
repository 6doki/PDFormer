import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from functools import partial
from logging import getLogger
from libcity.model import loss
from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel


def drop_path(x, drop_prob=0., training=False):
    '''
    一种正则化方法，训练时候随机丢弃残差连接路径，增强模型泛化能力
    :param x: 输入数据的张量形式
    :param drop_prob: 丢弃概率，0表示不丢弃
    :param training: 是否处于训练模式，推理时不能做Droppath
    ！！！注意：Dropout是对单个神经元维度进行随机归0，而Droppath是对整个路径随机丢弃或保留。也就是说，对每个样本说，整条路径要么丢弃要么保留
    :return:
    '''
    if drop_prob == 0. or not training:  # 跳过
        return x
    keep_prob = 1 - drop_prob  # 保留概率
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # 若x.shape=[batchs_size,len,dim]，则变成了[batch,1,1,...],后续广播可以对每个样本随机丢弃整条路径
    '''
    torch.rand 生成[0,1)之间的随机数
    keep_prob + torch.rand 生成[keep_prob,keep_prob+1)之间的随机数
    floor_() 对这些数向下取整: 小于keep_prob的变成0丢弃  大于等于keep_prob的变成1保留
    例：
    如果 keep_prob = 0.8，则：有 80% 的概率生成的值在 [0.8, 1) → floor 为 1
    有 20% 的概率生成的值在 [0.0, 0.8) → floor 为 0
    最终得到了一个 shape=(batch_size, 1, ..., 1) 的 0/1 mask。
    '''
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    '''
    x.div: 如果保留80%，每个保留下来的路径就要放大1/0.8=1.25，否则训练时会出现均值漂移
    * random_tensor: 乘0表示丢弃，乘以1表示保留
    '''
    output = x.div(keep_prob) * random_tensor
    return output


class TokenEmbedding(nn.Module):
    '''
    将输入数据线性映射成一个高维的嵌入向量，并且归一化
    '''
    def __init__(self, input_dim, embed_dim, norm_layer=None):
        super().__init__()
        self.token_embed = nn.Linear(input_dim, embed_dim, bias=True)
        self.norm = norm_layer(embed_dim) if norm_layer is not None else nn.Identity()

    def forward(self, x):
        x = self.token_embed(x)
        x = self.norm(x)
        return x


class PositionalEncoding(nn.Module):
    '''
    向时序预测模型中加入位置编码，让模型知道”第几个时间步的输入“
    '''
    def __init__(self, embed_dim, max_len=100):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, embed_dim).float()  # [max_len, embed_dim]的全0矩阵，每一行表示一个时间步的编码向量
        pe.require_grad = False  # 位置编码不训练

        position = torch.arange(0, max_len).float().unsqueeze(1)  # 0-max_len-1的索引
        div_term = (torch.arange(0, embed_dim, 2).float() * -(math.log(10000.0) / embed_dim)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)  # 每一行的0,2,4,...列用sin()编码
        pe[:, 1::2] = torch.cos(position * div_term)  # 每一行的1,3,5,...列用cos()编码

        pe = pe.unsqueeze(0)  # [1, max_len, embed_dim]
        self.register_buffer('pe', pe)  # 将位置编码保存为模型参数，避免每次都计算

    '''
    拆解前向传播过程：假设输入x形状是[B, T, N, D]
    1) self.pe[:, :x.size(1)]: [B, T, N, D]-->[1, T, D]
    2) unsqueeze(2): 为了与x对齐，增加一个维度  [1, T, D]-->[1, T, 1, D]
    3) expand_as(x): 广播机制把位置编码复制到每个样本上 [1, T, 1, D]-->[B, T, N, D]
    4) detach(): 禁用反向传播，固定编码
    '''
    def forward(self, x):
        return self.pe[:, :x.size(1)].unsqueeze(2).expand_as(x).detach()


class LaplacianPE(nn.Module):
    '''
    拉普拉斯编码
    有何用？ 将拉普拉斯的特征向量映射为与模型嵌入维度一致的位置编码，供下游模型使用
    为何用？ 因为图的拉普拉斯矩阵的特征向量可以反映节点的结构位置
    '''
    def __init__(self, lape_dim, embed_dim):
        '''
        :param lape_dim: 输入的拉普拉斯位置编码维度（通常是前k个拉普拉斯特征向量的维度）
        :param embed_dim: 模型最终映射的嵌入维度
        '''
        super().__init__()
        self.embedding_lap_pos_enc = nn.Linear(lape_dim, embed_dim)  # 将拉普拉斯特征线性映射到和模型一致的维度

    def forward(self, lap_mx):
        '''
        :param lap_mx: 假设lap_mx形状是[num_nodes, lape_dim]
        解释：每一行是一个节点的拉普拉斯位置编码（比如对应它在前k个拉普拉斯特征向量上的值）
        '''
        lap_pos_enc = self.embedding_lap_pos_enc(lap_mx).unsqueeze(0).unsqueeze(0)  # [num_nodes, lape_dim]-->[num_nodes, embed_dim]-->[1,1,N,D]
        return lap_pos_enc


class DataEmbedding(nn.Module):
    def __init__(
        self, feature_dim, embed_dim, lape_dim, adj_mx, drop=0.,
        add_time_in_day=False, add_day_in_week=False, device=torch.device('cpu'),
    ):
        '''
        :param feature_dim: 输入特征维度
        :param embed_dim: 嵌入的维度 统一输出维度
        :param lape_dim: 拉普拉斯位置编码的维度（特征向量个数）
        :param adj_mx: 邻接矩阵
        :param drop: dropout概率
        :param add_time_in_day: 是否加入当天时间编码（分钟粒度）
        :param add_day_in_week: 是否加入星期编码（星期几）
        :param device: 设备
        '''
        super().__init__()  # 继承父类nn.Module初始化方法

        self.add_time_in_day = add_time_in_day
        self.add_day_in_week = add_day_in_week

        self.device = device
        self.embed_dim = embed_dim
        self.feature_dim = feature_dim
        '''将原始输入数据的feature_dim维度映射到embed_dim维度'''
        self.value_embedding = TokenEmbedding(feature_dim, embed_dim)  # [B, T, N, feature_dim]-->[B, T, N, embed_dim]
        '''加入位置编码信息'''
        self.position_encoding = PositionalEncoding(embed_dim)  # [B, T, N, D]-->[1, T, 1, D]-->[B, T, N, D]

        if self.add_time_in_day:
            self.minute_size = 1440
            self.daytime_embedding = nn.Embedding(self.minute_size, embed_dim)  # 将当前时间的分钟(0-1439)转换为嵌入向量  24h
        if self.add_day_in_week:
            weekday_size = 7
            self.weekday_embedding = nn.Embedding(weekday_size, embed_dim)  # 将一周的星期几(0-6)转为嵌入向量
        self.spatial_embedding = LaplacianPE(lape_dim, embed_dim)  # 空间位置嵌入：从图结构生成拉普拉斯编码，并且嵌入到embed_dim
        self.dropout = nn.Dropout(drop)  # 防止过拟合

    def forward(self, x, lap_mx):  # 输入x:[B, T, N, C]  lap_mx:拉普拉斯特征向量（输入给LaplacianPE）
        origin_x = x
        '''
        只取前feature_dim个维度，代表数值特征，输入到TokenEmbedding（全连接+归一化）
        '''
        x = self.value_embedding(origin_x[:, :, :, :self.feature_dim])  # 输出为[B, T, N, embed_dim]
        x += self.position_encoding(x)  # 加上一个[1, T, 1, D]的位置编码
        if self.add_time_in_day:
            x += self.daytime_embedding((origin_x[:, :, :, self.feature_dim] * self.minute_size).round().long())
        if self.add_day_in_week:
            x += self.weekday_embedding(origin_x[:, :, :, self.feature_dim + 1: self.feature_dim + 8].argmax(dim=3))
        x += self.spatial_embedding(lap_mx)
        x = self.dropout(x)
        return x


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        '''
        在训练时随机将部分路径乘以0，并对剩余路径进行缩放，类似dropout，为了防止过拟合
        '''
        return drop_path(x, self.drop_prob, self.training)


class Chomp2d(nn.Module):
    def __init__(self, chomp_size):
        '''
        :param chomp_size: 需要裁剪的长度（通常是因为卷积padding产生了未来信息泄露）
        '''
        super(Chomp2d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        '''
        假设输入x形状是[B, C, T, N]
        x.shape[2] - self.chomp_size: 表示从时间维度去掉最后几个时间步
        例：
        conv = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(3, 1), padding=(2, 0))
        由于padding=2,输入的时间序列长度T会变成T+2,为了保持输出长度为T，需要：x = Chomp2d(2)(conv(x))  # 剪掉末尾的2个时间步
        '''
        return x[:, :, :x.shape[2] - self.chomp_size, :].contiguous()


class STSelfAttention(nn.Module):
    def __init__(
        self, dim, s_attn_size, t_attn_size, geo_num_heads=4, sem_num_heads=2, t_num_heads=2, qkv_bias=False,
        attn_drop=0., proj_drop=0., device=torch.device('cpu'), output_dim=1,
    ):
        '''
        :param dim: 输入特征维度
        :param s_attn_size: 空间注意力矩阵的大小
        :param t_attn_size: 时间注意力矩阵的大小
        :param geo_num_heads: 地理空间自注意力的头数
        :param sem_num_heads: 语义空间自注意力的头数
        :param t_num_heads: 时间自注意力的头数量
        :param qkv_bias: 是否给q/k/v加上偏置
        :param attn_drop:
        :param proj_drop:
        :param device:
        :param output_dim:
        '''
        super().__init__()
        assert dim % (geo_num_heads + sem_num_heads + t_num_heads) == 0
        self.geo_num_heads = geo_num_heads  # 地理空间注意力头数
        self.sem_num_heads = sem_num_heads
        self.t_num_heads = t_num_heads  # 时间注意力头数
        self.head_dim = dim // (geo_num_heads + sem_num_heads + t_num_heads)  # 每个head的维度
        self.scale = self.head_dim ** -0.5  # 用于缩放QK内积结果
        self.device = device
        self.s_attn_size = s_attn_size
        self.t_attn_size = t_attn_size
        '''每种注意力所占特征维度比例'''
        self.geo_ratio = geo_num_heads / (geo_num_heads + sem_num_heads + t_num_heads)
        self.sem_ratio = sem_num_heads / (geo_num_heads + sem_num_heads + t_num_heads)
        self.t_ratio = 1 - self.geo_ratio - self.sem_ratio
        self.output_dim = output_dim
        '''为每个pattern生成用于查询Q、键K、值V的列表'''
        self.pattern_q_linears = nn.ModuleList([
            nn.Linear(dim, int(dim * self.geo_ratio)) for _ in range(output_dim)
        ])
        self.pattern_k_linears = nn.ModuleList([
            nn.Linear(dim, int(dim * self.geo_ratio)) for _ in range(output_dim)
        ])
        self.pattern_v_linears = nn.ModuleList([
            nn.Linear(dim, int(dim * self.geo_ratio)) for _ in range(output_dim)
        ])

        '''三种注意力机制的Q/K/V'''
        # 地理空间注意力的Q/K/V卷积层
        self.geo_q_conv = nn.Conv2d(dim, int(dim * self.geo_ratio), kernel_size=1, bias=qkv_bias)
        self.geo_k_conv = nn.Conv2d(dim, int(dim * self.geo_ratio), kernel_size=1, bias=qkv_bias)
        self.geo_v_conv = nn.Conv2d(dim, int(dim * self.geo_ratio), kernel_size=1, bias=qkv_bias)
        self.geo_attn_drop = nn.Dropout(attn_drop)

        self.sem_q_conv = nn.Conv2d(dim, int(dim * self.sem_ratio), kernel_size=1, bias=qkv_bias)
        self.sem_k_conv = nn.Conv2d(dim, int(dim * self.sem_ratio), kernel_size=1, bias=qkv_bias)
        self.sem_v_conv = nn.Conv2d(dim, int(dim * self.sem_ratio), kernel_size=1, bias=qkv_bias)
        self.sem_attn_drop = nn.Dropout(attn_drop)

        # 时间注意力的Q/K/V卷积层
        self.t_q_conv = nn.Conv2d(dim, int(dim * self.t_ratio), kernel_size=1, bias=qkv_bias)
        self.t_k_conv = nn.Conv2d(dim, int(dim * self.t_ratio), kernel_size=1, bias=qkv_bias)
        self.t_v_conv = nn.Conv2d(dim, int(dim * self.t_ratio), kernel_size=1, bias=qkv_bias)
        self.t_attn_drop = nn.Dropout(attn_drop)

        '''三种注意力拼接后通过一个线性层还原到原始维度'''
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, x_patterns, pattern_keys, geo_mask=None, sem_mask=None):
        B, T, N, D = x.shape

        '''
        时间注意力
        '''
        # 将输入x从[B, T, N, D]转为[B, D, T, N]，然后通过卷积生成Q、K、V
        t_q = self.t_q_conv(x.permute(0, 3, 1, 2)).permute(0, 3, 2, 1)  # [B, N, T, D_t]
        t_k = self.t_k_conv(x.permute(0, 3, 1, 2)).permute(0, 3, 2, 1)
        t_v = self.t_v_conv(x.permute(0, 3, 1, 2)).permute(0, 3, 2, 1)
        # 将张量重塑为多头形式
        t_q = t_q.reshape(B, N, T, self.t_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)  # [B,N,t_heads,T,head_dim]
        t_k = t_k.reshape(B, N, T, self.t_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        t_v = t_v.reshape(B, N, T, self.t_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        # 计算Q和K的点积，并进行缩放
        t_attn = (t_q @ t_k.transpose(-2, -1)) * self.scale  # [B, N, t_heads, T, T]
        # 对最后一个维度（时间维度）进行softmax，将注意力分数转换为概率分布
        t_attn = t_attn.softmax(dim=-1)  # [B, N, t_heads, T, T]
        # 应用dropout防止过拟合
        t_attn = self.t_attn_drop(t_attn)  # [B, N, t_heads, T, T]
        # 使用注意力权重对V进行加权求和
        t_x = (t_attn @ t_v).transpose(2, 3).reshape(B, N, T, int(D * self.t_ratio)).transpose(1, 2)  # [B,T,N,D_t]

        '''空间注意力：地理geo+语义sem'''
        # 生成地理空间注意力的Q、K、V
        geo_q = self.geo_q_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)  # [B, T, N, D_geo]
        geo_k = self.geo_k_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        for i in range(self.output_dim):
            pattern_q = self.pattern_q_linears[i](x_patterns[..., i])
            pattern_k = self.pattern_k_linears[i](pattern_keys[..., i])
            pattern_v = self.pattern_v_linears[i](pattern_keys[..., i])
            pattern_attn = (pattern_q @ pattern_k.transpose(-2, -1)) * self.scale
            pattern_attn = pattern_attn.softmax(dim=-1)
            geo_k += pattern_attn @ pattern_v
        geo_v = self.geo_v_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        # 将张量重塑为多头形式
        geo_q = geo_q.reshape(B, T, N, self.geo_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        geo_k = geo_k.reshape(B, T, N, self.geo_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        geo_v = geo_v.reshape(B, T, N, self.geo_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        # 计算Q和K的点积，并进行缩放
        geo_attn = (geo_q @ geo_k.transpose(-2, -1)) * self.scale  # [B, N, geo_heads, T, N]
        # 应用地理掩码（限制远距离节点的注意力）
        if geo_mask is not None:
            geo_attn.masked_fill_(geo_mask, float('-inf'))
        # 对注意力分数应用softmax，得到注意力权重
        geo_attn = geo_attn.softmax(dim=-1)
        # 应用dropout防止过拟合
        geo_attn = self.geo_attn_drop(geo_attn)
        # 使用注意力权重对V进行加权求和
        geo_x = (geo_attn @ geo_v).transpose(2, 3).reshape(B, T, N, int(D * self.geo_ratio))  # [B, T, N, D_geo]

        sem_q = self.sem_q_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        sem_k = self.sem_k_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        sem_v = self.sem_v_conv(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        sem_q = sem_q.reshape(B, T, N, self.sem_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        sem_k = sem_k.reshape(B, T, N, self.sem_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        sem_v = sem_v.reshape(B, T, N, self.sem_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        sem_attn = (sem_q @ sem_k.transpose(-2, -1)) * self.scale
        if sem_mask is not None:
            sem_attn.masked_fill_(sem_mask, float('-inf'))
        sem_attn = sem_attn.softmax(dim=-1)
        sem_attn = self.sem_attn_drop(sem_attn)
        sem_x = (sem_attn @ sem_v).transpose(2, 3).reshape(B, T, N, int(D * self.sem_ratio))

        x = self.proj(torch.cat([t_x, geo_x, sem_x], dim=-1))
        x = self.proj_drop(x)
        return x  # [B, T, N, D]


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TemporalSelfAttention(nn.Module):  # 时间自注意力机制
    def __init__(
        self, dim, dim_out, t_attn_size, t_num_heads=6, qkv_bias=False,
        attn_drop=0., proj_drop=0., device=torch.device('cpu'),
    ):
        super().__init__()
        assert dim % t_num_heads == 0
        self.t_num_heads = t_num_heads  # 时间注意力头的数量
        self.head_dim = dim // t_num_heads  # 每个注意力头的维度
        self.scale = self.head_dim ** -0.5  # 防止梯度爆炸
        self.device = device
        self.t_attn_size = t_attn_size

        self.t_q_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=qkv_bias)
        self.t_k_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=qkv_bias)
        self.t_v_conv = nn.Conv2d(dim, dim, kernel_size=1, bias=qkv_bias)
        self.t_attn_drop = nn.Dropout(attn_drop)

        self.proj = nn.Linear(dim, dim_out)  # 对注意力输出做投影
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, T, N, D = x.shape
        t_q = self.t_q_conv(x.permute(0, 3, 1, 2)).permute(0, 3, 2, 1)  # [B, D, T, N]->[B, N, T, D]
        t_k = self.t_k_conv(x.permute(0, 3, 1, 2)).permute(0, 3, 2, 1)
        t_v = self.t_v_conv(x.permute(0, 3, 1, 2)).permute(0, 3, 2, 1)
        '''[B, N, T, D]-->[B, N, T, t_num_heads, head_dim]-->[B, N, t_num_heads, T, head_dim]'''
        t_q = t_q.reshape(B, N, T, self.t_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        t_k = t_k.reshape(B, N, T, self.t_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)
        t_v = t_v.reshape(B, N, T, self.t_num_heads, self.head_dim).permute(0, 1, 3, 2, 4)

        '''
        transformer的self_attention的标准公式
        在每个节点 N 对每个注意力头 t_num_heads 执行时间维度上的self_attention:
        '''
        t_attn = (t_q @ t_k.transpose(-2, -1)) * self.scale

        t_attn = t_attn.softmax(dim=-1)
        t_attn = self.t_attn_drop(t_attn)  # dropout防止过拟合

        t_x = (t_attn @ t_v).transpose(2, 3).reshape(B, N, T, D).transpose(1, 2)  # 加权求和 还原维度成[B,T,N,D]

        x = self.proj(t_x)  # 把D维映射到dim_out维
        x = self.proj_drop(x)  # 正则化 防止过拟合
        return x



class STEncoderBlock(nn.Module):
    def __init__(
        self, dim, s_attn_size, t_attn_size, geo_num_heads=4, sem_num_heads=2, t_num_heads=2, mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
        drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, device=torch.device('cpu'), type_ln="pre", output_dim=1,
    ):
        '''
        :param dim: 输入的特征维度
        :param s_attn_size: 空间注意力的窗口大小
        :param t_attn_size: 时间注意力的窗口大小
        :param geo_num_heads: 地理注意力的多头数量
        :param sem_num_heads: 语义注意力的多头数量
        :param t_num_heads: 时间注意力的多头数量
        :param mlp_ratio: FFN 隐藏层的扩展比（默认是 4×）
        :param qkv_bias:
        :param drop: dropout 概率
        :param attn_drop: attention dropout 概率
        :param drop_path: drop path 概率（残差随机丢弃）
        :param act_layer:
        :param norm_layer: 归一化层
        :param device:
        :param type_ln: 归一化策略 'pre' 表示 Pre-LN Transformer，'post' 表示 Post-LN Transformer
        :param output_dim: 模型的预测目标维度数量（一般是 1）
        '''
        super().__init__()
        self.type_ln = type_ln
        self.norm1 = norm_layer(dim)
        self.st_attn = STSelfAttention(
            dim, s_attn_size, t_attn_size, geo_num_heads=geo_num_heads, sem_num_heads=sem_num_heads, t_num_heads=t_num_heads, qkv_bias=qkv_bias,
            attn_drop=attn_drop, proj_drop=drop, device=device, output_dim=output_dim,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()  # 随机残差丢弃
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)  # 前馈神经网络层数
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, x_patterns, pattern_keys, geo_mask=None, sem_mask=None):
        '''
        :param x: 数据输入shape[B,T,N,D]
        :param x_patterns: 部分数据，[B,T,N,D,output_dim] 最后一维指的是模式数量 作为Q矩阵（参与注意力计算）
        :param pattern_keys: 作为K和V矩阵（参与注意力计算）
        :param geo_mask:  [B, T, geo_heads, N, N]  地理掩码 掩蔽掉不可达的节点或者无效边
        :param sem_mask: 语义掩码
        :return:
        '''
        if self.type_ln == 'pre':  # 前置层归一化
            x = x + self.drop_path(self.st_attn(self.norm1(x), x_patterns, pattern_keys, geo_mask=geo_mask, sem_mask=sem_mask))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        elif self.type_ln == 'post':  # 后置层归一化
            x = self.norm1(x + self.drop_path(self.st_attn(x, x_patterns, pattern_keys, geo_mask=geo_mask, sem_mask=sem_mask)))
            x = self.norm2(x + self.drop_path(self.mlp(x)))
        return x


class PDFormer(AbstractTrafficStateModel):
    def __init__(self, config, data_feature):
        print("--------进入PDFormer类__init__()----------")
        super().__init__(config, data_feature)

        self._scaler = self.data_feature.get('scaler')  # 数据标准化器
        self.num_nodes = self.data_feature.get("num_nodes", 1)  # 交通节点数量
        self.feature_dim = self.data_feature.get("feature_dim", 1)  # 输入特征维度
        self.ext_dim = self.data_feature.get("ext_dim", 0)
        self.num_batches = self.data_feature.get('num_batches', 1)
        self.dtw_matrix = self.data_feature.get('dtw_matrix')  # dtw矩阵
        self.adj_mx = data_feature.get('adj_mx')  # 空间邻接矩阵（物理拓扑）
        sd_mx = data_feature.get('sd_mx')  # 空间距离矩阵（地理距离）
        sh_mx = data_feature.get('sh_mx')
        self._logger = getLogger()
        self.dataset = config.get('dataset')  # 从配置中获取数据集名称

        self.embed_dim = config.get('embed_dim', 64)  # 嵌入维度 默认64
        self.skip_dim = config.get("skip_dim", 256)  # 跳层维度 默认256
        lape_dim = config.get('lape_dim', 8)  # 拉普拉斯特征向量维度 默认8
        geo_num_heads = config.get('geo_num_heads', 4)  # 地理注意力多头数量 默认4
        sem_num_heads = config.get('sem_num_heads', 2)  # 语义注意力多头数量 默认2
        t_num_heads = config.get('t_num_heads', 2)  # 时间注意力多头数量 默认2
        mlp_ratio = config.get("mlp_ratio", 4)  # MLP扩展比例。指多层感知器（MLP）中隐藏层神经元数量相对于输入/输出层神经元数量的缩放系数，通常用于平衡模型复杂度与计算效率
        qkv_bias = config.get("qkv_bias", True)  # QKV是否使用偏置
        drop = config.get("drop", 0.)
        attn_drop = config.get("attn_drop", 0.)
        drop_path = config.get("drop_path", 0.3)
        self.s_attn_size = config.get("s_attn_size", 3)  # 空间注意力窗口大小
        self.t_attn_size = config.get("t_attn_size", 3)  # 时间注意力窗口大小
        enc_depth = config.get("enc_depth", 6)  # 编码器层数
        type_ln = config.get("type_ln", "pre")  # 层归一化类型（pre/post）
        self.type_short_path = config.get("type_short_path", "hop")

        self.output_dim = config.get('output_dim', 1)  # 预测目标维度数量（一般是 1）
        self.input_window = config.get("input_window", 12)  # 输入时间步长
        self.output_window = config.get('output_window', 12)  # 输出预测步长
        add_time_in_day = config.get("add_time_in_day", True)  # 是否添加一天内时间特征
        add_day_in_week = config.get("add_day_in_week", True)  # 是否添加一周内时间特征
        self.device = config.get('device', torch.device('cpu'))
        self.world_size = config.get('world_size', 1)  # 训练设备数量
        self.huber_delta = config.get('huber_delta', 1)  # 损失函数的huber损失阈值
        self.quan_delta = config.get('quan_delta', 0.25)  # 损失函数的quan损失阈值
        self.far_mask_delta = config.get('far_mask_delta', 5)  # 距离掩码阈值
        self.dtw_delta = config.get('dtw_delta', 5)  # dtw邻居数量

        self.use_curriculum_learning = config.get('use_curriculum_learning', True)
        self.step_size = config.get('step_size', 2500)  # 更新预测长度的步数
        self.max_epoch = config.get('max_epoch', 200)  # 最大训练轮数
        self.task_level = config.get('task_level', 0)  # 任务级别
        '''
        Curriculum Learning: 训练早期，模型只预测前几个时间步，随着训练进展，逐步学习预测更多时间步，直到最终output_window
        step_size: 控制多少个batch后增加一个时间步的训练目标
        '''
        if self.max_epoch * self.num_batches * self.world_size < self.step_size * self.output_window:
            self._logger.warning('Parameter `step_size` is too big with {} epochs and '
                                 'the model cannot be trained for all time steps.'.format(self.max_epoch))
        if self.use_curriculum_learning:
            self._logger.info('Use use_curriculum_learning!')

        '''掩码构造'''
        if self.type_short_path == "dist":
            distances = sd_mx[~np.isinf(sd_mx)].flatten()  # 使用标准化的欧几里得空间距离（sd_mx）来构造掩码
            std = distances.std()
            sd_mx = np.exp(-np.square(sd_mx / std))
            self.far_mask = torch.zeros(self.num_nodes, self.num_nodes).to(self.device)
            self.far_mask[sd_mx < self.far_mask_delta] = 1
            self.far_mask = self.far_mask.bool()
        else:
            sh_mx = sh_mx.T  # 使用跳数矩阵（sh_mx）控制地理注意力
            # 地理掩码（跳数超过阈值的为True）
            self.geo_mask = torch.zeros(self.num_nodes, self.num_nodes).to(self.device)
            self.geo_mask[sh_mx >= self.far_mask_delta] = 1
            self.geo_mask = self.geo_mask.bool()
            '''基于DTW距离矩阵，只允许与前dtw_delta个最相似节点进行注意力交互'''
            # 语义掩码（DTW相似度最低的节点为True）
            self.sem_mask = torch.ones(self.num_nodes, self.num_nodes).to(self.device)
            sem_mask = self.dtw_matrix.argsort(axis=1)[:, :self.dtw_delta]  # 所有位置初始为1
            for i in range(self.sem_mask.shape[0]):
                self.sem_mask[i][sem_mask[i]] = 0  # 前dtw_delta个最近的节点设为0（允许注意力）
            self.sem_mask = self.sem_mask.bool()

        self.pattern_keys = torch.from_numpy(data_feature.get('pattern_keys')).float().to(self.device)
        self.pattern_embeddings = nn.ModuleList([
            TokenEmbedding(self.s_attn_size, self.embed_dim) for _ in range(self.output_dim)
        ])

        '''
        嵌入层构建：用于将原始交通序列编码为高维特征  输入交通流X:[B,T,N,D]->嵌入后:[B,T,N,embed_dim]
        self.feature_dim - self.ext_dim: 只用主特征（不含时间等外部特征）
        embed_dim: 编码后的输出维度
        lape_dim: 拉普拉斯特征维度，用于编码图结构
        adj_mx: 邻接矩阵，用于图卷积或位置嵌入
        add_time_in_day/add_day_in_week: 是否添加周期时间嵌入
        '''
        self.enc_embed_layer = DataEmbedding(
            self.feature_dim - self.ext_dim, self.embed_dim, lape_dim, self.adj_mx, drop=drop,
            add_time_in_day=add_time_in_day, add_day_in_week=add_day_in_week, device=self.device,
        )

        enc_dpr = [x.item() for x in torch.linspace(0, drop_path, enc_depth)]

        # 编码器（STEncoderBlock）模块构建（6块）
        self.encoder_blocks = nn.ModuleList([
            STEncoderBlock(
                dim=self.embed_dim, s_attn_size=self.s_attn_size, t_attn_size=self.t_attn_size, geo_num_heads=geo_num_heads, sem_num_heads=sem_num_heads, t_num_heads=t_num_heads,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop, attn_drop=attn_drop, drop_path=enc_dpr[i], act_layer=nn.GELU,
                norm_layer=partial(nn.LayerNorm, eps=1e-6), device=self.device, type_ln=type_ln, output_dim=self.output_dim,
            ) for i in range(enc_depth)
        ])

        # 跳跃连接层（每层STEncoderBlock一个连接层） 对应论文中的输出层部分的设计
        self.skip_convs = nn.ModuleList([
            nn.Conv2d(  # embed_dim-->skip_dim
                in_channels=self.embed_dim, out_channels=self.skip_dim, kernel_size=1,
            ) for _ in range(enc_depth)
        ])

        # 输出卷积层（调整时间维度）
        self.end_conv1 = nn.Conv2d(
            in_channels=self.input_window, out_channels=self.output_window, kernel_size=1, bias=True,
        )

        # 输出卷积层（调整特征维度）
        self.end_conv2 = nn.Conv2d(
            in_channels=self.skip_dim, out_channels=self.output_dim, kernel_size=1, bias=True,
        )

    def forward(self, batch, lap_mx=None):

        '''
        1, pattern构造与编码
        2, 输入数据嵌入
        3, Encoder块的堆叠处理
        4, Skip连接累加
        5, 卷积预测输出
        '''
        x = batch['X']  # 取出输入的交通流数据张量，维度[B,T,N,D]
        T = x.shape[1]  # 记录时间步长度

        x_pattern_list = []
        for i in range(self.s_attn_size):
            x_pattern = F.pad(
                x[:, :T + i + 1 - self.s_attn_size, :, :self.output_dim],  # x形状[B, T, N, D]
                (0, 0, 0, 0, self.s_attn_size - 1 - i, 0),
                "constant", 0,
            ).unsqueeze(-2)  # 在倒数第二个维度添加一个维度(B,T,N,output_dim)-->(B,T,N,1,output_dim)
            x_pattern_list.append(x_pattern)  # 列表存放了3个:[(B,T,N,1,output_dim),(B,T,N,1,output_dim),(B,T,N,1,output_dim)]
        # 在倒数第二个维度进行拼接
        x_patterns = torch.cat(x_pattern_list, dim=-2)  # (B, T, N, s_attn_size, output_dim)

        x_pattern_list = []
        pattern_key_list = []
        for i in range(self.output_dim):
            x_pattern_list.append(self.pattern_embeddings[i](x_patterns[..., i]).unsqueeze(-1))
            pattern_key_list.append(self.pattern_embeddings[i](self.pattern_keys[..., i]).unsqueeze(-1))
        x_patterns = torch.cat(x_pattern_list, dim=-1)   # 内容
        pattern_keys = torch.cat(pattern_key_list, dim=-1)  # 索引

        # x:[B,T,N,D]  lap_mx:[N, lape_dim]
        enc = self.enc_embed_layer(x, lap_mx)  # 特征嵌入层 x[B,T,N,D]-->[B,T,N,embed_dim]

        '''
        编码器堆叠+Skip Connection累加：
        1，多个STEncoder块对enc进行堆叠处理
        2，每一层：输入--时空嵌入+多pattern空间结构   输出：时空融合特征
          每一层输出enc：先permute(0,3,2,1)成[B,embed_dim,N,T],然后通过一维conv映射到skip_dim
        3，所有层的skip结果逐层相加，得到：[B,skip_dim,N,T]
        '''
        skip = 0
        for i, encoder_block in enumerate(self.encoder_blocks):
            enc = encoder_block(enc, x_patterns, pattern_keys, self.geo_mask, self.sem_mask)
            skip += self.skip_convs[i](enc.permute(0, 3, 2, 1))
        # [B,skip_dim,N,T]--> [B,T,N,skip_dim] --> [B,output_window,N,skip_dim]
        skip = self.end_conv1(F.relu(skip.permute(0, 3, 2, 1)))
        # [B, output_window, N, skip_dim] --> [B,output_window,N,output_dim]
        skip = self.end_conv2(F.relu(skip.permute(0, 3, 2, 1)))
        return skip.permute(0, 3, 2, 1)  # [B,output_window,N,output_dim]

    def get_loss_func(self, set_loss):
        if set_loss.lower() not in ['mae', 'mse', 'rmse', 'mape', 'logcosh', 'huber', 'quantile', 'masked_mae',
                                           'masked_mse', 'masked_rmse', 'masked_mape', 'masked_huber', 'r2', 'evar']:
            self._logger.warning('Received unrecognized train loss function, set default mae loss func.')
        if set_loss.lower() == 'mae':
            lf = loss.masked_mae_torch
        elif set_loss.lower() == 'mse':
            lf = loss.masked_mse_torch
        elif set_loss.lower() == 'rmse':
            lf = loss.masked_rmse_torch
        elif set_loss.lower() == 'mape':
            lf = loss.masked_mape_torch
        elif set_loss.lower() == 'logcosh':
            lf = loss.log_cosh_loss
        elif set_loss.lower() == 'huber':
            lf = partial(loss.huber_loss, delta=self.huber_delta)
        elif set_loss.lower() == 'quantile':
            lf = partial(loss.quantile_loss, delta=self.quan_delta)
        elif set_loss.lower() == 'masked_mae':
            lf = partial(loss.masked_mae_torch, null_val=0)
        elif set_loss.lower() == 'masked_mse':
            lf = partial(loss.masked_mse_torch, null_val=0)
        elif set_loss.lower() == 'masked_rmse':
            lf = partial(loss.masked_rmse_torch, null_val=0)
        elif set_loss.lower() == 'masked_mape':
            lf = partial(loss.masked_mape_torch, null_val=0)
        elif set_loss.lower() == 'masked_huber':
            lf = partial(loss.masked_huber_loss, delta=self.huber_delta, null_val=0)
        elif set_loss.lower() == 'r2':
            lf = loss.r2_score_torch
        elif set_loss.lower() == 'evar':
            lf = loss.explained_variance_score_torch
        else:
            lf = loss.masked_mae_torch
        return lf

    def calculate_loss_without_predict(self, y_true, y_predicted, batches_seen=None, set_loss='masked_mae'):
        lf = self.get_loss_func(set_loss=set_loss)

        y_true = self._scaler.inverse_transform(y_true[..., :self.output_dim])  # 反归一化 选择预测的前面output_dim=1个变量
        y_predicted = self._scaler.inverse_transform(y_predicted[..., :self.output_dim])

        if self.training:
            if batches_seen % self.step_size == 0 and self.task_level < self.output_window:
                self.task_level += 1  # 训练到的时间步
                self._logger.info('Training: task_level increase from {} to {}'.format(
                    self.task_level - 1, self.task_level))
                self._logger.info('Current batches_seen is {}'.format(batches_seen))
            if self.use_curriculum_learning:  # 课程学习，启用则计算前task_level个损失
                return lf(y_predicted[:, :self.task_level, :, :], y_true[:, :self.task_level, :, :])
            else:  # 否则计算所有时间步的损失
                return lf(y_predicted, y_true)
        else:
            return lf(y_predicted, y_true)

    def calculate_loss(self, batch, batches_seen=None, lap_mx=None):
        y_true = batch['y']  # 从batch中取出标签y_true
        y_predicted = self.predict(batch, lap_mx)  # 调用predict得到模型预测值y_predict
        return self.calculate_loss_without_predict(y_true, y_predicted, batches_seen)  # 调用calculate_loss_without_predict计算二者之间损失

    def predict(self, batch, lap_mx=None):
        return self.forward(batch, lap_mx)
