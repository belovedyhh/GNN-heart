"""
工具函数模块
包含随机种子设置、边权重平滑等基础工具函数
"""
import os
import random
import numpy as np
import torch


def set_random_seeds(seed=42):
    """设置所有随机种子以确保可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def edge_weight_smoothing(z, edge_index, edge_weight, num_nodes):
    """
    基于edge_weight的平滑操作
    使用归一化权重的拉普拉斯式平滑,并添加残差连接
    
    优势:
    1. 利用图结构信息进行特征平滑
    2. 保持原始特征的同时融入邻居信息
    3. 残差连接确保梯度流动和特征保持
    
    Args:
        z: 节点特征张量
        edge_index: 边索引
        edge_weight: 边权重
        num_nodes: 节点数量
        
    Returns:
        平滑后的节点特征
    """
    node_out_sum = torch.zeros(num_nodes, device=edge_weight.device)
    node_out_sum.index_add_(0, edge_index[0], edge_weight)
    rw = edge_weight / (node_out_sum[edge_index[0]] + 1e-12)
    out = torch.zeros_like(z)
    out.index_add_(0, edge_index[0], z[edge_index[1]] * rw.unsqueeze(-1))
    # 残差连接: 80%原始特征 + 20%平滑特征
    return 0.8 * z + 0.2 * out
