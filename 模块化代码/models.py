"""
GNN模型定义模块
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv
from .utils import edge_weight_smoothing


class GNNFeatureExtractor(nn.Module):
    """GNN特征提取器 - 用于学习节点表示和相似性建模"""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, dropout=0.3, gat_heads=4, num_gat_layers=2):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.num_gat_layers = num_gat_layers

        self.input_projection = nn.Linear(input_dim, hidden_dim)

        # GCN层数由num_layers参数控制
        self.gcn_layers = nn.ModuleList([GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)])
        # 启用基于边特征的注意力（edge_attr），假设边相似度为标量 -> edge_dim=1
        self.gat_layers = nn.ModuleList([
            GATConv(
                hidden_dim,
                hidden_dim,
                heads=gat_heads,
                concat=False,
                dropout=dropout,
                edge_dim=1  # 关键：让 GATConv 使用 edge_attr（形状 [E, 1]）
            ) for _ in range(num_gat_layers)
        ])

        self.feature_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x, edge_index, edge_attr=None, return_attention=False):
        x = F.relu(self.input_projection(x))
        
        # ========== 纯GCN路径: 严格2层图卷积+激活, 不做额外邻居平均 ==========
        gcn_features = x
        for gcn_layer in self.gcn_layers:
            gcn_features = F.dropout(F.relu(gcn_layer(gcn_features, edge_index, edge_weight=edge_attr)), p=self.dropout, training=self.training)
        
        # ========== GAT路径 ==========
        gat_features = x
        attention_weights = []
        for gat_layer in self.gat_layers:
            gat_edge_attr = None
            if edge_attr is not None:
                gat_edge_attr = edge_attr if edge_attr.dim() > 1 else edge_attr.unsqueeze(-1)
            if return_attention:
                gat_features, att = gat_layer(
                    gat_features,
                    edge_index,
                    edge_attr=gat_edge_attr,
                    return_attention_weights=True
                )
                attention_weights.append(att)
            else:
                gat_features = gat_layer(
                    gat_features,
                    edge_index,
                    edge_attr=gat_edge_attr
                )
            gat_features = F.dropout(F.relu(gat_features), p=self.dropout, training=self.training)
        
        # ========== 融合路径: GCN + GAT 特征拼接后经MLP ==========
        combined = torch.cat([gcn_features, gat_features], dim=1)
        node_embeddings = self.feature_fusion(combined)
        
        # ========== 融合后可选平滑(仅对融合后的node_embeddings,不动gcn_features) ==========
        if edge_attr is not None:
            node_embeddings = edge_weight_smoothing(node_embeddings, edge_index, edge_attr.view(-1), x.size(0))
        
        # 直接输出 gcn_features(纯GCN,无平滑), gat_features, 融合后的node_embeddings(可能经过平滑)
        if return_attention:
            return gcn_features, gat_features, node_embeddings, attention_weights
        return gcn_features, gat_features, node_embeddings
