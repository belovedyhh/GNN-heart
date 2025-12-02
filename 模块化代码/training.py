"""
训练与损失模块
"""
import torch
import torch.nn.functional as F


def sample_negative_edges(edge_index, num_nodes, num_samples=None, device=None):
    if device is None:
        device = edge_index.device
    if num_samples is None:
        num_samples = edge_index.size(1)
    pos = set()
    for i in range(edge_index.size(1)):
        u, v = int(edge_index[0, i]), int(edge_index[1, i])
        if u != v:
            pos.add((u, v)); pos.add((v, u))
    ni = torch.randint(0, num_nodes, (num_samples,), device=device)
    nj = torch.randint(0, num_nodes, (num_samples,), device=device)
    for _ in range(3):
        bad = (ni == nj)
        idx = bad.nonzero(as_tuple=True)[0]
        for k in idx.tolist():
            if (int(ni[k].item()), int(nj[k].item())) in pos:
                bad[k] = True
        if len(idx) == 0:
            break
        ni[idx] = torch.randint(0, num_nodes, (len(idx),), device=device)
        nj[idx] = torch.randint(0, num_nodes, (len(idx),), device=device)
    return torch.stack([ni, nj], dim=0)


def compute_reconstruction_loss_sparse(z, edge_index, edge_attr):
    z = F.normalize(z, dim=1)
    ei, ew = edge_index, edge_attr.view(-1).clamp(min=0)
    pos_sim = (z[ei[0]] * z[ei[1]]).sum(dim=1).clamp(min=0)
    pos_tgt = ew / (ew.max() + 1e-12)
    recon_pos = F.mse_loss(pos_sim, pos_tgt)
    neg_idx = sample_negative_edges(ei, z.size(0), device=z.device)
    neg_sim = (z[neg_idx[0]] * z[neg_idx[1]]).sum(dim=1).clamp(min=0)
    recon_neg = (neg_sim ** 2).mean()
    return 0.5 * (recon_pos + recon_neg), neg_idx


def train_gnn_feature_extractor(model, data, num_epochs=200, lr=0.001, weight_decay=1e-4,
                               reconstruction_weight=1.0, contrastive_weight=0.1,
                               reg_weight=0.01, tau=0.2, margin=0.0, random_state=42):
    torch.manual_seed(random_state)
    import numpy as np
    np.random.seed(random_state)

    if torch.cuda.is_available():
        torch.cuda.empty_cache(); torch.cuda.synchronize()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    data = data.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.7, patience=30)
    model.train(); losses = []

    # 新增：sim_weight 控制 similarity_features 损失项权重
    # 只对 GAT 原生输出加损失
    gat_recon_weight = 0.5
    gat_contrastive_weight = 0.05
    align_weight = 0.05  # GCN/GAT 输出轻微对齐损失权重
    for _ in range(num_epochs):
        optimizer.zero_grad()
        gcn_features, gat_features, node_embeddings = model(data.x, data.edge_index, data.edge_attr)
        # 主分支重构损失
        recon_loss, neg_idx = compute_reconstruction_loss_sparse(node_embeddings, data.edge_index, data.edge_attr)
        z = F.normalize(node_embeddings, dim=1)
        pos_sim = (z[data.edge_index[0]] * z[data.edge_index[1]]).sum(dim=1)
        neg_sim = (z[neg_idx[0]] * z[neg_idx[1]]).sum(dim=1)
        contrastive_loss = -torch.log(torch.sigmoid((pos_sim - neg_sim - margin) / tau) + 1e-9).mean()
        reg_loss = torch.norm(node_embeddings, p=2, dim=1).mean()
        # GAT 路径重构损失（直接用 gat_features）
        gat_recon_loss, gat_neg_idx = compute_reconstruction_loss_sparse(gat_features, data.edge_index, data.edge_attr)
        z_gat = F.normalize(gat_features, dim=1)
        pos_sim_gat = (z_gat[data.edge_index[0]] * z_gat[data.edge_index[1]]).sum(dim=1)
        neg_sim_gat = (z_gat[gat_neg_idx[0]] * z_gat[gat_neg_idx[1]]).sum(dim=1)
        contrastive_loss_gat = -torch.log(torch.sigmoid((pos_sim_gat - neg_sim_gat - margin) / tau) + 1e-9).mean()
        # GCN/GAT 输出轻微对齐损失
        align_loss = F.mse_loss(gcn_features, gat_features.detach())
        total_loss = (
            reconstruction_weight * recon_loss
            + contrastive_weight * contrastive_loss
            + reg_weight * reg_loss
            + gat_recon_weight * gat_recon_loss
            + gat_contrastive_weight * contrastive_loss_gat
            + align_weight * align_loss
        )
        total_loss.backward(); optimizer.step(); losses.append(total_loss.item()); scheduler.step(total_loss)
    return losses
