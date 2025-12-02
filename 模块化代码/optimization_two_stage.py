"""
两阶段优化模块
==============
阶段1: 图结构参数优化 (轻量级GNN + 网格搜索)
阶段2: GNN模型超参数优化 (Optuna + 固定图)
"""
import os
import time
import numpy as np
import torch
import optuna
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from torch_geometric.data import Data

from .graph_construction import create_graph_from_tabular_data
from .models import GNNFeatureExtractor
from .training import train_gnn_feature_extractor
from .clustering import extract_features_and_cluster


# ==================== 工具函数 ====================

def _safe_get_embeddings(model, data):
    """安全获取模型嵌入"""
    model.eval()
    with torch.no_grad():
        if hasattr(model, "extract_features"):
            z = model.extract_features(data.x, data.edge_index, getattr(data, 'edge_attr', None))
        elif hasattr(model, "encoder"):
            z = model.encoder(data.x, data.edge_index, getattr(data, 'edge_attr', None))
        else:
            out = model(data.x, data.edge_index, getattr(data, 'edge_attr', None))
            # 模型返回 (gcn_features, gat_features, node_embeddings)
            if isinstance(out, tuple) and len(out) == 3:
                z = out[2]  # 使用融合后的 node_embeddings
            elif isinstance(out, tuple):
                z = out[0]
            else:
                z = out
    return z.detach().cpu().numpy()


def _eval_cluster_scores(emb, n_clusters_range, random_state=0):
    """评估不同聚类数的得分"""
    best = None
    rows = []
    
    for K in n_clusters_range:
        lab = KMeans(n_clusters=K, n_init=10, random_state=random_state).fit_predict(emb)
        
        try:
            sil = silhouette_score(emb, lab)
        except Exception:
            sil = float('nan')
        
        try:
            ch = calinski_harabasz_score(emb, lab)
        except Exception:
            ch = float('nan')
        
        try:
            db = davies_bouldin_score(emb, lab)
        except Exception:
            db = float('nan')
        
        rows.append((K, sil, ch, db))
        
        if best is None or (not np.isnan(sil) and sil > best[1]):
            best = (K, sil, ch, db)
    
    return rows, best


# ==================== 阶段1: 图结构优化 ====================

def run_graph_structure_optimization(
    df,
    alpha_list=[0.3, 0.4, 0.5, 0.6, 0.7],
    beta_list=[0.4, 0.5, 0.6, 0.7, 0.8],
    k_list=[5, 8, 10, 12, 15],
    n_clusters_range=[2, 3, 4, 5, 6],
    train_epochs=30,
    random_state=42,
    output_dir='./results/'
):
    """
    阶段1: 图结构参数网格搜索
    
    使用固定的轻量级GNN,快速评估不同图构建参数组合。
    目标是找到最优的 (alpha, beta, k) 组合。
    
    参数:
        df: 数据DataFrame
        alpha_list: alpha参数候选列表
        beta_list: beta参数候选列表
        k_list: k-近邻参数候选列表
        n_clusters_range: 聚类数范围
        train_epochs: 训练轮数(轻量级,建议30-50)
        random_state: 随机种子
        output_dir: 结果保存目录
    
    返回:
        best_graph_params: (alpha, beta, k) 最优图参数
        best_graph_data: 最优图的PyG Data对象
        saved_graph_path: 保存的图文件路径
    """
    torch.manual_seed(random_state)
    np.random.seed(random_state)
    
    total_combos = len(alpha_list) * len(beta_list) * len(k_list)
    print(f"\n网格搜索配置:")
    print(f"  - alpha: {len(alpha_list)} 个候选值")
    print(f"  - beta:  {len(beta_list)} 个候选值")
    print(f"  - k:     {len(k_list)} 个候选值")
    print(f"  - 总组合数: {total_combos}")
    print(f"  - 训练轮数: {train_epochs} (轻量级)")
    print(f"  - 聚类数范围: {min(n_clusters_range)}-{max(n_clusters_range)}")
    print("-"*80)
    
    results = []
    best_overall = None
    
    # 固定的轻量级GNN配置
    input_dim = df.shape[1]
    hidden_dim = min(128, max(32, input_dim))
    
    print(f"\n开始网格搜索...")
    print(f"{'序号':<8} {'alpha':<7} {'beta':<7} {'k':<5} {'最优n':<7} "
          f"{'轮廓系数':<12} {'CH指数':<12} {'DB指数':<12} {'耗时(s)':<10}")
    print("-"*95)
    
    combo_idx = 0
    for alpha in alpha_list:
        for beta in beta_list:
            for k in k_list:
                combo_idx += 1
                
                # 构建图
                edge_index, edge_attr = create_graph_from_tabular_data(
                    df, k=k, alpha=alpha, beta=beta, random_state=random_state
                )
                
                x = torch.tensor(df.values, dtype=torch.float32)
                data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
                
                # 创建轻量级GNN
                model = GNNFeatureExtractor(
                    input_dim=input_dim,
                    hidden_dim=hidden_dim,
                    output_dim=hidden_dim,
                    num_layers=3,
                    dropout=0.3,
                    gat_heads=4,
                    num_gat_layers=2
                )
                
                data = data.to(next(model.parameters()).device)
                
                # 快速训练
                t0 = time.time()
                _ = train_gnn_feature_extractor(
                    model, data,
                    num_epochs=train_epochs,
                    lr=1e-3,
                    weight_decay=1e-4,
                    reconstruction_weight=1.0,
                    contrastive_weight=0.1,
                    reg_weight=0.01,
                    random_state=random_state
                )
                duration = time.time() - t0
                
                # 提取嵌入并评估
                emb = _safe_get_embeddings(model, data)
                rows, bestK = _eval_cluster_scores(emb, n_clusters_range, random_state)
                
                K_opt, sil, ch, db = bestK
                
                print(f"{combo_idx}/{total_combos:<5} {alpha:<7.2f} {beta:<7.2f} {k:<5} {K_opt:<7} "
                      f"{sil:<12.4f} {ch:<12.1f} {db:<12.3f} {duration:<10.1f}")
                
                results.append({
                    'alpha': alpha,
                    'beta': beta,
                    'k': k,
                    'best_K': K_opt,
                    'silhouette': sil,
                    'ch_score': ch,
                    'db_score': db,
                    'duration': duration
                })
                
                # 更新全局最优
                if (best_overall is None) or (not np.isnan(sil) and sil > best_overall['silhouette']):
                    best_overall = {
                        'alpha': alpha,
                        'beta': beta,
                        'k': k,
                        'best_K': K_opt,
                        'silhouette': sil,
                        'ch_score': ch,
                        'db_score': db,
                        'data': data,
                        'edge_index': edge_index,
                        'edge_attr': edge_attr
                    }
    
    print("-"*95)
    print(f"\n阶段1完成! 已评估 {total_combos} 个图结构组合")
    print(f"\n最优图结构参数:")
    print(f"  - alpha:      {best_overall['alpha']:.2f}")
    print(f"  - beta:       {best_overall['beta']:.2f}")
    print(f"  - k:          {best_overall['k']}")
    print(f"  - 最优聚类数: {best_overall['best_K']}")
    print(f"  - 轮廓系数:   {best_overall['silhouette']:.4f}")
    print(f"  - CH指数:     {best_overall['ch_score']:.1f}")
    print(f"  - DB指数:     {best_overall['db_score']:.3f}")
    
    # 保存最优图
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, 'stage1_best_graph.pt')
    
    torch.save({
        'edge_index': best_overall['edge_index'],
        'edge_attr': best_overall['edge_attr'],
        'x': best_overall['data'].x,
        'alpha': best_overall['alpha'],
        'beta': best_overall['beta'],
        'k': best_overall['k'],
        'best_K': best_overall['best_K'],
        'num_nodes': best_overall['data'].x.size(0),
        'num_features': best_overall['data'].x.size(1)
    }, save_path)
    
    print(f"\n✓ 最优图已保存: {save_path}")
    
    # 保存所有结果到CSV
    import pandas as pd
    results_df = pd.DataFrame(results)
    results_csv_path = os.path.join(output_dir, 'stage1_grid_search_results.csv')
    results_df.to_csv(results_csv_path, index=False)
    print(f"✓ 网格搜索详细结果已保存: {results_csv_path}")
    
    best_params = (best_overall['alpha'], best_overall['beta'], best_overall['k'], best_overall['best_K'])
    
    return best_params, best_overall['data'], save_path


def load_best_graph(graph_path):
    """
    加载阶段1保存的最优图
    
    参数:
        graph_path: 图文件路径
    
    返回:
        data: PyG Data对象
        params: (alpha, beta, k, best_K) 图参数元组
    """
    if not os.path.exists(graph_path):
        raise FileNotFoundError(f"图文件不存在: {graph_path}")
    
    saved = torch.load(graph_path)
    
    data = Data(
        x=saved['x'],
        edge_index=saved['edge_index'],
        edge_attr=saved['edge_attr']
    )
    
    best_K = saved.get('best_K', None)  # 兼容旧版本保存的图
    params = (saved['alpha'], saved['beta'], saved['k'], best_K)
    
    print(f"✓ 图加载成功")
    print(f"  - 节点数: {saved['num_nodes']}")
    print(f"  - 特征数: {saved['num_features']}")
    print(f"  - 边数:   {saved['edge_index'].size(1)}")
    
    return data, params


# ==================== 阶段2: GNN模型优化 ====================

def run_gnn_model_optimization(
    X_df,
    y_true,
    fixed_graph_data,
    n_trials=50,
    timeout=3600,
    random_state=42
):
    """
    阶段2: GNN模型超参数优化 (使用固定图)
    
    在固定的图结构上,使用Optuna优化GNN模型的架构和训练超参数。
    不再重建图,大幅提升效率。
    
    参数:
        X_df: 特征DataFrame
        y_true: 真实标签(可选)
        fixed_graph_data: 固定的图结构(PyG Data对象)
        n_trials: Optuna试验次数
        timeout: 超时时间(秒)
        random_state: 随机种子
    
    返回:
        study: Optuna Study对象
        best_model: 最优GNN模型
        final_data: 最终使用的图数据
    """
    print(f"\n阶段2配置:")
    print(f"  - Optuna试验次数: {n_trials}")
    print(f"  - 超时时间: {timeout}秒")
    print(f"  - 图结构: 固定(不重建)")
    print("-"*80)
    
    # 定义优化目标函数
    def objective(trial):
        trial_seed = random_state + trial.number
        torch.manual_seed(trial_seed)
        np.random.seed(trial_seed)
        
        try:
            # 只优化GNN参数,不重建图!
            params = {
                'hidden_dim': trial.suggest_categorical('hidden_dim', [32, 64, 128, 256]),
                'output_dim': trial.suggest_categorical('output_dim', [32, 64, 128]),
                'num_layers': trial.suggest_int('num_layers', 2, 5),
                'dropout': trial.suggest_float('dropout', 0.1, 0.5),
                'gat_heads': trial.suggest_categorical('gat_heads', [2, 4, 8]),
                'num_gat_layers': trial.suggest_int('num_gat_layers', 1, 3),
                'num_epochs': trial.suggest_int('num_epochs', 100, 500),
                'lr': trial.suggest_float('lr', 1e-4, 1e-2, log=True),
                'weight_decay': trial.suggest_float('weight_decay', 1e-5, 1e-3, log=True),
                'reconstruction_weight': trial.suggest_float('reconstruction_weight', 0.5, 2.0),
                'contrastive_weight': trial.suggest_float('contrastive_weight', 0.05, 1.0),
                'reg_weight': trial.suggest_float('reg_weight', 0.001, 0.1, log=True),
                'tau': trial.suggest_float('tau', 0.1, 1.0),
                'margin': trial.suggest_float('margin', 0.0, 0.5)
            }
            
            # 使用固定的图结构
            input_dim = X_df.shape[1]
            
            # 创建GNN模型
            model = GNNFeatureExtractor(
                input_dim=input_dim,
                hidden_dim=params['hidden_dim'],
                output_dim=params['output_dim'],
                num_layers=params['num_layers'],
                dropout=params['dropout'],
                gat_heads=params['gat_heads'],
                num_gat_layers=params['num_gat_layers']
            )
            
            # 训练模型
            train_gnn_feature_extractor(
                model, fixed_graph_data,
                num_epochs=params['num_epochs'],
                lr=params['lr'],
                weight_decay=params['weight_decay'],
                reconstruction_weight=params['reconstruction_weight'],
                contrastive_weight=params['contrastive_weight'],
                reg_weight=params['reg_weight'],
                tau=params['tau'],
                margin=params['margin'],
                random_state=trial_seed
            )
            
            # 提取特征并评估
            results = extract_features_and_cluster(
                model, fixed_graph_data,
                n_clusters_range=range(2, 8),
                random_state=trial_seed
            )
            
            return results['best_silhouette_score']
            
        except Exception as e:
            print(f"Trial {trial.number} 失败: {e}")
            return 0.0
    
    # 创建并运行Optuna优化
    print("\n开始Optuna优化...")
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=random_state),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=50)
    )
    
    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        show_progress_bar=True
    )
    
    # 输出最优参数
    best_params = study.best_params
    print("\n" + "="*80)
    print("Optuna优化完成!")
    print("="*80)
    print(f"最佳轮廓系数: {study.best_value:.4f}")
    print(f"\n最优超参数:")
    for key, value in best_params.items():
        print(f"  - {key}: {value}")
    
    # 使用最优参数训练最终模型
    print("\n使用最优参数训练最终模型...")
    
    input_dim = X_df.shape[1]
    best_model = GNNFeatureExtractor(
        input_dim=input_dim,
        hidden_dim=best_params['hidden_dim'],
        output_dim=best_params['output_dim'],
        num_layers=best_params['num_layers'],
        dropout=best_params['dropout'],
        gat_heads=best_params['gat_heads'],
        num_gat_layers=best_params['num_gat_layers']
    )
    
    train_gnn_feature_extractor(
        best_model, fixed_graph_data,
        num_epochs=best_params['num_epochs'],
        lr=best_params['lr'],
        weight_decay=best_params['weight_decay'],
        reconstruction_weight=best_params['reconstruction_weight'],
        contrastive_weight=best_params['contrastive_weight'],
        reg_weight=best_params['reg_weight'],
        tau=best_params['tau'],
        margin=best_params['margin'],
    random_state=random_state
    )
    
    print("\n✓ 最终模型训练完成")
    
    return study, best_model, fixed_graph_data
