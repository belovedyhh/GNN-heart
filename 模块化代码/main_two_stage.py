"""
两阶段优化主流程
=================
阶段1: 图构建参数优化 (轻量级GNN + 网格搜索)
    - 目标: 找到最优的图结构参数 (alpha, beta, k)
    - 策略: 固定使用轻量级GNN,快速评估不同图结构
    - 输出: 保存最优图的edge_index和edge_attr

阶段2: GNN模型超参数优化 (Optuna + 固定图)
    - 目标: 在固定图结构上,优化GNN架构和训练超参数
    - 策略: 使用Optuna贝叶斯优化,不再重建图
    - 输出: 最优GNN模型和聚类结果
"""
import os
import torch
import numpy as np
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

from .utils import set_random_seeds
from .data_preprocessing import prepare_data
from .optimization_two_stage import (
    run_graph_structure_optimization,
    run_gnn_model_optimization,
    load_best_graph
)
from .clustering import extract_features_and_cluster
from .visualization import visualize_all_clusters
from .save_results import (
    save_clustering_results_to_excel,
    save_results,
    save_environment_info,
    save_model
)
from .graph_construction import create_graph_from_tabular_data, visualize_degree_distribution
from torch_geometric.data import Data

# 导入配置（如果config.py不存在，使用默认值）
try:
    from .config import (
        get_graph_params,
        get_stage1_config,
        get_stage2_config,
        GLOBAL_CONFIG,
        print_config
    )
    CONFIG_AVAILABLE = True
except ImportError:
    CONFIG_AVAILABLE = False
    print("警告: config.py 未找到，将使用默认配置")


def main(
    file_path=None,
    random_state=42,
    run_stage1=True,
    run_stage2=True,
    stage1_graph_path=None,
    output_dir='./results/'
):
    """
    两阶段优化主流程
    
    参数:
        file_path: 数据文件路径
        random_state: 随机种子
        run_stage1: 是否运行阶段1(图结构优化)
        run_stage2: 是否运行阶段2(GNN模型优化)
        stage1_graph_path: 如果run_stage1=False,从此路径加载图
        output_dir: 结果输出目录
    
    使用示例:
        # 完整运行两个阶段
        main(random_state=42, run_stage1=True, run_stage2=True)
        
        # 只运行阶段1,找到最优图后停止
        main(random_state=42, run_stage1=True, run_stage2=False)
        
        # 跳过阶段1,使用已有图运行阶段2
        main(random_state=42, run_stage1=False, run_stage2=True, 
             stage1_graph_path='./results/stage1_best_graph.pt')
    """
    set_random_seeds(random_state)
    
    if file_path is None:
        file_path = r"C:\Users\beloved\OneDrive\桌面\心血管论文代码\模型搭建\合并数据编码.xlsx"
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*80)
    print("两阶段优化流水线启动".center(80))
    print("="*80)
    print(f"随机种子: {random_state}")
    print(f"输出目录: {output_dir}")
    print(f"阶段1 (图结构优化): {'启用' if run_stage1 else '跳过'}")
    print(f"阶段2 (GNN模型优化): {'启用' if run_stage2 else '跳过'}")
    
    # ==================== 数据预处理 ====================
    print("\n" + "="*80)
    print("数据预处理".center(80))
    print("="*80)
    X, y_true, feature_names, label_encoders, X_imputed_df = prepare_data(
        file_path, random_state=random_state
    )
    print(f"✓ 数据加载完成")
    print(f"  - 样本数: {X.shape[0]}")
    print(f"  - 特征数: {X.shape[1]}")
    if y_true is not None:
        print(f"  - 类别数: {len(np.unique(y_true))}")
    
    # ==================== 检查是否使用固定参数 ====================
    use_fixed_graph = False
    fixed_params = None
    
    if CONFIG_AVAILABLE:
        use_fixed_graph, fixed_params = get_graph_params()
        if use_fixed_graph:
            print("\n" + "="*80)
            print("使用固定的图构建参数 (跳过阶段一网格搜索)".center(80))
            print("="*80)
            print("固定参数:")
            for key, value in fixed_params.items():
                print(f"  - {key}: {value}")
            print("-"*80)
    
    # ==================== 阶段1: 图结构优化 ====================
    if run_stage1 and not use_fixed_graph:
        print("\n" + "="*80)
        print("阶段1: 图结构优化 (网格搜索)".center(80))
        print("="*80)
        print("目标: 找到最优的图构建参数 (alpha, beta, k)")
        print("策略: 使用固定的轻量级GNN,快速评估不同图结构")
        print("特点: 训练轮数少(30 epochs),快速迭代")
        print("-"*80)
        
        # 从配置文件获取搜索空间
        if CONFIG_AVAILABLE:
            stage1_config = get_stage1_config()
        else:
            stage1_config = {
                'alpha_list': [0.5],
                'beta_list': [0.7, 0.8],
                'k_list': [10],
                'n_clusters_range': [2],
                'train_epochs': 30
            }
        
        best_graph_params, graph_data, saved_graph_path = run_graph_structure_optimization(
            X_imputed_df,
            alpha_list=stage1_config['alpha_list'],
            beta_list=stage1_config['beta_list'],
            k_list=stage1_config['k_list'],
            n_clusters_range=stage1_config['n_clusters_range'],
            train_epochs=stage1_config['train_epochs'],
            random_state=random_state,
            output_dir=output_dir
        )
        
        best_alpha, best_beta, best_k, best_n_clusters = best_graph_params
        print("\n" + "="*80)
        print(f"✓ 阶段1完成!")
        print(f"  - 最佳 alpha:     {best_alpha:.2f}")
        print(f"  - 最佳 beta:      {best_beta:.2f}")
        print(f"  - 最佳 k:         {best_k}")
        print(f"  - 最佳聚类数 n:   {best_n_clusters}")
        print(f"  - 图已保存:       {saved_graph_path}")
        print("="*80)
        
        # 可视化图结构的邻接度分布
        print("\n生成图结构邻接度分布可视化...")
        degree_viz_path = os.path.join(output_dir, '图结构邻接度分布_阶段1.png')
        visualize_degree_distribution(
            graph_data.edge_index,
            num_nodes=graph_data.x.size(0),
            save_path=degree_viz_path,
            show_plot=False
        )
        print(f"✓ 图结构可视化已保存: {degree_viz_path}")
    
    elif use_fixed_graph:
        # 使用固定参数直接构建图
        print("\n使用固定参数构建图...")
        best_alpha = fixed_params['alpha']
        best_beta = fixed_params['beta']
        best_k = fixed_params['k']
        best_n_clusters = fixed_params.get('n_clusters', None)
        
        edge_index, edge_attr = create_graph_from_tabular_data(
            X_imputed_df,
            k=best_k,
            alpha=best_alpha,
            beta=best_beta,
            random_state=random_state
        )
        
        x = torch.tensor(X_imputed_df.values, dtype=torch.float32)
        graph_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        
        # 保存使用固定参数构建的图
        saved_graph_path = os.path.join(output_dir, 'stage1_best_graph.pt')
        torch.save({
            'edge_index': edge_index,
            'edge_attr': edge_attr,
            'x': x,
            'alpha': best_alpha,
            'beta': best_beta,
            'k': best_k,
            'best_K': best_n_clusters,
            'num_nodes': x.size(0),
            'num_features': x.size(1),
            'source': 'fixed_params'  # 标记来源
        }, saved_graph_path)
        
        print(f"✓ 图构建完成")
        print(f"  - alpha:      {best_alpha:.2f}")
        print(f"  - beta:       {best_beta:.2f}")
        print(f"  - k:          {best_k}")
        if best_n_clusters:
            print(f"  - 目标聚类数: {best_n_clusters}")
        print(f"  - 图已保存:   {saved_graph_path}")
        
        # 可视化图结构的邻接度分布
        print("\n生成图结构邻接度分布可视化...")
        degree_viz_path = os.path.join(output_dir, '图结构邻接度分布_固定参数.png')
        visualize_degree_distribution(
            graph_data.edge_index,
            num_nodes=graph_data.x.size(0),
            save_path=degree_viz_path,
            show_plot=False
        )
        print(f"✓ 图结构可视化已保存: {degree_viz_path}")
        
    else:
        # 加载已有的图
        if stage1_graph_path is None:
            raise ValueError(
                "如果 run_stage1=False 且未设置固定参数, 必须提供 stage1_graph_path 参数!\n"
                "例如: main(run_stage1=False, stage1_graph_path='./results/stage1_best_graph.pt')"
            )
        
        print("\n" + "="*80)
        print("跳过阶段1,加载已保存的图结构".center(80))
        print("="*80)
        graph_data, best_graph_params = load_best_graph(stage1_graph_path)
        best_alpha, best_beta, best_k, best_n_clusters = best_graph_params
        print(f"✓ 图加载完成: {stage1_graph_path}")
        print(f"  - alpha:         {best_alpha:.2f}")
        print(f"  - beta:          {best_beta:.2f}")
        print(f"  - k:             {best_k}")
        if best_n_clusters is not None:
            print(f"  - 最佳聚类数 n:  {best_n_clusters}")
        
        # 可视化加载的图结构
        print("\n生成图结构邻接度分布可视化...")
        degree_viz_path = os.path.join(output_dir, '图结构邻接度分布_加载图.png')
        visualize_degree_distribution(
            graph_data.edge_index,
            num_nodes=graph_data.x.size(0),
            save_path=degree_viz_path,
            show_plot=False
        )
        print(f"✓ 图结构可视化已保存: {degree_viz_path}")
    
    # ==================== 阶段2: GNN模型优化 ====================
    if not run_stage2:
        print("\n" + "="*80)
        print("跳过阶段2,流水线结束".center(80))
        print("="*80)
        print("提示: 如需运行阶段2,请使用:")
        print(f"  main(run_stage1=False, run_stage2=True, stage1_graph_path='{saved_graph_path if run_stage1 else stage1_graph_path}')")
        return
    
    print("\n" + "="*80)
    print("阶段2: GNN模型超参数优化".center(80))
    print("="*80)
    print("目标: 在固定图结构上,优化GNN模型架构和训练参数")
    print("策略: 使用Optuna进行贝叶斯优化")
    print("特点: 图结构固定,不再重建,大幅提升效率")
    print("-"*80)
    
    # 从配置文件获取阶段二参数
    if CONFIG_AVAILABLE:
        stage2_config = get_stage2_config()
    else:
        stage2_config = {
            'n_trials': 50,
            'timeout': 3600,
            'n_clusters_range': range(2, 8)
        }
    
    study, best_model, final_data = run_gnn_model_optimization(
        X_imputed_df,
        y_true,
        graph_data,  # 使用固定的图结构!
        n_trials=stage2_config['n_trials'],
        timeout=stage2_config['timeout'],
        random_state=random_state
    )
    
    print("\n" + "="*80)
    print("✓ 阶段2完成! GNN模型已优化")
    print("="*80)
    
    # ==================== 聚类评估 ====================
    print("\n" + "="*80)
    print("聚类评估".center(80))
    print("="*80)
    
    results = extract_features_and_cluster(
        best_model,
        final_data,
        n_clusters_range=range(2, 11),
        random_state=random_state
    )
    
    print("\n不同聚类数的评估指标:")
    print(f"{'聚类数':<8} {'轮廓系数':<12} {'CH指数':<14} {'DB指数':<12}")
    print("-" * 50)
    for i, n_clusters in enumerate(range(2, 11)):
        print(f"{n_clusters:<8} {results['silhouette_scores'][i]:<12.4f} "
              f"{results['calinski_harabasz_scores'][i]:<14.2f} "
              f"{results['davies_bouldin_scores'][i]:<12.4f}")
    
    print(f"\n最优聚类数:")
    print(f"  - 基于轮廓系数: {results['optimal_n_clusters']}")
    print(f"  - 基于CH指数:    {results['optimal_n_clusters_ch']}")
    print(f"  - 基于DB指数:    {results['optimal_n_clusters_db']}")
    
    # ==================== 保存结果 ====================
    print("\n" + "="*80)
    print("保存结果".center(80))
    print("="*80)
    
    # 保存Excel
    save_clustering_results_to_excel(
        X_imputed_df,
        feature_names,
        results['all_cluster_results'],
        results['silhouette_scores'],
        results['calinski_harabasz_scores'],
        results['davies_bouldin_scores'],
        output_dir=output_dir
    )
    print(f"✓ Excel结果已保存")
    
    # 保存评估指标图
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    axes[0].plot(range(2, 11), results['silhouette_scores'], 'bo-', linewidth=2, markersize=8)
    axes[0].set_xlabel('Number of Clusters')
    axes[0].set_ylabel('Silhouette Score')
    axes[0].set_title('Silhouette Score vs Number of Clusters')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xticks(range(2, 11))
    
    axes[1].plot(range(2, 11), results['calinski_harabasz_scores'], 'ro-', linewidth=2, markersize=8)
    axes[1].set_xlabel('Number of Clusters')
    axes[1].set_ylabel('Calinski-Harabasz Index')
    axes[1].set_title('CH Index vs Number of Clusters')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xticks(range(2, 11))
    
    axes[2].plot(range(2, 11), results['davies_bouldin_scores'], 'go-', linewidth=2, markersize=8)
    axes[2].set_xlabel('Number of Clusters')
    axes[2].set_ylabel('Davies-Bouldin Index')
    axes[2].set_title('DB Index vs Number of Clusters')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_xticks(range(2, 11))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '聚类综合评估指标变化图.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ 评估指标图已保存")
    
    # 可视化聚类结果
    print("\n生成聚类可视化...")
    visualize_all_clusters(results['gnn_features'], results['all_cluster_results'])
    print(f"✓ 聚类可视化已保存")
    
    # 保存模型和研究结果
    save_results(results, feature_names, study, output_dir=output_dir)
    save_environment_info(output_dir=output_dir)
    save_model(best_model, output_dir=output_dir)
    print(f"✓ 模型和环境信息已保存")
    
    # ==================== 与真实标签对比 ====================
    if y_true is not None:
        print("\n" + "="*80)
        print("与真实标签对比".center(80))
        print("="*80)
        
        le = LabelEncoder()
        y_true_encoded = le.fit_transform(y_true)
        
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
        ari = adjusted_rand_score(y_true_encoded, results['cluster_labels'])
        nmi = normalized_mutual_info_score(y_true_encoded, results['cluster_labels'])
        
        print(f"调整兰德指数 (ARI): {ari:.4f}")
        print(f"标准化互信息 (NMI): {nmi:.4f}")
    
    print("\n" + "="*80)
    print("流水线执行完毕!".center(80))
    print("="*80)
    print(f"所有结果已保存至: {output_dir}")


if __name__ == "__main__":
    import sys
    
    # 默认: 完整运行两个阶段
    mode = "full"
    if len(sys.argv) > 1:
        mode = sys.argv[1]
    
    random_state = 42
    
    if mode == "stage1":
        # 只运行阶段1
        print("\n>>> 模式: 仅运行阶段1 (图结构优化)")
        main(random_state=random_state, run_stage1=True, run_stage2=False)
        
    elif mode == "stage2":
        # 只运行阶段2 (需要先有阶段1的结果)
        print("\n>>> 模式: 仅运行阶段2 (GNN模型优化)")
        graph_path = './results/stage1_best_graph.pt'
        main(random_state=random_state, run_stage1=False, run_stage2=True,
             stage1_graph_path=graph_path)
        
    else:
        # 完整运行
        print("\n>>> 模式: 完整运行两阶段")
        main(random_state=random_state, run_stage1=True, run_stage2=True)
