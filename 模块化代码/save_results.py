"""
结果与模型保存模块
"""
import os
import numpy as np
import pandas as pd
import torch


def save_clustering_results_to_excel(
    X_imputed_df,
    feature_names,
    all_cluster_results,
    silhouette_scores,
    calinski_harabasz_scores,
    davies_bouldin_scores,
    output_dir='./results/',
    add_hard_onehot_sheet=True,
    hard_threshold=0.5,
    add_columnwise_binary_sheet=True,
    column_threshold=0.2,
    column_percentile=None
):
    """为每个聚类数保存包含KNN填补后数据和聚类标签的Excel文件"""
    os.makedirs(output_dir, exist_ok=True)
    df_original = X_imputed_df.copy()
    for i, (n_clusters, result) in enumerate(all_cluster_results.items()):
        df_result = df_original.copy()
        cluster_labels = result['labels']
        df_result[f'聚类标签_K{n_clusters}'] = cluster_labels
        filename = f'聚类结果_K{n_clusters}_综合评估.xlsx'
        filepath = os.path.join(output_dir, filename)
        with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
            df_result.to_excel(writer, sheet_name='聚类结果', index=False)
            cluster_stats = df_result.groupby(f'聚类标签_K{n_clusters}').agg({feature_names[0]: 'count'}).rename(columns={feature_names[0]: '样本数量'})
            cluster_stats.to_excel(writer, sheet_name='聚类统计')
            info_df = pd.DataFrame({
                '指标': ['聚类数', '轮廓系数', 'Calinski-Harabasz指数', 'Davies-Bouldin指数', '样本总数'],
                '数值': [n_clusters, silhouette_scores[i], calinski_harabasz_scores[i], davies_bouldin_scores[i], len(df_result)],
                '说明': ['聚类的簇数', '越大越好(-1到1)', '越大越好', '越小越好', '总样本数量']
            })
            info_df.to_excel(writer, sheet_name='评估指标', index=False)
            
            # 添加每个簇的轮廓系数（局部指标）
            if 'cluster_silhouette_scores' in result:
                cluster_sil_scores = result['cluster_silhouette_scores']
                cluster_sil_df = pd.DataFrame({
                    '簇编号': list(cluster_sil_scores.keys()),
                    '簇轮廓系数': [round(score, 4) for score in cluster_sil_scores.values()],
                    '说明': ['该簇内样本的平均轮廓系数'] * len(cluster_sil_scores)
                })
                cluster_sil_df = cluster_sil_df.sort_values('簇编号')
                cluster_sil_df.to_excel(writer, sheet_name='各簇轮廓系数', index=False)
            if add_hard_onehot_sheet:
                df_hard = df_result.copy()
                group_map = {}
                for col in df_hard.columns:
                    if '_' in col and pd.api.types.is_numeric_dtype(df_hard[col]):
                        prefix = col.split('_')[0]
                        group_map.setdefault(prefix, []).append(col)
                group_map = {k: v for k, v in group_map.items() if len(v) > 1}
                for _, gcols in group_map.items():
                    mat = df_hard[gcols].apply(pd.to_numeric, errors='coerce').fillna(0.0).values
                    if mat.size == 0:
                        continue
                    max_idx = np.argmax(mat, axis=1)
                    max_val = mat[np.arange(mat.shape[0]), max_idx]
                    hard = np.zeros_like(mat, dtype=np.int8)
                    sel = (max_val >= float(hard_threshold))
                    hard[np.arange(mat.shape[0])[sel], max_idx[sel]] = 1
                    df_hard[gcols] = hard
                df_hard.to_excel(writer, sheet_name='统计用_硬onehot', index=False)
            if add_columnwise_binary_sheet:
                df_bin = df_result.copy()
                candidate_cols = []
                for col in df_bin.columns:
                    if pd.api.types.is_numeric_dtype(df_bin[col]):
                        s_valid = pd.to_numeric(df_bin[col], errors='coerce').dropna()
                        if s_valid.empty:
                            continue
                        if (s_valid.min() >= -1e-6) and (s_valid.max() <= 1.0 + 1e-6):
                            candidate_cols.append(col)
                thresholds = {}
                for col in candidate_cols:
                    s = pd.to_numeric(df_bin[col], errors='coerce').fillna(0.0).values
                    if column_percentile is not None:
                        p = float(min(max(column_percentile, 0.0), 1.0))
                        t = float(np.nanpercentile(s, p * 100.0))
                    else:
                        t = float(column_threshold)
                    thresholds[col] = t
                for col, t in thresholds.items():
                    s = pd.to_numeric(df_bin[col], errors='coerce').fillna(0.0)
                    df_bin[col] = (s >= t).astype(int)
                df_bin.to_excel(writer, sheet_name='统计用_列阈值', index=False)
        print(f"已保存聚类结果: {filepath}")

    summary_data = []
    for i, (n_clusters, result) in enumerate(all_cluster_results.items()):
        row_data = {
            '聚类数': n_clusters,
            '轮廓系数': round(silhouette_scores[i], 4),
            'CH指数': round(calinski_harabasz_scores[i], 4),
            'DB指数': round(davies_bouldin_scores[i], 4)
        }
        
        # 添加各簇轮廓系数的统计信息
        if 'cluster_silhouette_scores' in result:
            cluster_sil = list(result['cluster_silhouette_scores'].values())
            row_data['簇轮廓系数_最小值'] = round(min(cluster_sil), 4)
            row_data['簇轮廓系数_最大值'] = round(max(cluster_sil), 4)
            row_data['簇轮廓系数_标准差'] = round(np.std(cluster_sil), 4)
        
        row_data['文件名'] = f'聚类结果_K{n_clusters}_综合评估.xlsx'
        summary_data.append(row_data)
    
    summary_df = pd.DataFrame(summary_data)
    summary_df['轮廓系数排名'] = summary_df['轮廓系数'].rank(ascending=False, method='min').astype(int)
    summary_df['CH指数排名'] = summary_df['CH指数'].rank(ascending=False, method='min').astype(int)
    summary_df['DB指数排名'] = summary_df['DB指数'].rank(ascending=True, method='min').astype(int)
    summary_filepath = os.path.join(output_dir, '聚类综合评估汇总.xlsx')
    summary_df.to_excel(summary_filepath, index=False)
    print(f"已保存综合评估汇总文件: {summary_filepath}")


def save_results(results, feature_names, study=None, output_dir='./results/'):
    os.makedirs(output_dir, exist_ok=True)
    cluster_df = pd.DataFrame(results['gnn_features'], columns=[f'gnn_feat_{i}' for i in range(results['gnn_features'].shape[1])])
    cluster_df['cluster_label'] = results['cluster_labels']
    cluster_df.to_csv(os.path.join(output_dir, 'clustering_results.csv'), index=False)
    if study:
        study.trials_dataframe().to_csv(os.path.join(output_dir, 'optuna_trials.csv'), index=False)
        with open(os.path.join(output_dir, 'best_params.txt'), 'w', encoding='utf-8') as f:
            f.write(str(study.best_params))


def save_model(model, output_dir='./results/'):
    os.makedirs(output_dir, exist_ok=True)
    # 注释掉完整模型保存,因为中文路径会导致pickle错误
    # complete_model_path = os.path.join(output_dir, 'best_gnn_complete_model.pth')
    # torch.save(model, complete_model_path)
    # print(f"完整模型已保存到: {complete_model_path}")
    
    # 只保存模型参数(推荐做法,文件更小且更可靠)
    params_path = os.path.join(output_dir, 'best_gnn_model_params.pth')
    torch.save(model.state_dict(), params_path)
    print(f"模型参数已保存到: {params_path}")
    config_path = os.path.join(output_dir, 'model_config.txt')
    with open(config_path, 'w', encoding='utf-8') as f:
        f.write(f"模型类型: {type(model).__name__}\n")
        f.write(f"模型结构:\n{model}\n")
        f.write(f"参数数量: {sum(p.numel() for p in model.parameters())}\n")
        f.write(f"可训练参数: {sum(p.numel() for p in model.parameters() if p.requires_grad)}\n")
    print(f"模型配置信息已保存到: {config_path}")


def load_complete_model(model_path, device='cpu'):
    try:
        model = torch.load(model_path, map_location=device)
        model.eval()
        print(f"完整模型已从 {model_path} 加载成功")
        return model
    except Exception as e:
        print(f"加载模型失败: {e}")
        return None


def load_model_params(model_class, model_path, model_params, device='cpu'):
    try:
        model = model_class(**model_params)
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        print(f"模型参数已从 {model_path} 加载成功")
        return model
    except Exception as e:
        print(f"加载模型参数失败: {e}")
        return None


def save_environment_info(output_dir='./results/'):
    import sys
    import sklearn
    from datetime import datetime
    os.makedirs(output_dir, exist_ok=True)
    env_info = {
        '运行时间': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'Python版本': sys.version,
        'PyTorch版本': torch.__version__,
        'Scikit-learn版本': sklearn.__version__,
        'Pandas版本': pd.__version__,
        'NumPy版本': np.__version__,
        'CUDA可用': torch.cuda.is_available(),
        'CUDA版本': torch.version.cuda if torch.cuda.is_available() else 'N/A',
        '随机种子': 42,
        '操作系统': os.name,
        '平台': sys.platform
    }
    with open(os.path.join(output_dir, 'environment_info.txt'), 'w', encoding='utf-8') as f:
        for key, value in env_info.items():
            f.write(f"{key}: {value}\n")
    print(f"环境信息已保存到: {os.path.join(output_dir, 'environment_info.txt')}")
