"""
配置文件 - 固定阶段一的图构建参数
=====================================
当你完成阶段一的参数调优后，可以在这里设置固定的参数，
这样后续运行就可以跳过阶段一，直接使用最优图结构。

使用方法:
1. 运行阶段一，从输出或 stage1_grid_search_results.csv 中获取最优参数
2. 在下面的 FIXED_GRAPH_PARAMS 中设置这些参数
3. 设置 USE_FIXED_GRAPH = True
4. 运行流程时会自动跳过阶段一，直接构建图并进行阶段二优化
"""

# ==================== 是否使用固定的图参数 ====================
# 设置为 True 时，将跳过阶段一的网格搜索，直接使用下面的固定参数
USE_FIXED_GRAPH = True  # 修改为 True 以启用固定参数

# ==================== 固定的图构建参数 ====================
# 从阶段一的结果中获取这些最优参数
FIXED_GRAPH_PARAMS = {
    'alpha': 0.5,      # 相似度权重参数 (从阶段一结果中填入)
    'beta': 0.8,       # 距离衰减参数 (从阶段一结果中填入)
    'k': 20,            # KNN近邻数 (从阶段一结果中填入)
    'n_clusters': 4    # 最优聚类数 (从阶段一结果中填入，可选)
}

# ==================== 阶段一的搜索空间配置 ====================
# 如果不使用固定参数，将进行网格搜索
STAGE1_SEARCH_SPACE = {
    'alpha_list': [0.3, 0.4, 0.5, 0.6, 0.7],
    'beta_list': [0.4, 0.5, 0.6, 0.7, 0.8],
    'k_list': [5, 8, 10, 12, 15],
    'n_clusters_range': [2, 3, 4, 5, 6],
    'train_epochs': 30  # 轻量级训练轮数
}

# ==================== 阶段二的Optuna配置 ====================
STAGE2_OPTUNA_CONFIG = {
    'n_trials': 50,      # Optuna试验次数
    'timeout': 3600,     # 超时时间(秒)
    'n_clusters_range': range(2, 8)  # 聚类数评估范围
}

# ==================== 其他全局配置 ====================
GLOBAL_CONFIG = {
    'random_state': 42,
    'output_dir': './results/'
}


def get_graph_params():
    """
    获取图构建参数
    
    返回:
        use_fixed: bool, 是否使用固定参数
        params: dict, 图构建参数
    """
    return USE_FIXED_GRAPH, FIXED_GRAPH_PARAMS


def get_stage1_config():
    """获取阶段一配置"""
    return STAGE1_SEARCH_SPACE


def get_stage2_config():
    """获取阶段二配置"""
    return STAGE2_OPTUNA_CONFIG


def print_config():
    """打印当前配置"""
    print("\n" + "="*80)
    print("当前配置".center(80))
    print("="*80)
    
    if USE_FIXED_GRAPH:
        print("✓ 使用固定的图参数 (跳过阶段一)")
        print("\n固定参数:")
        for key, value in FIXED_GRAPH_PARAMS.items():
            print(f"  - {key}: {value}")
    else:
        print("○ 将进行阶段一网格搜索")
        print("\n搜索空间:")
        for key, value in STAGE1_SEARCH_SPACE.items():
            if isinstance(value, list):
                print(f"  - {key}: {len(value)} 个候选值 {value}")
            else:
                print(f"  - {key}: {value}")
    
    print("\n阶段二配置:")
    for key, value in STAGE2_OPTUNA_CONFIG.items():
        print(f"  - {key}: {value}")
    
    print("\n全局配置:")
    for key, value in GLOBAL_CONFIG.items():
        print(f"  - {key}: {value}")
    
    print("="*80)


# ==================== 使用示例 ====================
if __name__ == '__main__':
    print_config()
    
    # 示例：更新固定参数（在实际使用中，你会手动编辑上面的字典）
    print("\n" + "="*80)
    print("使用说明".center(80))
    print("="*80)
    print("""
    1. 首次运行（进行阶段一搜索）:
       - 保持 USE_FIXED_GRAPH = False
       - 运行完成后，查看 results/stage1_grid_search_results.csv
       - 找到最优的 alpha, beta, k, best_K 值
    
    2. 后续运行（跳过阶段一）:
       - 将最优参数填入 FIXED_GRAPH_PARAMS 字典
       - 设置 USE_FIXED_GRAPH = True
       - 再次运行时会直接使用这些参数构建图，跳过网格搜索
    
    3. 示例：假设阶段一找到的最优参数是:
       FIXED_GRAPH_PARAMS = {
           'alpha': 0.6,      # 从结果中获取
           'beta': 0.7,       # 从结果中获取
           'k': 10,           # 从结果中获取
           'n_clusters': 4    # 从结果中获取
       }
    """)
    print("="*80)
