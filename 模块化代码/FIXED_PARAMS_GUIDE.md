# 固定参数使用指南

## 概述

完成阶段一的参数调优后，您可以将最优参数固定在配置文件中，后续运行时自动跳过耗时的网格搜索步骤。

## 文件说明

- **config.py**: 配置文件，用于设置固定参数
- **run_with_fixed_params.py**: 使用固定参数运行的示例脚本
- **results/stage1_grid_search_results.csv**: 阶段一所有参数组合的评估结果

## 使用流程

### 步骤 1: 首次运行 - 参数搜索

首次运行时需要进行网格搜索找到最优参数:

```bash
python run_pipeline.py
```

或者:

```bash
python run_with_fixed_params.py
```

确保 `config.py` 中的设置:
```python
USE_FIXED_GRAPH = False  # 进行网格搜索
```

等待阶段一完成，输出会显示类似信息:
```
阶段1完成! 已评估 X 个图结构组合

最优图结构参数:
  - alpha:      0.60
  - beta:       0.70
  - k:          10
  - 最优聚类数: 4
  - 轮廓系数:   0.4567
```

### 步骤 2: 查看详细结果

打开 `results/stage1_grid_search_results.csv` 查看所有参数组合的结果:

| alpha | beta | k  | best_K | silhouette | ch_score | db_score | duration |
|-------|------|----|----- --|-----------|----------|----------|----------|
| 0.5   | 0.7  | 5  | 2       | 0.3234    | 1234.5   | 0.8765   | 45.2     |
| 0.6   | 0.7  | 10 | 4       | 0.4567    | 2345.6   | 0.6543   | 52.1     |
| ...   | ...  | ...| ...     | ...       | ...      | ...      | ...      |

找到 `silhouette` 列最大的那一行，记录对应的参数。

### 步骤 3: 配置固定参数

编辑 `模型搭建/无监督学习/模块化代码/config.py`:

```python
# 启用固定参数模式
USE_FIXED_GRAPH = True

# 填入从步骤2获得的最优参数
FIXED_GRAPH_PARAMS = {
    'alpha': 0.6,       # 从结果中获取
    'beta': 0.7,        # 从结果中获取
    'k': 10,            # 从结果中获取
    'n_clusters': 4     # 从结果中获取（可选）
}
```

### 步骤 4: 后续运行

再次运行相同的命令:

```bash
python run_pipeline.py
```

此时会自动:
1. ✅ **跳过阶段一的网格搜索**（节省时间！）
2. ✅ 使用固定参数直接构建图
3. ✅ 进入阶段二的 GNN 模型优化

控制台输出:
```
================================================================================
               使用固定的图构建参数 (跳过阶段一网格搜索)
================================================================================
固定参数:
  - alpha: 0.6
  - beta: 0.7
  - k: 10
  - n_clusters: 4
--------------------------------------------------------------------------------

使用固定参数构建图...
✓ 图构建完成
  - alpha:      0.60
  - beta:       0.70
  - k:          10
  - 目标聚类数: 4
  - 图已保存:   ./results/stage1_best_graph.pt
```

## 配置文件详解

### config.py 主要配置项

#### 1. 固定参数模式开关
```python
USE_FIXED_GRAPH = True  # True: 使用固定参数, False: 进行网格搜索
```

#### 2. 固定参数
```python
FIXED_GRAPH_PARAMS = {
    'alpha': 0.5,       # 相似度权重 (0-1)
    'beta': 0.7,        # 距离衰减参数 (0-1)
    'k': 5,             # KNN 近邻数
    'n_clusters': 2     # 目标聚类数（可选）
}
```

#### 3. 阶段一搜索空间（当USE_FIXED_GRAPH=False时使用）
```python
STAGE1_SEARCH_SPACE = {
    'alpha_list': [0.3, 0.4, 0.5, 0.6, 0.7],
    'beta_list': [0.4, 0.5, 0.6, 0.7, 0.8],
    'k_list': [5, 8, 10, 12, 15],
    'n_clusters_range': [2, 3, 4, 5, 6],
    'train_epochs': 30
}
```

#### 4. 阶段二配置
```python
STAGE2_OPTUNA_CONFIG = {
    'n_trials': 50,             # Optuna 试验次数
    'timeout': 3600,            # 超时时间（秒）
    'n_clusters_range': range(2, 8)  # 聚类数评估范围
}
```

## 运行模式对比

### 模式 1: 完整搜索（首次运行）
```python
# config.py
USE_FIXED_GRAPH = False

# 运行
python run_pipeline.py
```
- 阶段一: 网格搜索 (可能需要30分钟 - 2小时)
- 阶段二: Optuna优化 (可能需要1-2小时)
- **总时间: 1.5 - 4 小时**

### 模式 2: 使用固定参数（后续运行）
```python
# config.py
USE_FIXED_GRAPH = True
FIXED_GRAPH_PARAMS = {'alpha': 0.6, 'beta': 0.7, 'k': 10, 'n_clusters': 4}

# 运行
python run_pipeline.py
```
- 阶段一: **跳过** (使用固定参数直接构图，只需几秒)
- 阶段二: Optuna优化 (可能需要1-2小时)
- **总时间: 1-2 小时** ✅

**时间节省: 30分钟 - 2小时!**

## 高级用法

### 只测试固定参数（不运行阶段二）
```bash
python -c "from 模型搭建.无监督学习.模块化代码.main_two_stage import main; main(run_stage1=True, run_stage2=False)"
```

### 直接运行阶段二（使用已保存的图）
```bash
python -c "from 模型搭建.无监督学习.模块化代码.main_two_stage import main; main(run_stage1=False, run_stage2=True, stage1_graph_path='./results/stage1_best_graph.pt')"
```

### 查看当前配置
```bash
python -c "from 模型搭建.无监督学习.模块化代码.config import print_config; print_config()"
```

## 参数调优建议

### Alpha (相似度权重)
- **范围**: 0 - 1
- **意义**: 控制特征相似度在边权重中的重要性
- **建议**: 
  - 0.3-0.5: 更依赖距离信息
  - 0.5-0.7: 平衡相似度和距离
  - 0.7-1.0: 更依赖相似度信息

### Beta (距离衰减)
- **范围**: 0 - 1
- **意义**: 控制距离对边权重的影响程度
- **建议**:
  - 0.4-0.6: 较慢衰减，远距离节点也有较大权重
  - 0.6-0.8: 中等衰减（推荐）
  - 0.8-1.0: 快速衰减，只关注近邻

### K (近邻数)
- **范围**: 3 - 20
- **意义**: 每个节点连接的最近邻数量
- **建议**:
  - 3-5: 稀疏图，适合小数据集
  - 5-10: 中等密度（推荐）
  - 10-20: 稠密图，适合大数据集

## 故障排除

### 问题1: 找不到 config.py
```
ImportError: cannot import name 'get_graph_params' from '...'
```
**解决**: 确保 `config.py` 在正确位置: `模型搭建/无监督学习/模块化代码/config.py`

### 问题2: 参数效果不好
**解决**: 
1. 检查 `stage1_grid_search_results.csv` 确认参数是否真的最优
2. 尝试稍微调整参数（±10%）
3. 考虑扩大阶段一的搜索空间重新搜索

### 问题3: 图文件损坏
```
FileNotFoundError: 图文件不存在
```
**解决**: 删除 `results/stage1_best_graph.pt`，重新运行阶段一

## 总结

使用固定参数可以:
- ✅ **节省 30分钟-2小时** 的网格搜索时间
- ✅ 快速迭代阶段二的模型优化
- ✅ 确保结果可复现
- ✅ 方便进行消融实验

**建议工作流程**:
1. 首次运行: 完整搜索，找到最优参数
2. 固定参数: 在 config.py 中设置
3. 后续运行: 自动跳过阶段一，专注于阶段二优化
4. 参数调优: 如需微调，只需修改 config.py
