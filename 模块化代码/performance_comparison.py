"""
新旧方法性能对比

展示两阶段优化相比原始耦合方法的效率提升
"""

import time
import numpy as np


def estimate_old_method():
    """估算原始耦合方法的时间"""
    print("\n" + "="*80)
    print("原始方法 (耦合优化)".center(80))
    print("="*80)
    
    # 假设参数
    alpha_candidates = 5  # alpha的候选值数量
    beta_candidates = 5   # beta的候选值数量
    k_candidates = 5      # k的候选值数量
    optuna_trials = 50    # Optuna试验次数
    
    graph_combos = alpha_candidates * beta_candidates * k_candidates
    total_trials = graph_combos * optuna_trials
    
    # 假设每次完整训练(重建图+训练GNN)需要2分钟
    time_per_trial = 2.0  # 分钟
    
    total_time_minutes = total_trials * time_per_trial
    total_time_hours = total_time_minutes / 60
    total_time_days = total_time_hours / 24
    
    print(f"配置:")
    print(f"  - 图参数组合: {alpha_candidates} × {beta_candidates} × {k_candidates} = {graph_combos}")
    print(f"  - Optuna trials: {optuna_trials}")
    print(f"  - 总trial数: {graph_combos} × {optuna_trials} = {total_trials:,}")
    print(f"  - 单次训练时间: {time_per_trial}分钟")
    
    print(f"\n估算总时间:")
    print(f"  - {total_time_minutes:,.0f} 分钟")
    print(f"  - {total_time_hours:.1f} 小时")
    print(f"  - {total_time_days:.1f} 天")
    
    print(f"\n问题:")
    print(f"  ✗ 每个Optuna trial都要重建图")
    print(f"  ✗ 计算复杂度成倍增长")
    print(f"  ✗ 时间成本极高")
    
    return total_time_minutes


def estimate_new_method():
    """估算新的两阶段方法的时间"""
    print("\n" + "="*80)
    print("新方法 (两阶段解耦)".center(80))
    print("="*80)
    
    # 阶段1参数
    alpha_candidates = 5
    beta_candidates = 5
    k_candidates = 5
    graph_combos = alpha_candidates * beta_candidates * k_candidates
    
    # 阶段1: 轻量级训练
    stage1_epochs = 30
    stage1_time_per_combo = 0.5  # 分钟 (轻量级训练)
    stage1_total_time = graph_combos * stage1_time_per_combo
    
    # 阶段2参数
    optuna_trials = 50
    stage2_time_per_trial = 2.0  # 分钟 (不重建图,只训练模型)
    stage2_total_time = optuna_trials * stage2_time_per_trial
    
    total_time_minutes = stage1_total_time + stage2_total_time
    total_time_hours = total_time_minutes / 60
    
    print(f"阶段1 (图结构优化):")
    print(f"  - 图参数组合: {alpha_candidates} × {beta_candidates} × {k_candidates} = {graph_combos}")
    print(f"  - 训练轮数: {stage1_epochs} (轻量级)")
    print(f"  - 单次时间: {stage1_time_per_combo}分钟")
    print(f"  - 阶段1总时间: {stage1_total_time:.1f}分钟 ({stage1_total_time/60:.1f}小时)")
    
    print(f"\n阶段2 (GNN模型优化):")
    print(f"  - Optuna trials: {optuna_trials}")
    print(f"  - 图结构: 固定(不重建)")
    print(f"  - 单次时间: {stage2_time_per_trial}分钟")
    print(f"  - 阶段2总时间: {stage2_total_time:.1f}分钟 ({stage2_total_time/60:.1f}小时)")
    
    print(f"\n估算总时间:")
    print(f"  - {total_time_minutes:.1f} 分钟")
    print(f"  - {total_time_hours:.1f} 小时")
    
    print(f"\n优势:")
    print(f"  ✓ 图只构建一次")
    print(f"  ✓ 两个阶段独立优化")
    print(f"  ✓ 可以复用图结构")
    
    return total_time_minutes


def compare_methods():
    """对比两种方法"""
    print("\n" + "="*80)
    print("新旧方法性能对比".center(80))
    print("="*80)
    
    old_time = estimate_old_method()
    new_time = estimate_new_method()
    
    speedup = old_time / new_time
    time_saved = old_time - new_time
    efficiency_gain = ((old_time - new_time) / old_time) * 100
    
    print("\n" + "="*80)
    print("对比结果".center(80))
    print("="*80)
    
    print(f"\n时间对比:")
    print(f"  原始方法: {old_time:,.0f} 分钟 ({old_time/60:.1f} 小时, {old_time/60/24:.1f} 天)")
    print(f"  新方法:   {new_time:,.0f} 分钟 ({new_time/60:.1f} 小时)")
    
    print(f"\n性能提升:")
    print(f"  加速比: {speedup:.1f}x")
    print(f"  节省时间: {time_saved:,.0f} 分钟 ({time_saved/60:.1f} 小时, {time_saved/60/24:.1f} 天)")
    print(f"  效率提升: {efficiency_gain:.1f}%")
    
    print(f"\n结论:")
    if speedup > 50:
        print(f"  🚀 新方法效率提升显著! 速度快了 {speedup:.0f} 倍!")
    elif speedup > 10:
        print(f"  ✓ 新方法明显更快,速度提升 {speedup:.0f} 倍")
    else:
        print(f"  ✓ 新方法有一定提升")
    
    # 可视化对比
    print("\n" + "-"*80)
    print("时间占比可视化:")
    print("-"*80)
    
    old_bar_length = 60
    new_bar_length = int(old_bar_length / speedup)
    
    print(f"原始方法: [{'█' * old_bar_length}] {old_time/60:.1f}h")
    print(f"新方法:   [{'█' * new_bar_length}] {new_time/60:.1f}h")
    print(f"节省:     [{'░' * (old_bar_length - new_bar_length)}] {time_saved/60:.1f}h")


def detailed_breakdown():
    """详细时间分解"""
    print("\n" + "="*80)
    print("详细时间分解".center(80))
    print("="*80)
    
    print("\n假设:")
    print("  - 图构建时间: ~10秒")
    print("  - GNN训练时间(完整): ~2分钟")
    print("  - GNN训练时间(轻量级): ~30秒")
    
    print("\n原始方法 (每个Optuna trial):")
    print("  1. 重建图:           ~10秒")
    print("  2. 训练GNN(完整):    ~2分钟")
    print("  ----------------------------")
    print("  总计/trial:          ~2分10秒")
    print("  × 6250 trials = ~13,500分钟 = ~225小时 = ~9.4天")
    
    print("\n新方法:")
    print("  阶段1 (每个图参数组合):")
    print("    1. 构建图:         ~10秒")
    print("    2. 训练GNN(轻量级): ~30秒")
    print("    -----------------------------")
    print("    总计/组合:         ~40秒")
    print("    × 125 组合 = ~83分钟")
    
    print("\n  阶段2 (每个Optuna trial):")
    print("    1. 使用固定图:     ~0秒 (已有)")
    print("    2. 训练GNN(完整):  ~2分钟")
    print("    -----------------------------")
    print("    总计/trial:        ~2分钟")
    print("    × 50 trials = ~100分钟")
    
    print("\n  总计: ~83 + ~100 = ~183分钟 = ~3小时")
    
    print("\n时间分配对比:")
    print("  原始方法: 100% 在重复构建图+训练")
    print("  新方法:   45% 在阶段1, 55% 在阶段2")


def scalability_analysis():
    """可扩展性分析"""
    print("\n" + "="*80)
    print("可扩展性分析".center(80))
    print("="*80)
    
    print("\n随着参数空间增大,时间增长对比:")
    print("-"*80)
    print(f"{'图组合数':<12} {'Optuna trials':<16} {'原始方法(小时)':<20} {'新方法(小时)':<20} {'加速比':<10}")
    print("-"*80)
    
    for graph_combos in [50, 100, 200, 500]:
        for optuna_trials in [25, 50, 100]:
            # 原始方法
            old_time = graph_combos * optuna_trials * 2.0  # 分钟
            
            # 新方法
            stage1_time = graph_combos * 0.5  # 分钟
            stage2_time = optuna_trials * 2.0  # 分钟
            new_time = stage1_time + stage2_time
            
            speedup = old_time / new_time
            
            print(f"{graph_combos:<12} {optuna_trials:<16} {old_time/60:<20.1f} {new_time/60:<20.1f} {speedup:<10.1f}")


def recommendation():
    """使用建议"""
    print("\n" + "="*80)
    print("使用建议".center(80))
    print("="*80)
    
    print("""
根据你的需求选择合适的配置:

1. 快速原型 (1-2小时):
   阶段1: alpha=3, beta=3, k=3 (27组合), epochs=20
   阶段2: trials=20
   适用于: 初步验证方法可行性

2. 中等规模 (3-5小时):
   阶段1: alpha=5, beta=5, k=5 (125组合), epochs=30
   阶段2: trials=50
   适用于: 常规实验和论文

3. 大规模搜索 (8-12小时):
   阶段1: alpha=7, beta=7, k=7 (343组合), epochs=50
   阶段2: trials=100
   适用于: 追求极致性能

4. 超大规模 (1-2天):
   阶段1: alpha=10, beta=10, k=10 (1000组合), epochs=50
   阶段2: trials=200
   适用于: 系统性对比研究

建议策略:
- 先用配置1快速验证
- 确认可行后用配置2/3进行正式实验
- 只在必要时使用配置4

记住: 新方法允许你灵活调整!
- 阶段1找到好图后,可以多次运行阶段2尝试不同模型配置
- 不满意可以重新运行阶段1,不会浪费太多时间
    """)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        mode = sys.argv[1]
        if mode == 'compare':
            compare_methods()
        elif mode == 'breakdown':
            detailed_breakdown()
        elif mode == 'scalability':
            scalability_analysis()
        elif mode == 'recommend':
            recommendation()
        elif mode == 'all':
            compare_methods()
            detailed_breakdown()
            scalability_analysis()
            recommendation()
        else:
            print(f"未知模式: {mode}")
            print("用法: python performance_comparison.py [compare|breakdown|scalability|recommend|all]")
    else:
        # 默认运行完整对比
        compare_methods()
        detailed_breakdown()
        scalability_analysis()
        recommendation()
