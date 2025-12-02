"""
数据预处理模块
包含数据加载、缺失值填补、标准化等数据预处理功能
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer


def prepare_data(file_path, random_state=42):
    """
    数据预处理函数
    
    Args:
        file_path: Excel数据文件路径
        random_state: 随机种子
        
    Returns:
        X_scaled: 标准化后的特征数组
        y_true: 真实标签(如果存在)
        feature_names: 特征名称列表
        label_encoders: 标签编码器(已弃用,返回None)
        X_imputed_df: KNN填补后的DataFrame
    """
    # 在函数开始时设置随机种子
    np.random.seed(random_state)
    
    print("正在加载数据...")
    
    # 读取数据
    df = pd.read_excel(file_path)
    print(f"数据形状: {df.shape}")
    
    # 检查是否有目标变量(用于评估聚类效果)
    target_col = None
    if '心衰类型' in df.columns:
        target_col = '心衰类型'
        y_true = df[target_col]
        X = df.drop(target_col, axis=1)
        print(f"发现目标变量'{target_col}',将用于评估聚类效果")
        print(f"真实类别分布:\n{y_true.value_counts()}")
    else:
        X = df
        y_true = None
        print("未发现目标变量,将进行纯无监督聚类")
    
    print(f"特征数量: {X.shape[1]}")
    print(f"样本数量: {X.shape[0]}")
   
    # 定义连续性变量列表
    continuous_columns = [
        '住院年龄', '体重', '坐位动脉收缩压(mmHg)', '坐位动脉舒张压(mmHg)', 
        '静息心率(手数测量)(bpm)', '空腹血糖(mmol/L)', '血清肌酐(μmol/L)', 
        '血红蛋白(g/L)', '血钠(mmol/L)', '血钾(mmol/L)', '总胆固醇(mmol/L)', 
        '低密度脂蛋白(mmol/L)', '尿酸(umol/L)', 'NT-proBNP(pg/ml)', 
        '心电图心率', '左心室射血分数(%)'
    ]

    # 找出实际存在的连续性变量
    existing_continuous_cols = [col for col in continuous_columns if col in X.columns]
    print(f"发现的连续性变量: {existing_continuous_cols}")
    
    # 识别one-hot编码变量(假设为二进制变量,值为0或1)
    onehot_cols = []
    for col in X.columns:
        if col not in existing_continuous_cols:
            unique_vals = X[col].dropna().unique()
            # 检查是否为二进制变量(0和1)
            if len(unique_vals) <= 2 and all(val in [0, 1] for val in unique_vals):
                onehot_cols.append(col)
    
    print(f"识别的one-hot编码变量: {onehot_cols}")
    
    # 其他变量(既不是连续变量也不是one-hot编码变量)
    other_cols = [col for col in X.columns if col not in existing_continuous_cols and col not in onehot_cols]
    print(f"其他变量: {other_cols}")

    # 处理缺失值
    print("处理缺失值...")
    missing_info = X.isnull().sum()
    if missing_info.sum() > 0:
        print(f"发现缺失值:\n{missing_info[missing_info > 0]}")
        
        X_imputed_df = X.copy()
        
        # 1. 对连续变量使用标准KNN填补
        if existing_continuous_cols:
            print(f"对连续变量使用标准KNN填补: {existing_continuous_cols}")
            continuous_imputer = KNNImputer(n_neighbors=10, weights='uniform')
            X_imputed_df[existing_continuous_cols] = continuous_imputer.fit_transform(X[existing_continuous_cols])
        
        # 2. 对one-hot编码变量使用KNN填补+后处理
        if onehot_cols:
            print(f"对one-hot编码变量使用KNN填补+后处理: {onehot_cols}")
            
            # 识别one-hot编码组(假设以相同前缀命名)
            onehot_groups = {}
            for col in onehot_cols:
                # 简单的分组策略:按列名前缀分组
                prefix = col.split('_')[0] if '_' in col else col
                if prefix not in onehot_groups:
                    onehot_groups[prefix] = []
                onehot_groups[prefix].append(col)
            
            print(f"识别的one-hot编码组: {onehot_groups}")
            
            # 对每个one-hot编码组分别处理
            for group_name, group_cols in onehot_groups.items():
                group_df = X[group_cols]
                mask_missing = group_df.isnull().any(axis=1)
                if mask_missing.sum() == 0:
                    continue  # 没有缺失直接跳过
                if len(group_cols) > 1:
                    print(f"处理one-hot编码组 '{group_name}': {group_cols}")
                    # 只对有缺失的行做KNN填补
                    group_to_impute = group_df.copy()
                    # 只对有缺失的行做KNN填补,未缺失的行保持原值
                    onehot_imputer = KNNImputer(n_neighbors=10, weights='uniform')
                    imputed_values = onehot_imputer.fit_transform(group_to_impute)
                    # 后处理:确保每行只有一个1(或全为0)
                    for i in range(imputed_values.shape[0]):
                        if not mask_missing.iloc[i]:
                            continue  # 未缺失的行跳过
                        row = imputed_values[i, :]
                        max_idx = np.argmax(row)
                        new_row = np.zeros_like(row)
                        if row[max_idx] > 0.5:
                            new_row[max_idx] = 1
                        imputed_values[i, :] = new_row
                    # 只更新原本有缺失的行
                    for idx, is_missing in enumerate(mask_missing):
                        if is_missing:
                            X_imputed_df.loc[group_df.index[idx], group_cols] = imputed_values[idx, :]
                else:
                    # 单个二进制变量,直接KNN填补缺失位置
                    col = group_cols[0]
                    mask_col_missing = group_df[col].isnull()
                    if mask_col_missing.sum() == 0:
                        continue
                    single_imputer = KNNImputer(n_neighbors=10, weights='uniform')
                    imputed_val = single_imputer.fit_transform(group_df)
                    # 只更新缺失位置
                    for idx, is_missing in enumerate(mask_col_missing):
                        if is_missing:
                            X_imputed_df.loc[group_df.index[idx], col] = int(round(imputed_val[idx, 0]))
        
        # 3. 对其他变量使用众数填补
        if other_cols:
            print(f"对其他变量使用众数填补: {other_cols}")
            for col in other_cols:
                if X_imputed_df[col].isnull().sum() > 0:
                    mode_val = X_imputed_df[col].mode()
                    if len(mode_val) > 0:
                        X_imputed_df[col].fillna(mode_val[0], inplace=True)
                    else:
                        # 如果没有众数,使用0填补
                        X_imputed_df[col].fillna(0, inplace=True)
        
    else:
        X_imputed_df = X.copy()
        print("无缺失值")
    
    # 只对指定的连续性变量进行标准化
    X_processed = X_imputed_df.copy()
    scaler = None
    
    if existing_continuous_cols:
        print(f"对以下连续性变量进行标准化: {existing_continuous_cols}")
        scaler = StandardScaler()
        X_processed[existing_continuous_cols] = scaler.fit_transform(X_imputed_df[existing_continuous_cols])
        print("连续性变量标准化完成")
    else:
        print("未发现指定的连续性变量,跳过标准化步骤")
    
    # 分类变量、等级变量和其他变量保持原样
    non_continuous_cols = [col for col in X.columns if col not in existing_continuous_cols]
    if non_continuous_cols:
        print(f"以下变量保持原样(不进行标准化): {non_continuous_cols}")
    
    # 转换为numpy数组用于后续处理
    X_scaled = X_processed.values
    
    # 由于移除了LabelEncoder,这里返回None
    label_encoders = None
    
    return X_scaled, y_true, X.columns.tolist(), label_encoders, X_imputed_df
