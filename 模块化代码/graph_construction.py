"""
图构建模块
负责：
1. 分块特征类型识别与相似度矩阵计算
2. 通道融合(alpha, beta)
3. Top-k + mutual 过滤形成稀疏图
4. 将DataFrame转为 PyTorch Geometric Data 对象
5. 邻接度分布可视化
"""
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix, coo_matrix
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
from collections import Counter
import warnings

# 配置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

try:
    import faiss  # type: ignore
    _HAVE_FAISS = True
except Exception:
    faiss = None  # type: ignore
    _HAVE_FAISS = False


def create_graph_from_tabular_data(
    df: pd.DataFrame,
    k: int = 10,
    alpha: float = 0.5,
    beta: float = 0.6,
    random_state: int = 0,
    use_faiss: bool = False,
    knn_metric: str = 'euclidean',
    knn_algorithm: str = 'auto',
) -> Tuple[torch.LongTensor, torch.FloatTensor]:
    """
    稀疏高效版分块建图：
    - 各块先各自标准化/0-1
    - 每块用 KNN（sklearn 的 BallTree/KDTree 或 FAISS）找 top-k 邻居（O(n·k)）
    - 仅在这些邻居对上计算相似度（连续:RBF；二值:Jaccard），得到稀疏图
    - 多块图对同一条边做加权融合（体征融合 beta，通道融合 alpha）
    - 最后在融合图上做 mutual kNN 保留双向近邻

    Returns:
        edge_index (torch.LongTensor [2,E])
        edge_attr  (torch.FloatTensor [E])
    """
    np.random.seed(random_state)
    n = df.shape[0]

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cont_cols, bin_cols = [], []
    for c in numeric_cols:
        s = df[c].dropna()
        if len(s) == 0:
            bin_cols.append(c); continue
        uniq = np.unique(s)
        if len(uniq) <= 2 and set(uniq).issubset({0, 1}):
            bin_cols.append(c)
        elif (s.max() <= 1 and s.min() >= 0 and (s != 0).mean() < 0.1):
            bin_cols.append(c)
        else:
            cont_cols.append(c)

    drug_keywords = [
        '血管紧张素受体脑啡肽酶抑制剂（ARNI）','甘露醇','伊伐布雷定','呋塞米','托拉塞米','氢氯噻嗪','吲达帕胺','阿米洛利','氨苯喋啶','托伐普坦','维立西呱','芪苈强心胶囊','曲美他唑','尼可地尔','辅酶Q10','胺碘酮',
        '钙通道阻滞剂_乐卡地平','钙通道阻滞剂_地尔硫卓','钙通道阻滞剂_尼卡地平','钙通道阻滞剂_尼群地平','钙通道阻滞剂_拉西地平','钙通道阻滞剂_氨氯地平','钙通道阻滞剂_硝苯地平','钙通道阻滞剂_维拉帕米','钙通道阻滞剂_贝尼地平','钙通道阻滞剂_非洛地平',
        '降脂类药物_PCSK9抑制剂','降脂类药物_他汀类药物','降脂类药物_依折麦布','血管紧张素受体抑制剂(ARB)_厄贝沙坦','血管紧张素受体抑制剂(ARB)_坎地沙坦','血管紧张素受体抑制剂(ARB)_奥美沙坦','血管紧张素受体抑制剂(ARB)_替米沙坦','血管紧张素受体抑制剂(ARB)_氯沙坦','血管紧张素受体抑制剂(ARB)_缬沙坦',
        '血管紧张素受体抑制剂(ARB)_阿利沙坦','血管紧张素转化酶抑制剂(ACEI)_依那普利','血管紧张素转化酶抑制剂(ACEI)_卡托普利','血管紧张素转化酶抑制剂(ACEI)_培哚普利','血管紧张素转化酶抑制剂(ACEI)_福辛普利','血管紧张素转化酶抑制剂(ACEI)_贝那普利','血管紧张素转化酶抑制剂(ACEI)_赖诺普利','血管紧张素转化酶抑制剂(ACEI)_雷米普利',
        'β-受体阻滞剂_卡维地洛','β-受体阻滞剂_普萘洛尔','β-受体阻滞剂_比索洛尔','β-受体阻滞剂_琥珀酸美托洛尔','β-受体阻滞剂_艾司洛尔','β-受体阻滞剂_酒石酸美托洛尔','β-受体阻滞剂_阿替洛尔','β-受体阻滞剂_阿罗洛尔',
        '静脉扩血管药物_重组人利钠肽','静脉扩血管药物_硝酸酯类药物','静脉扩血管药物_硝普钠','静脉扩血管药物_乌拉地尔','静脉正性肌力药物_地高辛','静脉正性肌力药物_西地兰','静脉正性肌力药物_肾上腺素','静脉正性肌力药物_多巴胺','静脉正性肌力药物_异丙肾上腺素','静脉正性肌力药物_左西孟旦','静脉正性肌力药物_去甲肾上腺素','静脉正性肌力药物_米力农',
        '抗血小板药_阿司匹林','抗血小板药_氯吡格雷','抗血小板药_替格瑞洛','抗血小板药_替罗非班','抗血小板药_吲哚布芬','抗血小板药_西洛他唑','抗糖尿病药_达格列净','抗糖尿病药_格列奈类','抗糖尿病药_α-糖苷酶抑制剂','抗糖尿病药_恩格列净','抗糖尿病药_二甲双胍','抗糖尿病药_胰岛素','抗糖尿病药_二肽基肽酶4抑制剂(DPP4i)','抗糖尿病药_磺脲类','抗糖尿病药_噻唑烷二酮类','抗糖尿病药_胰高血糖素样肽-1(GLP1)受体激动剂','抗糖尿病药_艾托格列净','抗糖尿病药_卡格列净','抗凝药_利伐沙班','抗凝药_艾多沙班','抗凝药_华法林','抗凝药_达比加群酯','抗凝药_阿哌沙班','醛固酮受体阻断剂_依普利酮','醛固酮受体阻断剂_螺内酯'
    ]

    meds_bin_cols, vitals_bin_cols = [], []
    for c in bin_cols:
        lc = c.lower()
        if any(kw.lower() in lc for kw in drug_keywords):
            meds_bin_cols.append(c)
        else:
            vitals_bin_cols.append(c)

    X_cont = df[cont_cols].copy() if cont_cols else pd.DataFrame(index=df.index)
    if not X_cont.empty:
        X_cont = X_cont.fillna(X_cont.median(numeric_only=True))
        X_cont.loc[:, :] = StandardScaler().fit_transform(X_cont.values).astype(float)

    X_vbin = df[vitals_bin_cols].copy() if vitals_bin_cols else pd.DataFrame(index=df.index)
    if not X_vbin.empty:
        X_vbin = X_vbin.fillna(0).clip(0,1).round()

    X_mbin = df[meds_bin_cols].copy() if meds_bin_cols else pd.DataFrame(index=df.index)
    if not X_mbin.empty:
        X_mbin = X_mbin.fillna(0).clip(0,1).round()

    # ------------------------
    # 工具函数：KNN 与稀疏相似度
    # ------------------------
    def _knn_sklearn(X: np.ndarray, k: int, metric: str = 'euclidean', algorithm: str = 'auto') -> Tuple[np.ndarray, np.ndarray]:
        k_eff = max(1, min(k + 1, X.shape[0]))  # +1 以去掉自身
        nbrs = NearestNeighbors(n_neighbors=k_eff, algorithm=algorithm, metric=metric)
        nbrs.fit(X)
        dists, inds = nbrs.kneighbors(X, return_distance=True)
        # 去掉自身（距离最小的一项应为0）
        if dists.shape[1] > 0 and np.allclose(dists[:, 0], 0.0):
            dists, inds = dists[:, 1:], inds[:, 1:]
        else:
            dists, inds = dists[:, :k], inds[:, :k]
        return dists.astype(np.float32), inds.astype(np.int32)

    def _knn_faiss(X: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        # 仅支持 L2
        xb = X.astype('float32')
        d = xb.shape[1]
        index = faiss.IndexFlatL2(d)
        index.add(xb)
        D, I = index.search(xb, min(k + 1, xb.shape[0]))
        # 去掉自身（距离=0 的条目）
        if D.shape[1] > 0 and np.allclose(D[:, 0], 0.0):
            D, I = D[:, 1:], I[:, 1:]
        else:
            D, I = D[:, :k], I[:, :k]
        return D.astype(np.float32), I.astype(np.int32)

    def _estimate_sigma_from_knn(dists: np.ndarray) -> float:
        # 用所有 KNN 距离的中位数做 sigma，避免全局 O(n^2)
        flats = dists.ravel()
        flats = flats[np.isfinite(flats) & (flats > 0)]
        if flats.size == 0:
            return 1.0
        med = np.median(flats)
        return float(med) if med > 1e-8 else 1.0

    def _sparse_rbf_from_knn(knn_dists: np.ndarray, knn_inds: np.ndarray, sigma: Optional[float] = None, n_nodes: Optional[int] = None) -> csr_matrix:
        if n_nodes is None:
            n_nodes = knn_inds.shape[0]
        if sigma is None:
            sigma = _estimate_sigma_from_knn(knn_dists)
        gamma = 1.0 / (2.0 * (sigma ** 2) + 1e-12)
        weights = np.exp(-(knn_dists ** 2) * gamma).astype(np.float32)
        rows = np.repeat(np.arange(n_nodes, dtype=np.int32), knn_inds.shape[1])
        cols = knn_inds.ravel()
        data = weights.ravel()
        return csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes))

    def _sparse_jaccard_on_pairs(B: np.ndarray, knn_inds: np.ndarray) -> csr_matrix:
        # 仅在 knn 对上计算 Jaccard(B[i], B[j])
        n_nodes, k_col = knn_inds.shape
        rows: List[int] = []
        cols: List[int] = []
        vals: List[float] = []
        # 预先计算每个节点的 1 的个数
        row_sum = B.sum(axis=1).astype(np.float32)
        for i in range(n_nodes):
            bi = B[i]
            si = row_sum[i]
            neigh = knn_inds[i]
            # 向量化计算一行的交并比
            bj = B[neigh]
            inter = (bj @ bi).astype(np.float32)  # 0/1 时点积即交集大小
            sj = row_sum[neigh]
            unions = (si + sj - inter)
            sim = np.divide(inter, np.maximum(unions, 1e-12))
            for j_idx, sim_ij in zip(neigh.tolist(), sim.tolist()):
                if j_idx == i:
                    continue
                if sim_ij > 0:
                    rows.append(i); cols.append(j_idx); vals.append(float(sim_ij))
        return csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes))

    def _minmax_scale_sparse(M: csr_matrix) -> csr_matrix:
        if M.nnz == 0:
            return M
        data = M.data
        dmin, dmax = float(data.min()), float(data.max())
        if dmax - dmin < 1e-12:
            return M.copy()
        scaled = (data - dmin) / (dmax - dmin)
        return csr_matrix((scaled, M.indices.copy(), M.indptr.copy()), shape=M.shape)

    # ------------------------
    # 每个块：KNN -> 稀疏相似度
    # ------------------------
    def _block_knn_and_similarity(X_block: pd.DataFrame, mode: str) -> csr_matrix:
        if X_block.empty:
            return csr_matrix((n, n), dtype=np.float32)
        X = X_block.values.astype(np.float32)
        if use_faiss and _HAVE_FAISS and knn_metric == 'euclidean':
            dists, inds = _knn_faiss(X, k)
        else:
            dists, inds = _knn_sklearn(X, k, metric=knn_metric, algorithm=knn_algorithm)
        if mode == 'rbf':
            S = _sparse_rbf_from_knn(dists, inds, n_nodes=n)
        elif mode == 'jaccard':
            # 对二值块，Jaccard 需要 0/1
            B = np.rint(np.clip(X, 0, 1)).astype(np.uint8)
            S = _sparse_jaccard_on_pairs(B, inds)
        else:
            raise ValueError(f"未知相似度模式: {mode}")
        return S.astype(np.float32)

    # 药物二值块：Jaccard
    S_meds = _block_knn_and_similarity(X_mbin, mode='jaccard') if not X_mbin.empty else csr_matrix((n, n), dtype=np.float32)

    # 体征连续块：RBF；体征二值块：Jaccard -> 融合（beta）
    parts: List[Tuple[csr_matrix, float]] = []
    wsum = 0.0
    if not X_cont.empty:
        S_cont = _block_knn_and_similarity(X_cont, mode='rbf')
        parts.append((_minmax_scale_sparse(S_cont), beta)); wsum += beta
    if not X_vbin.empty:
        S_vbin = _block_knn_and_similarity(X_vbin, mode='jaccard')
        parts.append((_minmax_scale_sparse(S_vbin), 1.0 - beta)); wsum += (1.0 - beta)
    if parts:
        # 加权和并归一
        S_vitals = csr_matrix((n, n), dtype=np.float32)
        for Sx, w in parts:
            S_vitals = (S_vitals + Sx.multiply(w)).tocsr()
        S_vitals = S_vitals.multiply(1.0 / max(wsum, 1e-6))
    else:
        S_vitals = csr_matrix((n, n), dtype=np.float32)

    # 通道融合（alpha）
    S = (S_vitals.multiply(alpha) + _minmax_scale_sparse(S_meds).multiply(1.0 - alpha)).tocsr()

    # 最后：mutual kNN（在融合权重上做）
    k_eff = max(1, min(k, n - 1))
    # 对每行取 top-k 的列索引
    rows, cols, vals = [], [], []
    # 先提取每行 top-k（根据权重降序）
    indptr = S.indptr; indices = S.indices; data = S.data
    topk_sets: List[set] = []
    for i in range(n):
        start, end = indptr[i], indptr[i + 1]
        nbr_idx = indices[start:end]
        nbr_w = data[start:end]
        if nbr_idx.size == 0:
            topk_sets.append(set())
            continue
        # 排序取 top-k
        order = np.argsort(-nbr_w)
        sel = order[:k_eff]
        chosen = set(int(j) for j in nbr_idx[sel] if j != i)
        topk_sets.append(chosen)

    # mutual 过滤
    for i in range(n):
        for j in topk_sets[i]:
            if i in topk_sets[j]:
                # 取边权：使用融合矩阵中的权重（i->j）
                # 查找 i 行 j 列的权重
                start, end = indptr[i], indptr[i + 1]
                row_idx = indices[start:end]
                row_w = data[start:end]
                pos = np.searchsorted(row_idx, j)
                # searchsorted 需要保证 row_idx 有序，scipy 的 indices 在每行是升序
                if pos < row_idx.size and row_idx[pos] == j:
                    w_ij = float(row_w[pos])
                else:
                    # 兜底：若未找到则设为 0（理论上不应出现）
                    w_ij = 0.0
                rows.append(i); cols.append(j); vals.append(w_ij)

    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    edge_attr = torch.tensor(vals, dtype=torch.float)
    
    # 在构图完成后立即进行质量评估
    _print_graph_quality_assessment(edge_index, n)
    
    return edge_index, edge_attr


def _evaluate_graph_quality(stats: Dict, num_nodes: int, num_edges: int) -> Dict:
    """
    评估图的质量，给出具体判断和建议
    
    评估维度:
    1. 连通性 - 孤立节点比例
    2. 稀疏性 - 边密度是否合理
    3. 度分布均匀性 - 标准差与平均值的比值
    4. 异常节点检测 - 是否有度数过高的hub节点
    5. 平均度合理性 - 是否在推荐范围内
    
    返回:
        包含评分、等级、详细评估和建议的字典
    """
    assessment = {
        'overall_score': 0,
        'overall_grade': '',
        'criteria': {},
        'suggestions': []
    }
    
    scores = []
    
    # 1. 连通性评估
    isolated_ratio = stats['num_isolated_nodes'] / num_nodes
    if isolated_ratio == 0:
        conn_score = 100
        conn_status = '良好'
        conn_comment = '所有节点都有连接，图完全连通'
    elif isolated_ratio < 0.01:
        conn_score = 90
        conn_status = '良好'
        conn_comment = f'仅{isolated_ratio*100:.2f}%的节点孤立，连通性很好'
    elif isolated_ratio < 0.05:
        conn_score = 70
        conn_status = '警告'
        conn_comment = f'{isolated_ratio*100:.2f}%的节点孤立，建议检查数据或增大k值'
    else:
        conn_score = 40
        conn_status = '较差'
        conn_comment = f'{isolated_ratio*100:.2f}%的节点孤立，连通性差，需增大k值或检查数据'
    
    assessment['criteria']['connectivity'] = {
        'name': '连通性',
        'score': conn_score,
        'status': conn_status,
        'comment': conn_comment,
        'value': isolated_ratio
    }
    scores.append(conn_score)
    
    # 2. 稀疏性评估（边密度）
    max_edges = num_nodes * (num_nodes - 1)  # 有向图最大边数
    edge_density = num_edges / max_edges if max_edges > 0 else 0
    
    if 0.001 <= edge_density <= 0.05:  # 理想的稀疏度
        sparse_score = 100
        sparse_status = '良好'
        sparse_comment = f'边密度{edge_density*100:.4f}%，稀疏图结构理想'
    elif edge_density < 0.001:
        sparse_score = 75
        sparse_status = '警告'
        sparse_comment = f'边密度{edge_density*100:.4f}%，图过于稀疏，可能影响信息传播'
    elif edge_density <= 0.1:
        sparse_score = 85
        sparse_status = '良好'
        sparse_comment = f'边密度{edge_density*100:.4f}%，稀疏度可接受'
    else:
        sparse_score = 60
        sparse_status = '警告'
        sparse_comment = f'边密度{edge_density*100:.4f}%，图较密集，可能影响计算效率'
    
    assessment['criteria']['sparsity'] = {
        'name': '稀疏性',
        'score': sparse_score,
        'status': sparse_status,
        'comment': sparse_comment,
        'value': edge_density
    }
    scores.append(sparse_score)
    
    # 3. 度分布均匀性评估
    if stats['mean_degree'] > 0:
        cv = stats['std_degree'] / stats['mean_degree']  # 变异系数
        if cv < 0.3:
            uniform_score = 100
            uniform_status = '良好'
            uniform_comment = f'变异系数{cv:.2f}，度分布非常均匀'
        elif cv < 0.5:
            uniform_score = 90
            uniform_status = '良好'
            uniform_comment = f'变异系数{cv:.2f}，度分布较均匀'
        elif cv < 1.0:
            uniform_score = 70
            uniform_status = '警告'
            uniform_comment = f'变异系数{cv:.2f}，度分布不太均匀，存在一定偏差'
        else:
            uniform_score = 50
            uniform_status = '较差'
            uniform_comment = f'变异系数{cv:.2f}，度分布很不均匀，可能存在明显的hub节点'
    else:
        cv = 0
        uniform_score = 0
        uniform_status = '异常'
        uniform_comment = '平均度为0，无法评估'
    
    assessment['criteria']['uniformity'] = {
        'name': '度分布均匀性',
        'score': uniform_score,
        'status': uniform_status,
        'comment': uniform_comment,
        'value': cv
    }
    scores.append(uniform_score)
    
    # 4. Hub节点检测
    hub_threshold = stats['mean_degree'] + 3 * stats['std_degree']
    if stats['max_degree'] <= hub_threshold:
        hub_score = 100
        hub_status = '良好'
        hub_comment = f'最大度{stats["max_degree"]}在合理范围内，无明显hub节点'
    elif stats['max_degree'] <= hub_threshold * 1.5:
        hub_score = 80
        hub_status = '警告'
        hub_comment = f'最大度{stats["max_degree"]}略高，存在少量hub节点'
    else:
        hub_score = 60
        hub_status = '警告'
        hub_comment = f'最大度{stats["max_degree"]}过高(阈值{hub_threshold:.1f})，存在明显hub节点'
    
    assessment['criteria']['hub_nodes'] = {
        'name': 'Hub节点检测',
        'score': hub_score,
        'status': hub_status,
        'comment': hub_comment,
        'value': stats['max_degree']
    }
    scores.append(hub_score)
    
    # 5. 平均度合理性
    if 5 <= stats['mean_degree'] <= 20:  # GNN推荐范围
        avg_score = 100
        avg_status = '良好'
        avg_comment = f'平均度{stats["mean_degree"]:.2f}在推荐范围[5,20]内，适合GNN学习'
    elif 3 <= stats['mean_degree'] < 5:
        avg_score = 80
        avg_status = '良好'
        avg_comment = f'平均度{stats["mean_degree"]:.2f}略低但可接受'
    elif 20 < stats['mean_degree'] <= 30:
        avg_score = 85
        avg_status = '良好'
        avg_comment = f'平均度{stats["mean_degree"]:.2f}略高但可接受'
    elif stats['mean_degree'] < 3:
        avg_score = 60
        avg_status = '较差'
        avg_comment = f'平均度{stats["mean_degree"]:.2f}过低，图过于稀疏，建议增大k值'
    else:
        avg_score = 70
        avg_status = '警告'
        avg_comment = f'平均度{stats["mean_degree"]:.2f}过高，可能增加计算开销'
    
    assessment['criteria']['avg_degree'] = {
        'name': '平均度合理性',
        'score': avg_score,
        'status': avg_status,
        'comment': avg_comment,
        'value': stats['mean_degree']
    }
    scores.append(avg_score)
    
    # 计算总分
    assessment['overall_score'] = np.mean(scores)
    
    # 确定等级
    if assessment['overall_score'] >= 90:
        assessment['overall_grade'] = '优秀 (A)'
    elif assessment['overall_score'] >= 80:
        assessment['overall_grade'] = '良好 (B)'
    elif assessment['overall_score'] >= 70:
        assessment['overall_grade'] = '中等 (C)'
    elif assessment['overall_score'] >= 60:
        assessment['overall_grade'] = '及格 (D)'
    else:
        assessment['overall_grade'] = '较差 (F)'
    
    # 生成建议
    if isolated_ratio > 0.05:
        assessment['suggestions'].append(f'增大k值以减少孤立节点（当前孤立率{isolated_ratio*100:.1f}%）')
    
    if edge_density > 0.1:
        assessment['suggestions'].append('考虑减小k值或提高相似度阈值以降低边密度')
    elif edge_density < 0.001:
        assessment['suggestions'].append('考虑增大k值以增加图的连接性')
    
    if cv > 1.0:
        assessment['suggestions'].append('度分布不均匀，考虑使用度正则化或调整相似度计算方法')
    
    if stats['max_degree'] > hub_threshold * 1.5:
        assessment['suggestions'].append('存在明显hub节点，可能需要度归一化或边权重调整')
    
    if stats['mean_degree'] < 5:
        assessment['suggestions'].append(f'平均度{stats["mean_degree"]:.2f}偏低，建议增大k值至{int(stats["mean_degree"]*1.5)+3}以上')
    elif stats['mean_degree'] > 25:
        assessment['suggestions'].append(f'平均度{stats["mean_degree"]:.2f}偏高，可以适当减小k值以提高效率')
    
    if not assessment['suggestions']:
        assessment['suggestions'].append('图结构质量良好，各项指标均在合理范围内')
    
    return assessment


def _print_graph_quality_assessment(edge_index: torch.LongTensor, num_nodes: int) -> None:
    """
    在构图时打印图质量评估信息（简化版，不包含可视化）
    
    参数:
        edge_index: 边索引张量 [2, num_edges]
        num_nodes: 节点总数
    """
    # 计算度分布统计
    edge_index_np = edge_index.cpu().numpy()
    in_degree = np.bincount(edge_index_np[1], minlength=num_nodes)
    out_degree = np.bincount(edge_index_np[0], minlength=num_nodes)
    total_degree = in_degree + out_degree
    
    stats = {
        'mean_degree': float(np.mean(total_degree)),
        'median_degree': float(np.median(total_degree)),
        'max_degree': int(np.max(total_degree)),
        'min_degree': int(np.min(total_degree)),
        'std_degree': float(np.std(total_degree)),
        'num_isolated_nodes': int(np.sum(total_degree == 0)),
    }
    
    num_edges = edge_index.shape[1]
    
    # 打印基础统计信息
    print("\n" + "="*60)
    print("图构建完成 - 基础统计")
    print("="*60)
    print(f"节点总数: {num_nodes:,}")
    print(f"边总数: {num_edges:,}")
    print(f"平均度: {stats['mean_degree']:.2f}")
    print(f"中位数度: {stats['median_degree']:.2f}")
    print(f"度数范围: [{stats['min_degree']}, {stats['max_degree']}]")
    print(f"度标准差: {stats['std_degree']:.2f}")
    print(f"孤立节点数: {stats['num_isolated_nodes']}")
    print("="*60)
    
    # 图质量评估
    quality_assessment = _evaluate_graph_quality(stats, num_nodes, num_edges)
    
    print("\n" + "="*60)
    print("图质量评估")
    print("="*60)
    print(f"📊 总体评分: {quality_assessment['overall_score']:.1f}/100")
    print(f"🏆 质量等级: {quality_assessment['overall_grade']}")
    print("\n" + "-"*60)
    print("各项指标评估:")
    print("-"*60)
    
    for criterion, result in quality_assessment['criteria'].items():
        if result['status'] == '良好':
            status_symbol = "✓"
            status_color = ""
        elif result['status'] == '警告':
            status_symbol = "⚠"
            status_color = ""
        else:
            status_symbol = "✗"
            status_color = ""
        
        print(f"{status_symbol} {result['name']:12s} [{result['status']:4s}] {result['comment']}")
    
    print("-"*60)
    print("\n💡 优化建议:")
    print("-"*60)
    for i, suggestion in enumerate(quality_assessment['suggestions'], 1):
        print(f"{i}. {suggestion}")
    print("="*60 + "\n")


def visualize_degree_distribution(edge_index: torch.LongTensor, 
                                  num_nodes: int,
                                  save_path: Optional[str] = None,
                                  show_plot: bool = True,
                                  figsize: Tuple[int, int] = (12, 5)) -> Dict[str, any]:
    """
    可视化图的邻接度分布
    
    参数:
        edge_index: 边索引张量 [2, num_edges]
        num_nodes: 节点总数
        save_path: 图片保存路径（可选）
        show_plot: 是否显示图形
        figsize: 图形大小
    
    返回:
        包含度分布统计信息的字典
    """
    # 计算入度和出度
    edge_index_np = edge_index.cpu().numpy()
    in_degree = np.bincount(edge_index_np[1], minlength=num_nodes)
    out_degree = np.bincount(edge_index_np[0], minlength=num_nodes)
    total_degree = in_degree + out_degree
    
    # 统计信息
    stats = {
        'mean_degree': float(np.mean(total_degree)),
        'median_degree': float(np.median(total_degree)),
        'max_degree': int(np.max(total_degree)),
        'min_degree': int(np.min(total_degree)),
        'std_degree': float(np.std(total_degree)),
        'num_isolated_nodes': int(np.sum(total_degree == 0)),
        'degree_distribution': Counter(total_degree.tolist())
    }
    
    # 创建可视化
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # 子图1: 度分布直方图
    axes[0].hist(total_degree, bins=min(50, stats['max_degree'] + 1), 
                 edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].axvline(stats['mean_degree'], color='red', linestyle='--', 
                    linewidth=2, label=f"平均度: {stats['mean_degree']:.2f}")
    axes[0].axvline(stats['median_degree'], color='green', linestyle='--', 
                    linewidth=2, label=f"中位数: {stats['median_degree']:.2f}")
    axes[0].set_xlabel('节点度数', fontsize=12)
    axes[0].set_ylabel('节点数量', fontsize=12)
    axes[0].set_title('度分布直方图', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 子图2: 累积分布函数 (CDF)
    sorted_degrees = np.sort(total_degree)
    cdf = np.arange(1, len(sorted_degrees) + 1) / len(sorted_degrees)
    axes[1].plot(sorted_degrees, cdf, linewidth=2, color='darkblue')
    axes[1].set_xlabel('节点度数', fontsize=12)
    axes[1].set_ylabel('累积概率', fontsize=12)
    axes[1].set_title('度分布累积分布函数 (CDF)', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    # 子图3: 箱线图
    box_data = [in_degree, out_degree, total_degree]
    bp = axes[2].boxplot(box_data, labels=['入度', '出度', '总度'], 
                         patch_artist=True, showmeans=True)
    for patch, color in zip(bp['boxes'], ['lightblue', 'lightgreen', 'lightcoral']):
        patch.set_facecolor(color)
    axes[2].set_ylabel('度数', fontsize=12)
    axes[2].set_title('度分布箱线图', fontsize=14, fontweight='bold')
    axes[2].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    # 保存图形
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"度分布图已保存至: {save_path}")
    
    # 显示图形
    if show_plot:
        plt.show()
    else:
        plt.close()
    
    # 打印统计信息
    print("\n" + "="*50)
    print("邻接度分布统计")
    print("="*50)
    print(f"节点总数: {num_nodes}")
    print(f"边总数: {edge_index.shape[1]}")
    print(f"平均度: {stats['mean_degree']:.2f}")
    print(f"中位数度: {stats['median_degree']:.2f}")
    print(f"最大度: {stats['max_degree']}")
    print(f"最小度: {stats['min_degree']}")
    print(f"度标准差: {stats['std_degree']:.2f}")
    print(f"孤立节点数: {stats['num_isolated_nodes']}")
    print("="*50)
    
    # 图质量评估
    quality_assessment = _evaluate_graph_quality(stats, num_nodes, edge_index.shape[1])
    stats['quality_assessment'] = quality_assessment
    
    print("\n" + "="*50)
    print("图质量评估")
    print("="*50)
    print(f"总体评分: {quality_assessment['overall_score']:.1f}/100")
    print(f"质量等级: {quality_assessment['overall_grade']}")
    print("\n各项指标评估:")
    for criterion, result in quality_assessment['criteria'].items():
        status_symbol = "✓" if result['status'] == '良好' else ("⚠" if result['status'] == '警告' else "✗")
        print(f"  {status_symbol} {result['name']}: {result['status']} - {result['comment']}")
    
    print("\n总体建议:")
    for suggestion in quality_assessment['suggestions']:
        print(f"  • {suggestion}")
    print("="*50 + "\n")
    
    return stats


def create_pytorch_geometric_data(X_df, k=10, random_state=42, 
                                   visualize_degree: bool = False,
                                   degree_plot_path: Optional[str] = None):
    """
    将预处理后的 DataFrame 构建为 PyG Data 对象
    
    参数:
        X_df: 输入数据框
        k: KNN 的 k 值
        random_state: 随机种子
        visualize_degree: 是否可视化度分布
        degree_plot_path: 度分布图保存路径
    
    返回:
        data: PyG Data 对象
    """
    if not isinstance(X_df, pd.DataFrame):
        raise ValueError("create_pytorch_geometric_data 需要 DataFrame")
    edge_index, edge_attr = create_graph_from_tabular_data(X_df, k=k, random_state=random_state)
    x = torch.tensor(X_df.values, dtype=torch.float)
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    print(f"图统计: 节点={data.num_nodes} 边={data.num_edges} 平均度={data.num_edges/data.num_nodes:.2f}")
    
    # 可视化度分布
    if visualize_degree:
        visualize_degree_distribution(
            edge_index=edge_index,
            num_nodes=data.num_nodes,
            save_path=degree_plot_path,
            show_plot=True
        )
    
    return data
