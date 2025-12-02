import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap


def extract_features_and_cluster(model, data, n_clusters_range=range(2, 11), random_state=42):
    from sklearn.metrics import silhouette_score, silhouette_samples, calinski_harabasz_score, davies_bouldin_score
    import torch
    torch.manual_seed(random_state); np.random.seed(random_state)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device); data = data.to(device); model.eval()
    with torch.no_grad():
        gcn_features, gat_features, node_embeddings = model(data.x, data.edge_index, data.edge_attr)
        gnn_features = node_embeddings.cpu().numpy()
        similarity_features_np = gat_features.cpu().numpy()

    silhouette_scores = []; calinski_harabasz_scores = []; davies_bouldin_scores = []; inertias = []; all_cluster_labels = {}
    for n_clusters in n_clusters_range:
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        cluster_labels = kmeans.fit_predict(gnn_features)
        silhouette_avg = silhouette_score(gnn_features, cluster_labels)
        ch_score = calinski_harabasz_score(gnn_features, cluster_labels)
        db_score = davies_bouldin_score(gnn_features, cluster_labels)
        
        # 计算每个簇的平均 silhouette 分数（局部指标）
        sample_silhouette_values = silhouette_samples(gnn_features, cluster_labels)
        cluster_silhouette_scores = {}
        for cluster_id in range(n_clusters):
            cluster_mask = (cluster_labels == cluster_id)
            cluster_silhouette_scores[cluster_id] = np.mean(sample_silhouette_values[cluster_mask])
        
        silhouette_scores.append(silhouette_avg); calinski_harabasz_scores.append(ch_score); davies_bouldin_scores.append(db_score); inertias.append(kmeans.inertia_)
        all_cluster_labels[n_clusters] = {'labels': cluster_labels,'silhouette': silhouette_avg,'calinski_harabasz': ch_score,'davies_bouldin': db_score,'inertia': kmeans.inertia_,'kmeans_model': kmeans,'cluster_silhouette_scores': cluster_silhouette_scores}

    optimal_n_clusters = n_clusters_range[np.argmax(silhouette_scores)]
    optimal_n_clusters_ch = n_clusters_range[np.argmax(calinski_harabasz_scores)]
    optimal_n_clusters_db = n_clusters_range[np.argmin(davies_bouldin_scores)]
    final_cluster_labels = all_cluster_labels[optimal_n_clusters]['labels']
    final_silhouette_score = all_cluster_labels[optimal_n_clusters]['silhouette']
    final_kmeans = all_cluster_labels[optimal_n_clusters]['kmeans_model']

    return {
        'gnn_features': gnn_features,
        'similarity_features': similarity_features_np,
        'cluster_labels': final_cluster_labels,
        'optimal_n_clusters': optimal_n_clusters,
        'optimal_n_clusters_ch': optimal_n_clusters_ch,
        'optimal_n_clusters_db': optimal_n_clusters_db,
        'silhouette_scores': silhouette_scores,
        'calinski_harabasz_scores': calinski_harabasz_scores,
        'davies_bouldin_scores': davies_bouldin_scores,
        'inertias': inertias,
        'kmeans_model': final_kmeans,
        'best_silhouette_score': final_silhouette_score,
        'all_cluster_results': all_cluster_labels
    }


def get_dr_embeddings(model, data):
    """返回三种降维后的特征(2D): PCA, t-SNE, UMAP"""
    import torch
    model.eval();
    with torch.no_grad():
        gcn_features, gat_features, node_embeddings = model(data.x, data.edge_index, data.edge_attr)
        X = node_embeddings.detach().cpu().numpy()
    pca_2d = PCA(n_components=2).fit_transform(X)
    tsne_2d = TSNE(n_components=2, random_state=42, perplexity=min(30, len(X)-1)).fit_transform(X)
    umap_2d = umap.UMAP(n_components=2, random_state=42).fit_transform(X)
    return pca_2d, tsne_2d, umap_2d
