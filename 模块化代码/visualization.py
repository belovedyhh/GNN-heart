import os
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap


def compute_reductions(
    gnn_features,
    tsne_perplexity: Optional[int] = None,
) -> Dict[str, Tuple]:
    """Compute and return 2D embeddings (PCA, t-SNE, UMAP) once for given GNN features.

    Args:
        gnn_features: Array-like of shape (n_samples, n_features), the GNN embeddings.
        tsne_perplexity: Optional perplexity for t-SNE. If None, uses min(30, n_samples-1).

    Returns:
        A dict with keys 'pca', 'tsne', 'umap', each mapping to a (n_samples, 2) array.
    """
    n = len(gnn_features)
    perplexity = tsne_perplexity if tsne_perplexity is not None else max(5, min(30, n - 1))

    pca_2d = PCA(n_components=2).fit_transform(gnn_features)
    tsne_2d = TSNE(n_components=2, random_state=42, perplexity=perplexity).fit_transform(gnn_features)
    reducer = umap.UMAP(n_components=2, random_state=42)
    umap_2d = reducer.fit_transform(gnn_features)

    return {"pca": pca_2d, "tsne": tsne_2d, "umap": umap_2d}


def visualize_all_clusters(
    gnn_features,
    all_cluster_results,
    y_true=None,
    out_dir='.',
    reductions: Optional[Dict[str, Tuple]] = None,
    tsne_perplexity: Optional[int] = None,
):
    """Visualize clustering results on shared 2D embeddings.

    Computes PCA/t-SNE/UMAP only once on the final GNN embeddings, then for each K
    draws three scatter plots with colors changed according to cluster labels.

    Args:
        gnn_features: GNN embeddings, shape (n_samples, n_features).
        all_cluster_results: dict-like mapping K -> { 'labels': np.ndarray, 'silhouette': float }.
        y_true: Unused placeholder for potential future overlay of ground truth.
        out_dir: Directory to save figures.
        reductions: Optional precomputed dict from compute_reductions; if provided, will be reused.
        tsne_perplexity: Optional t-SNE perplexity if reductions is not provided and we compute here.
    """
    # Compute reductions once if not provided
    if reductions is None:
        reductions = compute_reductions(gnn_features, tsne_perplexity=tsne_perplexity)

    pca_2d = reductions["pca"]
    tsne_2d = reductions["tsne"]
    umap_2d = reductions["umap"]

    os.makedirs(out_dir, exist_ok=True)
    for n_clusters, result in all_cluster_results.items():
        labels = result['labels']; sil = result['silhouette']
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(22, 6))
        sc1 = ax1.scatter(pca_2d[:,0], pca_2d[:,1], c=labels, cmap='tab10'); ax1.set_title(f'PCA 2D - K={n_clusters}, Sil={sil:.4f}')
        fig.colorbar(sc1, ax=ax1)
        sc2 = ax2.scatter(tsne_2d[:,0], tsne_2d[:,1], c=labels, cmap='tab10'); ax2.set_title(f't-SNE 2D - K={n_clusters}, Sil={sil:.4f}')
        fig.colorbar(sc2, ax=ax2)
        sc3 = ax3.scatter(umap_2d[:,0], umap_2d[:,1], c=labels, cmap='tab10'); ax3.set_title(f'UMAP 2D - K={n_clusters}, Sil={sil:.4f}')
        fig.colorbar(sc3, ax=ax3)
        plt.tight_layout();
        plt.savefig(os.path.join(out_dir, f'聚类数{n_clusters}_visualization.png'), dpi=300, bbox_inches='tight')
        plt.close(fig)
