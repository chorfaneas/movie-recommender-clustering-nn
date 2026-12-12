# -*- coding: utf-8 -*-
# %% CELL 1: Imports and Data Loading


from sklearn.manifold import TSNE
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


datafolder = "datafiles"
r_matrix_path = os.path.join(datafolder, "R_matrix.npy")

print("Loading R matrix from disk...")


R = np.load(r_matrix_path)
n_users, m_items = R.shape
print(f"Data loaded successfully! Users (n): {n_users}, Items (m): {m_items}")


# %% CELL 2: Distance Functions

def custom_distances(R_matrix, centroids, metric):

    n = R_matrix.shape[0]
    L = centroids.shape[0]
    distances = np.zeros((n, L))

    for c_idx in range(L):

        centroid = centroids[c_idx]

        mask = (R_matrix > 0) & (centroid > 0)

        if metric == "euclidean":

            sq_diff = np.square(R_matrix-centroid) * mask
            dist = np.sqrt(np.sum(sq_diff, axis=1))

            common_counts = np.sum(mask, axis=1)
            dist[common_counts == 0] = np.inf

            distances[:, c_idx] = dist

        elif metric == "cosine":

            numerator = np.sum(R_matrix * centroid * mask, axis=1)

            norm_u_sq = np.sum(np.square(R_matrix)*mask, axis=1)
            norm_v_sq = np.sum(np.square(centroid)*mask, axis=1)

            denominator = np.sqrt(norm_u_sq)*np.sqrt(norm_v_sq)

            valid = denominator > 0
            dist = np.zeros(n)
            dist[valid] = 1 - (numerator[valid] / denominator[valid])

            dist[~valid] = np.inf
            distances[:, c_idx] = dist

    return distances


print("Distance functions defined.")

# %% CELL 3: Custom K-Means Implementation


def custom_kmeans(R_matrix, L_clusters, metric, max_iters=30, seed=42):
    n, m = R_matrix.shape
    rng = np.random.default_rng(seed)
    initial_indices = rng.choice(n, L_clusters, replace=False)
    centroids = R_matrix[initial_indices].astype(np.float64).copy()
    labels = -np.ones(n, dtype=int)

    print(f"Starting K-means with L={L_clusters}, metric={metric}")

    for iteration in range(max_iters):
        dists = custom_distances(R_matrix, centroids, metric=metric)

        all_inf = np.all(np.isinf(dists), axis=1)
        new_labels = np.argmin(np.where(np.isinf(dists), 1e12, dists), axis=1)
        new_labels[all_inf] = rng.integers(0, L_clusters, all_inf.sum())

        if np.array_equal(labels, new_labels):
            print(f"Converged at iteration {iteration+1}")
            labels = new_labels
            break

        labels = new_labels

        for c_idx in range(L_clusters):
            members = R_matrix[labels == c_idx]
            if len(members) > 0:

                mask = members > 0
                counts = mask.sum(axis=0)
                sums = (members * mask).sum(axis=0)
                centroids[c_idx] = np.divide(sums, counts,
                                             out=np.zeros(m), where=counts > 0)
            else:
                centroids[c_idx] = R_matrix[rng.integers(0, n)]

    return labels, centroids


print("K-Means algorithm defined.")


# %% CELL 4: Run K-Means and Plot Results for various L

L_values = [3, 4, 5]

pca = PCA(n_components=2, random_state=42)
R_2d = pca.fit_transform(R)

for L in L_values:
    print(f"\n--- run for L = {L}---")

    labels_eucl, _ = custom_kmeans(R, L_clusters=L, metric="euclidean")
    labels_cos, _ = custom_kmeans(R, L_clusters=L, metric="cosine")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f"resuts K-Means for L = {L}", fontsize=16, fontweight='bold')

    # Subplot 1: euc
    scatter_eucl = axes[0].scatter(
        R_2d[:, 0], R_2d[:, 1], c=labels_eucl, cmap='viridis', alpha=0.6, s=30)
    axes[0].set_title(f"Custom K-Means (euclidean)", fontsize=14)
    axes[0].set_xlabel("PCA Component 1")
    axes[0].set_ylabel("PCA Component 2")
    axes[0].grid(True, alpha=0.3)
    fig.colorbar(scatter_eucl, ax=axes[0], label='Ομάδα (Cluster)')

    # Subplot 2: Cosine
    scatter_cos = axes[1].scatter(
        R_2d[:, 0], R_2d[:, 1], c=labels_cos, cmap='plasma', alpha=0.6, s=30)
    axes[1].set_title(f"Custom K-Means (Cosine)", fontsize=14)
    axes[1].set_xlabel("PCA Component 1")
    axes[1].set_ylabel("PCA Component 2")
    axes[1].grid(True, alpha=0.3)
    fig.colorbar(scatter_cos, ax=axes[1], label=' (Cluster)')

    fig_path = os.path.join("figures", f"kmeans_comparison_L{L}.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.show()
