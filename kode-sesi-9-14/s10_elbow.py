import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.9, random_state=7)

print(" k |  inertia | silhouette | Davies-Bouldin")
for k in range(2, 9):
    km = KMeans(k, n_init=10, random_state=0).fit(X)
    print(f"{k:2d} | {km.inertia_:8.1f} | {silhouette_score(X, km.labels_):10.3f} | "
          f"{davies_bouldin_score(X, km.labels_):.3f}")
