import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.9, random_state=7)

def kmeans(X, k, iters=20, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)]            # 1) centroid awal acak
    for it in range(1, iters + 1):
        d = np.linalg.norm(X[:, None] - C[None], axis=2)   # jarak tiap titik ke tiap centroid
        label = d.argmin(axis=1)                           # 2) assign ke centroid terdekat
        newC = np.array([X[label == j].mean(axis=0) for j in range(k)])  # 3) update centroid
        inertia = (d.min(axis=1) ** 2).sum()
        print(f"iter {it}: inertia = {inertia:8.2f}")
        if np.allclose(newC, C): break                     # 4) berhenti jika tidak berubah
        C = newC
    return label, C

label, C = kmeans(X, 4)
km = KMeans(4, n_init=10, random_state=0).fit(X)
print("sklearn inertia = %.2f" % km.inertia_)
