from sklearn.datasets import make_moons
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score, silhouette_score

X, y = make_moons(n_samples=300, noise=0.07, random_state=1)
X = StandardScaler().fit_transform(X)

modelos = {
    "K-Means (k=2)":           KMeans(2, n_init=10, random_state=0),
    "DBSCAN (eps=0.3)":        DBSCAN(eps=0.3, min_samples=5),
    "Agglomerative (single)":  AgglomerativeClustering(2, linkage="single"),
    "Agglomerative (ward)":    AgglomerativeClustering(2, linkage="ward"),
}
print(f"{'Model':24s} {'ARI':>6s} {'Silhouette':>11s} {'Noise':>6s}")
for nama, m in modelos.items():
    lab = m.fit_predict(X)
    noise = (lab == -1).sum()
    print(f"{nama:24s} {adjusted_rand_score(y, lab):6.3f} "
          f"{silhouette_score(X, lab):11.3f} {noise:6d}")
