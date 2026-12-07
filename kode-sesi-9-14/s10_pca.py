import numpy as np
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

data = load_wine()
X = StandardScaler().fit_transform(data.data)               # 13 fitur kimia anggur

pca = PCA().fit(X)
cum = np.cumsum(pca.explained_variance_ratio_)
for i in (1, 2, 3, 5):
    print(f"{i} komponen menjelaskan {cum[i-1]*100:5.1f}% variansi")

Z = PCA(n_components=2).fit_transform(X)                    # untuk visualisasi 2D
for nama, F in [("13 fitur asli", X), ("2 komponen PCA", Z)]:
    lab = KMeans(3, n_init=10, random_state=0).fit_predict(F)
    print(f"{nama:15s} ARI={adjusted_rand_score(data.target, lab):.3f}  "
          f"silhouette={silhouette_score(F, lab):.3f}")
