import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score

rng = np.random.default_rng(3)
n = 150
grp = rng.integers(0, 3, n)                                 # 3 segmen asli (disembunyikan)
gaji = np.array([10, 14, 18])[grp] * 1e6 + rng.normal(0, 2_500_000, n)   # skala jutaan, pembeda lemah
skor = np.array([20, 50, 85])[grp] + rng.normal(0, 8, n)     # skala puluhan, pembeda kuat
X = pd.DataFrame({"gaji": gaji, "skor_belanja": skor})

raw = KMeans(3, n_init=10, random_state=0).fit_predict(X)
scl = KMeans(3, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(X))

print("Rentang gaji        :", f"{X.gaji.min():,.0f} – {X.gaji.max():,.0f}")
print("Rentang skor belanja:", f"{X.skor_belanja.min():.0f} – {X.skor_belanja.max():.0f}")
print("ARI tanpa scaling   : %.3f" % adjusted_rand_score(grp, raw))
print("ARI dengan scaling  : %.3f" % adjusted_rand_score(grp, scl))
