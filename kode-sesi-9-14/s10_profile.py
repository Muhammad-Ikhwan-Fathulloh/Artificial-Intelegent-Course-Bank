import numpy as np, pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(11)
seg = rng.choice(3, 600, p=[.45, .35, .20])
df = pd.DataFrame({
    "recency_hari": np.array([12, 45, 120])[seg] + rng.normal(0, 8, 600).round(),
    "frekuensi":    np.array([14, 5, 1.5])[seg] + rng.normal(0, 1.2, 600),
    "belanja_rb":   np.array([2500, 900, 250])[seg] + rng.normal(0, 150, 600)}).clip(lower=1)

Z = StandardScaler().fit_transform(df)
df["klaster"] = KMeans(3, n_init=10, random_state=0).fit_predict(Z)

profil = df.groupby("klaster").agg(jumlah=("belanja_rb", "size"),
                                  recency=("recency_hari", "mean"),
                                  frekuensi=("frekuensi", "mean"),
                                  belanja=("belanja_rb", "mean")).round(1)
profil["porsi"] = (100 * profil.jumlah / len(df)).round(1)
print(profil.sort_values("belanja", ascending=False))
