import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(1); n = 400
df = pd.DataFrame({"luas": rng.uniform(30, 200, n), "kamar": rng.integers(1, 6, n),
                   "jarak_km": rng.uniform(1, 25, n),
                   "lokasi": rng.choice(["pusat", "pinggir", "desa"], n)})
bonus = df.lokasi.map({"pusat": 250, "pinggir": 80, "desa": 0})
df["harga"] = 20 + 7*df.luas + 25*df.kamar - 6*df.jarak_km + bonus + rng.normal(0, 40, n)

X, y = df.drop(columns="harga"), df["harga"]
prep = ColumnTransformer([("num", StandardScaler(), ["luas", "kamar", "jarak_km"]),
                          ("cat", OneHotEncoder(), ["lokasi"])])
for nama, reg in [("Linear", LinearRegression()), ("RandomForest", RandomForestRegressor(200, random_state=0))]:
    pipe = Pipeline([("prep", prep), ("model", reg)])
    r2  = cross_val_score(pipe, X, y, cv=5, scoring="r2")
    mae = -cross_val_score(pipe, X, y, cv=5, scoring="neg_mean_absolute_error")
    print(f"{nama:13s} R2={r2.mean():.3f} (±{r2.std():.3f})  MAE={mae.mean():.1f} juta")
