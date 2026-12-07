import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

t = np.arange(60); rng = np.random.default_rng(7)
s = pd.Series(200 + 3*t + 30*np.sin(2*np.pi*t/12) + rng.normal(0, 8, 60),
              index=pd.date_range("2019-01", periods=60, freq="MS"))

df = pd.DataFrame({"y": s})
for lag in (1, 2, 3, 12):
    df[f"lag{lag}"] = s.shift(lag)                  # fitur dari masa lalu
df["bulan"], df["t"] = s.index.month, np.arange(60) # musiman + tren
df = df.dropna()

X, y = df.drop(columns="y"), df["y"]
Xtr, Xte, ytr, yte = X[:-12], X[-12:], y[:-12], y[-12:]   # 12 bulan terakhir = test
for nama, m in [("LinearRegression", LinearRegression()),
                ("RandomForest", RandomForestRegressor(300, random_state=0))]:
    m.fit(Xtr, ytr)
    print(f"{nama:17s} MAE = {mean_absolute_error(yte, m.predict(Xte)):.2f}")
print("\nFitur:", list(X.columns))
