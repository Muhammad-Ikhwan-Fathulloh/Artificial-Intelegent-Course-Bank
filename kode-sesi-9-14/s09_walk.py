import numpy as np, pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

t = np.arange(60)
rng = np.random.default_rng(7)
s = pd.Series(200 + 3*t + 30*np.sin(2*np.pi*t/12) + rng.normal(0, 8, 60))
df = pd.DataFrame({"y": s, "lag1": s.shift(1), "lag12": s.shift(12), "t": t}).dropna()
X, y = df[["lag1", "lag12", "t"]], df["y"]

tscv = TimeSeriesSplit(n_splits=4, test_size=6)       # walk-forward validation
for i, (tr, te) in enumerate(tscv.split(X), 1):
    m = LinearRegression().fit(X.iloc[tr], y.iloc[tr])
    mae = mean_absolute_error(y.iloc[te], m.predict(X.iloc[te]))
    print(f"fold {i}: train={len(tr):2d} bulan → test={len(te)} bulan | MAE={mae:.2f}")
