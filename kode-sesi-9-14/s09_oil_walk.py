import numpy as np, pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

URL = "https://raw.githubusercontent.com/datasets/oil-prices/master/data/brent-daily.csv"
p = pd.read_csv(URL, parse_dates=["Date"]).set_index("Date")["Price"].dropna()
d = pd.DataFrame({"y": p})
for k in (1, 2, 5, 7): d[f"lag{k}"] = p.shift(k)
d["mean30"] = p.shift(1).rolling(30).mean()
d = d.dropna(); X, y = d.drop(columns="y"), d["y"]

rows = []
for i, (tr, te) in enumerate(TimeSeriesSplit(n_splits=5).split(X), 1):
    mae = lambda pr: mean_absolute_error(y.iloc[te], pr)
    rf = RandomForestRegressor(100, random_state=0, n_jobs=-1).fit(X.iloc[tr], y.iloc[tr])
    rg = Ridge(alpha=1).fit(X.iloc[tr], y.iloc[tr])
    rows.append((i, y.index[te[0]].year, mae(X.iloc[te]["lag1"]), mae(rg.predict(X.iloc[te])), mae(rf.predict(X.iloc[te]))))
t = pd.DataFrame(rows, columns=["fold", "mulai", "naive", "ridge", "rf"]).set_index("fold")
print(t.round(2).to_string()); print("\nrata-rata MAE:\n", t[["naive", "ridge", "rf"]].mean().round(3).to_string())
