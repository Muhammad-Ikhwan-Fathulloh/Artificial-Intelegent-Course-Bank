import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

URL = "https://raw.githubusercontent.com/datasets/oil-prices/master/data/brent-daily.csv"
p = pd.read_csv(URL, parse_dates=["Date"]).set_index("Date")["Price"].dropna()

d = pd.DataFrame({"y": p})                       # target: harga HARI INI
for k in (1, 2, 5, 7):
    d[f"lag{k}"] = p.shift(k)                    # harga k hari lalu
d["mean30"] = p.shift(1).rolling(30).mean()     # shift(1): tidak melihat hari ini
d = d.dropna()

X, y = d.drop(columns="y"), d["y"]
n = int(len(d) * 0.8)                            # split kronologis
Xtr, Xte, ytr, yte = X[:n], X[n:], y[:n], y[n:]

hasil = {"Naive (harga kemarin)": Xte["lag1"].values}
model = {"Linear": LinearRegression(), "Ridge": Ridge(alpha=1),
         "RandomForest": RandomForestRegressor(200, random_state=0, n_jobs=-1)}
for nama, m in model.items():
    hasil[nama] = m.fit(Xtr, ytr).predict(Xte)
print("uji:", yte.index[0].date(), "→", yte.index[-1].date(), f"({len(yte)} hari)\n")
for nama, pr in hasil.items():
    print(f"{nama:22s} MAE={mean_absolute_error(yte, pr):5.2f}  R2={r2_score(yte, pr):.4f}")
