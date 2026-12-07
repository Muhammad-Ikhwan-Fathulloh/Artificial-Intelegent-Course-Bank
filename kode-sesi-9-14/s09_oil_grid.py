import joblib, pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

URL = "https://raw.githubusercontent.com/datasets/oil-prices/master/data/brent-daily.csv"
p = pd.read_csv(URL, parse_dates=["Date"]).set_index("Date")["Price"].dropna()
d = pd.DataFrame({"y": p})
for k in (1, 2, 5, 7): d[f"lag{k}"] = p.shift(k)
d["mean30"] = p.shift(1).rolling(30).mean()
d = d.dropna(); X, y = d.drop(columns="y"), d["y"]
n = int(len(d) * 0.8); Xtr, Xte, ytr, yte = X[:n], X[n:], y[:n], y[n:]

grid = {"n_estimators": [100, 200], "max_depth": [5, 10, None], "min_samples_split": [2, 10]}
gs = GridSearchCV(RandomForestRegressor(random_state=0, n_jobs=-1), grid,
                  cv=TimeSeriesSplit(4), scoring="neg_mean_absolute_error").fit(Xtr, ytr)
print("parameter terbaik:", gs.best_params_)
print(f"MAE CV (walk-forward): {-gs.best_score_:.2f}")
print(f"MAE data uji         : {mean_absolute_error(yte, gs.predict(Xte)):.2f}")
print(f"naive (kemarin)      : {mean_absolute_error(yte, Xte['lag1']):.2f}")
joblib.dump(gs.best_estimator_, "model_rf_best.pkl")        # simpan model
print("\nmodel disimpan: model_rf_best.pkl")
