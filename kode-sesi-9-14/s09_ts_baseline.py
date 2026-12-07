import numpy as np, pandas as pd
from sklearn.metrics import mean_absolute_error

t = np.arange(60)
rng = np.random.default_rng(7)
sales = 200 + 3*t + 30*np.sin(2*np.pi*t/12) + rng.normal(0, 8, 60)
s = pd.Series(sales, index=pd.date_range("2019-01", periods=60, freq="MS"))

train, test = s[:48], s[48:]                    # split KRONOLOGIS, bukan acak!
print("train:", train.index[0].date(), "→", train.index[-1].date())
print("test :", test.index[0].date(),  "→", test.index[-1].date(), "\n")

naive    = np.repeat(train.iloc[-1], 12)        # nilai terakhir diulang
snaive   = train.iloc[-12:].values              # nilai tahun lalu
mov_avg  = np.repeat(train.iloc[-3:].mean(), 12)
drift    = train.iloc[-1] + (train.iloc[-1]-train.iloc[0])/47 * np.arange(1, 13)

for nama, f in [("Naive", naive), ("Seasonal naive", snaive),
                ("Moving avg (3)", mov_avg), ("Drift", drift)]:
    print(f"{nama:15s} MAE = {mean_absolute_error(test, f):6.2f}")
