import numpy as np, pandas as pd, matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing

URL = "https://raw.githubusercontent.com/datasets/oil-prices/master/data/brent-daily.csv"
m = pd.read_csv(URL, parse_dates=["Date"]).set_index("Date")["Price"].dropna().resample("MS").mean()
train, test = m[:-12], m[-12:]
hw = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=12).fit().forecast(12)

plt.figure(figsize=(11, 4))
plt.plot(train["2023":], label="train"); plt.plot(test, "k", label="asli (2026)")
plt.plot(hw, "--", label="Holt-Winters"); plt.axhline(train.iloc[-1], color="gray", ls=":", label="naive")
plt.ylabel("USD/barel"); plt.legend(); plt.tight_layout(); plt.show()
