import numpy as np, matplotlib.pyplot as plt, statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing

co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().ffill()
s = co2["1990":"2001"]; train, test = s[:-24], s[-24:]
hw = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=12).fit().forecast(24)
sar = sm.tsa.SARIMAX(train, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False).get_forecast(24)
ci = sar.conf_int()

plt.figure(figsize=(11, 4))
plt.plot(train["1996":], label="train"); plt.plot(test, "k", label="asli (test)")
plt.plot(hw, "--", label="Holt-Winters"); plt.plot(sar.predicted_mean, ":", lw=2, label="SARIMA")
plt.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], alpha=.2, label="interval 95% SARIMA")
plt.ylabel("CO2 (ppm)"); plt.legend(); plt.tight_layout(); plt.show()
