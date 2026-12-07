import numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.metrics import mean_absolute_error

co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().ffill()
s = co2["1990":"2001"]
train, test = s[:-24], s[-24:]

m = sm.tsa.SARIMAX(train, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
fc = m.get_forecast(24)
mean, ci = fc.predicted_mean, fc.conf_int(alpha=0.05)

print(f"SARIMA(1,1,1)(0,1,1,12)  MAE = {mean_absolute_error(test, mean):.2f} ppm")
print(f"AIC = {m.aic:.1f}\n")
hasil = pd.DataFrame({"forecast": mean, "bawah95": ci.iloc[:, 0], "atas95": ci.iloc[:, 1],
                      "asli": test}).round(2)
print(hasil.head(4).to_string())
cover = ((test >= ci.iloc[:, 0]) & (test <= ci.iloc[:, 1])).mean()
print(f"\nNilai asli yang masuk interval 95%: {cover:.0%}")
