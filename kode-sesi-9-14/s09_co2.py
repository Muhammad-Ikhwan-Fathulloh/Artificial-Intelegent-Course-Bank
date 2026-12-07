import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error

# Data nyata CO2 Mauna Loa (sudah termasuk di statsmodels, tanpa unduh)
co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().ffill()
s = co2["1990":"2001"]                        # 12 tahun, bulanan
train, test = s[:-24], s[-24:]                # uji = 2 tahun terakhir
print("data:", s.index[0].date(), "→", s.index[-1].date(), "| n =", len(s))

hw = ExponentialSmoothing(train, trend="add", seasonal="add",
                          seasonal_periods=12).fit()
f = hw.forecast(24)
snaive = np.tile(train.iloc[-12:].values, 2)
print(f"Seasonal naive MAE = {mean_absolute_error(test, snaive):.2f} ppm")
print(f"Holt-Winters   MAE = {mean_absolute_error(test, f):.2f} ppm")
print("\nForecast 3 bulan pertama:\n", f.head(3).round(2).to_string())
