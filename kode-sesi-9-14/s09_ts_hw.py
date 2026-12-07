import numpy as np, pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

t = np.arange(60)
rng = np.random.default_rng(7)
s = pd.Series(200 + 3*t + 30*np.sin(2*np.pi*t/12) + rng.normal(0, 8, 60),
              index=pd.date_range("2019-01", periods=60, freq="MS"))
train, test = s[:48], s[48:]

model = ExponentialSmoothing(train, trend="add", seasonal="add",
                             seasonal_periods=12).fit()
fc = model.forecast(12)

print("alpha (level)   = %.3f" % model.params["smoothing_level"])
print("beta  (trend)   = %.3f" % model.params["smoothing_trend"])
print("gamma (seasonal)= %.3f" % model.params["smoothing_seasonal"])
print("MAE  = %.2f" % mean_absolute_error(test, fc))
print("MAPE = %.2f%%" % (100*mean_absolute_percentage_error(test, fc)))
print(pd.DataFrame({"aktual": test.round(1), "forecast": fc.round(1)}).head(4))
