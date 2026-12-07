import numpy as np, pandas as pd, statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error

URL = "https://raw.githubusercontent.com/datasets/oil-prices/master/data/brent-daily.csv"
m = (pd.read_csv(URL, parse_dates=["Date"]).set_index("Date")["Price"]
       .dropna().resample("MS").mean())           # rata-rata bulanan
train, test = m[:-12], m[-12:]                    # uji = 12 bulan terakhir
print("train:", train.index[0].date(), "→", train.index[-1].date(), f"({len(train)} bulan)")
print("test :", test.index[0].date(), "→", test.index[-1].date(), "\n")

naive  = np.repeat(train.iloc[-1], 12)
snaive = train.iloc[-12:].values
holt   = ExponentialSmoothing(train, trend="add", damped_trend=True).fit().forecast(12)
hw     = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=12).fit().forecast(12)
sarima = sm.tsa.SARIMAX(train, order=(1, 1, 1)).fit(disp=False).forecast(12)

for nama, f in [("Naive", naive), ("Seasonal naive", snaive), ("Holt (damped)", holt),
                ("Holt-Winters", hw), ("ARIMA(1,1,1)", sarima)]:
    print(f"{nama:15s} MAE = {mean_absolute_error(test, f):6.2f} USD")
