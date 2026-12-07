import numpy as np, pandas as pd, matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

rng = np.random.default_rng(7)
t = np.arange(60)
s = pd.Series(200 + 3*t + 30*np.sin(2*np.pi*t/12) + rng.normal(0, 8, 60),
              index=pd.date_range("2019-01", periods=60, freq="MS"))
seasonal_decompose(s, model="additive", period=12).plot()
plt.gcf().set_size_inches(10, 6); plt.tight_layout(); plt.show()
