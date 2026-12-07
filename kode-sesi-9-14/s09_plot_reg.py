import numpy as np, matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(42)
luas = rng.uniform(30, 200, 100)
harga = 50 + 8 * luas + rng.normal(0, 60, 100)
m = LinearRegression().fit(luas.reshape(-1, 1), harga)
pred = m.predict(luas.reshape(-1, 1))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(luas, harga, s=18, label="data"); ax[0].plot(np.sort(luas), m.predict(np.sort(luas).reshape(-1, 1)), "r", label="garis regresi")
ax[0].set(xlabel="luas (m2)", ylabel="harga (juta Rp)", title="Harga vs Luas"); ax[0].legend()
ax[1].scatter(pred, harga - pred, s=18); ax[1].axhline(0, color="k")
ax[1].set(xlabel="prediksi", ylabel="residual", title="Residual (harus acak di sekitar 0)")
plt.tight_layout(); plt.show()
