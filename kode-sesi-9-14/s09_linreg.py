import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

rng = np.random.default_rng(42)
luas  = rng.uniform(30, 200, 100)                 # luas rumah (m2)
harga = 50 + 8 * luas + rng.normal(0, 60, 100)    # harga (juta Rp)

# 1) Normal equation: w = (XᵀX)⁻¹ Xᵀy
X = np.c_[np.ones_like(luas), luas]
w = np.linalg.inv(X.T @ X) @ X.T @ harga
print("Manual  : intercept=%.2f  slope=%.2f" % tuple(w))

# 2) scikit-learn
m = LinearRegression().fit(luas.reshape(-1, 1), harga)
print("sklearn : intercept=%.2f  slope=%.2f" % (m.intercept_, m.coef_[0]))

# 3) Evaluasi
pred = m.predict(luas.reshape(-1, 1))
print("MAE  = %.2f juta" % mean_absolute_error(harga, pred))
print("RMSE = %.2f juta" % np.sqrt(mean_squared_error(harga, pred)))
print("R2   = %.3f"      % r2_score(harga, pred))
print("Prediksi rumah 120 m2 = %.1f juta" % m.predict([[120]])[0])
