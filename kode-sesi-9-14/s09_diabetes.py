import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

X, y = load_diabetes(return_X_y=True, as_frame=True)   # 442 pasien, 10 fitur
print("bentuk X:", X.shape, "| target = progres penyakit setelah 1 tahun\n")

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
m = LinearRegression().fit(Xtr, ytr)
p = m.predict(Xte)

print(f"MAE  = {mean_absolute_error(yte, p):.1f}")
print(f"RMSE = {mean_squared_error(yte, p) ** 0.5:.1f}")
print(f"R2   = {r2_score(yte, p):.3f}")
print("baseline (rata-rata y) MAE =", round(mean_absolute_error(yte, [ytr.mean()] * len(yte)), 1))
print("\nKoefisien terbesar:")
print(pd.Series(m.coef_, X.columns).sort_values(key=abs, ascending=False).head(4).round(1).to_string())
