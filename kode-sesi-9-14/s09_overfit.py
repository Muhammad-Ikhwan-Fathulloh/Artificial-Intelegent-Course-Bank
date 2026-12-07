import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(-3, 3, 60))
y = np.sin(x) + rng.normal(0, 0.3, 60)
Xtr, Xte, ytr, yte = train_test_split(x.reshape(-1,1), y, test_size=0.3, random_state=1)

print("derajat |  R2 train |  R2 test | Ridge(0.1)")
for d in (1, 3, 5, 9, 15):
    poly  = make_pipeline(PolynomialFeatures(d), StandardScaler(), LinearRegression())
    ridge = make_pipeline(PolynomialFeatures(d), StandardScaler(), Ridge(alpha=0.1))
    poly.fit(Xtr, ytr); ridge.fit(Xtr, ytr)
    print(f"{d:7d} | {r2_score(ytr, poly.predict(Xtr)):9.3f} | "
          f"{r2_score(yte, poly.predict(Xte)):8.3f} | {r2_score(yte, ridge.predict(Xte)):10.3f}")
