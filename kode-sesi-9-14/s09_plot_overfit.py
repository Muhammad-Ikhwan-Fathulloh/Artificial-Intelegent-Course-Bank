import numpy as np, matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(-3, 3, 60))
y = np.sin(x) + rng.normal(0, 0.3, 60)
xs = np.linspace(-3, 3, 200).reshape(-1, 1)

fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for a, d, t in zip(ax, (1, 4, 15), ("Underfit (d=1)", "Pas (d=4)", "Overfit (d=15)")):
    m = make_pipeline(PolynomialFeatures(d), StandardScaler(), LinearRegression()).fit(x.reshape(-1, 1), y)
    a.scatter(x, y, s=14, label="data")
    a.plot(xs, m.predict(xs), "r", label=f"polinomial d={d}")
    a.set(title=t, xlabel="x"); a.set_ylim(-2, 2)
ax[0].set_ylabel("y"); ax[0].legend(loc="lower left", fontsize=9)
plt.tight_layout(); plt.show()
