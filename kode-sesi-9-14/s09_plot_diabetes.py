import numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge

X, y = load_diabetes(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42)
p = Ridge(alpha=1).fit(Xtr, ytr).predict(Xte)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(yte, p, s=18); lim = [yte.min(), yte.max()]; ax[0].plot(lim, lim, "r--")
ax[0].set(xlabel="nilai asli", ylabel="prediksi", title="Prediksi vs asli (garis merah = sempurna)")
ax[1].hist(yte - p, bins=20); ax[1].axvline(0, color="k")
ax[1].set(xlabel="residual", title="Sebaran residual")
plt.tight_layout(); plt.show()
