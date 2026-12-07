import numpy as np, matplotlib.pyplot as plt

t = np.arange(100)
fig, ax = plt.subplots(2, 1, figsize=(10, 3.4), sharex=True)
ax[0].scatter(t[:80], np.zeros(80), c="tab:blue", s=24, label="train")
ax[0].scatter(t[80:], np.zeros(20), c="tab:red", s=24, label="test")
ax[0].set(yticks=[], title="Split KRONOLOGIS: train = masa lalu, test = masa depan")
ax[0].legend(loc="upper left", ncol=2)

rng = np.random.default_rng(3)
idx = rng.permutation(100); test = set(idx[:20])
c = ["tab:red" if i in test else "tab:blue" for i in t]
ax[1].scatter(t, np.zeros(100), c=c, s=24)
ax[1].set(yticks=[], xlabel="urutan waktu", title="Split ACAK: data masa depan ikut masuk training (leakage)")
plt.tight_layout(); plt.show()
