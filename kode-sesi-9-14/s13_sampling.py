import numpy as np

kata   = ["makan", "minum", "tidur", "lari", "terbang"]
logits = np.array([3.0, 2.2, 1.0, 0.2, -1.0])          # skor mentah model

def softmax(z, T=1.0):                                  # T = temperature
    e = np.exp((z - z.max()) / T); return e / e.sum()

for T in (0.2, 1.0, 2.0):
    p = softmax(logits, T)
    print(f"T={T}:", " ".join(f"{k}={x:.2f}" for k, x in zip(kata, p)))

rng = np.random.default_rng(0)
def sampel(T, top_k=None, n=1000):
    p = softmax(logits, T)
    if top_k:                                           # buang token di luar top-k
        p[np.argsort(p)[:-top_k]] = 0; p /= p.sum()
    c = np.bincount(rng.choice(5, n, p=p), minlength=5)
    return dict(zip(kata, c.tolist()))

print("\n1000 sampel:")
print("T=0.2        :", sampel(0.2))
print("T=2.0        :", sampel(2.0))
print("T=2.0, top_k=2:", sampel(2.0, top_k=2))
