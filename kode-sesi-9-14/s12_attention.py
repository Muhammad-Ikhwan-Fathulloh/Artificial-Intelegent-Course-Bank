import numpy as np

np.set_printoptions(precision=2, suppress=True)
rng = np.random.default_rng(0)
kata, d = ["saya", "makan", "nasi"], 4
X = rng.normal(size=(3, d))                          # embedding 3 token
Wq, Wk, Wv = (rng.normal(size=(d, d)) for _ in range(3))

Q, K, V = X @ Wq, X @ Wk, X @ Wv                     # Query, Key, Value
skor = Q @ K.T / np.sqrt(d)                          # kecocokan tiap pasangan
def softmax(z):
    e = np.exp(z - z.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)

A = softmax(skor)                                    # bobot atensi
print("atensi (baris = token yang 'bertanya'):"); print(A)
print("jumlah per baris:", A.sum(1))

mask = np.triu(np.ones((3, 3)), 1).astype(bool)      # causal mask (GPT)
Ac = softmax(np.where(mask, -1e9, skor))
print("\nsetelah causal mask (tak boleh lihat masa depan):"); print(Ac)
print("\nshape output:", (Ac @ V).shape, "= (jumlah token, d)")
