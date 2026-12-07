import numpy as np
from sklearn.datasets import make_moons

X, y = make_moons(400, noise=0.2, random_state=0)
y = y.reshape(-1, 1)
rng = np.random.default_rng(0)
W1, b1 = rng.normal(0, 0.8, (2, 16)), np.zeros((1, 16))      # 2 -> 16
W2, b2 = rng.normal(0, 0.8, (16, 1)), np.zeros((1, 1))       # 16 -> 1
sigmoid = lambda z: 1 / (1 + np.exp(-z))

lr = 0.5
for epoch in range(1, 1001):
    h = np.tanh(X @ W1 + b1)                  # forward: hidden layer
    p = sigmoid(h @ W2 + b2)                  # forward: output (probabilitas)
    loss = -np.mean(y*np.log(p+1e-9) + (1-y)*np.log(1-p+1e-9))   # binary cross-entropy
    dz2 = (p - y) / len(X)                    # backward: ∂L/∂z2
    dW2, db2 = h.T @ dz2, dz2.sum(0, keepdims=True)
    dh = dz2 @ W2.T * (1 - h**2)              # chain rule lewat tanh
    dW1, db1 = X.T @ dh, dh.sum(0, keepdims=True)
    W1 -= lr*dW1; b1 -= lr*db1; W2 -= lr*dW2; b2 -= lr*db2
    if epoch in (1, 10, 100, 300, 1000):
        print(f"epoch {epoch:4d} | loss={loss:.4f} | acc={((p>.5)==y).mean():.3f}")
