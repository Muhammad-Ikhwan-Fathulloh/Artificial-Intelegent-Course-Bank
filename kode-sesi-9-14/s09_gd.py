import numpy as np

rng = np.random.default_rng(42)
x = rng.uniform(0, 1, 100)
y = 3 * x + 2 + rng.normal(0, 0.2, 100)      # sebenarnya w=3, b=2

w, b, lr = 0.0, 0.0, 0.5
for epoch in range(1, 201):
    y_hat = w * x + b
    err   = y_hat - y
    dw = 2 * np.mean(err * x)                 # ∂MSE/∂w
    db = 2 * np.mean(err)                     # ∂MSE/∂b
    w -= lr * dw
    b -= lr * db
    if epoch in (1, 5, 20, 50, 100, 200):
        print(f"epoch {epoch:3d} | MSE={np.mean(err**2):.4f} | w={w:.3f} b={b:.3f}")
print("Target: w=3, b=2")
