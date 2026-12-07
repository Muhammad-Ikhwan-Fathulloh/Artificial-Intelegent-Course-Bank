import numpy as np

z = np.array([-6., -2., 0., 2., 6.])
sig  = 1 / (1 + np.exp(-z))
fns = {"sigmoid": (sig, sig * (1 - sig)),
       "tanh":    (np.tanh(z), 1 - np.tanh(z)**2),
       "ReLU":    (np.maximum(0, z), (z > 0).astype(float))}

print("z          :", z)
for nama, (f, g) in fns.items():
    print(f"{nama:8s} f(z):", np.round(f, 3))
    print(f"{'':8s} f'(z):", np.round(g, 3))

# vanishing gradient: 10 lapisan sigmoid, tiap lapisan mengalikan gradien ≤ 0.25
print("\nGradien maks sigmoid = 0.25 → setelah 10 lapisan ≤ %.1e" % 0.25**10)
