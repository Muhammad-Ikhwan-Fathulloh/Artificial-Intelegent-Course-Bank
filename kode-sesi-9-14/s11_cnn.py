import torch, torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X/16.0, y, test_size=0.25,
                                      random_state=0, stratify=y)
T = lambda a, d=torch.float32: torch.tensor(a, dtype=d)
Xtr, Xte = T(Xtr).reshape(-1, 1, 8, 8), T(Xte).reshape(-1, 1, 8, 8)  # (N,kanal,H,W)
ytr, yte = T(ytr, torch.long), T(yte, torch.long)

cnn = nn.Sequential(
    nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 8x8 -> 4x4
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 4x4 -> 2x2
    nn.Flatten(), nn.Linear(32*2*2, 10))
print("parameter CNN:", sum(p.numel() for p in cnn.parameters()))

opt = torch.optim.Adam(cnn.parameters(), lr=5e-3)
for epoch in range(1, 21):
    for i in torch.randperm(len(Xtr)).split(64):
        opt.zero_grad()
        nn.functional.cross_entropy(cnn(Xtr[i]), ytr[i]).backward(); opt.step()
    if epoch in (1, 5, 10, 20):
        with torch.no_grad(): acc = (cnn(Xte).argmax(1) == yte).float().mean()
        print(f"epoch {epoch:2d} | test acc = {acc:.3f}")
