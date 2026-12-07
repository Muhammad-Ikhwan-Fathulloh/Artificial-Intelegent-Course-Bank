import torch, torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

torch.manual_seed(0)
X, y = load_digits(return_X_y=True)                  # angka 8x8 = 64 piksel
Xtr, Xte, ytr, yte = train_test_split(X/16.0, y, test_size=0.25,
                                      random_state=0, stratify=y)
T = lambda a, d=torch.float32: torch.tensor(a, dtype=d)
Xtr, Xte, ytr, yte = T(Xtr), T(Xte), T(ytr, torch.long), T(yte, torch.long)

model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(),
                      nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
print("jumlah parameter:", sum(p.numel() for p in model.parameters()))

for epoch in range(1, 31):
    for i in torch.randperm(len(Xtr)).split(64):     # mini-batch 64
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(Xtr[i]), ytr[i])
        loss.backward(); opt.step()
    if epoch in (1, 2, 5, 10, 20, 30):
        with torch.no_grad():
            acc = (model(Xte).argmax(1) == yte).float().mean()
        print(f"epoch {epoch:2d} | loss={loss.item():.4f} | test acc={acc:.3f}")
