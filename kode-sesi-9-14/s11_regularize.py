import torch, torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
X, y = load_digits(return_X_y=True)
Xa, Xt, ya, yt = train_test_split(X/16.0, y, test_size=0.4, random_state=0, stratify=y)
T = lambda a, d=torch.float32: torch.tensor(a, dtype=d)
Xtr, ytr, Xte, yte = T(Xa[:150]), T(ya[:150], torch.long), T(Xt), T(yt, torch.long)
def jalankan(dropout, wd):
    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Dropout(dropout),
                      nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout),
                      nn.Linear(256, 10))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=wd)
    for _ in range(150):
        m.train(); opt.zero_grad()
        nn.functional.cross_entropy(m(Xtr), ytr).backward(); opt.step()
    m.eval()
    with torch.no_grad():
        return [(m(a).argmax(1) == b).float().mean().item() for a, b in ((Xtr, ytr), (Xte, yte))]

print("konfigurasi             | train | test")
for n, dr, wd in [("tanpa regularisasi", 0, 0), ("dropout 0.3", .3, 0),
                  ("weight decay 1e-3", 0, 1e-3), ("dropout + decay", .3, 1e-3)]:
    tr, te = jalankan(dr, wd); print(f"{n:23s} | {tr:.3f} | {te:.3f}")
