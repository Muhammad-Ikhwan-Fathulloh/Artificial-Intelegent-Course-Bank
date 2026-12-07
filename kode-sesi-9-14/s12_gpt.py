import torch, torch.nn as nn, torch.nn.functional as F
from s12_block import Block

teks = "kucing makan ikan. anjing makan tulang. burung makan biji. " * 4
chars = sorted(set(teks)); stoi = {c: i for i, c in enumerate(chars)}
data, ctx = torch.tensor([stoi[c] for c in teks]), 32

class GPT(nn.Module):
    def __init__(s, V, d=64, L=2):
        super().__init__()
        s.tok, s.pos = nn.Embedding(V, d), nn.Embedding(ctx, d)   # token + posisi
        s.blocks = nn.Sequential(*[Block(d) for _ in range(L)])
        s.ln, s.head = nn.LayerNorm(d), nn.Linear(d, V)
    def forward(s, idx):
        x = s.tok(idx) + s.pos(torch.arange(idx.shape[1]))
        return s.head(s.ln(s.blocks(x)))                          # logits tiap posisi

def train(steps=300, verbose=True):
    torch.manual_seed(0); m = GPT(len(chars))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for step in range(1, steps + 1):
        ix = torch.randint(0, len(data) - ctx - 1, (32,))
        x = torch.stack([data[i:i+ctx] for i in ix])
        y = torch.stack([data[i+1:i+ctx+1] for i in ix])          # target = token berikutnya
        loss = F.cross_entropy(m(x).reshape(-1, len(chars)), y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if verbose and step in (1, 25, 50, 100, 200, 300): print(f"step {step:3d} | loss={loss.item():.3f}")
    return m

if __name__ == "__main__":
    print("vocab:", len(chars), "| parameter:", sum(p.numel() for p in GPT(len(chars)).parameters()))
    train()
