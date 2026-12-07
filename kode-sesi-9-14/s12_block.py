import torch, torch.nn as nn
class Block(nn.Module):                  # satu blok Transformer
    def __init__(s, d=64, h=4):
        super().__init__(); s.h = h
        s.qkv, s.proj = nn.Linear(d, 3*d), nn.Linear(d, d)
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.mlp = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(),
                              nn.Linear(4*d, d))
    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(s.ln1(x)).split(D, dim=2)
        q, k, v = [t.view(B, T, s.h, D//s.h).transpose(1, 2)
                   for t in (q, k, v)]
        att = q @ k.transpose(-2, -1) / (D//s.h) ** 0.5   # Q·Kᵀ/√dₖ
        mask = torch.triu(torch.ones(T, T), 1).bool()
        s.att = att.masked_fill(mask, float("-inf")).softmax(-1)
        y = (s.att @ v).transpose(1, 2).reshape(B, T, D)  # gabung head
        x = x + s.proj(y)                                 # residual 1
        return x + s.mlp(s.ln2(x))                        # residual 2
