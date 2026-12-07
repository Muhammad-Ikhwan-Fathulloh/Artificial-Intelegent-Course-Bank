import torch
from s12_gpt import train, chars, stoi, ctx

model = train(300, verbose=False).eval()

def generate(prompt, n=40):
    idx = torch.tensor([[stoi[c] for c in prompt]])
    for _ in range(n):
        with torch.no_grad():
            logits = model(idx[:, -ctx:])[0, -1]
        idx = torch.cat([idx, logits.argmax().view(1, 1)], dim=1)     # greedy decoding
    return "".join(chars[i] for i in idx[0])

for p in ["kucing ", "anjing ", "burung makan "]:
    print(repr(generate(p)))

# lihat atensi: token mana yang diperhatikan saat membaca "anjing makan"
x = torch.tensor([[stoi[c] for c in "anjing makan"]])
model(x)
att = model.blocks[0].att[0].mean(0)                                   # rata-rata semua head, blok 1
print("\natensi huruf terakhir ('n') ke tiap huruf, blok 1:")
print(" ".join(f"{c!r}:{a:.2f}" for c, a in zip("anjing makan", att[-1].tolist())))
