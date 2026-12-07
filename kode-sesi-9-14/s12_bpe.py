from collections import Counter
corpus = {"makan": 5, "makanan": 3, "pemakan": 2, "memakan": 4}   # kata: frekuensi
words = {tuple(w) + ("</w>",): f for w, f in corpus.items()}      # mulai dari karakter
def merge(words, pair):
    out = {}
    for w, f in words.items():
        new, i = [], 0
        while i < len(w):
            if i < len(w) - 1 and (w[i], w[i+1]) == pair:
                new.append(w[i] + w[i+1]); i += 2
            else:
                new.append(w[i]); i += 1
        out[tuple(new)] = f
    return out
for step in range(1, 8):                                          # 7 merge
    pairs = Counter()
    for w, f in words.items():
        for a, b in zip(w, w[1:]): pairs[(a, b)] += f
    best = pairs.most_common(1)[0][0]
    words = merge(words, best)
    print(f"merge {step}: {best[0]!r} + {best[1]!r} → {best[0]+best[1]!r}")
for w in words: print(" ".join(w))
