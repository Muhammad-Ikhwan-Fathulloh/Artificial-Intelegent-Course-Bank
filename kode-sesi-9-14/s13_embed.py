import os
import numpy as np
from openai import OpenAI

client = OpenAI(base_url="https://ai.nocturnailed.com/v1",
                api_key=os.getenv("NOCTURN_API_KEY"))

dokumen = ["Pembayaran UKT dapat dicicil dua kali dengan mengajukan permohonan.",
           "Perpustakaan buka Senin sampai Jumat pukul 08.00-16.00.",
           "Nilai C ke bawah wajib diperbaiki melalui semester pendek."]
tanya = "Bagaimana cara mencicil UKT?"

res = client.embeddings.create(model="text-embedding-3-small",
                               input=dokumen + [tanya])
V = np.array([d.embedding for d in res.data])
V /= np.linalg.norm(V, axis=1, keepdims=True)      # normalisasi

skor = V[:-1] @ V[-1]                              # kemiripan kosinus
for i in np.argsort(-skor):
    print(f"{skor[i]:.2f}  {dokumen[i]}")
print("biaya (USD):", res.usage.cost)              # field tambahan Nocturnailed
