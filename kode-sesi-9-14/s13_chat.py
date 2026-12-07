import os
from openai import OpenAI

PROVIDER = {                                   # semuanya "OpenAI-compatible"
    "lokal":  dict(url="http://localhost:11434/v1", key="ollama",
                   model="llama3.2"),
    "router": dict(url="https://router.nocturnailed.com/v1",
                   key=os.getenv("NOCTURN_API_KEY"), model="NAMA-MODEL-DASHBOARD"),
    "moon":   dict(url="https://ai.nocturnailed.com/v1",
                   key=os.getenv("MOON_API_KEY"), model="NAMA-MODEL-DASHBOARD"),
}
cfg = PROVIDER[os.getenv("PROVIDER", "lokal")]
client = OpenAI(base_url=os.getenv("BASE_URL", cfg["url"]),
                api_key=cfg["key"] or "kosong")

resp = client.chat.completions.create(
    model=os.getenv("MODEL", cfg["model"]), temperature=0.2, max_tokens=200,
    messages=[{"role": "system", "content": "Kamu asisten dosen. Jawab singkat."},
              {"role": "user", "content": "Jelaskan overfitting dalam 2 kalimat."}])

print(resp.choices[0].message.content)
print("\nfinish_reason:", resp.choices[0].finish_reason)
u = resp.usage; print("usage:", u.prompt_tokens, "token masuk +", u.completion_tokens, "keluar")
