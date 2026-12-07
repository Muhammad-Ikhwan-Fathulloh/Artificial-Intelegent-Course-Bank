import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()                                   # baca NOCTURN_API_KEY dari .env
PROVIDER = {                                    # semuanya "OpenAI-compatible"
    "ollama":  dict(url="http://localhost:11434/v1", key="ollama", model="llama3.2"),
    "gguf":    dict(url="http://localhost:8000/v1",  key="llama-cpp", model="model"),
    "nocturn": dict(url="https://ai.nocturnailed.com/v1",
                    key=os.getenv("NOCTURN_API_KEY"), model="gpt-5-mini"),
}
cfg = PROVIDER[os.getenv("PROVIDER", "nocturn")]
client = OpenAI(base_url=os.getenv("BASE_URL", cfg["url"]),
                api_key=cfg["key"] or "kosong")

resp = client.chat.completions.create(
    model=os.getenv("MODEL", cfg["model"]), max_tokens=200,
    messages=[{"role": "system", "content": "Kamu asisten dosen. Jawab singkat."},
              {"role": "user", "content": "Jelaskan overfitting dalam 2 kalimat."}])

print(resp.choices[0].message.content)
print("\nfinish_reason:", resp.choices[0].finish_reason)
u = resp.usage
print("usage:", u.prompt_tokens, "masuk +", u.completion_tokens, "keluar")
print("biaya (USD):", getattr(u, "cost", None))   # field tambahan dari Nocturnailed
