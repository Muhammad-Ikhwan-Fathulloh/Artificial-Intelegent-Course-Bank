import os
from openai import OpenAI

client = OpenAI(base_url=os.getenv("BASE_URL", "https://ai.nocturnailed.com/v1"),
                api_key=os.getenv("NOCTURN_API_KEY", "kosong"))

stream = client.chat.completions.create(
    model=os.getenv("MODEL", "gpt-5-mini"), stream=True,       # tampilkan token saat dihasilkan
    messages=[{"role": "user", "content": "Jelaskan overfitting dalam 2 kalimat."}])

for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()
