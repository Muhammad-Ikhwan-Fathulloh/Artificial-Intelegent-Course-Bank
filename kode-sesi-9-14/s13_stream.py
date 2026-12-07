import os
from openai import OpenAI

client = OpenAI(base_url=os.getenv("BASE_URL", "http://localhost:11434/v1"),
                api_key=os.getenv("API_KEY", "ollama"))

stream = client.chat.completions.create(
    model=os.getenv("MODEL", "llama3.2"), stream=True,       # tampilkan token saat dihasilkan
    messages=[{"role": "user", "content": "Jelaskan overfitting dalam 2 kalimat."}])

for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()
