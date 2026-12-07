import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from openai import OpenAI

app = FastAPI(title="Chat API")
client = OpenAI(
    base_url=os.getenv("LLM_BASE_URL", "https://router.nocturnailed.com/v1"),
    api_key=os.getenv("LLM_API_KEY", "kosong"))      # kunci HANYA di server

class Tanya(BaseModel):
    pertanyaan: str = Field(min_length=3, max_length=1000)

@app.post("/chat")
def chat(t: Tanya):
    try:
        r = client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "NAMA-MODEL-DASHBOARD"),
            temperature=0.2, max_tokens=300,
            messages=[{"role": "system", "content": "Asisten kampus."},
                      {"role": "user", "content": t.pertanyaan}])
    except Exception as e:                           # LLM down / key salah
        raise HTTPException(502, "Layanan LLM bermasalah") from e
    return {"jawaban": r.choices[0].message.content,
            "token": r.usage.total_tokens}

if __name__ == "__main__":
    from fastapi.testclient import TestClient
    c = TestClient(app)
    r = c.post("/chat", json={"pertanyaan": "Apa itu overfitting?"})
    print(r.status_code, r.json())
    print(c.post("/chat", json={"pertanyaan": "hi"}).status_code, "← terlalu pendek (min 3)")
