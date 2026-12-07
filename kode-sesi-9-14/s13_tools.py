import os, json
from openai import OpenAI

client = OpenAI(base_url=os.getenv("BASE_URL", "https://ai.nocturnailed.com/v1"),
                api_key=os.getenv("NOCTURN_API_KEY", "kosong"))
MODEL = os.getenv("MODEL", "gpt-5-mini")

def cuaca(kota): return json.dumps({"kota": kota, "suhu_c": 24, "kondisi": "hujan"})
tools = [{"type": "function", "function": {
    "name": "cuaca", "description": "Cuaca terkini suatu kota",
    "parameters": {"type": "object", "required": ["kota"],
                   "properties": {"kota": {"type": "string"}}}}}]

msgs = [{"role": "user", "content": "Perlu payung di Bandung sekarang?"}]
r = client.chat.completions.create(model=MODEL, messages=msgs, tools=tools)
call = r.choices[0].message.tool_calls[0]           # model MEMINTA fungsi dipanggil
print("model minta:", call.function.name, call.function.arguments)

hasil = cuaca(**json.loads(call.function.arguments))  # kodemu yang mengeksekusi
msgs += [r.choices[0].message,
         {"role": "tool", "tool_call_id": call.id, "content": hasil}]
r2 = client.chat.completions.create(model=MODEL, messages=msgs, tools=tools)
print("jawaban akhir:", r2.choices[0].message.content)
