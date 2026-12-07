# Server tiruan OpenAI-compatible, HANYA untuk menguji kode klien (bukan model sungguhan).
import json, time
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
app = FastAPI()
USAGE = {"prompt_tokens": 38, "completion_tokens": 52, "total_tokens": 90, "cost": 0.0000315}
TEXT = "Overfitting terjadi saat model menghafal data latih termasuk noise, sehingga nilainya bagus di data latih tetapi buruk di data baru. Cegah dengan data lebih banyak, regularisasi, dan validasi."
@app.get("/v1/models")
def models(): return {"object": "list", "data": [{"id": "model-contoh", "object": "model"}]}
@app.post("/v1/chat/completions")
async def chat(req: Request):
    b = await req.json(); msgs = b["messages"]
    base = {"id": "chatcmpl-test", "object": "chat.completion", "created": int(time.time()), "model": b["model"]}
    if b.get("stream"):
        def gen():
            for w in TEXT.split(" "):
                yield "data: " + json.dumps({**base, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": w + " "}, "finish_reason": None}]}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    if b.get("tools") and msgs[-1]["role"] != "tool":
        call = {"id": "call_1", "type": "function", "function": {"name": b["tools"][0]["function"]["name"], "arguments": json.dumps({"kota": "Bandung"})}}
        return {**base, "choices": [{"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [call]}, "finish_reason": "tool_calls"}], "usage": USAGE}
    if msgs[-1]["role"] == "tool":
        return {**base, "choices": [{"index": 0, "message": {"role": "assistant", "content": "Cuaca di Bandung: " + msgs[-1]["content"] + ". Bawa payung ya."}, "finish_reason": "stop"}], "usage": USAGE}
    return {**base, "choices": [{"index": 0, "message": {"role": "assistant", "content": TEXT}, "finish_reason": "stop"}], "usage": USAGE}
