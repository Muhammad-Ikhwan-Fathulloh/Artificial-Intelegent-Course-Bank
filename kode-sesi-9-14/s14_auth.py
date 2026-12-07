import os
from fastapi import FastAPI, Depends, Header, HTTPException

API_KEYS = set(filter(None, os.getenv("API_KEYS", "").split(",")))

def cek_key(x_api_key: str = Header(default="")):
    if x_api_key not in API_KEYS:
        raise HTTPException(status_code=401, detail="API key tidak valid")

app = FastAPI()

@app.get("/rahasia", dependencies=[Depends(cek_key)])
def rahasia():
    return {"data": "hanya untuk pemegang key"}

if __name__ == "__main__":           # uji cepat tanpa server
    from fastapi.testclient import TestClient
    c = TestClient(app)
    h = lambda k: {"x-api-key": k}
    print("tanpa key :", c.get("/rahasia").status_code)
    print("key salah :", c.get("/rahasia", headers=h("salah")).status_code)
    r = c.get("/rahasia", headers=h("kunci-uji"))
    print("key benar :", r.status_code, r.json())
