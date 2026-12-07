from fastapi.testclient import TestClient
from s14_app import app

def tampil(label, r, isi):
    print(f"{label:20s}", r.status_code, isi)

with TestClient(app) as c:           # 'with' agar lifespan (load model) jalan
    r = c.get("/health");              tampil("GET /health", r, r.json())
    r = c.get("/sapa/Ani?keras=true"); tampil("GET /sapa/Ani", r, r.json())

    ok = {"sepal_length": 5.1, "sepal_width": 3.5,
          "petal_length": 1.4, "petal_width": 0.2}
    r = c.post("/predict", json=ok);   tampil("POST /predict ok", r, r.json())

    r = c.post("/predict", json={**ok, "petal_width": -3})
    tampil("POST /predict neg", r, r.json()["detail"][0]["msg"])
    r = c.post("/predict", json={"sepal_length": 5})
    tampil("POST /predict kurang", r, f"{len(r.json()['detail'])} field hilang")

    assert c.post("/predict", json=ok).json()["kelas"] == "setosa"
    print("\nassert lulus: bunga setosa terdeteksi")
