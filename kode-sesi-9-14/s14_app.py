from contextlib import asynccontextmanager
import joblib, numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

NAMA = ["setosa", "versicolor", "virginica"]
state = {}

@asynccontextmanager
async def lifespan(app):
    state["model"] = joblib.load("model.joblib")    # dimuat SEKALI saat server start
    yield
    state.clear()

app = FastAPI(title="Iris API", version="1.0", lifespan=lifespan)

class Bunga(BaseModel):                             # validasi input otomatis
    sepal_length: float = Field(gt=0, lt=15, description="cm")
    sepal_width:  float = Field(gt=0, lt=15)
    petal_length: float = Field(gt=0, lt=15)
    petal_width:  float = Field(gt=0, lt=15)

class Hasil(BaseModel):
    kelas: str
    probabilitas: float

@app.get("/health")
def health():
    return {"status": "ok", "model_dimuat": "model" in state}

@app.get("/sapa/{nama}")                            # path parameter + query parameter
def sapa(nama: str, keras: bool = False):
    pesan = f"Halo, {nama}!"
    return {"pesan": pesan.upper() if keras else pesan}

@app.post("/predict", response_model=Hasil)
def predict(b: Bunga):
    x = np.array([[b.sepal_length, b.sepal_width, b.petal_length, b.petal_width]])
    p = state["model"].predict_proba(x)[0]
    return Hasil(kelas=NAMA[int(p.argmax())], probabilitas=round(float(p.max()), 3))
