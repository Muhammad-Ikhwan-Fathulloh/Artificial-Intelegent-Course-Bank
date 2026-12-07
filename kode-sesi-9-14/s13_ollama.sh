# 1) Pasang Ollama (ollama.com), lalu unduh model kecil
ollama pull llama3.2            # ~2 GB, jalan di laptop biasa
ollama run llama3.2 "Halo!"     # uji cepat di terminal

# 2) Server API lokal otomatis aktif di port 11434
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "llama3.2",
       "messages": [{"role": "user", "content": "Apa itu overfitting?"}]}'

# 3) Cek model yang terpasang
ollama list
curl http://localhost:11434/v1/models
