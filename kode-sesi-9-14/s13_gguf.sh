# 1) Pasang library (dikompilasi dari C++, butuh compiler: gcc / Xcode CLT / VS Build Tools)
pip install llama-cpp-python
pip install "llama-cpp-python[server]"     # tambahan untuk mode server

# 2) Unduh satu file GGUF (contoh via Hugging Face CLI)
pip install -U huggingface_hub
huggingface-cli download <repo-id> <nama-file>.gguf --local-dir models

# 3) Jalankan server yang kompatibel dengan OpenAI (port 8000)
python -m llama_cpp.server --model models/<nama-file>.gguf --n_ctx 4096

# 4) Panggil dengan kode klien yang sama
PROVIDER=gguf python s13_chat.py
curl http://localhost:8000/v1/models
