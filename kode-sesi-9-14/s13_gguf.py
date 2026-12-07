from llama_cpp import Llama          # pip install llama-cpp-python

llm = Llama(
    model_path="models/llama-3.2-3b-instruct-q4_k_m.gguf",   # file .gguf di laptopmu
    n_ctx=4096,             # panjang konteks (token)
    n_gpu_layers=0,         # 0 = CPU saja; -1 = pindahkan semua layer ke GPU
    verbose=False)

out = llm.create_chat_completion(
    messages=[{"role": "system", "content": "Kamu asisten dosen. Jawab singkat."},
              {"role": "user", "content": "Jelaskan overfitting dalam 2 kalimat."}],
    temperature=0.2, max_tokens=200)

print(out["choices"][0]["message"]["content"])
print(out["usage"])          # prompt_tokens, completion_tokens, total_tokens
