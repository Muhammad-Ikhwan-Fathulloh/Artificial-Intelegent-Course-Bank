export NOCTURN_API_KEY="sk-isi-dari-halaman-API-Keys"
BASE=https://ai.nocturnailed.com/v1

# 1) Model apa saja yang boleh dipakai kunci ini
curl $BASE/models -H "Authorization: Bearer $NOCTURN_API_KEY"

# 2) Chat completion
curl $BASE/chat/completions \
  -H "Authorization: Bearer $NOCTURN_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gpt-5-mini",
    "messages": [{"role": "user", "content": "Halo!"}]
  }'

# 3) Embedding untuk pencarian / RAG
curl $BASE/embeddings \
  -H "Authorization: Bearer $NOCTURN_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "text-embedding-3-small", "input": ["hello", "world"]}'
