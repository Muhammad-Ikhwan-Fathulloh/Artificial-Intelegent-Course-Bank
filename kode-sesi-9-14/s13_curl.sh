# Simpan kunci di environment, JANGAN di kode / repo
export NOCTURN_API_KEY="isi-dengan-kunci-dari-dashboard"

curl https://router.nocturnailed.com/v1/chat/completions \
  -H "Authorization: Bearer $NOCTURN_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "NAMA-MODEL-DASHBOARD",
    "temperature": 0.2,
    "messages": [
      {"role": "system", "content": "Jawab singkat dalam bahasa Indonesia."},
      {"role": "user",   "content": "Apa itu overfitting?"}]
  }'

# Daftar model yang tersedia untuk kunci ini
curl https://router.nocturnailed.com/v1/models \
  -H "Authorization: Bearer $NOCTURN_API_KEY"
