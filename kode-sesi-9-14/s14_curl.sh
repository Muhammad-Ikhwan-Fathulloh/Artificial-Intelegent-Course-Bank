uvicorn s14_app:app --port 8100 &    # jalankan server

curl -s localhost:8100/health
curl -s "localhost:8100/sapa/Budi?keras=true"

curl -s -X POST localhost:8100/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":6.7,"sepal_width":3.0,
       "petal_length":5.2,"petal_width":2.3}'

curl -s -o /dev/null -w "HTTP %{http_code}\n" localhost:8100/docs

curl -s -X POST localhost:8100/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length":-1}'
