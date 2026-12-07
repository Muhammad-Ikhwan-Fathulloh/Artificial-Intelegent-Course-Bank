import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

URL = "https://raw.githubusercontent.com/datasets/oil-prices/master/data/brent-daily.csv"
df = pd.read_csv(URL, parse_dates=["Date"]).set_index("Date").dropna()
X = pd.DataFrame({"Year": df.index.year, "Month": df.index.month}, index=df.index)
y = df["Price"]

n = int(len(df) * 0.8)
splits = {
    "ACAK 80/20 (seperti studi kasus)": train_test_split(X, y, test_size=0.2, random_state=42),
    "KRONOLOGIS (80% awal → 20% akhir)": (X[:n], X[n:], y[:n], y[n:]),
}
for nama, (Xtr, Xte, ytr, yte) in splits.items():
    print(nama)
    for mn, m in [("Linear", LinearRegression()), ("RandomForest", RandomForestRegressor(random_state=42))]:
        p = m.fit(Xtr, ytr).predict(Xte)
        print(f"  {mn:13s} R2 = {r2_score(yte, p):7.3f}   MAE = {mean_absolute_error(yte, p):6.2f}")
