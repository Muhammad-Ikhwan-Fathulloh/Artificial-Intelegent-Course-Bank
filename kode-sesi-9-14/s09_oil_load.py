import pandas as pd

URL = "https://raw.githubusercontent.com/datasets/oil-prices/master/data/brent-daily.csv"
df = pd.read_csv(URL, parse_dates=["Date"]).set_index("Date").dropna()

print("bentuk :", df.shape)
print("rentang:", df.index.min().date(), "→", df.index.max().date(), "\n")
print(df["Price"].describe().round(2).to_string())
print("\nHarga tertinggi:", df["Price"].idxmax().date(), f"(${df['Price'].max():.2f})")
print("Harga terendah :", df["Price"].idxmin().date(), f"(${df['Price'].min():.2f})")
