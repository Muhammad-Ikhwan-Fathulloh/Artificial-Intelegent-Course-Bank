import pandas as pd, matplotlib.pyplot as plt

URL = "https://raw.githubusercontent.com/datasets/oil-prices/master/data/brent-daily.csv"
p = pd.read_csv(URL, parse_dates=["Date"]).set_index("Date")["Price"].dropna()

fig, ax = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [2, 1]})
ax[0].plot(p, lw=.8); ax[0].set(title="Harga minyak Brent harian (USD)", ylabel="USD/barel")
ax[0].scatter([p.idxmax(), p.idxmin()], [p.max(), p.min()], color="r", zorder=3)
ax[1].hist(p, bins=40); ax[1].set(title="Sebaran harga", xlabel="USD")
plt.tight_layout(); plt.show()
