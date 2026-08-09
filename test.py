from pathlib import Path
import pandas as pd



df = pd.read_csv(Path("data/prices.csv"), parse_dates = ["date"])
df["ret"] = df.groupby("ticker")["open"].pct_change()
print(df.info())

new_df = df[["close"]]
print(new_df.info())

