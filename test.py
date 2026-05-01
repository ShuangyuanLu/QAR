from pathlib import Path
import pandas as pd


factors = pd.read_csv(Path("data/factors.csv"), parse_dates=["date"])
print(factors.iloc[1000: 1010])


