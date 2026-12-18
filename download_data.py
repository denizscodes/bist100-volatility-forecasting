"""Download raw daily data once and freeze it to CSV for reproducibility."""
import yfinance as yf

for ticker, name in [("XU100.IS", "xu100"), ("USDTRY=X", "usdtry")]:
    df = yf.download(ticker, start="2005-01-01", end="2026-01-01", auto_adjust=False, progress=False)
    df.columns = df.columns.get_level_values(0)
    df.to_csv(f"data/{name}_raw.csv")
    print(name, df.shape, df.index.min().date(), df.index.max().date())
