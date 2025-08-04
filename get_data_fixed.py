import yfinance as yf
import pandas as pd
from datetime import datetime

TICKERS = ["AAPL", "GOOGL", "MSFT"]
START_DATE = "2020-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")

def fetch_data(ticker):
    df = yf.download(ticker, start=START_DATE, end=END_DATE)
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.to_csv(f"data/{ticker}.csv", index=False)  # ذخیره بدون index
    print(f"{ticker} saved to data/{ticker}.csv")

if __name__ == "__main__":
    for t in TICKERS:
        fetch_data(t)
