"""
price_data.py

Fetches daily OHLCV price data via yfinance (free, no API key needed).

Note: yfinance requires normal outbound internet access to Yahoo Finance's
endpoints. It is not reachable from a locked-down sandbox environment, but
works normally on a personal machine or any standard cloud host (Streamlit
Cloud included).
"""

from __future__ import annotations

import pandas as pd
import yfinance as yf


def get_daily_prices(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Returns a DataFrame indexed by date with columns:
    Open, High, Low, Close, Volume, and a derived `return` column
    (close-to-close daily return) and `next_day_return` (forward return,
    used as the prediction target for the signal).
    """
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError(f"No price data returned for {ticker} between {start} and {end}.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df["return"] = df["Close"].pct_change()
    df["next_day_return"] = df["return"].shift(-1)
    df.index.name = "date"
    return df


if __name__ == "__main__":
    prices = get_daily_prices("AAPL", "2024-01-01", "2024-06-01")
    print(prices.tail())
