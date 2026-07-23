"""
news_data.py

Fetches financial news headlines/summaries via Alpha Vantage's free
NEWS_SENTIMENT endpoint (free tier: 25 requests/day, API key required —
sign up free at alphavantage.co).

Important design choice: we deliberately DISCARD Alpha Vantage's own
built-in sentiment scores and only use the raw headline/summary text. Our
own FinBERT model (sentiment_model.py) does the actual scoring. This keeps
the pipeline's sentiment judgment fully ours — auditable, swappable, and
comparable against Alpha Vantage's score as an independent sanity check
(see eval_harness.py) rather than just wrapping someone else's black box.
"""

from __future__ import annotations

import os

import pandas as pd
import requests

BASE_URL = "https://www.alphavantage.co/query"


def get_news(ticker: str, api_key: str | None = None, limit: int = 50) -> pd.DataFrame:
    """
    Returns a DataFrame with columns: date, headline, summary,
    alphavantage_sentiment_label (kept only for comparison — see module docstring).
    """
    key = api_key or os.environ.get("ALPHAVANTAGE_API_KEY")
    if not key:
        raise ValueError(
            "Alpha Vantage API key required. Get a free one at "
            "https://www.alphavantage.co/support/#api-key and set ALPHAVANTAGE_API_KEY."
        )

    params = {
        "function": "NEWS_SENTIMENT",
        "tickers": ticker,
        "limit": limit,
        "apikey": key,
    }
    resp = requests.get(BASE_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    if "feed" not in data:
        raise ValueError(f"Unexpected Alpha Vantage response: {data}")

    rows = []
    for item in data["feed"]:
        rows.append(
            {
                "date": pd.to_datetime(item["time_published"][:8], format="%Y%m%d"),
                "headline": item["title"],
                "summary": item.get("summary", ""),
                "alphavantage_sentiment_label": item.get("overall_sentiment_label"),
            }
        )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    news = get_news("AAPL")
    print(news.head())
