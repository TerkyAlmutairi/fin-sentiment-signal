"""
signal_builder.py

Aggregates per-headline sentiment scores into a daily per-ticker sentiment
signal, then merges it with price data to produce a single DataFrame ready
for backtesting: one row per trading day, with that day's sentiment score
and the next day's realized return (the thing we're testing whether
sentiment predicts).
"""

from __future__ import annotations

import pandas as pd


def aggregate_daily_sentiment(news_df: pd.DataFrame, sentiment_scores: list[float]) -> pd.Series:
    """
    news_df: DataFrame with a 'date' column (one row per headline).
    sentiment_scores: parallel list of scores in [-1, 1], same length/order as news_df.

    Returns a Series indexed by date: the mean sentiment score across all
    headlines published that day. Using the mean (not sum) means signal
    strength doesn't just track "how much news was published."
    """
    df = news_df.copy()
    df["sentiment_score"] = sentiment_scores
    daily = df.groupby(df["date"].dt.normalize())["sentiment_score"].mean()
    daily.name = "sentiment_score"
    return daily


def build_signal_frame(price_df: pd.DataFrame, daily_sentiment: pd.Series) -> pd.DataFrame:
    """
    Merges price data (with `next_day_return` already computed, see
    price_data.py) with the daily sentiment signal. Rows without a matching
    sentiment score (no news that day) are dropped -- we only evaluate the
    signal on days it actually has an opinion.
    """
    merged = price_df.join(daily_sentiment, how="inner")
    return merged[["Close", "return", "next_day_return", "sentiment_score"]].dropna()


if __name__ == "__main__":
    import numpy as np

    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    price_df = pd.DataFrame(
        {
            "Close": 100 + np.cumsum(np.random.randn(10)),
            "return": np.random.randn(10) * 0.01,
            "next_day_return": np.random.randn(10) * 0.01,
        },
        index=dates,
    )
    price_df.index.name = "date"

    news_df = pd.DataFrame({"date": [dates[2], dates[2], dates[5]]})
    scores = [0.5, -0.2, 0.8]

    daily = aggregate_daily_sentiment(news_df, scores)
    print(daily)
    signal = build_signal_frame(price_df, daily)
    print(signal)
