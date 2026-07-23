"""
pipeline.py

Ties the whole thing together: fetch news -> score sentiment -> build daily
signal -> merge with price data -> backtest against a null baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from backtest import BacktestResult, run_null_baseline, run_sentiment_signal_backtest, summarize_vs_null
from news_data import get_news
from price_data import get_daily_prices
from sentiment_model import FinBertScorer
from signal_builder import aggregate_daily_sentiment, build_signal_frame


@dataclass
class PipelineResult:
    signal_df: pd.DataFrame
    news_df: pd.DataFrame
    backtest_result: BacktestResult
    null_results: list[BacktestResult]
    summary_text: str


def run_pipeline(
    ticker: str,
    start: str,
    end: str,
    alphavantage_api_key: str,
    threshold: float = 0.1,
    scorer: FinBertScorer | None = None,
) -> PipelineResult:
    scorer = scorer or FinBertScorer()

    news_df = get_news(ticker, api_key=alphavantage_api_key)
    news_df["sentiment"] = news_df["summary"].fillna(news_df["headline"]).apply(scorer.score)
    scores = [s.score for s in news_df["sentiment"]]

    daily_sentiment = aggregate_daily_sentiment(news_df, scores)
    price_df = get_daily_prices(ticker, start, end)
    signal_df = build_signal_frame(price_df, daily_sentiment)

    real = run_sentiment_signal_backtest(signal_df, threshold=threshold)
    nulls = run_null_baseline(signal_df, threshold=threshold)
    summary = summarize_vs_null(real, nulls)

    return PipelineResult(
        signal_df=signal_df,
        news_df=news_df,
        backtest_result=real,
        null_results=nulls,
        summary_text=summary,
    )


if __name__ == "__main__":
    import os

    key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if not key:
        print("Set ALPHAVANTAGE_API_KEY to run the full pipeline end-to-end.")
    else:
        result = run_pipeline("AAPL", "2024-01-01", "2024-12-01", key)
        print(result.summary_text)
