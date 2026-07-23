"""
Unit tests for the deterministic parts of the pipeline (signal construction,
backtest math). These run fully offline with synthetic data -- no network,
no FinBERT model download needed.

sentiment_model.py and the real news/price fetchers are NOT covered here,
since they require network access (Alpha Vantage, Yahoo Finance,
Hugging Face Hub) unavailable in a locked-down CI/sandbox environment. See
eval_harness.py for the real, network-dependent validation of the sentiment
model itself, meant to be run locally -- see README for why this split
exists.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from signal_builder import aggregate_daily_sentiment, build_signal_frame  # noqa: E402
from backtest import run_sentiment_signal_backtest, run_null_baseline, _sharpe  # noqa: E402


def test_aggregate_daily_sentiment_averages_same_day_headlines():
    dates = pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"])
    news_df = pd.DataFrame({"date": dates})
    scores = [0.5, -0.5, 1.0]

    daily = aggregate_daily_sentiment(news_df, scores)
    assert daily["2024-01-01"] == 0.0  # (0.5 + -0.5) / 2
    assert daily["2024-01-02"] == 1.0


def test_build_signal_frame_drops_days_without_news():
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    price_df = pd.DataFrame(
        {"Close": range(5), "return": [0.0] * 5, "next_day_return": [0.01] * 5}, index=dates
    )
    price_df.index.name = "date"

    daily_sentiment = pd.Series([0.5], index=pd.to_datetime(["2024-01-02"]), name="sentiment_score")
    result = build_signal_frame(price_df, daily_sentiment)

    assert len(result) == 1
    assert result.index[0] == pd.Timestamp("2024-01-02")


def test_sharpe_zero_when_no_variance():
    returns = pd.Series([0.01, 0.01, 0.01])
    assert _sharpe(returns) == 0.0


def test_backtest_produces_no_trades_below_threshold():
    df = pd.DataFrame({"sentiment_score": [0.01, -0.02, 0.03], "next_day_return": [0.01, -0.01, 0.02]})
    result = run_sentiment_signal_backtest(df, threshold=0.5)
    assert result.n_trades == 0


def test_backtest_detects_planted_signal_beats_null():
    rng = np.random.default_rng(1)
    n = 300
    sentiment = rng.uniform(-1, 1, n)
    next_day_return = sentiment * 0.02 + rng.normal(0, 0.01, n)
    signal_df = pd.DataFrame({"sentiment_score": sentiment, "next_day_return": next_day_return})

    real = run_sentiment_signal_backtest(signal_df)
    nulls = run_null_baseline(signal_df, n_shuffles=50)
    null_sharpes = [r.sharpe_ratio for r in nulls if r.n_trades > 0]

    # The real (planted) signal should clearly beat the vast majority of
    # random shuffles -- if this fails, the backtest math itself is broken.
    percentile = sum(s < real.sharpe_ratio for s in null_sharpes) / len(null_sharpes)
    assert percentile > 0.9


def test_backtest_random_signal_does_not_reliably_beat_null():
    rng = np.random.default_rng(0)
    n = 100
    signal_df = pd.DataFrame(
        {"sentiment_score": rng.uniform(-1, 1, n), "next_day_return": rng.normal(0, 0.01, n)}
    )
    real = run_sentiment_signal_backtest(signal_df)
    nulls = run_null_baseline(signal_df, n_shuffles=50)
    null_sharpes = [r.sharpe_ratio for r in nulls if r.n_trades > 0]

    percentile = sum(s < real.sharpe_ratio for s in null_sharpes) / len(null_sharpes)
    # A genuinely random signal should NOT consistently land in the extreme
    # tail -- loose bounds since this is inherently stochastic, but it
    # should not be at the very top.
    assert percentile < 0.95
