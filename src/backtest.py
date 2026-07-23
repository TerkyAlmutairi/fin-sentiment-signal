"""
backtest.py

Tests whether the sentiment signal has any genuine predictive relationship
with next-day returns — and, critically, compares against a random-shuffle
null baseline rather than reporting the strategy's numbers in isolation.

This is the single most important discipline in signal research and the
most commonly skipped step in portfolio projects: a strategy's Sharpe ratio
means nothing on its own. It's only meaningful relative to what a random
signal with the same trade frequency and market exposure would produce.
If our real signal's metrics aren't clearly separated from the null
distribution, the honest conclusion is "no detectable edge" -- and saying
that plainly is a stronger signal of rigor than overselling a fragile result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    strategy_name: str
    n_trades: int
    hit_rate: float  # fraction of trades where direction correctly predicted
    mean_return: float
    sharpe_ratio: float  # annualized, assuming ~252 trading days
    cumulative_return: float


def _sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    if returns.std() == 0 or len(returns) < 2:
        return 0.0
    return round(float(returns.mean() / returns.std() * np.sqrt(periods_per_year)), 3)


def run_sentiment_signal_backtest(
    signal_df: pd.DataFrame, threshold: float = 0.1
) -> BacktestResult:
    """
    A simple, honest strategy: go long when sentiment_score > threshold,
    short when < -threshold, flat otherwise. Position return = position *
    next_day_return.

    threshold=0.1 means we only trade on reasonably confident sentiment
    reads, not noise around zero -- this is a deliberate design choice, not
    a free parameter tuned to make results look good (see README for the
    calibration approach and its limitations).
    """
    df = signal_df.copy()
    df["position"] = 0
    df.loc[df["sentiment_score"] > threshold, "position"] = 1
    df.loc[df["sentiment_score"] < -threshold, "position"] = -1

    traded = df[df["position"] != 0].copy()
    if traded.empty:
        return BacktestResult("sentiment_signal", 0, 0.0, 0.0, 0.0, 0.0)

    traded["strategy_return"] = traded["position"] * traded["next_day_return"]
    traded["correct_direction"] = np.sign(traded["position"]) == np.sign(traded["next_day_return"])

    return BacktestResult(
        strategy_name="sentiment_signal",
        n_trades=len(traded),
        hit_rate=round(traded["correct_direction"].mean(), 3),
        mean_return=round(traded["strategy_return"].mean(), 5),
        sharpe_ratio=_sharpe(traded["strategy_return"]),
        cumulative_return=round(float((1 + traded["strategy_return"]).prod() - 1), 4),
    )


def run_null_baseline(
    signal_df: pd.DataFrame, threshold: float = 0.1, n_shuffles: int = 200, seed: int = 42
) -> list[BacktestResult]:
    """
    Shuffles the sentiment scores randomly (breaking any real relationship
    to next_day_return while preserving the same distribution of
    long/short/flat trade frequency) and reruns the backtest many times.
    This builds the null distribution the real strategy should be judged
    against, rather than judged against zero.
    """
    rng = np.random.default_rng(seed)
    results = []
    scores = signal_df["sentiment_score"].values.copy()

    for _ in range(n_shuffles):
        shuffled = signal_df.copy()
        shuffled["sentiment_score"] = rng.permutation(scores)
        results.append(run_sentiment_signal_backtest(shuffled, threshold))

    return results


def summarize_vs_null(real: BacktestResult, null_results: list[BacktestResult]) -> str:
    null_sharpes = [r.sharpe_ratio for r in null_results if r.n_trades > 0]
    if not null_sharpes:
        return "Null baseline produced no trades -- cannot compare."

    percentile = round(100 * sum(s < real.sharpe_ratio for s in null_sharpes) / len(null_sharpes), 1)

    lines = [
        f"Real signal Sharpe: {real.sharpe_ratio}  (hit rate: {real.hit_rate}, n_trades: {real.n_trades})",
        f"Null baseline Sharpe: mean={np.mean(null_sharpes):.3f}, std={np.std(null_sharpes):.3f}",
        f"Real signal sits at the {percentile}th percentile of the null distribution.",
    ]
    if percentile >= 95:
        lines.append("=> Signal is in the top 5% of random outcomes: suggestive of real edge, though a single ticker/period is not conclusive.")
    elif percentile <= 5:
        lines.append("=> Signal performs WORSE than 95% of random outcomes: no evidence of edge here.")
    else:
        lines.append("=> Signal is indistinguishable from random noise on this data. Honest conclusion: no detectable edge.")
    return "\n".join(lines)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 100
    signal_df = pd.DataFrame(
        {
            "sentiment_score": rng.uniform(-1, 1, n),
            "next_day_return": rng.normal(0, 0.01, n),
        }
    )

    real = run_sentiment_signal_backtest(signal_df)
    null_results = run_null_baseline(signal_df)
    print(summarize_vs_null(real, null_results))
