"""
app.py

Streamlit front end. Enter a ticker and date range, fetch real news +
price data, score sentiment with FinBERT, and see whether the resulting
signal has any genuine predictive edge -- honestly compared against a
random null baseline, not just reported in isolation.

Requires an Alpha Vantage API key (free, 25 requests/day: 
https://www.alphavantage.co/support/#api-key).
"""

import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from pipeline import run_pipeline  # noqa: E402
from sentiment_model import FinBertScorer  # noqa: E402

st.set_page_config(page_title="Financial Sentiment Signal", page_icon="📈", layout="centered")

st.title("📈 Financial Sentiment Signal")
st.caption(
    "Scores real financial news with FinBERT, builds a daily sentiment signal, and "
    "backtests it against next-day returns -- benchmarked honestly against a random "
    "null baseline rather than reported in isolation."
)

with st.sidebar:
    st.header("Settings")
    ticker = st.text_input("Ticker", value="AAPL")
    start = st.date_input("Start date", value=pd.Timestamp("2024-01-01"))
    end = st.date_input("End date", value=pd.Timestamp.today())
    threshold = st.slider(
        "Sentiment threshold to trade",
        min_value=0.0,
        max_value=0.5,
        value=0.1,
        step=0.05,
        help="Only trade when |sentiment score| exceeds this -- filters out noisy, low-confidence reads.",
    )
    api_key = st.text_input(
        "Alpha Vantage API key",
        type="password",
        help="Free key at alphavantage.co/support/#api-key (25 requests/day free tier)",
        value=os.environ.get("ALPHAVANTAGE_API_KEY", ""),
    )
    run_button = st.button("Run analysis", type="primary", use_container_width=True)

if "scorer" not in st.session_state:
    with st.spinner("Loading FinBERT model (first run only)..."):
        st.session_state["scorer"] = FinBertScorer()

if run_button:
    if not api_key:
        st.error("Add an Alpha Vantage API key in the sidebar.")
    else:
        with st.spinner("Fetching news, scoring sentiment, running backtest..."):
            try:
                result = run_pipeline(
                    ticker,
                    str(start),
                    str(end),
                    api_key,
                    threshold=threshold,
                    scorer=st.session_state["scorer"],
                )
            except Exception as e:
                st.error(f"Pipeline error: {e}")
                st.stop()

        st.subheader("Signal vs. null baseline")
        st.text(result.summary_text)

        st.subheader("Daily sentiment vs. price")
        chart_df = result.signal_df[["Close", "sentiment_score"]].copy()
        st.line_chart(chart_df["Close"])
        st.bar_chart(chart_df["sentiment_score"])

        with st.expander("Backtest details"):
            r = result.backtest_result
            st.write(f"Trades: {r.n_trades}")
            st.write(f"Hit rate: {r.hit_rate}")
            st.write(f"Mean return per trade: {r.mean_return}")
            st.write(f"Sharpe ratio (annualized): {r.sharpe_ratio}")
            st.write(f"Cumulative return: {r.cumulative_return}")

        with st.expander("Scored headlines"):
            display_df = result.news_df[["date", "headline"]].copy()
            display_df["sentiment"] = [s.label for s in result.news_df["sentiment"]]
            display_df["score"] = [s.score for s in result.news_df["sentiment"]]
            st.dataframe(display_df)
else:
    st.info("Enter a ticker and API key in the sidebar, then click **Run analysis**.")
