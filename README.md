# Financial Sentiment Signal

Scores real financial news headlines with FinBERT, builds a daily sentiment signal per ticker, and backtests whether it has any genuine predictive relationship with next-day returns — benchmarked honestly against a random null baseline, not reported in isolation.

## The honest premise

Most portfolio "sentiment trading" projects report a backtest's Sharpe ratio and stop there. That number means almost nothing on its own — you need to know what a *random* signal with the same trade frequency would produce, because with enough trades and enough parameter freedom, it's easy to find a strategy that looks good by chance.

This project's actual contribution isn't "I found a profitable trading signal" — raw news sentiment alone is a weak, well-studied signal, and claiming otherwise without extraordinary evidence would be the wrong lesson to take from this exercise. The contribution is the **evaluation discipline**: every backtest result here is reported alongside a null distribution built from hundreds of randomly shuffled versions of the same signal, and the honest conclusion — "no detectable edge" — is reported as often as not, because that's usually what a fair test of a simple signal finds.

## Pipeline

```
news headlines → FinBERT sentiment scoring → daily aggregation
                                                      │
price data → merge → backtest signal → compare vs. null baseline (shuffled signal, 200 runs)
```

1. **News** (`src/news_data.py`) — real headlines/summaries via Alpha Vantage's free NEWS_SENTIMENT API. We deliberately discard Alpha Vantage's own built-in sentiment score and only use the raw text — our own FinBERT model does the scoring, keeping the sentiment judgment fully ours and auditable.
2. **Sentiment scoring** (`src/sentiment_model.py`) — [FinBERT](https://github.com/ProsusAI/finBERT) (Araci, 2019), a BERT model fine-tuned on the Financial PhraseBank dataset (Malo et al., 2014) specifically for financial text. The standard reference model in financial NLP research.
3. **Signal construction** (`src/signal_builder.py`) — daily mean sentiment per ticker, merged with next-day returns.
4. **Backtest + null comparison** (`src/backtest.py`) — a simple long/short-on-threshold strategy, evaluated against 200 random shuffles of the same signal to establish what "no edge" looks like, and where the real result sits relative to it.
5. **Deployable UI** (`app.py`) — enter a ticker, see the signal, the backtest, and the honest verdict.

## Validating the sentiment model itself

`src/eval_harness.py` has two tiers:
- A small, hand-picked smoke test (`run_smoke_test`) — runs fast, no extra dependencies, checks the model hasn't obviously broken.
- `run_full_benchmark()` — the real check: samples from the actual [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) dataset that FinBERT itself was fine-tuned and evaluated on (via the Hugging Face `datasets` library), and reports real accuracy/F1 against expert human labels. This is the number worth quoting in an interview, not the smoke test.

```bash
python src/eval_harness.py          # fast smoke test
python src/eval_harness.py --full   # real benchmark (needs `pip install datasets` + network)
```

## Running it

```bash
git clone <this-repo>
cd fin-sentiment-signal
pip install -r requirements.txt

# Fast offline tests (signal math + backtest logic, no model download needed)
pytest tests/ -v

# Full pipeline (needs a free Alpha Vantage API key: alphavantage.co/support/#api-key)
export ALPHAVANTAGE_API_KEY=your_key_here
python src/pipeline.py

# Interactive app
streamlit run app.py
```

## Testing approach — split deliberately, same pattern as my other two projects

- **CI (`tests/`)**: pure pandas/numpy logic — signal aggregation, Sharpe calculation, null-baseline comparison — tested with synthetic data, no network or model download. Fast, runs on every push.
- **Local (`eval_harness.py --full`)**: the real, network-dependent check that FinBERT itself is accurate against genuine labeled data. Not run in CI because it needs a model download (~440MB) and, for the full benchmark, the `datasets` package and Hugging Face Hub access — the kind of dependency that makes CI slow and flaky if run on every push.

## What I'd flag honestly in an interview

- **Raw headline sentiment is a well-studied, generally weak signal** on its own. If this pipeline finds a null-beating result on a particular ticker/period, that's worth reporting with appropriate skepticism (multiple testing across tickers/thresholds inflates the odds of a false positive) rather than treated as a discovered strategy.
- **The threshold parameter (0.1) is a design choice, not tuned to maximize backtest performance** — tuning it to whatever number produces the best-looking result would be exactly the kind of overfitting this project's whole framing is trying to avoid.
- **Survivorship and lookahead bias** aren't fully addressed here — Alpha Vantage's free tier gives recent news only, so this isn't a proper historical backtest across market regimes, just a demonstration of the evaluation methodology on live/recent data.
- **A single ticker's result is not statistically strong evidence either way** — a more rigorous version would run this across many tickers and require the null-beating result to replicate.

## Stack

Python, pandas, NumPy, PyTorch, Hugging Face `transformers` (FinBERT), yfinance, Alpha Vantage API, Streamlit.

## References

- Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* [arXiv:1908.10063](https://arxiv.org/abs/1908.10063)
- Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts.* Journal of the Association for Information Science and Technology, 65(4), 782-796.
