# Portfolio Strategy Backtest

Interactive Streamlit app for the 2270 Financial Modeling group assignment. The user changes an
assumption (assets, weights, rebalancing, transaction costs, period, risk-free rate) and sees the
strategy's performance against its benchmark.

**Status: draft.** The strategy in `strategy.py` is a placeholder from Lecture 3 (1/n portfolio of
US financial stocks against the S&P 500 total return index). The group's own strategy replaces it.

- Deployed app: _to be added_
- Notebook: _to be added_

## Run it locally

Requires Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. It needs an internet connection: prices come from Yahoo
Finance (`yfinance`) and the risk-free rate from FRED. No API key is required.

Check the calculations:

```bash
python test_backtest.py
```

## Files

| File | Purpose |
|---|---|
| `strategy.py` | The strategy: assets, benchmark, sample period and the weighting rule. Edit this file to change the strategy. |
| `backtest.py` | Data download, month-by-month backtest and performance measures. Shared with the notebook so both report the same numbers. |
| `app.py` | The Streamlit interface. Contains no calculations of its own. |
| `test_backtest.py` | Checks of the engine against numbers worked out by hand. |
| `requirements.txt` | Dependencies. |

## Method

- **Data.** Daily closing prices from Yahoo Finance, adjusted for splits and dividends, sampled on
  the last trading day of each month. Monthly simple returns. Only months in which every asset and
  the benchmark have a price are used.
- **Timing.** Weights decided at a month-end are held from the following month, so no decision
  uses information from the month it earns.
- **Rebalancing.** Holdings are reset to the target weights on rebalancing dates and drift with
  prices in between.
- **Transaction costs.** Basis points times the value traded, including the first purchase.
- **Performance measures.** Average return = 12 x mean monthly return; volatility = sqrt(12) x
  standard deviation; Sharpe ratio on returns in excess of the risk-free rate; beta and alpha from
  excess returns against the benchmark (beta not annualized); information ratio = annualized mean
  return over the benchmark divided by tracking error.

## Deploy

1. Push this repository to GitHub.
2. On https://share.streamlit.io choose **Create app**, select the repository, branch `main` and
   file `app.py`, set Python 3.12 under advanced settings, and deploy.
3. Add the app URL and the repository URL to the prospectus and the notebook. Both must be
   reachable without a login, so the repository has to be public at submission.

## Use of AI

The app code is written with AI coding assistance (Claude Code). The strategy is chosen by the
group, not by AI. The engine is checked with `test_backtest.py`; the comparison of the app's
numbers with the notebook follows once the notebook exists.
