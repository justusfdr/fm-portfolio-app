# Portfolio Strategy Backtest

Interactive Streamlit app for the 2270 Financial Modeling group assignment. It opens on the
settings used in the investor prospectus. Changing an assumption (transaction cost, rebalancing,
period, holdings, benchmark, risk-free rate) updates every number, and the page always shows how
the result compares with the benchmark and with the prospectus settings.

**Status: the strategy is a placeholder.** `strategy.py` holds the Lecture 3 example (equal-weight
portfolio of 15 US financial stocks against the S&P 500 total return index). The group's own
strategy replaces it there; nothing else has to change.

- Deployed app: _to be added_
- Notebook: _to be added_

## What the app shows

The page is laid out like a fund factsheet.

- **Header:** strategy name, a facts strip (period, benchmark, rebalancing, cost, fee, risk-free
  rate) and a badge that says whether the prospectus settings or a changed scenario are shown.
  Changed facts show the prospectus value underneath; "Reset to prospectus" goes back.
- **The answer:** one sentence comparing return and risk with the benchmark, what the investment
  became in money, and the six required measures (average return, volatility, Sharpe ratio, alpha
  with its standard error, information ratio, beta).
- **Growth chart:** in money or as growth of 1, with Max / 10Y / 5Y / 3Y period buttons. When a
  setting changes the strategy, the prospectus result appears as a dashed line.
- **Tabs:** Performance (measures table with plain-English notes, trailing returns, calendar
  years), Risk (drawdowns, stress periods, rolling beta and alpha, dependence on single holdings),
  Costs (turnover, costs and fees, breakeven costs, robustness grid), Holdings, Method & data.

Assumptions in the sidebar: the group's own strategy settings (from `strategy.py`), initial amount
and monthly savings, trading cost, annual fund fee, rebalancing, period, benchmark, and under
"Holdings & risk-free rate" the holdings and the risk-free rate. Every setting is kept in the page
address, so a link reproduces the exact view.

## Where the strategy goes

Only `strategy.py` changes: name and description, `TICKERS`, `BENCHMARKS`, the prospectus settings
(`FIRST_YEAR`, `LAST_YEAR`, `REBALANCING`, `COST_BPS`, `FEE_PERCENT`), optional `PARAMETERS` (each
becomes a slider under "Strategy settings") and `target_weights()`, the allocation rule. The rule
receives month-end prices up to each date and returns the target weights; the engine holds them
from the next month on, so it cannot look ahead. Set `IS_PLACEHOLDER = False` and the group name
when done, then run `python update_snapshot.py` and `python test_backtest.py`.

## Run it locally

Requires Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. Prices come from Yahoo Finance (`yfinance`) and the
risk-free rate from FRED; no API key is needed. If either source cannot be reached, the app uses
the saved copies in `data/` and says so on the page. Refresh them with `python update_snapshot.py`.

Check the calculations:

```bash
python test_backtest.py
```

## Files

| File | Purpose |
|---|---|
| `strategy.py` | The strategy: name, assets, benchmarks, prospectus settings and the weighting rule. Edit this file to change the strategy. |
| `backtest.py` | Data download, month-by-month backtest and performance measures. The notebook uses the same functions, so both report the same numbers. |
| `app.py` | The Streamlit page. All measures come from `backtest.py`; the page only compares and formats them. |
| `charts.py` | The Altair charts. |
| `explain.py` | The sentences that explain the numbers. |
| `style.css` | The factsheet look (loaded by `app.py`). Avoid angle brackets in it: Streamlit's HTML filter drops the whole stylesheet otherwise. |
| `test_backtest.py` | Checks of the engine against numbers worked out by hand. |
| `update_snapshot.py`, `data/` | Backup copy of the prices and T-bill rates. |
| `.streamlit/config.toml` | Theme: colours and the IBM Plex fonts. |

## Method

- **Data.** Daily closing prices from Yahoo Finance, adjusted for splits and dividends, sampled on
  the last trading day of each month. Monthly simple returns. Only months in which every holding
  and the benchmark have a price are used; a gap inside the sample stops the backtest.
- **Timing.** Weights decided at a month-end are held from the following month, so no decision uses
  information from the month it earns. `test_backtest.py` also checks that the weighting rule gives
  the same weights whether or not later prices exist.
- **Rebalancing.** Holdings are reset to the target weights at calendar month-, quarter-, half-year-
  or year-ends and drift with prices in between.
- **Costs and fees.** Basis points of the amount bought or sold on each rebalancing trade (the
  first purchase is not charged, as for the benchmark), and an optional annual fund fee taken
  monthly.
- **Performance measures.** Average return = 12 × mean monthly return; volatility = √12 × standard
  deviation; Sharpe ratio on returns above the risk-free rate (3-month T-bill); beta and alpha from
  regressing excess returns on the benchmark's (beta not annualised); information ratio =
  annualised mean return above the benchmark ÷ tracking error; maximum drawdown at month-ends.
  Standard errors are shown for alpha and the Sharpe ratio.

## Deploy

1. Make the repository public (the graders must reach it without a login).
2. On https://share.streamlit.io choose **Create app**, select this repository, branch `main` and
   file `app.py`, and set Python 3.12 under *Advanced settings*.
3. Add the app URL and the repository URL to the prospectus, the notebook and this README.

## Use of AI

The app code is written with AI coding assistance (Claude Code). The strategy is chosen by the
group, not by AI. The engine is checked with `test_backtest.py`; the app's numbers are compared with
the notebook.
