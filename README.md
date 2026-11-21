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

- **Answer first:** one sentence comparing return and risk with the benchmark, six key figures
  (return, volatility, Sharpe ratio, maximum drawdown, alpha with its standard error, beta) and
  the growth of 1 invested.
- **Measures:** the full table of performance measures and one plain-English sentence per measure.
- **Investor view:** what 10,000 became, compound growth, worst year, longest time below a previous
  high, calendar-year returns and drawdowns.
- **Costs & rebalancing:** turnover, return lost to costs, breakeven costs, and a robustness grid of
  rebalancing frequency × cost.
- **Risk & exposure:** the split of the return into risk-free rate, market exposure and alpha,
  rolling 60-month beta and alpha, and how much the result depends on single holdings.
- **Method & data:** timing, costs, formulas, limitations, data checks and a CSV download.

Every setting is kept in the address bar, so a link reproduces the exact view. "Reset to
prospectus" returns to the prospectus settings.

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
| `test_backtest.py` | Checks of the engine against numbers worked out by hand. |
| `update_snapshot.py`, `data/` | Backup copy of the prices and T-bill rates. |
| `.streamlit/config.toml` | Colours and fonts, light and dark mode. |

## Method

- **Data.** Daily closing prices from Yahoo Finance, adjusted for splits and dividends, sampled on
  the last trading day of each month. Monthly simple returns. Only months in which every holding
  and the benchmark have a price are used; a gap inside the sample stops the backtest.
- **Timing.** Weights decided at a month-end are held from the following month, so no decision uses
  information from the month it earns. `test_backtest.py` also checks that the weighting rule gives
  the same weights whether or not later prices exist.
- **Rebalancing.** Holdings are reset to the target weights at calendar month-, quarter-, half-year-
  or year-ends and drift with prices in between.
- **Transaction costs.** Basis points of the amount bought or sold on each rebalancing trade. The
  first purchase is not charged, as for the benchmark.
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
