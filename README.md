# Lifecycle Trend Portfolio: interactive backtest

Streamlit app for the 2270 Financial Modeling group assignment (Group BH). It opens on the settings
of the investor prospectus. Changing an assumption updates every number, and the page always shows
how the result compares with the two benchmarks and with the prospectus settings.

- Deployed app: _to be added_
- Notebook: _to be added_

## The strategy in short

- **Equities:** MSCI World, in euros.
- **Trend filter:** if the index ends a month below its average of the last 10 month-ends, the
  equity share for the next month is halved. Above the average it returns to its base.
- **Glide path:** the base equity share is 100% up to age 50, 90% at 60 and 80% from 65.
- **Defensive part:** whatever is not in equities, split 50% Bund 10Y, 40% euro government bonds 2Y
  and 10% gold.
- **Trading:** the weight is reset only when it is more than 5 percentage points away from its
  target; a reset costs 10 bps per euro traded.
- **Benchmarks:** 100% MSCI World, and a static 75/25 mix of the same building blocks with a similar
  volatility.
- **Sample:** monthly data, October 2006 to October 2026, in euros.

## What the app shows

The page is laid out like a fund factsheet.

- **Header:** the settings in use (period, life stage, trend filter, tolerance band, trading cost,
  benchmark) and a badge that says whether the prospectus settings or a changed scenario are shown.
  Changed settings show the prospectus value underneath; "Reset to prospectus" goes back.
- **The answer:** one sentence comparing return and risk with the benchmark, what the investment
  became in money, and the six required measures: average return, volatility, Sharpe ratio, alpha
  with its t-statistic, information ratio and beta.
- **Growth chart:** the strategy against both benchmarks, in euros or starting at 1, with the
  strategy's equity share underneath. When a setting changes the rule, the prospectus result
  appears as a dashed line.
- **Tabs:**
  - *Performance*: all measures for the three portfolios, the strategy against each benchmark,
    plain-English explanations, trailing returns and calendar years.
  - *Risk*: drawdowns, stress periods and recoveries, and how large losses got.
  - *Portfolio & rule*: the rule step by step, the glide path, what the portfolio held, the three
    life stages side by side and the four building blocks.
  - *Savings plan*: a monthly savings plan with the glide path, simulated to retirement and through
    the withdrawal years, with the lowest point against the money paid in; the last 20 years as a
    savings plan; a crash at an age of your choice.
  - *Robustness & costs*: trading costs and breakeven, other filter lengths, the look-ahead check
    and the two halves of the period.
  - *Method & data*: how the backtest works, its limits and the data sources.

## Assumptions you can change

| Where | Assumption |
|---|---|
| Scenario card at the top | Life stage (base equity share) and benchmark; under "Adjust assumptions": trend filter length, equity kept while the trend is down (100% switches the filter off), tolerance band, trading cost, glide path, period, amount invested |
| Savings plan tab | Monthly savings (Plan A, Plan B or your own), starting capital, start, retirement and end age, cautious or historical returns, equity risk premium, inflation, long bond yield, how often the pension has to last, age at which a crash starts |

Every setting is kept in the page address, so a link reproduces the exact view.

## Same numbers as the notebook

The app does not re-invent the calculations. `data.py`, `backtest.py` and `plan.py` use the data
sources, adjustments and formulas of the group's notebook, and the tests prove it:

- `tests/notebook_reference/` holds the notebook's monthly returns and result tables. They are
  written by `export_cell.py`, a cell that is pasted at the end of the submission notebook. Three of
  these tables are not printed in the notebook and are worked out by that cell from the notebook's
  own objects: the end values of the crash test, the last 20 years as a savings plan and the
  statistics of the building blocks.
- `tests/test_notebook.py` checks that the app reproduces them: the monthly euro returns of every
  building block, the rule month by month, the static mix, the required measures, the regressions,
  the parameter grid, the stress periods, the life stages and the statistics of the building blocks.
- `tests/test_plan.py` does the same for the savings plan: the notebook's tables of wealth at
  retirement and of the withdrawal years (Section 9), the last 20 years as a plan and the crash
  test.
- `tests/test_page_figures.py` runs the page and reads every figure of the prospectus view from its
  own cell. Each one is compared with the notebook's table, or with a value worked out in the test
  from the notebook's monthly returns.
- `tests/test_app.py` runs the page with changed settings and with live, revised and unreachable
  data. `tests/test_data.py` checks the download functions against recorded answers of the three
  sources. `tests/test_engine.py` and `tests/test_explain.py` check the formulas and the wording
  against cases worked out by hand.

Five conventions matter when a figure is compared with the notebook:

- **The savings plan** is simulated on the 5,000 paths of the notebook's savings-plan table
  (Section 9), the figures the prospectus quotes. The lowest point against the money paid in comes
  from the same 5,000 paths. The notebook measures it in its lifecycle comparison on 2,000 paths;
  on those the app gives the notebook's values, and on its own paths, for Plan B, the same two
  decimals.
- **Trades and turnover.** The notebook counts from January 2006, when the simulation starts
  (33 trades, 144% a year). The page counts inside the period shown (31 trades, 140%) and names the
  notebook's count next to it.
- **Differences** between two figures are calculated before rounding, so they can deviate by one
  unit in the last digit from the difference of the rounded figures.
- **Drawdowns** are measured from the value at the start of the period. For the prospectus period
  this gives the notebook's figure; for a period that starts with a loss it gives the larger loss
  an investor would have had.
- **The crash test** shows wealth rounded to 1,000 €, the precision at which it agrees with the
  notebook's table.

After a change in the notebook: run the export cell there, copy `notebook_monthly.csv` and
`notebook_tables.json` into `tests/notebook_reference/`, run `python update_snapshot.py` and then
`pytest`.

## Run it locally

Requires Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. The data comes from Yahoo Finance (`yfinance`), FRED and
the ECB Data Portal; no API key is needed. The sample ends in October 2026, so the sources should
always deliver the same values as the saved copy in `data/`. If a source cannot be reached, or
delivers other values than the copy, the app uses the copy and says so on the page, so the figures
stay those of the prospectus. Refresh the copy with `python update_snapshot.py`.

Run the tests:

```bash
pip install -r requirements-dev.txt
pytest
```

## Files

| File | Purpose |
|---|---|
| `strategy.py` | The strategy: names and texts, sample, building blocks, the rule's prospectus settings, benchmarks and the savings plans. Change a setting here and the whole app follows. |
| `data.py` | Downloads the six input series and turns them into monthly euro returns. |
| `backtest.py` | The allocation rule, the month-by-month simulation and the performance measures. |
| `plan.py` | The savings plan: simulation, historical run and crash test. |
| `app.py` | The Streamlit page. It only compares and formats what the modules above calculate. |
| `charts.py` | The Altair charts. |
| `explain.py` | The sentences that explain the numbers. |
| `style.css` | The look of the page (loaded by `app.py`). Avoid angle brackets in it: Streamlit's HTML filter drops the whole stylesheet otherwise. |
| `tests/` | Tests against hand-worked numbers, against the notebook, of the downloads and of the page itself. |
| `update_snapshot.py`, `data/` | The saved copy of the market data. |
| `.streamlit/config.toml` | Theme: colours and the IBM Plex fonts. |

## Method

- **Data.** MSCI World price index and EUR/USD from Yahoo Finance as monthly bars, the gold future
  as the last daily close of each month; 10-year Bund yield from FRED; 3-month Euribor and the
  2-year and 30-year euro-area government spot rates from the ECB. Download window 2003-01-01 to 2026-10-31.
- **Adjustments.** Dollar series are converted to euros. The MSCI World series is a price index, so
  a flat 2% dividend yield is added. Bond returns are approximated from yields with a constant
  duration and convexity.
- **Timing.** The trend signal of a month-end sets the equity share held during the following
  month, so no decision uses information from the month in which the return is earned. A test cuts
  the data off at several dates and checks that earlier months do not change.
- **Costs.** 10 bps of every euro bought or sold when the weight is reset; the first purchase is
  free, for the strategy and for the static mix. Fund costs and taxes are not part of the backtest;
  the savings plan deducts fund costs.
- **Performance measures.** Average return = 12 × mean monthly return; volatility = √12 × standard
  deviation; Sharpe ratio = annualised mean return above the risk-free rate (3-month euro rate) ÷
  annualised volatility; beta and alpha from regressing the return above the risk-free rate on the
  benchmark's (beta not annualised), with Newey-West t-statistics; information ratio = annualised
  mean return above the benchmark ÷ tracking error; the appraisal ratio (alpha ÷ the residual
  risk of that regression) is shown next to it; an alpha passes a single test if its two-sided p-value is
  below 0.05; maximum drawdown at month-ends, measured from the value at the start of the period.
- **Savings plan.** 5,000 paths built from 12-month blocks of the historical monthly returns
  (block bootstrap, fixed seed). The cautious assumption shifts the returns to today's long bond
  yield plus a 4% risk premium for equities; the trend filter gets no extra return for its
  timing, but its smaller losses stay in the paths, because the ups and downs are those of history.

## Deploy

1. Make the repository public (the graders must reach it without a login).
2. On https://share.streamlit.io choose **Create app**, select this repository, branch `main` and
   file `app.py`, and set Python 3.12 under *Advanced settings*.
3. Add the app URL and the repository URL to the prospectus, the notebook and this README, and the
   notebook link to `NOTEBOOK_URL` in `strategy.py`.

## Use of AI

The app code was written with AI coding assistance (Claude Code). Its output was checked in three
ways: tests against numbers worked out by hand, tests against the monthly returns and tables of the
group's notebook, and a visual check of every tab in the browser. How AI was used for the strategy
and the report is disclosed in the prospectus.
