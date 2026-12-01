# Lifecycle Trend Portfolio: the fund for its saver

Streamlit app for the 2270 Financial Modeling group assignment (Group BH). It presents the group's
fund to the person it is made for: a saver in their mid-20s without investing experience who wants
to know what the fund does and what their own monthly savings could become. The fund's rule is
fixed, as in the prospectus; the visitor sets up their own savings plan and can try one what-if on
the track record.

- Deployed app: https://fm-portfolio-app-7kc3mhtxwxj62mflsghcj5.streamlit.app
- Notebook: _to be added_

## The strategy in short

- **Equities:** MSCI World, in euros.
- **Trend filter:** if the index ends a month below its average of the last 10 month-ends, the
  equity share for the next month is halved. Above the average it returns to its base.
- **Glide path:** the base equity share is 100% up to age 50, 90% at 60 and 80% from 65.
- **Defensive part:** whatever is not in equities, split 50% Bund 10Y, 40% euro government bonds 2Y
  (both held directly) and 10% gold (held as a physically backed gold ETC).
- **Trading:** the weight is reset only when it is more than 5 percentage points away from its
  target. There is no trading cost in the base case; 3, 10 and 25 bps per euro traded are a
  sensitivity.
- **Costs:** every month the ongoing costs of the building blocks are deducted at the weights
  held: 0.20% a year for the MSCI World ETF, 0.12% for the gold ETC, nothing for the bonds. That is
  about 0.18% a year for the strategy and 0.20% for 100% MSCI World. No fund margin.
- **Benchmarks:** 100% MSCI World, held as the same ETF and net of its cost; a static 75/25 mix of
  the same building blocks with a similar volatility; and a static mix at the strategy's average
  equity share (89/11 with the prospectus settings), both with the same 5-point band and their own
  ongoing costs. The 89/11 mix separates the timing of the filter from the effect of holding fewer
  equities.
- **Sample:** monthly data, October 2006 to October 2026, in euros.

## What the app shows

One page, top to bottom:

- **Header:** the fund's name and line, and four figures next to MSCI World: the largest loss in 20
  years, growth a year, what a one-off 10,000 € became, and the ongoing costs (no extra fund fee).
  The "Factsheet (PDF)" button is here.
- **What the fund aims for and how it works:** three aims in plain words, one line on what the fund
  does not promise (taken from the backtest's figures), the rule in four steps, the position at the
  end of the sample, and the equity share by age as a chart.
- **Four tabs:**
  - *Savings plan* (opens first): monthly savings (Plan A, Plan B or an own plan), the visitor's age
    (18 to 60) and what they have already saved, and cautious or historical returns. The plan is
    simulated to retirement at 65 and through the withdrawal years to 85, in the fund and in three
    other portfolios, and replayed over the last years as they were (20 at most, fewer if the saving
    years are fewer). A preset plan started later than 25 pays the amounts its schedule sets from that
    age on.
  - *Track record*: the backtest of October 2006 to October 2026. Growth of 1 € for the strategy and
    its three benchmarks (100% MSCI World, the static 75/25 mix, the static 89/11 mix), the equity
    share held, the six required measures against MSCI World, a table with every measure of the four
    portfolios, the two halves of the period, drawdowns, stress periods and how large losses got. One
    control: the length of the trend filter (off, 6, 8, 10 or 12 months) as a what-if; the fund's rule
    stays visible as a dashed line and a column. The what-if reaches nothing outside this tab.
  - *Method & data*: how the backtest works, what a trading cost of 3, 10 or 25 bp would have cost,
    the look-ahead check, the limitations, the data sources and the page's own check against the
    notebook.
  - *Documents*: the investor prospectus, the notebook (on GitHub and in Colab), the factsheet, the
    monthly returns as CSV and the repository. The prospectus and the notebook are offered as soon as
    `documents/prospectus.pdf` and `notebook/FM_Submission_Notebook.ipynb` are in the repository.
- **Factsheet (PDF):** two pages on the fund's rule with the savings plan set up on the page.

## What you can change

| Where | Input |
|---|---|
| Savings plan tab | Monthly savings (Plan A, Plan B or your own), your age, what you have already saved, cautious or historical returns |
| Track record tab | Length of the trend filter as a what-if (off, 6, 8, 10 or 12 months; the fund uses 10) |

Everything else is fixed at the fund's rule: the glide path, the share kept while the trend is down
(50%), the tolerance band (5 percentage points), no trading cost, and the three benchmarks. The
inputs are kept in the page address, so a link reproduces the plan and the what-if.

## Same numbers as the notebook

The app does not re-invent the calculations. `data.py`, `backtest.py` and `plan.py` use the data
sources, adjustments and formulas of the group's notebook, and the tests prove it:

- `tests/notebook_reference/` holds the notebook's monthly returns and result tables. They are
  written by `export_cell.py`, a cell that is pasted at the end of the submission notebook. Four of
  these tables are not printed in full in the notebook and are worked out by that cell from the
  notebook's own objects: the end values of the crash test, the last 20 years as a savings plan, the
  statistics of the building blocks and the strategy against the 89/11 mix.
- `tests/test_notebook.py` checks that the app reproduces them: the monthly euro returns of every
  building block, the rule month by month, the static 75/25 and 89/11 mixes, the market net of the
  ETF cost, the ongoing costs, the required measures, the regressions, the parameter grid, the
  trading-cost sensitivity, the stress periods, the life stages and the statistics of the building
  blocks.
- `tests/test_plan.py` does the same for the savings plan: the notebook's tables of wealth at
  retirement and of the withdrawal years (Section 9), the lifecycle comparison, the last 20 years as
  a plan and the crash test. The return series are already net of ongoing costs, so the plan
  deducts no cost a second time; a test checks that too.
- `tests/test_page_figures.py` runs the page and reads every figure of the fund's rule from its
  own cell, the four portfolios of the track record and the notebook's trading-cost table included. Each one is compared with the notebook's table, or with a value worked out in the test
  from the notebook's monthly returns.
- `tests/test_app.py` runs the page with every tab open and with live, revised and unreachable
  data. It checks that the rule offers no choices, that the top of the page states the aims and the
  four steps, that ages 18 to 60 and money already saved run with sensible text and charts, that the
  what-if changes the track record and nothing else (also after a tab switch and from a link), and
  the documents with and without the final files. `tests/test_factsheet.py` reads the PDF back.
  `tests/test_data.py` checks the download functions against recorded answers of the three
  sources. `tests/test_engine.py` and `tests/test_explain.py` check the formulas and the wording
  against cases worked out by hand.

The page shows the check too: the *Method & data* tab recalculates the fund's rule on every
visit and puts the six required measures next to the values the notebook exported, together with
the number of monthly returns that are identical.

Four conventions matter when a figure is compared with the notebook:

- **The savings plan** is simulated on the 5,000 paths of the notebook's savings-plan table
  (Section 9), the figures the prospectus quotes. The lowest point against the money paid in comes
  from the same 5,000 paths. The notebook's lifecycle comparison counts the static mix with the
  equity share it held on average instead of its 75% target; with that share the app gives the
  notebook's values exactly, and with the target, as on the page, the same two decimals.
- **Trades.** The notebook counts from January 2006, when the simulation starts (33 trades). The
  page counts inside the period shown (31 trades) and names the notebook's count next to it.
- **Differences** between two figures are calculated before rounding, so they can deviate by one
  unit in the last digit from the difference of the rounded figures.
- **Drawdowns** are measured at month-ends from the highest value reached since the start of the
  period, the starting value included.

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

Run the tests (187 tests, about 40 seconds):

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
- **Costs.** Every month the ongoing costs of the building blocks are deducted at the weights
  actually held (0.20% a year for the equity ETF, 0.12% for the gold ETC, nothing for the bonds held
  directly), for the strategy and for every benchmark. No trading cost in the base case; the
  *Method & data* tab shows what 3, 10 or 25 bps on every euro bought or sold would have cost (the
  first purchase is free). Taxes are not included. The savings plan uses the same series, net of these costs.
- **Performance measures.** Average return = 12 × mean monthly return; volatility = √12 × standard
  deviation; Sharpe ratio = annualised mean return above the risk-free rate (3-month euro rate) ÷
  annualised volatility; beta and alpha from regressing the return above the risk-free rate on the
  benchmark's (beta not annualised), with Newey-West t-statistics; information ratio = annualised
  mean return above the benchmark ÷ tracking error; the appraisal ratio (alpha ÷ the residual
  risk of that regression) is shown next to it; an alpha passes a single test if its two-sided p-value is
  below 0.05; maximum drawdown at month-ends, measured from the value at the start of the period.
- **Savings plan.** 5,000 paths built from 12-month blocks of the historical monthly returns
  (block bootstrap, fixed seed). The cautious assumption shifts the returns to today's long bond
  yield plus a 4% risk premium for equities, less each series' ongoing costs; the trend filter gets
  no extra return for its
  timing, but its smaller losses stay in the paths, because the ups and downs are those of history.

## Deploy

1. Make the repository public (the graders must reach it without a login).
2. On https://share.streamlit.io choose **Create app**, select this repository, branch `main` and
   file `app.py`, and set Python 3.12 under *Advanced settings*.
3. Add the app URL and the repository URL to the prospectus, the notebook and this README.
4. Put the final notebook at `notebook/FM_Submission_Notebook.ipynb` and the prospectus at
   `documents/prospectus.pdf`; the *Documents* tab then offers both (paths set in `strategy.py`).

## Use of AI

The app code was written with AI coding assistance (Claude Code). Its output was checked in three
ways: tests against numbers worked out by hand, tests against the monthly returns and tables of the
group's notebook, and a visual check of every tab in the browser. How AI was used for the strategy
and the report is disclosed in the prospectus.
