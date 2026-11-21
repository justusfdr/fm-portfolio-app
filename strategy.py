"""The strategy definition. This is the only file the group needs to edit.

EVERYTHING BELOW IS A PLACEHOLDER: the 1/n portfolio of large US financial
stocks from Lecture 3, benchmarked on the S&P 500 total return index.
Replace the values and the body of `target_weights`; the app and the notebook
pick the changes up from here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- how the app presents the strategy
NAME = "Placeholder strategy"
TAGLINE = "Equal-weight portfolio of large US financial stocks, the Lecture 3 example"
IS_PLACEHOLDER = True             # set to False once the group's own strategy is in
GROUP_NAME = ""                   # the Moodle group name, shown in the header and footer
COURSE = "2270 Financial Modeling"
CURRENCY = "USD"
REPO_URL = "https://github.com/justusfdr/fm-portfolio-app"
NOTEBOOK_URL = ""                 # link to the Colab notebook, once it exists

# ---------------------------------------------------------------- assets and benchmarks (Yahoo Finance tickers)
TICKERS = ["JPM", "BAC", "WFC", "C", "GS", "MS", "BLK", "SCHW",
           "AXP", "V", "MA", "BX", "KKR", "CB", "PGR"]
# name: (ticker, short name, one-line description). The first one is the prospectus benchmark.
# Use total-return indices or funds, so dividends count on both sides.
BENCHMARKS = {
    "S&P 500 Total Return": ("^SP500TR", "S&P 500 TR", "Broad US equity market, dividends reinvested"),
    "Financial Select Sector SPDR (XLF)": ("XLF", "XLF", "US financial sector ETF"),
}

# ---------------------------------------------------------------- the prospectus settings
FIRST_YEAR = 2011                 # returns from January of FIRST_YEAR ...
LAST_YEAR = 2025                  # ... to December of LAST_YEAR
REBALANCING = "Monthly"           # Monthly, Quarterly, Semi-annually, Annually or "Never (buy and hold)"
COST_BPS = 10                     # trading cost, basis points of the amount bought or sold
FEE_PERCENT = 0.0                 # annual fund fee in percent (0.5 = 0.5% a year)
DATA_FROM = "2000-01-01"          # prices are downloaded from here, so other periods can be tested

# ---------------------------------------------------------------- the group's own assumptions
# Each entry becomes a slider in "Strategy settings" and is passed to target_weights() by name.
# The placeholder has none. Format:
# PARAMETERS = {"name": {"label": "Shown label", "min": 1, "max": 10, "step": 1, "default": 5,
#                        "help": "One sentence that explains it."}}
PARAMETERS: dict[str, dict] = {}

# ---------------------------------------------------------------- stress periods shown in the Risk tab
STRESS_PERIODS = {               # name: (first month, last month)
    "Dot-com crash": ("2000-09", "2002-09"),
    "Financial crisis": ("2007-11", "2009-02"),
    "2011 euro crisis": ("2011-05", "2011-09"),
    "COVID crash": ("2020-02", "2020-03"),
    "2022 rate shock": ("2022-01", "2022-09"),
}


def target_weights(prices: pd.DataFrame, **parameters) -> pd.DataFrame:
    """Target weights decided at each month-end, one column per asset in `prices`.

    Row t may only use prices up to and including month-end t. The backtest
    engine holds these weights from month t+1 onwards, so a rule written this
    way cannot look ahead.

    Placeholder rule: the same weight for every asset (1/n), in every month.
    """
    equal_weight = 1 / prices.shape[1]
    return pd.DataFrame(np.full(prices.shape, equal_weight),
                        index=prices.index, columns=prices.columns)
