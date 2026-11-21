"""The strategy definition. This is the file to edit once the group has chosen its strategy.

EVERYTHING BELOW IS A PLACEHOLDER: the 1/n portfolio of large US financial
stocks from Lecture 3, benchmarked on the S&P 500 total return index.
Replace the constants and the body of `target_weights`; the app and the
notebook pick the changes up from here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# What the app shows in its title area and in its one-line summary
NAME = "Placeholder strategy"
TAGLINE = "Equal-weight portfolio of large US financial stocks, the Lecture 3 example"
HOLDINGS = "15 US financial stocks, equal weights"
GROUP_NAME = "Moodle group: to be added"
CURRENCY = "USD"
REPO_URL = "https://github.com/justusfdr/fm-portfolio-app"
NOTEBOOK_URL = ""            # link to the Colab notebook, once it exists

# Assets and benchmarks, as Yahoo Finance tickers. The first benchmark is the prospectus benchmark.
TICKERS = ["JPM", "BAC", "WFC", "C", "GS", "MS", "BLK", "SCHW",
           "AXP", "V", "MA", "BX", "KKR", "CB", "PGR"]
BENCHMARKS = {
    "S&P 500 total return": "^SP500TR",
    "US financial sector ETF (XLF)": "XLF",
}

# Sample period of the prospectus: returns from January of FIRST_YEAR to December of LAST_YEAR
FIRST_YEAR = 2011
LAST_YEAR = 2025
# The app downloads prices from here on, so the user can also test other periods
DATA_FROM = "2000-01-01"

# Implementation assumptions of the prospectus
REBALANCING = "Monthly"      # a key of backtest.REBALANCE_MONTHS
COST_BPS = 10                # cost per unit of portfolio value traded, in basis points

# Strategy-specific assumptions the app lets the user change. Each entry becomes a slider
# and is passed to target_weights() by name. The placeholder has none. Example:
# PARAMETERS = {"lookback": {"label": "Lookback (months)", "min": 3, "max": 24, "step": 1,
#                            "default": 12, "help": "Months of past returns used for the signal."}}
PARAMETERS: dict[str, dict] = {}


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
