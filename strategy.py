"""The strategy definition. This is the file to edit once the group has chosen its strategy.

EVERYTHING BELOW IS A PLACEHOLDER: the 1/n portfolio of large US financial
stocks from Lecture 3, benchmarked on the S&P 500 total return index.
Replace the constants and, if the rule is more than fixed weights, the body of
`target_weights`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

GROUP_NAME = "Moodle group: TBD"

# Assets and benchmark, as Yahoo Finance tickers
TICKERS = ["JPM", "BAC", "WFC", "C", "GS", "MS", "BLK", "SCHW",
           "AXP", "V", "MA", "BX", "KKR", "CB", "PGR"]
BENCHMARK = "^SP500TR"

# Sample period (both dates inclusive)
START = "2010-12-01"
END = "2025-12-31"

# Default implementation assumptions
REBALANCING = "Monthly"
COST_BPS = 10

EQUAL = "Equal weight (1/n)"
CUSTOM = "Custom fixed weights"
WEIGHTING_RULES = [EQUAL, CUSTOM]


def target_weights(prices: pd.DataFrame, rule: str = EQUAL,
                   custom_weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Target weights decided at each month-end.

    Row t may only use prices up to and including month-end t. The backtest
    engine holds these weights from month t+1 onwards, so a rule written this
    way cannot look ahead.
    """
    if rule == EQUAL:
        weights = np.full(prices.shape[1], 1 / prices.shape[1])
    else:
        raw = pd.Series(custom_weights, dtype=float).reindex(prices.columns).fillna(0.0)
        weights = (raw / raw.sum()).to_numpy()
    return pd.DataFrame(np.tile(weights, (len(prices), 1)),
                        index=prices.index, columns=prices.columns)
