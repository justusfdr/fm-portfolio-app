"""Every figure of the fund's rule on the page, read from its own cell and checked against an independent value.

The expected values come from the notebook's exported tables, or are worked out here with plain
numpy and pandas from the notebook's monthly returns. None of them is calculated with the app's
own functions, so a wrong formula or a figure in the wrong cell is noticed.
"""

import numpy as np
import pandas as pd
import pytest

import explain as ex
from pagetools import hero, key_figures, open_page, plain, small_cells, table_under, text

pytestmark = pytest.mark.usefixtures("offline")
CHOSEN = "Gewählte Strategie (Filter, Basis 100 %)"
MARKET = "Benchmark: 100 % MSCI World TR*"
MIXES = ("Statisch 75/25", "Statisch 89/11")
pct, num, eur = ex.percent, ex.number, ex.euros


@pytest.fixture(scope="module")
def monthly(notebook) -> pd.DataFrame:
    """The notebook's monthly returns over the prospectus period."""
    frame = notebook.loc["2006-10-31":"2026-10-31"]
    return frame.rename(columns={"rule_100": "strategy"})          # "market": MSCI World net of the ETF cost


# ------------------------------------------------------------------ plain formulas, written out again here

def growth_a_year(returns: pd.Series) -> float:
    return float(np.prod(1 + returns.to_numpy()) ** (12 / len(returns)) - 1)


def losses_from_the_high(returns: pd.Series) -> pd.Series:
    """Loss from the highest value so far, the starting value of 1 included."""
    wealth = np.concatenate([[1.0], np.cumprod(1 + returns.to_numpy())])
    return pd.Series(wealth[1:] / np.maximum.accumulate(wealth)[1:] - 1, index=returns.index)


def longest_spell_below_a_high(returns: pd.Series) -> int:
    longest = spell = 0
    for loss in losses_from_the_high(returns):
        spell = spell + 1 if loss < -1e-12 else 0
        longest = max(longest, spell)
    return longest


def worst_twelve_months(returns: pd.Series) -> float:
    values = returns.to_numpy()
    return min(float(np.prod(1 + values[i - 12:i]) - 1) for i in range(12, len(values) + 1))


# ------------------------------------------------------------------ Savings plan

def test_savings_plan_tiles_and_pension_as_in_the_notebook(tables):
    """Plan B at 25, cautious: the notebook's wealth at 65 (rounded to thousands), the money paid in and the pension."""
    page = open_page("Savings plan")
    cells = small_cells(page)
    own = tables["plans"]["B|Strategie (Lebenszyklus)|fwd"]
    thousands = lambda x: eur(round(x, -3))
    assert cells["Typical"][0] == thousands(own["Vermögen real Median (€)"]) == "329,000 €"
    assert cells["If markets disappoint"][0] == thousands(own["Vermögen real P10 (€)"]) == "185,000 €"
    assert cells["If markets deliver"][0] == thousands(own["Vermögen real P90 (€)"]) == "612,000 €"
    assert cells["You paid in"][0] == eur(own["Einzahlungen gesamt (€)"]) == "186,000 €"
    pension = own["Rente pro Monat real, Median-Kapital (€)"]
    assert f"about <b>{eur(round(pension, -1))}</b> a month until" in text(page) and round(pension, -1) == 1490
