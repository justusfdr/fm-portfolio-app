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

def test_savings_plan_cells_and_tables(tables):
    page = open_page("Savings plan")
    cells = small_cells(page)
    own = tables["plans"]["B|Strategie (Lebenszyklus)|fwd"]
    assert cells["Paid in"] == (eur(own["Einzahlungen gesamt (€)"]), "Over 40 years")
    assert cells["Typical outcome at 65"][0] == eur(own["Vermögen real Median (€)"])
    assert cells["Weak outcome"][0] == eur(own["Vermögen real P10 (€)"])
    assert cells["Strong outcome"][0] == eur(own["Vermögen real P90 (€)"])
    assert cells["Pension a month"][0] == eur(own["Rente pro Monat real, Median-Kapital (€)"])
    assert cells["Ends below paid in"][0] == pct(own["Wkt. real unter Einzahlungen"], 1)

    header, *rows = table_under(page, "The same plan in four portfolios")
    assert header == ["Portfolio", "Weak outcome", "Typical outcome", "Strong outcome", "Ends below paid in",
                      "Lowest point", "Withdrawal rate", "Pension, weak", "Pension, typical"]
    names = ("Strategie (Lebenszyklus)", "Strategie ohne Absenkung", "Statisch 75/25", "100 % Aktien")
    for row, name in zip(rows, names):
        reference = tables["plans"][f"B|{name}|fwd"]
        assert row[1:5] + row[6:] == [
            eur(reference["Vermögen real P10 (€)"]), eur(reference["Vermögen real Median (€)"]),
            eur(reference["Vermögen real P90 (€)"]), pct(reference["Wkt. real unter Einzahlungen"], 1),
            pct(reference["Sichere Entnahmerate"], 1), eur(reference["Rente pro Monat real, P10-Kapital (€)"]),
            eur(reference["Rente pro Monat real, Median-Kapital (€)"])], name
    # the lowest point reads as in the notebook's lifecycle comparison (0.82, 0.63 and 0.76 of the money paid in)
    for row, name in ((rows[0], "F GEWÄHLT"), (rows[2], "Referenz: statisch 75/25"), (rows[3], "Referenz: 100 % Aktien")):
        lowest = tables["lowest_point"][f"{name}|Plan B"]["Tiefster Stand/Einzahlungen, schlechte 10 %"]
        assert row[5] == f"{pct(1 - round(lowest, 2), 0)} below", name

    history = table_under(page, "The last 20 years as this savings plan")[1:]
    for row, name in zip(history, ("Strategie (Lebenszyklus)", "100 % Aktien", "Statisch 75/25")):
        reference = tables["historical_plan"][f"B: Staffel 200-500 €|{name}"]
        lowest = reference["Tiefster Stand Wert/Einzahlungen"]
        assert row[1:] == [eur(reference["Endwert nominal (T€)"] * 1e3), pct(reference["IRR p. a."], 1),
                           f"{pct(1 - lowest, 0)} below" if lowest < 1 else "never below"], name
