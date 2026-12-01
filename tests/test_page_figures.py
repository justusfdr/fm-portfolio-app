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


# ------------------------------------------------------------------ Performance

def test_measures_table_row_by_row(tables, monthly):
    """All measures of the four portfolios side by side, as the notebook's table of measures prints them."""
    rows = {row[0]: row for row in table_under(open_page("Track record"), "All measures")[1:]}
    portfolios = [tables["measures"][name] for name in (CHOSEN, MARKET, *MIXES)]
    alpha = tables["alpha"]["gegen 100 % MSCI World"]

    def row(label: str) -> list[str]:
        return rows[label][1:5]                                    # strategy, MSCI World, 75/25 mix, 89/11 mix

    assert row("Average return p.a.") == [pct(x["Ø Rendite p.a."]) for x in portfolios]
    assert row("Volatility p.a.") == [pct(x["Vola p.a."]) for x in portfolios]
    assert row("Sharpe ratio") == [num(x["Sharpe"]) for x in portfolios]
    assert row("Maximum drawdown") == [pct(x["MaxDD"]) for x in portfolios]
    assert row("Worst 12 months") == [pct(x["Worst 12M"]) for x in portfolios]
    assert row("Compound growth p.a.") == [pct(x["CAGR"]) for x in portfolios]
    assert row("Alpha p.a.")[0] == f"{pct(alpha['Alpha p.a.'])} t {num(alpha['t (Newey-West)'])}"
    assert row("Beta")[0] == num(alpha["Beta"]) and row("Beta")[1] == "1.00"
    assert row("Information ratio")[0] == num(portfolios[0]["Information Ratio"]) and row("Information ratio")[1] == "–"
    for i, name in ((2, MIXES[0]), (3, MIXES[1])):                 # the two mixes against MSCI World
        mix = tables["measures"][name]
        assert row("Alpha p.a.")[i] == pct(mix["Alpha p.a."]) and row("Beta")[i] == num(mix["Beta (nicht annualisiert)"])
        assert row("Information ratio")[i] == num(mix["Information Ratio"]), name

    active = monthly["strategy"] - monthly["market"]
    assert row("Tracking error p.a.")[0] == pct(active.std() * np.sqrt(12))
    x, y = monthly["market"] - monthly["risk_free"], monthly["strategy"] - monthly["risk_free"]
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - intercept - slope * x
    regression_form = intercept * 12 / (np.sqrt((residual ** 2).sum() / (len(y) - 2)) * np.sqrt(12))
    assert row("Appraisal ratio")[0] == num(regression_form) == "0.63"


def test_relative_measures_against_each_benchmark(tables):
    rows = table_under(open_page("Track record"), "The strategy against each benchmark")
    for row, name in ((rows[1], "gegen 100 % MSCI World"), (rows[2], "gegen statisch 75/25")):
        reference = tables["alpha"][name]
        assert row[1] == ex.points(reference["Aktive Rendite p.a."])
        assert row[2] == f"{pct(reference['Alpha p.a.'])} t {num(reference['t (Newey-West)'])}"
        assert row[3] == num(reference["Beta"])
    matched = tables["matched"]                                    # the strategy against the 89/11 mix
    assert rows[3][1] == ex.points(matched["Aktive Rendite p.a."]) == "+0.69 pp"
    assert rows[3][2].startswith(pct(matched["Alpha p.a."])) and rows[3][3] == num(matched["Beta"])
    assert rows[3][4] == num(matched["Information Ratio"]) == "0.16"
    assert [row[0] for row in rows[1:]] == ["Against MSCI World", "Against the 75/25 mix", "Against the 89/11 mix"]


def test_the_six_key_figures(tables):
    figures = key_figures(open_page("Track record"))
    reference, alpha = tables["measures"][CHOSEN], tables["alpha"]["gegen 100 % MSCI World"]
    for value in (pct(reference["Ø Rendite p.a."]), pct(reference["Vola p.a."]), num(reference["Sharpe"]),
                  pct(reference["Alpha p.a."]), num(reference["Information Ratio"]),
                  num(reference["Beta (nicht annualisiert)"])):
        assert f'<div class="kf-v">{value}</div>' in figures, value
    assert f"t {num(alpha['t (Newey-West)'])} · p {num(alpha['p-Wert (zweiseitig)'], 3)}" in figures


def test_the_two_halves(tables):
    halves = tables["halves"]
    own, market = "Gewählte Strategie (10 M, 0,5, 100 %)", "100 % MSCI World TR*"
    page = open_page("Track record")
    rows = table_under(page, "Does it hold in both halves of the period?")[1:]
    for row, half in zip(rows, ("1. Hälfte", "2. Hälfte")):
        mine, theirs = halves[f"{half}|{own}"], halves[f"{half}|{market}"]
        assert row[1:3] == [pct(mine["CAGR"]), pct(theirs["CAGR"])], half
        assert row[3] == ex.points(mine["CAGR"] - theirs["CAGR"])
        assert row[4:] == [pct(mine["MaxDD"], 1), pct(theirs["MaxDD"], 1)]
    second = halves[f"2. Hälfte|{own}"]["CAGR"] - halves[f"2. Hälfte|{market}"]["CAGR"]
    assert (f"Its lead in return did not hold: ahead of MSCI World in the first half, it was "
            f"{abs(second) * 100:.2f} percentage points a year behind in the second.") in plain(text(page))




# ------------------------------------------------------------------ Risk

def test_risk_cells(tables, monthly):
    page = open_page("Track record")
    cells = small_cells(page)
    own, market = tables["risk"]["Filter, Basis 100 % (bis Alter 50)"], tables["risk"]["100 % MSCI World"]
    assert cells["Maximum drawdown"] == (pct(own["Max. Verlust vom Höchststand"], 1),
                                         f"MSCI World {pct(market['Max. Verlust vom Höchststand'], 1)}")
    assert cells["Worst 12 months"] == (pct(own["Schlechtestes 12-Monats-Ergebnis"], 1),
                                        f"MSCI World {pct(market['Schlechtestes 12-Monats-Ergebnis'], 1)}")
    assert cells["Worst 12 months"][0] == pct(worst_twelve_months(monthly["strategy"]), 1)
    years = (1 + monthly[["strategy", "market"]]).groupby(monthly.index.year).prod().iloc[1:-1] - 1   # full years
    assert years["strategy"].idxmin() == 2022 and years["market"].idxmin() == 2008
    assert cells["Worst calendar year (2022)"] == (pct(own["Ergebnis 2022"], 1),
                                                   f"MSCI World {pct(years['market'].min(), 1)} (2008)")
    assert cells["Worst month"] == (pct(monthly["strategy"].min(), 1), f"MSCI World {pct(monthly['market'].min(), 1)}")
    assert cells["Longest time below a high"] == (f"{longest_spell_below_a_high(monthly['strategy'])} months",
                                                  f"MSCI World {longest_spell_below_a_high(monthly['market'])} months")
    assert cells["Risk class"] == (f"{own['Risikoklasse (SRRI-Näherung)']:.0f} of 7", f"Volatility {pct(own['Vola p.a.'], 1)}")


def test_largest_drawdown_and_its_month(monthly):
    whole = plain(text(open_page("Track record")))
    parts = []
    for column in ("strategy", "market"):
        losses = losses_from_the_high(monthly[column])
        parts.append(f"{pct(losses.min(), 1)} ({losses.idxmin():%b %Y})")
    assert f"Largest: strategy {parts[0]}, MSCI World {parts[1]}" in whole
    assert parts[0] == "−25.1% (Feb 2009)"




def test_stress_table_row_by_row(tables):
    page = open_page("Track record")
    rows = [row for row in table_under(page, "Stress periods")[1:] if len(row) > 1]
    assert len(rows) == len(tables["stress"]) == 8
    gaps = []
    for row, reference in zip(rows, tables["stress"].values()):
        assert f"· {reference['Monate']:.0f} months" in row[0]
        assert row[1:5] == [pct(reference[name], 1)
                            for name in ("Strategie", "100 % Aktien", "Statisch 75/25", "Statisch 89/11")]
        assert row[5] == ex.points(reference["Strategie minus 100 % Aktien (pp)"] / 100, 1)
        assert row[6] == pct(reference["Ø Aktienquote Strategie"], 0)
        gaps.append(reference["Strategie minus 100 % Aktien (pp)"])
    crises, recoveries = np.mean(gaps[:6]), np.mean(gaps[6:])
    assert (f"In the 6 stress periods the strategy was on average {crises:.1f} pp ahead of MSCI World; in the "
            f"2 recoveries it was {abs(recoveries):.1f} pp behind.") in text(page)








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








# ------------------------------------------------------------------ the top of the page

def test_money_sentence_and_chart_legend(monthly):
    page = open_page("Track record")
    whole = text(page)
    ends = {column: 10_000 * float(np.prod(1 + monthly[column])) for column in ("strategy", "static", "market")}
    assert f"10,000 € invested once at the end of September 2006 grew to <b>{eur(ends['strategy'])}</b> by October 2026" in whole
    assert f"grew to {eur(ends['static'])} in the 75/25 mix" in whole
    assert f"grew to {eur(ends['market'])} in MSCI World" in whole
    assert f"average <b>{pct(monthly['equity_share_100'].mean(), 0)}</b>" in whole
    for name, column in (("Lifecycle Trend Portfolio", "strategy"), ("MSCI World", "market")):
        assert f"{name}<b>{np.prod(1 + monthly[column]):.2f}</b>" in whole, name
    band = hero(page)                                              # the dark band shows the same money
    assert f"One-off 10,000 € from end of Sep 2006 {eur(ends['strategy'])} MSCI World {eur(ends['market'])}" in band


# ------------------------------------------------------------------ Method & data

def test_look_ahead_table_and_current_position(tables, notebook):
    page = open_page("Method & data")
    lags = table_under(page, "Does the backtest look ahead?")[1:]
    assert len(lags) == 3
    for row, reference in zip(lags, tables["lag"].values()):
        assert row[1:] == [pct(reference["CAGR"]), pct(reference["MaxDD"], 1), num(reference["Sharpe"])]
    level = (1 + notebook["equity"].dropna()).cumprod()
    assert level.iloc[-1] > level.iloc[-10:].mean()
    assert "End of October 2026: the MSCI World is above its 10-month average" in plain(text(page))


def test_trading_cost_sensitivity_as_in_the_notebook(tables):
    """The trading cost is fixed at zero; the notebook's 0 / 3 / 10 / 25 bp table replaces the old choice."""
    rows = table_under(open_page("Method & data"), "What if trading cost money?")
    assert rows[0] == ["Trading cost", "Growth p.a.", "Growth lost a year", "Sharpe ratio", "Max. drawdown"]
    assert [row[0] for row in rows[1:]] == ["0 bp · base case", "3 bp", "10 bp", "25 bp"]
    for row, reference in zip(rows[1:], tables["costs"].values()):
        assert row[1:] == [pct(reference["CAGR"]), pct(reference["Kosten p.a. (CAGR-Verlust gegen 0 bp)"]),
                           num(reference["Sharpe"]), pct(reference["MaxDD"], 1)]


def test_the_page_shows_its_check_against_the_notebook(tables):
    """The Method tab recalculates the fund's rule and puts it next to the notebook's exported values."""
    own = tables["measures"][CHOSEN]
    for changes in ({}, {"filter": 6}):                     # a what-if left in the session does not reach the check
        page = open_page("Method & data", **changes)
        rows = {row[0]: row[1:] for row in table_under(page, "Checked against the notebook")[1:]}
        assert list(rows) == ["Average return p.a.", "Volatility p.a.", "Sharpe ratio", "Alpha p.a.",
                              "Information ratio", "Beta"]
        assert all(row[2] == "identical" and row[0] == row[1] for row in rows.values())
        assert rows["Average return p.a."][0] == pct(own["Ø Rendite p.a."], 4)
        assert rows["Beta"][0] == num(own["Beta (nicht annualisiert)"], 4)
        assert ("241 of 241 monthly returns of the strategy are identical to the notebook's, and so are the six "
                "required measures.") in text(page)
