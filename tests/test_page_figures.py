"""Every figure of the prospectus view, read from its own cell and checked against an independent value.

The expected values come from the notebook's exported tables, or are worked out here with plain
numpy and pandas from the notebook's monthly returns. None of them is calculated with the app's
own functions, so a wrong formula or a figure in the wrong cell is noticed.
"""

import numpy as np
import pandas as pd
import pytest

import explain as ex
from pagetools import key_figures, open_page, plain, small_cells, table_under, text

pytestmark = pytest.mark.usefixtures("offline")
CHOSEN = "Gewählte Strategie (Filter, Basis 100 %)"
MARKET = "Benchmark: 100 % MSCI World TR*"
pct, num, eur = ex.percent, ex.number, ex.euros


@pytest.fixture(scope="module")
def monthly(notebook) -> pd.DataFrame:
    """The notebook's monthly returns over the prospectus period."""
    frame = notebook.loc["2006-10-31":"2026-10-31"]
    return frame.rename(columns={"rule_100": "strategy", "equity": "market"})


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
    rows = {row[0]: row for row in table_under(open_page("Performance"), "Performance measures")[1:]}
    own, mix, market = tables["measures"][CHOSEN], tables["measures"]["Statisch 75/25"], tables["measures"][MARKET]
    alpha = tables["alpha"]["gegen 100 % MSCI World"]

    def row(label: str) -> list[str]:
        return rows[label][1:4]                                    # strategy, static mix, MSCI World

    assert row("Average return p.a.") == [pct(x["Ø Rendite p.a."]) for x in (own, mix, market)]
    assert row("Volatility p.a.") == [pct(x["Vola p.a."]) for x in (own, mix, market)]
    assert row("Sharpe ratio") == [num(x["Sharpe"]) for x in (own, mix, market)]
    assert row("Maximum drawdown") == [pct(x["MaxDD"]) for x in (own, mix, market)]
    assert row("Worst 12 months") == [pct(x["Worst 12M"]) for x in (own, mix, market)]
    assert row("Compound growth p.a.") == [pct(x["CAGR"]) for x in (own, mix, market)]
    assert row("Alpha p.a.")[0] == f"{pct(alpha['Alpha p.a.'])} t {num(alpha['t (Newey-West)'])}"
    assert row("Beta")[0] == num(alpha["Beta"]) and row("Beta")[2] == "1.00"
    assert row("Information ratio")[0] == num(own["Information Ratio"]) and row("Information ratio")[2] == "–"

    active = monthly["strategy"] - monthly["market"]
    assert row("Tracking error p.a.")[0] == pct(active.std() * np.sqrt(12))
    x, y = monthly["market"] - monthly["risk_free"], monthly["strategy"] - monthly["risk_free"]
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - intercept - slope * x
    regression_form = intercept * 12 / (np.sqrt((residual ** 2).sum() / (len(y) - 2)) * np.sqrt(12))
    assert row("Appraisal ratio")[0] == num(regression_form) == "0.60"


def test_relative_measures_against_both_benchmarks(tables):
    rows = table_under(open_page("Performance"), "The strategy against each benchmark")
    for row, name in ((rows[1], "gegen 100 % MSCI World"), (rows[2], "gegen statisch 75/25")):
        reference = tables["alpha"][name]
        assert row[1] == ex.points(reference["Aktive Rendite p.a."])
        assert row[2] == f"{pct(reference['Alpha p.a.'])} t {num(reference['t (Newey-West)'])}"
        assert row[3] == num(reference["Beta"])
    assert rows[1][0] == "Against MSCI World" and rows[2][0] == "Against the 75/25 mix"


def test_trailing_returns_and_calendar_years(monthly):
    page = open_page("Performance")
    rows = {row[0]: row[1:] for row in table_under(page, "Trailing returns")[1:]}
    for label, months in (("1Y", 12), ("3Y", 36), ("5Y", 60), ("10Y", 120), ("Whole period", len(monthly))):
        last = monthly.iloc[-months:]
        expected = [growth_a_year(last[column]) for column in ("strategy", "static", "market")]
        assert rows[label] == [pct(x) for x in expected] + [ex.points(expected[0] - expected[2])], label

    years = (1 + monthly[["strategy", "market"]]).groupby(monthly.index.year).prod() - 1
    lead = (years["strategy"].round(3) - years["market"].round(3)).round(3)
    counts = (int((lead > 0).sum()), int((lead == 0).sum()), int((lead < 0).sum()))
    assert sum(counts) == 21
    assert f"ahead of MSCI World in {counts[0]} years, level in {counts[1]}, behind in {counts[2]};" in text(page)


# ------------------------------------------------------------------ Risk

def test_risk_cells(tables, monthly):
    page = open_page("Risk")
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
    whole = plain(text(open_page("Risk")))
    parts = []
    for column in ("strategy", "market"):
        losses = losses_from_the_high(monthly[column])
        parts.append(f"{pct(losses.min(), 1)} ({losses.idxmin():%b %Y})")
    assert f"Largest: strategy {parts[0]}, MSCI World {parts[1]}" in whole
    assert parts[0] == "−25.0% (Feb 2009)"


def test_a_loss_in_the_first_month_counts_as_a_drawdown(notebook):
    """From October 2008 the first month is a loss: it is measured from the money invested at the start."""
    later = notebook.loc["2008-10-31":"2026-10-31"].rename(columns={"rule_100": "strategy", "equity": "market"})
    assert later["market"].iloc[0] < -0.09
    cells = small_cells(open_page("Risk", period=("Oct 2008", "Oct 2026")))
    expected = [pct(losses_from_the_high(later[column]).min(), 1) for column in ("strategy", "market")]
    assert cells["Maximum drawdown"] == (expected[0], f"MSCI World {expected[1]}")
    assert expected[1] == "−28.8%"                                 # −20.9% if the first month were left out
    assert cells["Longest time below a high"] == (f"{longest_spell_below_a_high(later['strategy'])} months",
                                                  f"MSCI World {longest_spell_below_a_high(later['market'])} months")


def test_stress_table_row_by_row(tables):
    page = open_page("Risk")
    rows = [row for row in table_under(page, "Stress periods")[1:] if len(row) > 1]
    assert len(rows) == len(tables["stress"]) == 8
    gaps = []
    for row, reference in zip(rows, tables["stress"].values()):
        assert f"· {reference['Monate']:.0f} months" in row[0]
        assert row[1:4] == [pct(reference[name], 1) for name in ("Strategie", "100 % Aktien", "Statisch 75/25")]
        assert row[4] == ex.points(reference["Strategie minus 100 % Aktien (pp)"] / 100, 1)
        assert row[5] == pct(reference["Ø Aktienquote Strategie"], 0)
        gaps.append(reference["Strategie minus 100 % Aktien (pp)"])
    crises, recoveries = np.mean(gaps[:6]), np.mean(gaps[6:])
    assert (f"In the 6 stress periods the strategy was on average {crises:.1f} pp ahead of MSCI World; in the "
            f"2 recoveries it was {abs(recoveries):.1f} pp behind.") in text(page)


# ------------------------------------------------------------------ Portfolio & rule

def test_life_stage_table(tables):
    rows = table_under(open_page("Portfolio & rule"), "The strategy at three life stages")[1:]
    stages = (("Up to 50", "Filter, Basis 100 % (bis Alter 50)", "T100", "100%"),
              ("At 60", "Filter, Basis 90 % (Alter 60)", "T90", "90%"),
              ("From 65", "Filter, Basis 80 % (ab Alter 65)", "T80", "80%"))
    for row, (label, name, block, base) in zip(rows, stages):
        risk = tables["risk"][name]
        assert row[:3] == [label, base, pct(tables["shares"][block], 0)]
        assert row[4] == pct(risk["Vola p.a."]) and row[6] == pct(risk["Max. Verlust vom Höchststand"], 1)
        assert row[7] == pct(risk["Schlechtestes 12-Monats-Ergebnis"], 1)
        assert row[8] == f"{risk['Risikoklasse (SRRI-Näherung)']:.0f}"
    assert rows[0][3] == pct(tables["measures"][CHOSEN]["CAGR"]) and rows[0][5] == num(tables["measures"][CHOSEN]["Sharpe"])
    assert rows[3][0] == "Static 75/25 mix" and rows[3][3] == pct(tables["measures"]["Statisch 75/25"]["CAGR"])
    assert rows[4][0] == "100% MSCI World" and rows[4][2] == "100%"


def test_current_position(notebook, monthly):
    level = (1 + notebook["equity"].dropna()).cumprod()
    above = level.iloc[-1] > level.iloc[-10:].mean()
    held = monthly["equity_share_100"].iloc[-1]
    whole = plain(text(open_page("Portfolio & rule")))
    assert above and round(held, 2) == 1.0
    assert ("End of October 2026: the index is above its 10-month average, so the target for the next month is "
            "100% equities. Held in October: 100% equities, 0% Bund 10Y, 0% euro 2Y, 0% gold.") in whole


def test_building_block_table(monthly):
    rows = table_under(open_page("Portfolio & rule"), "The four building blocks")[1:]
    weights_up = ["100%", "0%", "0%", "0%"]
    weights_down = ["50%", "25%", "20%", "5%"]                    # half in equities, the rest 50 / 40 / 10
    for row, column, up, down in zip(rows, ("market", "bund_10y", "euro_2y", "gold"), weights_up, weights_down):
        returns = monthly[column]
        assert row[1:3] == [up, down]
        assert row[3] == pct(growth_a_year(returns), 1) and row[4] == pct(returns.std() * np.sqrt(12), 1)
        expected = "–" if column == "market" else num(np.corrcoef(returns, monthly["market"])[0, 1])
        assert row[5] == expected
        assert row[6] == pct(float(np.prod(1 + returns.loc["2022-01-31":"2022-12-31"]) - 1), 1)
    assert rows[0][0].startswith("Global equities") and rows[3][0].startswith("Gold")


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

    history = table_under(page, "How it went")[1:]
    for row, name in zip(history, ("Strategie (Lebenszyklus)", "100 % Aktien", "Statisch 75/25")):
        reference = tables["historical_plan"][f"B: Staffel 200-500 €|{name}"]
        lowest = reference["Tiefster Stand Wert/Einzahlungen"]
        assert row[1:] == [eur(reference["Endwert nominal (T€)"] * 1e3), pct(reference["IRR p. a."], 1),
                           f"{pct(1 - lowest, 0)} below" if lowest < 1 else "never below"], name


# ------------------------------------------------------------------ Robustness & costs

def test_robustness_cells(tables, monthly):
    cells = small_cells(open_page("Robustness & costs"))
    assert cells["Trades"] == ("31", "33 counted from January 2006")
    assert cells["Turnover p.a."] == ("140%", f"{pct(tables['trading']['Umsatz p.a.'], 0)} counted from January 2006")
    assert cells["Trading cost p.a."][0] == pct(tables["costs"]["10 bp"]["Kosten p.a. (CAGR-Verlust gegen 0 bp)"])
    assert cells["Breakeven vs MSCI World"][0] == "32 bps"
    assert cells["Fund costs p.a."][0] == pct(tables["fees"]["T100"])
    assert cells["Trend down"][0] == pct(tables["costs"]["10 bp"]["Risk-off-Anteil"], 0)
    assert float(monthly["equity_share_100"].lt(0.75).mean()) == pytest.approx(0.22, abs=0.02)   # cut in about 22%


def test_parameter_grid_cell_by_cell(tables):
    page = open_page("Robustness & costs")
    market = tables["measures"][MARKET]
    for title, key in (("Compound growth a year", "CAGR"), ("Maximum drawdown", "MaxDD")):
        header, *rows = table_under(page, title)
        assert header == ["Filter length", "Cut to 0%", "Cut to 50%", "Filter off"]
        for row, months in zip(rows, (6, 8, 10, 12)):
            cut_to_zero = tables["grid"][f"SMA {months} M, Faktor 0, Basis 100%"][key]
            halved = tables["grid"][f"SMA {months} M, Faktor 0.5, Basis 100%"][key]
            assert row == [f"{months} months", pct(cut_to_zero, 1), pct(halved, 1), pct(market[key], 1)], (title, months)


def test_cost_lag_and_halves_tables(tables):
    page = open_page("Robustness & costs")
    costs = table_under(page, "Higher trading costs")[1:]
    free = tables["costs"]["0 bp"]["CAGR"]
    for row, bps in zip(costs, (0, 10, 25, 50)):
        reference = tables["costs"][f"{bps} bp"]
        assert row == [f"{bps} bps", pct(reference["CAGR"]), ex.points(reference["CAGR"] - free), num(reference["Sharpe"])]

    lags = table_under(page, "Does the backtest look ahead?")[1:]
    for row, reference in zip(lags, tables["lag"].values()):
        assert row[1:] == [pct(reference["CAGR"]), pct(reference["MaxDD"], 1), num(reference["Sharpe"])]

    halves = [row for row in table_under(page, "Does it hold in both halves of the period?")[1:] if len(row) > 1]
    names = ("Gewählte Strategie (10 M, 0,5, 100 %)", "Statisch 75/25", "100 % MSCI World TR*")
    for half, rows in (("1. Hälfte", halves[:3]), ("2. Hälfte", halves[3:])):
        for row, name in zip(rows, names):
            reference = tables["halves"][f"{half}|{name}"]
            assert row[1:] == [pct(reference["CAGR"]), pct(reference["Vola"]), num(reference["Sharpe"]),
                               pct(reference["MaxDD"], 1)], (half, name)


# ------------------------------------------------------------------ the top of the page

def test_money_sentence_and_chart_legend(monthly):
    page = open_page()
    whole = text(page)
    ends = {column: 10_000 * float(np.prod(1 + monthly[column])) for column in ("strategy", "static", "market")}
    assert f"10,000 € invested once at the end of September 2006 grew to <b>{eur(ends['strategy'])}</b> by October 2026" in whole
    assert f"grew to {eur(ends['static'])} in the 75/25 mix" in whole
    assert f"grew to {eur(ends['market'])} in MSCI World" in whole
    assert f"average <b>{pct(monthly['equity_share_100'].mean(), 0)}</b>" in whole
    assert 'class="kf-v">' in key_figures(page)
