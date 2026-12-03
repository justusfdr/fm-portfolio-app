"""Every figure of the fund's rule on the page, read from its own cell and checked against an independent value.

The expected values come from the notebook's exported tables, or are worked out here with plain
numpy and pandas from the notebook's monthly returns. None of them is calculated with the app's
own functions, so a wrong formula or a figure in the wrong cell is noticed.
"""

import re

import numpy as np
import pandas as pd
import pytest

import explain as ex
from pagetools import block, chart_lines, open_page, plain, small_cells, table_under, text

pytestmark = pytest.mark.usefixtures("offline")
CHOSEN = "Gewählte Strategie (Filter, Basis 100 %)"
MARKET = "Benchmark: 100 % MSCI World TR*"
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
    assert f"<b>{eur(round(pension))}</b> a month until" in text(page) and round(pension) == 1495   # as in Table 6


# ------------------------------------------------------------------ Fund data

def test_the_characteristics_table_row_by_row(tables):
    """Fund and MSCI World side by side, as the notebook's tables print them."""
    rows = {row[0]: row[1:] for row in table_under(open_page("Fund data"), "Fund characteristics")[1:]}
    own, market = tables["measures"][CHOSEN], tables["measures"][MARKET]
    alpha = tables["alpha"]["gegen 100 % MSCI World"]
    assert rows["Return a year"][:2] == [pct(own["CAGR"], 1), pct(market["CAGR"], 1)] == ["9.6%", "9.1%"]
    assert rows["Maximum drawdown"][:2] == [pct(own["MaxDD"], 1), pct(market["MaxDD"], 1)] == ["−25.1%", "−49.1%"]
    assert rows["Volatility"][:2] == [pct(own["Vola p.a."], 1), pct(market["Vola p.a."], 1)] == ["10.7%", "13.6%"]
    assert rows["Sharpe ratio"][:2] == [num(own["Sharpe"]), num(market["Sharpe"])] == ["0.81", "0.62"]
    assert rows["Beta"] == [num(alpha["Beta"]), "1.00",
                            f"when the market moves 1%, the fund has moved about {num(alpha['Beta'])}% on average"]
    assert rows["Beta"][0] == "0.73"
    assert rows["Alpha a year"][:2] == [pct(alpha["Alpha p.a."], 1, sign=True), "–"] and rows["Alpha a year"][0] == "+2.4%"
    assert rows["Alpha a year"][2].startswith("a market-like return earned with less market exposure")
    assert rows["Alpha a year"][2].endswith("Historical, against MSCI World. Not a statistically reliable excess return.")
    assert rows["Worst 12 months"][:2] == [pct(own["Worst 12M"], 1), pct(market["Worst 12M"], 1)] == ["−17.9%", "−38.3%"]
    assert list(rows) == ["Return a year", "Maximum drawdown", "Volatility", "Sharpe ratio", "Beta", "Alpha a year",
                          "Worst 12 months"]
    for gone in ("Information ratio", "Tracking error", "bootstrap"):
        assert gone not in plain(text(open_page("Fund data")))


def test_the_characteristics_from_the_monthly_returns(monthly):
    """The same figures worked out here with plain numpy from the notebook's monthly returns."""
    rows = {row[0]: row[1:3] for row in table_under(open_page("Fund data"), "Fund characteristics")[1:]}
    for column, index in (("strategy", 0), ("market", 1)):
        r = monthly[column]
        assert rows["Return a year"][index] == pct(growth_a_year(r), 1)
        assert rows["Maximum drawdown"][index] == pct(losses_from_the_high(r).min(), 1)
        assert rows["Volatility"][index] == pct(r.std() * np.sqrt(12), 1)
        assert rows["Worst 12 months"][index] == pct(worst_twelve_months(r), 1)
        excess = r - monthly["risk_free"]
        assert rows["Sharpe ratio"][index] == num(excess.mean() * 12 / (r.std() * np.sqrt(12)))
    x, y = monthly["market"] - monthly["risk_free"], monthly["strategy"] - monthly["risk_free"]
    slope, intercept = np.polyfit(x, y, 1)
    assert rows["Beta"][0] == num(slope) and rows["Alpha a year"][0] == pct(intercept * 12, 1, sign=True)


def risk_class(volatility: float) -> int:
    """The bands of the EU risk indicator, written out again: below 0.5% 1, 2% 2, 5% 3, 10% 4, 15% 5, 25% 6, else 7."""
    return 1 + sum(volatility >= limit for limit in (0.005, 0.02, 0.05, 0.10, 0.15, 0.25))


def test_the_risk_class_follows_the_volatility_of_the_rule(returns, tables):
    import backtest as bt

    own = bt.evaluate_scenario(returns)["metrics"]["strategy"]["Volatility"]
    at_60 = bt.evaluate_scenario(returns, base=0.9)["metrics"]["strategy"]["Volatility"]
    assert (round(own, 4), round(at_60, 4)) == (0.1065, 0.0970)
    assert (risk_class(own), risk_class(at_60)) == (5, 4)
    assert tables["risk"]["Filter, Basis 100 % (bis Alter 50)"]["Risikoklasse (SRRI-Näherung)"] == 5
    facts = {row[0]: row[1] for row in re.findall(r"<span>(.*?)</span><b>(.*?)</b>", block(open_page("Fund data"),
                                                                                           'class="facts"'))}
    assert plain(facts["Risk class"]).startswith("5 of 7, 4 from around age 60")
    for volatility, expected in ((0.0049, 1), (0.005, 2), (0.0199, 2), (0.02, 3), (0.0499, 3), (0.05, 4), (0.0999, 4),
                                 (0.10, 5), (0.1499, 5), (0.15, 6), (0.2499, 6), (0.25, 7), (0.5, 7)):
        assert bt.risk_class(volatility) == risk_class(volatility) == expected, volatility


def test_the_risk_class_has_one_number_if_both_rules_agree(monkeypatch):
    import backtest as bt

    monkeypatch.setattr(bt, "risk_class", lambda volatility: 5)
    facts = block(open_page("Fund data"), 'class="facts"')
    assert "<b>5 of 7<span" in facts


def test_the_key_facts(returns):
    page = open_page("Fund data")
    facts = {row[0]: plain(row[1]) for row in re.findall(r"<span>(.*?)</span><b>(.*?)</b>", block(page, 'class="facts"'))}
    assert list(facts) == ["Asset class", "Invests in", "Benchmark", "Currency", "Risk class",
                           "Ongoing costs", "Distributions", "Target group", "Backtest period"]
    assert facts["Asset class"] == "Multi-asset, equity-led"
    assert facts["Invests in"] == ("iShares Core MSCI World UCITS ETF (IE00B4L5Y983); German 10-year and euro-area "
                                   "AAA 2-year government bonds, held directly; iShares Physical Gold ETC "
                                   "(IE00B4ND3602)")                                # the ISINs of the prospectus's Table 3
    assert facts["Benchmark"] == "MSCI World (in euro)"
    assert facts["Currency"] == "Euro; the equity ETF and gold carry unhedged exchange-rate exposure"
    assert facts["Ongoing costs"] == "About 0.18% a year at the average allocation; a fund management fee is not included"
    assert facts["Distributions"] == "None: bond coupons and ETF dividends are reinvested"
    assert facts["Target group"] == ("Savers from their mid-twenties in Germany who put money aside every month for "
                                     "retirement")
    assert facts["Backtest period"] == "Oct 2006 to Oct 2026"
    assert ('data-tip="SRRI class, an approximation: the official method uses five years of weekly data, this one '
            'twenty years of monthly data."') in block(page, 'class="facts"')


def test_the_performance_chart_starts_at_100(monthly):
    page = open_page("Fund data")
    lines = chart_lines(page)
    assert len(lines) == 242 and lines.iloc[0].tolist() == [100.0, 100.0]       # September 2006 and 241 returns
    assert lines.index[0] == pd.Timestamp("2006-09-30") and lines.index[-1] == pd.Timestamp("2026-10-31")
    assert lines["s0"].iloc[-1] == pytest.approx(100 * np.prod(1 + monthly["strategy"]))
    assert lines["s1"].iloc[-1] == pytest.approx(100 * np.prod(1 + monthly["market"]))
    assert "Fund 630 MSCI World 574" in plain(block(page, 'class="legend"'))


def test_a_chosen_period_starts_at_100_at_the_month_end_before(monthly):
    page = open_page("Fund data", perf_from_year=2010, perf_from_month="Mar", perf_to_year=2020, perf_to_month="Jun")
    lines = chart_lines(page)
    assert lines.index[0] == pd.Timestamp("2010-02-28") and lines.index[-1] == pd.Timestamp("2020-06-30")
    assert lines.iloc[0].tolist() == [100.0, 100.0]
    window = monthly.loc["2010-03-31":"2020-06-30"]
    assert lines["s0"].iloc[-1] == pytest.approx(100 * np.prod(1 + window["strategy"]))
    assert lines["s1"].iloc[-1] == pytest.approx(100 * np.prod(1 + window["market"]))
    assert "Choose a start and an end" not in text(page)


@pytest.mark.parametrize("choice", [
    dict(perf_from_year=2020, perf_to_year=2020, perf_from_month="Jan", perf_to_month="Dec"),      # 11 months apart
    dict(perf_from_year=2022, perf_to_year=2021),                                                  # end before start
    dict(perf_from_year=2006, perf_from_month="Jan"),                                              # before the data
    dict(perf_to_year=2026, perf_to_month="Dec")])                                                 # after the data
def test_an_unusable_period_shows_a_hint_and_the_whole_period(choice):
    page = open_page("Fund data", **choice)
    assert not page.exception and "Choose a start and an end at least 12 months apart" in text(page)
    assert len(chart_lines(page)) == 242


def test_twelve_months_apart_is_enough(monthly):
    page = open_page("Fund data", perf_from_year=2020, perf_to_year=2021, perf_from_month="Jan", perf_to_month="Jan")
    assert "Choose a start and an end" not in text(page) and len(chart_lines(page)) == 14


def test_the_biggest_falls_are_the_loss_from_the_highest_value_so_far(monthly):
    page = open_page("Fund data", perf_view="Biggest falls", perf_from_year=2007, perf_from_month="Jan",
                     perf_to_year=2012, perf_to_month="Dec")
    lines = chart_lines(page)
    for column, key in (("strategy", "s0"), ("market", "s1")):
        expected = losses_from_the_high(monthly.loc["2007-01-31":"2012-12-31", column])
        assert lines[key].iloc[1:].to_numpy() == pytest.approx(expected.to_numpy())
        assert lines[key].iloc[0] == 0.0
    whole = open_page("Fund data", perf_view="Biggest falls")
    assert chart_lines(whole)["s0"].min() == pytest.approx(losses_from_the_high(monthly["strategy"]).min())
    assert "Fund −25.1% MSCI World −49.1%" in plain(block(whole, 'class="legend"'))
