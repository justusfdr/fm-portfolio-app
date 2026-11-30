"""The app against the group's notebook.

notebook_reference/ holds the notebook's monthly returns and result tables (written by
export_cell.py at the end of the notebook). These tests check that the app's data layer and
engine reproduce them, so the app and the notebook show the same numbers.
"""

import numpy as np
import pandas as pd
import pytest

import backtest as bt
import data
import strategy

EXACT = dict(rel=1e-12, abs=1e-14)
STRATEGY, STATIC, MARKET = "Gewählte Strategie (Filter, Basis 100 %)", "Statisch 75/25", "Benchmark: 100 % MSCI World TR*"
MEASURES = {"Average return": "Ø Rendite p.a.", "Compound growth": "CAGR", "Volatility": "Vola p.a.",
            "Sharpe ratio": "Sharpe", "Maximum drawdown": "MaxDD", "Worst 12 months": "Worst 12M"}
RELATIVE = {"Alpha": "Alpha p.a.", "Beta": "Beta (nicht annualisiert)", "Tracking error": "Tracking Error",
            "Information ratio": "Information Ratio"}


@pytest.fixture(scope="module")
def scenario(returns):
    return bt.evaluate_scenario(returns)


def test_sample_is_the_notebooks(tables, scenario):
    sample = tables["sample"]
    assert strategy.SIMULATION_START == sample["simulation_start"]
    assert f"{scenario['run'].index[0]:%Y-%m-%d}" == sample["first_month"]
    assert f"{scenario['run'].index[-1]:%Y-%m-%d}" == sample["last_month"]
    assert len(scenario["run"]) == sample["months"] == 241


def test_prospectus_settings_are_the_notebooks(tables):
    rule = tables["rule"]
    assert (rule["base"], rule["risk_off"], rule["band"], rule["trend_months"]) == \
        (strategy.GLIDE_PATH[0][1], strategy.RISK_OFF_FACTOR, strategy.TOLERANCE_BAND, strategy.TREND_MONTHS)
    assert rule["cost"] == strategy.COST_BPS / 1e4
    assert [age for age, _ in tables["glide_path"]] == [age for age, _ in strategy.GLIDE_PATH]
    assert [name for _, name in tables["glide_path"]] == ["T100", "T90", "T80"]
    assert [bt.block_name(base) for _, base in strategy.GLIDE_PATH] == ["rule_100", "rule_90", "rule_80"]


def test_data_layer_reproduces_the_notebooks_monthly_returns(returns, notebook):
    """Same sources, same adjustments: every monthly euro return equals the notebook's."""
    for column in data.RETURN_COLUMNS:
        theirs = notebook[column].dropna()
        mine = returns[column].reindex(theirs.index)
        assert mine.to_numpy() == pytest.approx(theirs.to_numpy(), **EXACT), column
    assert returns["equity"].first_valid_index() == notebook["equity"].first_valid_index()


@pytest.mark.parametrize("base, column", [(1.0, "rule_100"), (0.9, "rule_90"), (0.8, "rule_80")])
def test_engine_reproduces_the_rule_month_by_month(returns, notebook, base, column):
    run = bt.window(bt.run_rule(returns, base=base), strategy.FIRST_MONTH, strategy.LAST_MONTH)
    theirs = notebook[column].dropna()
    assert len(run) == len(theirs) == 241
    assert run["net"].to_numpy() == pytest.approx(theirs.to_numpy(), **EXACT)


def test_engine_reproduces_the_equity_share(returns, notebook):
    run = bt.run_rule(returns)
    theirs = notebook["equity_share_100"].dropna()
    assert run.index.equals(theirs.index)
    assert run["equity_share"].to_numpy() == pytest.approx(theirs.to_numpy(), **EXACT)


def test_engine_reproduces_the_static_mix(returns, notebook):
    run = bt.window(bt.run_static(returns), strategy.FIRST_MONTH, strategy.LAST_MONTH)
    assert run["net"].to_numpy() == pytest.approx(notebook["static"].dropna().to_numpy(), **EXACT)


def test_engine_alone_reproduces_the_rule_from_the_notebooks_returns(notebook):
    """Independent of the app's data: the notebook's returns in, the notebook's results out."""
    run = bt.window(bt.run_rule(notebook), strategy.FIRST_MONTH, strategy.LAST_MONTH)
    assert run["net"].to_numpy() == pytest.approx(notebook["rule_100"].dropna().to_numpy(), **EXACT)


def test_required_measures_match_the_notebook(tables, scenario):
    for portfolio, name in (("strategy", STRATEGY), ("static", STATIC), ("market", MARKET)):
        for mine, theirs in MEASURES.items():
            assert scenario["metrics"][portfolio][mine] == pytest.approx(tables["measures"][name][theirs], **EXACT)
    for portfolio, name in (("strategy", STRATEGY), ("static", STATIC)):      # alpha, beta, IR against MSCI World
        for mine, theirs in RELATIVE.items():
            assert scenario["relative"]["market"][portfolio][mine] == \
                pytest.approx(tables["measures"][name][theirs], rel=1e-9, abs=1e-12)


def test_alpha_regressions_match_the_notebook(tables, scenario):
    for benchmark, name in (("market", "gegen 100 % MSCI World"), ("static", "gegen statisch 75/25")):
        mine, theirs = scenario["relative"][benchmark]["strategy"], tables["alpha"][name]
        assert mine["Alpha"] == pytest.approx(theirs["Alpha p.a."], rel=1e-9)
        assert mine["Beta"] == pytest.approx(theirs["Beta"], rel=1e-9)
        assert mine["Alpha t-statistic"] == pytest.approx(theirs["t (Newey-West)"], rel=1e-9)
        assert mine["Alpha p-value"] == pytest.approx(theirs["p-Wert (zweiseitig)"], rel=1e-7)
        assert mine["Active return"] == pytest.approx(theirs["Aktive Rendite p.a."], rel=1e-9, abs=1e-12)


def test_trades_and_turnover_match_the_notebook(tables, scenario):
    """The notebook counts from the start of the simulation (January 2006), the page from the first month shown."""
    assert scenario["simulation"]["trades"] == tables["trading"]["Umschichtungen"] == 33
    assert scenario["simulation"]["turnover_per_year"] == pytest.approx(tables["trading"]["Umsatz p.a."], **EXACT)
    assert scenario["trading"]["trades"] == 31
    assert scenario["trading"]["average_equity_share"] == pytest.approx(tables["shares"]["T100"], **EXACT)
    risk_off = tables["grid"]["SMA 10 M, Faktor 0.5, Basis 100%"]["Risk-off-Anteil"]
    assert scenario["trading"]["share_of_months_trend_down"] == pytest.approx(risk_off, **EXACT)


def test_parameter_grid_matches_the_notebook(returns, tables):
    grid = bt.parameter_grid(returns, base=1.0, band=0.05, cost_bps=10, months_list=[6, 8, 10, 12],
                             risk_off_list=[0.5, 0.0], first_month=strategy.FIRST_MONTH, last_month=strategy.LAST_MONTH)
    for (months, risk_off), mine in grid.iterrows():
        theirs = tables["grid"][f"SMA {months} M, Faktor {risk_off:g}, Basis 100%"]
        for a, b in (("Compound growth", "CAGR"), ("Volatility", "Vola"), ("Sharpe ratio", "Sharpe"),
                     ("Maximum drawdown", "MaxDD"), ("Average equity share", "Ø Aktienquote")):
            assert mine[a] == pytest.approx(theirs[b], **EXACT)


def test_cost_and_lag_variations_match_the_notebook(returns, tables):
    sample = dict(first_month=strategy.FIRST_MONTH, last_month=strategy.LAST_MONTH)
    costs = bt.variation(returns, "cost_bps", [0, 10, 25, 50], base=1.0, **sample)
    for bps, mine in costs.iterrows():
        assert mine["Compound growth"] == pytest.approx(tables["costs"][f"{bps} bp"]["CAGR"], **EXACT)
    lags = bt.variation(returns, "lag", [0, 1, 2], base=1.0, **sample)
    names = {0: "Lag 0 (Look-ahead, nicht umsetzbar)", 1: "Lag 1 (gewählt: Signal vom Vormonatsende)",
             2: "Lag 2 (Signal zwei Monate alt)"}
    for lag, mine in lags.iterrows():
        assert mine["Compound growth"] == pytest.approx(tables["lag"][names[lag]]["CAGR"], **EXACT)
        assert mine["Maximum drawdown"] == pytest.approx(tables["lag"][names[lag]]["MaxDD"], **EXACT)
    cost_a_year = costs.loc[0, "Compound growth"] - costs.loc[10, "Compound growth"]
    assert cost_a_year == pytest.approx(tables["costs"]["10 bp"]["Kosten p.a. (CAGR-Verlust gegen 0 bp)"], **EXACT)


def test_stress_periods_match_the_notebook(tables, scenario):
    names = {"Financial crisis 2008": "Finanzkrise 2008 (Jan-Dez)", "Euro crisis 2011": "Euro-Krise 2011 (Jul-Sep)",
             "Sell-off 2015/16": "Kursrutsch 2015/16 (Aug 2015-Feb 2016)", "COVID crash 2020": "Corona 2020 (Feb-Mar)",
             "Rate and inflation shock 2022": "Zins- und Inflationsschock 2022 (Jan-Dez)",
             "Tariff shock 2025": "Zollschock 2025 (Feb-Apr)", "Recovery 2009": "Erholung 2009 (Mar-Dez)",
             "Recovery 2020": "Erholung 2020 (Apr-Dez)"}
    table = bt.stress_table(scenario["series"], scenario["run"]["equity_share"],
                            {**strategy.STRESS_PERIODS, **strategy.RECOVERY_PERIODS})
    assert list(table.index) == list(names)
    for mine, theirs in names.items():
        row, reference = table.loc[mine], tables["stress"][theirs]
        assert row["strategy"] == pytest.approx(reference["Strategie"], **EXACT)
        assert row["market"] == pytest.approx(reference["100 % Aktien"], **EXACT)
        assert row["static"] == pytest.approx(reference["Statisch 75/25"], **EXACT)
        assert row["equity_share"] == pytest.approx(reference["Ø Aktienquote Strategie"], **EXACT)
        assert row["months"] == reference["Monate"]


def test_two_halves_match_the_notebook(tables, scenario):
    halves = bt.two_halves(scenario["series"], scenario["rf"])
    names = {"strategy": "Gewählte Strategie (10 M, 0,5, 100 %)", "static": "Statisch 75/25",
             "market": "100 % MSCI World TR*"}
    for mine, theirs in (("First half", "1. Hälfte"), ("Second half", "2. Hälfte")):
        for portfolio, name in names.items():
            row, reference = halves.loc[(mine, portfolio)], tables["halves"][f"{theirs}|{name}"]
            assert row["Compound growth"] == pytest.approx(reference["CAGR"], **EXACT)
            assert row["Volatility"] == pytest.approx(reference["Vola"], **EXACT)
            assert row["Sharpe ratio"] == pytest.approx(reference["Sharpe"], **EXACT)
            assert row["Maximum drawdown"] == pytest.approx(reference["MaxDD"], **EXACT)
    assert len(scenario["series"].loc[:halves.loc[("First half", "strategy"), "last"]]) == 121


def test_life_stages_match_the_notebook(returns, tables, blocks):
    names = {"rule_100": "T100", "rule_90": "T90", "rule_80": "T80", "equity": "100 % Aktien",
             "static": "Statisch 75/25"}
    assert list(blocks.returns.columns) == list(names) and len(blocks.returns) == 241
    for mine, theirs in names.items():
        assert blocks.shares[mine] == pytest.approx(tables["shares"][theirs], **EXACT)
        assert blocks.fees[mine] == pytest.approx(tables["fees"][theirs], **EXACT)
    risk = {"rule_100": "Filter, Basis 100 % (bis Alter 50)", "rule_90": "Filter, Basis 90 % (Alter 60)",
            "rule_80": "Filter, Basis 80 % (ab Alter 65)", "equity": "100 % MSCI World", "static": "Statisch 75/25"}
    rf = returns["risk_free"]
    for mine, theirs in risk.items():
        stats = bt.performance(blocks.returns[mine], rf)
        reference = tables["risk"][theirs]
        assert stats["Volatility"] == pytest.approx(reference["Vola p.a."], **EXACT)
        assert bt.risk_class(stats["Volatility"]) == reference["Risikoklasse (SRRI-Näherung)"]
        assert stats["Maximum drawdown"] == pytest.approx(reference["Max. Verlust vom Höchststand"], **EXACT)
        assert stats["Worst 12 months"] == pytest.approx(reference["Schlechtestes 12-Monats-Ergebnis"], **EXACT)
        assert bt.period_return(blocks.returns[mine], "2022-01", "2022-12") == \
            pytest.approx(reference["Ergebnis 2022"], **EXACT)


def test_bond_return_assumption_matches_the_notebook(tables, curve):
    assert curve["date"] == tables["curve_date"] == strategy.CURVE_DATE
    assert data.expected_bond_return(curve) == pytest.approx(tables["bond_return"], **EXACT)


def test_building_block_statistics_match_the_notebooks_table(returns, tables):
    """The notebook's table of the defensive building blocks covers May 2009 to October 2026.

    Over the same months the app's formulas give the same correlation with equities, volatility,
    compound growth and return in 2022.
    """
    first, last = tables["blocks_sample"]["first_month"][:7], tables["blocks_sample"]["last_month"][:7]
    assert (first, last, tables["blocks_sample"]["months"]) == ("2009-05", "2026-10", 210)
    sample = bt.window(returns, first, last)
    stats = bt.block_statistics(sample)
    for block, name in (("bund_10y", "Bund 10Y"), ("euro_2y", "DE 2Y"), ("gold", "Gold")):
        reference = tables["blocks"][name]
        assert stats.loc[block, "Correlation with equities"] == pytest.approx(reference["Korrelation gesamt"], **EXACT)
        assert stats.loc[block, "Volatility"] == pytest.approx(reference["Vola p. a."], **EXACT)
        assert stats.loc[block, "Compound growth"] == pytest.approx(reference["CAGR"], **EXACT)
        assert bt.period_return(sample[block], "2022-01", "2022-12") == pytest.approx(reference["2022 kumuliert"], **EXACT)
    assert stats.loc["equity", "Correlation with equities"] == pytest.approx(1.0)


def test_the_mix_with_the_same_equity_share_matches_the_notebooks_printed_line(scenario):
    """Section 5 of the notebook prints the static 89/11 mix; the export cell does not hold it, so the
    printed figures are written out here: "Static 89%/11%: CAGR 8.7%, volatility 12.1%, max drawdown -43.4%"
    and "active return +0.7% p.a., tracking error 4.2%, information ratio 0.17, drawdown 18.4 pp smaller"."""
    assert scenario["matched_share"] == 0.89
    mix, against = scenario["metrics"]["matched"], scenario["relative"]["matched"]["strategy"]
    assert f"{mix['Compound growth']:.1%}" == "8.7%" and f"{mix['Volatility']:.1%}" == "12.1%"
    assert mix["Maximum drawdown"] == pytest.approx(-0.4345, abs=6e-4)             # printed as -43.4%
    assert f"{against['Active return']:+.1%}" == "+0.7%" and f"{against['Tracking error']:.1%}" == "4.2%"
    assert f"{against['Information ratio']:.2f}" == "0.17"
    gain = (scenario["metrics"]["strategy"]["Maximum drawdown"] - mix["Maximum drawdown"]) * 100
    assert f"{gain:.1f}" == "18.4"
