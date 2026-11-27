"""The PDF factsheet: it builds for any scenario, stays within two pages and prints the page's figures.

Expected strings are formatted with explain.py, the formatter the page uses, from the results of the
same engine functions. A few prospectus figures are also written out, and one test reads the page itself
and checks that the factsheet prints the same settings, sentences and key figures.
"""

import datetime as dt
import io
from html import escape

import pandas as pd
import pytest
from pypdf import PdfReader

import backtest as bt
import data
import explain as ex
import factsheet as fs
import plan
import strategy
from pagetools import open_page, text

MONTHS = [f"{m:%b %Y}" for m in pd.period_range(strategy.FIRST_MONTH, strategy.LAST_MONTH, freq="M")]
PROSPECTUS = {"stage": "build", "months": strategy.TREND_MONTHS, "keep": round(strategy.RISK_OFF_FACTOR * 100),
              "band": round(strategy.TOLERANCE_BAND * 100), "cost": strategy.COST_BPS,
              "period": (MONTHS[0], MONTHS[-1]), "benchmark": strategy.BENCHMARK,
              "at60": round(strategy.GLIDE_PATH[1][1] * 100), "at65": round(strategy.GLIDE_PATH[2][1] * 100)}
CHANGED = {
    "from 65": {"stage": "retired"},
    "filter off": {"keep": 100},
    "short period, other benchmark, higher cost": {"period": ("Oct 2023", "Oct 2026"), "benchmark": "static",
                                                   "cost": 25},
    "glide path": {"stage": "sixty", "at60": 70},
}
DAY = dt.date(2026, 11, 27)


def scenario_inputs(settings: dict) -> dict:
    """The arguments of backtest.evaluate_scenario for a set of page settings (as app.scenario_inputs)."""
    base = fs.glide_path(settings)[list(fs.STAGES).index(settings["stage"])][1]
    first, last = (str(pd.Period(label, "M")) for label in settings["period"])
    return dict(base=base, first_month=first, last_month=last, months=settings["months"],
                risk_off=settings["keep"] / 100, band=settings["band"] / 100, cost_bps=settings["cost"])


def savings_plan(returns, curve, settings: dict) -> fs.SavingsPlan:
    """Plan B with the cautious assumption, as the Savings plan tab opens."""
    path = fs.glide_path(settings)
    rule = {k: v for k, v in scenario_inputs(settings).items() if k in ("months", "risk_off", "band", "cost_bps")}
    blocks = bt.life_stage_blocks(returns, glide_path=path, **rule)
    paid = plan.contributions(12 * (strategy.RETIREMENT_AGE - strategy.PLAN_START_AGE), strategy.PLAN_START_AGE,
                              strategy.PLANS[strategy.PLAN])
    results = {variant: plan.simulate_plan(blocks.returns, blocks.shares, blocks.fees, paid=paid, variant=variant,
                                           kind="cautious", bond_return=data.expected_bond_return(curve), glide_path=path)
               for variant in plan.VARIANTS}
    return fs.SavingsPlan(results, strategy.PLAN, strategy.PLAN_START_AGE, strategy.RETIREMENT_AGE,
                          strategy.END_AGE, strategy.SAFETY_LEVEL, schedule=ex.schedule_text(paid, 25))


def build(returns, settings: dict, savings=None, prospectus_scenario=None) -> bytes:
    return fs.build_factsheet(bt.evaluate_scenario(returns, **scenario_inputs(settings)), settings=settings,
                              prospectus=PROSPECTUS, prospectus_scenario=prospectus_scenario, savings_plan=savings,
                              generated=DAY)


def read(pdf: bytes) -> tuple[int, str]:
    """Number of pages and the text of the PDF with every run of white space as one space."""
    reader = PdfReader(io.BytesIO(pdf))
    return len(reader.pages), " ".join(" ".join(page.extract_text() for page in reader.pages).split())


def shown(value: str) -> str:
    """A string as the PDF prints it (tags removed, the minus sign as an en dash)."""
    return " ".join(fs.pdf_text(value).split())


@pytest.fixture(scope="module")
def prospectus_run(returns):
    return bt.evaluate_scenario(returns, **scenario_inputs(PROSPECTUS))


@pytest.fixture(scope="module")
def prospectus_pdf(returns, curve, prospectus_run) -> tuple[int, str]:
    return read(fs.build_factsheet(prospectus_run, settings=PROSPECTUS, prospectus=PROSPECTUS,
                                   prospectus_scenario=prospectus_run,
                                   savings_plan=savings_plan(returns, curve, PROSPECTUS), generated=DAY))


# ------------------------------------------------------------------ it builds

def test_prospectus_factsheet_is_a_valid_pdf_of_two_pages(prospectus_pdf):
    pages, content = prospectus_pdf
    assert pages <= 2
    assert content.startswith(strategy.NAME)
    for part in (strategy.TAGLINE, strategy.GROUP_NAME, strategy.COURSE, "Generated 27 November 2026",
                 "Prospectus settings", strategy.REPO_URL, "Page 1 of 2", "Page 2 of 2",
                 "past performance is not a reliable indicator", "Yahoo Finance", "FRED", "ECB"):
        assert part in content, part
    assert "Custom scenario" not in content


@pytest.mark.parametrize("name", list(CHANGED))
def test_changed_scenarios_build_and_are_labelled_custom(returns, prospectus_run, name):
    settings = {**PROSPECTUS, **CHANGED[name]}
    pdf = build(returns, settings, prospectus_scenario=prospectus_run)
    assert pdf.startswith(b"%PDF-")
    pages, content = read(pdf)
    assert pages <= 2
    changes = fs.changed_settings(settings, PROSPECTUS)
    assert f"Custom scenario · {ex.count(len(changes), 'change')}" in content
    for label, value, changed, was in fs.scenario_facts(settings, PROSPECTUS):
        assert shown(value) in content, label
        assert (shown(was) in content) == changed, label        # the prospectus value next to a changed one
    assert "Prospectus" in content                                   # the prospectus column of the key figures


def test_extreme_settings_and_no_savings_plan(returns):
    settings = {**PROSPECTUS, "months": 14, "keep": 0, "band": 0, "cost": 50, "at60": 50, "at65": 50,
                "stage": "retired", "period": ("Mar 2015", "Feb 2018"), "benchmark": "static"}
    pages, content = read(build(returns, settings))
    assert pages <= 2
    assert "Savings plan" not in content
    assert "Custom scenario" in content


# ------------------------------------------------------------------ it prints the page's figures

def test_key_figures_row_by_row(prospectus_pdf, prospectus_run):
    _, content = prospectus_pdf
    rows = fs.key_figure_rows(prospectus_run, "market", 10_000)
    for label, values, note in rows:
        assert shown(f"{label} {' '.join(values)}") in content, label
        assert shown(note) in content, label
    m, b = prospectus_run["metrics"]["strategy"], prospectus_run["metrics"]["market"]
    s, rel = prospectus_run["metrics"]["static"], prospectus_run["relative"]["market"]
    pct, num = ex.percent, ex.number
    expected = {   # strategy, MSCI World (chosen benchmark), 75/25 mix (against MSCI World)
        "Average return p.a.": [pct(m["Average return"]), pct(b["Average return"]), pct(s["Average return"])],
        "Volatility p.a.": [pct(m["Volatility"]), pct(b["Volatility"]), pct(s["Volatility"])],
        "Sharpe ratio": [num(m["Sharpe ratio"]), num(b["Sharpe ratio"]), num(s["Sharpe ratio"])],
        "Alpha p.a.": [pct(rel["strategy"]["Alpha"]), "–", pct(rel["static"]["Alpha"])],
        "Alpha t-statistic": [num(rel["strategy"]["Alpha t-statistic"]), "–",
                              num(rel["static"]["Alpha t-statistic"])],
        "Beta": [num(rel["strategy"]["Beta"]), "1.00", num(rel["static"]["Beta"])],
        "Information ratio": [num(rel["strategy"]["Information ratio"]), "–",
                              num(rel["static"]["Information ratio"])],
        "Tracking error p.a.": [pct(rel["strategy"]["Tracking error"]), "–", pct(rel["static"]["Tracking error"])],
        "Maximum drawdown": [pct(m["Maximum drawdown"]), pct(b["Maximum drawdown"]), pct(s["Maximum drawdown"])],
        "Worst 12 months": [pct(m["Worst 12 months"]), pct(b["Worst 12 months"]), pct(s["Worst 12 months"])],
        "Compound growth p.a.": [pct(m["Compound growth"]), pct(b["Compound growth"]), pct(s["Compound growth"])],
        "Growth of 10,000 €": [ex.euros(10_000 * r["Final value of 1"]) for r in (m, b, s)],
    }
    for label, values in expected.items():
        assert shown(f"{label} {' '.join(values)}") in content, label


def test_prospectus_figures_written_out(prospectus_pdf):
    """The figures the prospectus quotes, as the page prints them (the minus printed as an en dash)."""
    _, content = prospectus_pdf
    for row in ("Average return p.a. 9.83%", "Volatility p.a. 10.64%", "Sharpe ratio 0.82", "Alpha p.a. 2.32%",
                "Alpha t-statistic 2.11", "Beta 0.73", "Information ratio –0.01", "Maximum drawdown –25.04%",
                "Compound growth p.a. 9.67%", "Growth of 10,000 € 63,896 €"):
        assert row in content, row
    assert "About the same average yearly return as MSCI World, with smaller swings" in content
    assert "grew to 63,896 € by October 2026" in content
    assert "average 89% · trend down in 22% of the months · 31 trades" in content


def test_verdict_and_money_sentences(prospectus_pdf, prospectus_run):
    _, content = prospectus_pdf
    m, b = prospectus_run["metrics"]["strategy"], prospectus_run["metrics"]["market"]
    headline, detail = ex.verdict(m, b, "MSCI World")
    assert shown(headline) in content and shown(detail) in content


def test_savings_plan_summary(prospectus_pdf, returns, curve):
    _, content = prospectus_pdf
    mine = savings_plan(returns, curve, PROSPECTUS).results[plan.LIFECYCLE]
    assert f"Savings plan: {strategy.PLAN}" in content
    for value in (ex.euros(mine["paid_in"]), ex.euros(mine["wealth_low"]), ex.euros(mine["wealth_median"]),
                  ex.euros(mine["wealth_high"]), ex.percent(mine["probability_below_paid_in"], 1),
                  fs.lowest_point(mine["lowest_ratio_low"]), ex.percent(mine["safe_rate"], 1),
                  ex.euros(mine["pension_low"]), ex.euros(mine["pension_median"])):
        assert value in content, value
    # the row of the strategy in the table of four portfolios, with the notebook's lowest point (0.82)
    assert "Strategy with glide path 183,736 € 326,269 € 607,901 € 1.4% 18% below 5.4% 831 € 1,476 €" in content
    assert "186,000 €" in content


def test_lowest_point_reads_as_on_the_savings_plan_tab():
    assert fs.lowest_point(0.8227) == "18% below"
    assert fs.lowest_point(0.996) == "less than 1% below"
    assert fs.lowest_point(1.0) == "never below"
    assert fs.lowest_point(float("nan")) == "–"


def test_printable_text_keeps_the_euro_and_prints_the_minus_as_an_en_dash():
    assert fs.pdf_text(ex.percent(-0.2504)) == "–25.04%"
    assert fs.pdf_text(f"<b>{ex.euros(63_896)}</b>") == "63,896 €"
    assert fs.pdf_text("x · y – z").encode("cp1252")


@pytest.mark.usefixtures("offline")
@pytest.mark.parametrize("changes", [{}, {"stage": "retired", "benchmark": "static", "cost": 25}])
def test_factsheet_and_page_agree(returns, prospectus_run, changes):
    """Settings, sentences and key figures of the page appear in the factsheet in the same words."""
    settings = {**PROSPECTUS, **changes}
    page = text(open_page(**changes))
    _, content = read(build(returns, settings, prospectus_scenario=prospectus_run))
    for label, value, changed, was in fs.scenario_facts(settings, PROSPECTUS):
        assert escape(value) in page and shown(value) in content, label
        if changed:
            assert escape(was) in page and shown(was) in content, label
    run = bt.evaluate_scenario(returns, **scenario_inputs(settings))
    bench = settings["benchmark"]
    name = {"static": "the 75/25 mix", "market": "MSCI World"}[bench]
    headline, _ = ex.verdict(run["metrics"]["strategy"], run["metrics"][bench], name)
    assert escape(headline) in page and shown(headline) in content
    m, rel = run["metrics"]["strategy"], run["relative"][bench]["strategy"]
    for value in (ex.percent(m["Average return"]), ex.percent(m["Volatility"]), ex.number(m["Sharpe ratio"]),
                  ex.percent(rel["Alpha"]), ex.number(rel["Information ratio"]), ex.number(rel["Beta"])):
        assert f">{value}<" in page and shown(value) in content, value
    assert ("Custom scenario" in content) == bool(changes)
