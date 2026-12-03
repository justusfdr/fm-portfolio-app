"""The PDF factsheet: it always describes the fund's rule, stays on its two pages and prints the page's figures.

Expected strings are formatted with explain.py, the formatter the page uses, from the results of the
same engine functions. The notebook's figures are also written out, and two tests read the page itself
and check that the factsheet prints the same figures and follows the savings plan set up there.
"""

import datetime as dt

import pytest

import backtest as bt
import data
import explain as ex
import factsheet as fs
import plan
import strategy
from pagetools import factsheet_download, hero, open_page, read_pdf as read

DAY = dt.date(2026, 11, 27)
OWN = "Own plan"


def savings_plan(returns, curve, age: int = 25, saved: float = 0.0, name: str = strategy.PLAN) -> fs.SavingsPlan:
    """A savings plan as the Savings plan tab builds it (cautious returns); "Own plan" saves 1,000 € rising by 250 €."""
    blocks = bt.life_stage_blocks(returns)
    n = (strategy.RETIREMENT_AGE - age) * 12
    paid = (plan.stepped_contributions(n, 1_000, 250, 5) if name == OWN
            else plan.contributions(n, age, strategy.PLANS[name]))
    common = dict(start_age=age, start_capital=saved)
    results = {variant: plan.simulate_plan(blocks.returns, blocks.shares, blocks.fees, paid=paid, variant=variant,
                                           kind="cautious", bond_return=data.expected_bond_return(curve), **common)
               for variant in plan.VARIANTS}
    history = {variant: plan.historical_plan(blocks.returns, paid=paid[:240], variant=variant, **common)
               for variant in (plan.LIFECYCLE, plan.EQUITY, plan.STATIC)}
    return fs.SavingsPlan(results, name, age, strategy.RETIREMENT_AGE, strategy.END_AGE, strategy.SAFETY_LEVEL,
                          start_capital=saved, schedule=ex.schedule_text(paid, age), history=history)


def shown(value: str) -> str:
    """A string as the PDF prints it (tags removed, the minus sign as an en dash)."""
    return " ".join(fs.pdf_text(value).split())


@pytest.fixture(scope="module")
def fund(returns):
    return bt.evaluate_scenario(returns)


@pytest.fixture(scope="module")
def factsheet(returns, curve, fund) -> tuple[int, str]:
    return read(fs.build_factsheet(fund, savings_plan=savings_plan(returns, curve), generated=DAY))


# ------------------------------------------------------------------ it builds and describes the fund's rule

def test_the_factsheet_is_a_valid_pdf_of_two_pages(factsheet):
    pages, content = factsheet
    assert pages == 2
    assert content.startswith(strategy.NAME)
    for part in (strategy.TAGLINE, strategy.GROUP_NAME, strategy.COURSE, "Generated 27 November 2026",
                 strategy.REPO_URL.removeprefix("https://"), "Who it is for.", "one standing order and a rule that runs without them",
                 ex.disclaimer(strategy.FIRST_MONTH, strategy.LAST_MONTH), "Yahoo Finance", "Bund 10Y yield from FRED",
                 "3-month Euribor from the ECB Data Portal", "The fund's rule · Oct 2006 – Oct 2026"):
        assert part in content, part


def test_it_states_the_funds_rule_and_no_choices(factsheet):
    _, content = factsheet
    assert ("The rule. Trend filter of 10 months · equity share 100% up to 50, 90% at 60, 80% from 65, halved while "
            "the trend is down · trades only beyond a 5-point band · ongoing costs 0.18% a year; no fund management "
            "fee and no trading costs included.") in content
    assert "HOW IT WORKS" in content
    for name, text in ex.rule_steps():                              # the page's four steps, word for word
        assert shown(f"{name}. {text}") in content, name
    positions = [content.index(shown(f"{name}. {text}")) for name, text in ex.rule_steps()]
    assert positions == sorted(positions)
    assert shown(ex.trading_line(33, 2006)) in content            # the notebook's count, from the rule's first month
    assert "31 trades" not in content
    for gone in ("Custom scenario", "Prospectus settings", "Cost per trade", "Life stage", "Shown here", "bps",
                 "Tolerance band", "Benchmark"):
        assert gone not in content, gone


@pytest.mark.parametrize("age, saved, name", [(25, 0, strategy.PLAN), (18, 0, strategy.PLAN),
                                              (60, 5_000, strategy.PLAN), (35, 250_000, OWN)])
def test_nothing_runs_into_the_footer(returns, curve, fund, age, saved, name):
    """Every section of both pages ends above the footer, for young and old savers and large amounts."""
    document = fs.compose(fund, savings_plan=savings_plan(returns, curve, age, saved, name), generated=DAY,
                          data_note="Market data: the copy saved in the repository on 27 November 2026.")
    assert set(document.reached) == {1, 2}
    assert max(document.reached.values()) <= fs.FOOTER_TOP - 2
    pages, content = read(bytes(document.output()))
    assert pages == 2
    assert f"age {age} to 65, then a monthly pension to 85" in content
    assert (f"{ex.euros(saved)} already saved, invested at the start." in content) == (saved > 0)


def test_without_a_savings_plan_it_still_has_two_pages(fund):
    pages, content = read(fs.build_factsheet(fund, generated=DAY))
    assert pages == 2 and "SAVINGS PLAN" not in content and "HOW IT WORKS" in content


# ------------------------------------------------------------------ it prints the notebook's figures

def test_key_figures_row_by_row(factsheet, fund, tables):
    _, content = factsheet
    for label, values, note in fs.key_figure_rows(fund):
        assert shown(f"{label} {' '.join(values)}") in content, label
        assert shown(note) in content, label
    portfolios = [tables["measures"][name] for name in ("Gewählte Strategie (Filter, Basis 100 %)",
                                                         "Benchmark: 100 % MSCI World TR*", "Statisch 75/25",
                                                         "Statisch 89/11")]
    pct = ex.percent
    for label, key in (("Average return a year", "Ø Rendite p.a."), ("Volatility", "Vola p.a."),
                       ("Return a year", "CAGR"), ("Maximum drawdown", "MaxDD")):
        assert shown(f"{label} {' '.join(pct(x[key]) for x in portfolios)}") in content, label
    assert shown("Beta 0.73 1.00 0.75 0.90") in content


def test_the_notebooks_figures_written_out(factsheet):
    """The figures the prospectus quotes, as the page prints them (the minus printed as an en dash)."""
    _, content = factsheet
    for row in ("Average return a year 9.77%", "Volatility 10.65%", "Sharpe ratio 0.81", "Alpha a year 2.38%",
                "(t 2.18, p 0.029)", "Information ratio 0.02", "Maximum drawdown –25.12%",
                "Return a year 9.60%",
                "Return a year 9.6% MSCI World 9.1% Maximum drawdown –25.1% MSCI World –49.1% "
                "Volatility 10.7% MSCI World 13.6% Ongoing costs a year 0.18% Fund management fee not included",
                "Growth of a one-off 10,000 €".upper(), "63,034 €", "57,425 €"):
        assert row in content, row
    assert "A higher return a year than MSCI World, with smaller swings; its largest loss was 25.1% against 49.1%." in content
    assert "Per unit of risk it earned more: Sharpe ratio 0.81 vs 0.62." in content
    assert "Compounded" not in content
    assert "In the period: average equity share 89%, trend down in 22% of the months" in content


def test_stress_periods_with_the_four_portfolios(factsheet, fund):
    _, content = factsheet
    stress = bt.stress_table(fund["series"], fund["run"]["equity_share"], strategy.STRESS_PERIODS)
    for name, row in stress.iterrows():
        gap = ex.points(ex.difference(row["strategy"], row["market"], 3), 1)
        assert shown(f"{name} {fs.period_label(row['first'], row['last'])} {ex.percent(row['strategy'], 1)} "
                     f"{ex.percent(row['market'], 1)} {ex.percent(row['static'], 1)} {ex.percent(row['matched'], 1)} "
                     f"{gap} {ex.percent(row['equity_share'], 0)}") in content, name
    assert "Financial crisis 2008 Jan – Dec 2008 –15.7% –38.3% –27.3% –33.2% +22.6 pp 49%" in content


def test_savings_plan_summary(factsheet, returns, curve):
    _, content = factsheet
    mine = savings_plan(returns, curve).results[plan.LIFECYCLE]
    assert f"Savings plan: {strategy.PLAN}".upper() in content
    for value in (ex.euros(mine["paid_in"]), ex.wealth(mine["wealth_low"]), ex.wealth(mine["wealth_median"]),
                  ex.wealth(mine["wealth_high"]), ex.percent(mine["probability_below_paid_in"], 1),
                  fs.lowest_point(mine["lowest_ratio_low"]), ex.percent(mine["safe_rate"], 1),
                  ex.pension(mine["pension_low"]), ex.pension(mine["pension_median"])):
        assert value in content, value
    # the row of the strategy in the table of four portfolios: the notebook's Plan B (lowest point 0.82), as the page rounds
    assert "The fund 185,000 € 329,000 € 612,000 € 1.3% 18% below 5.4% 839 € 1,495 €" in content     # Table 6, Plan B
    assert "Typical 329,000 € at 65, in today's money" in content
    assert "If markets disappoint 185,000 € 1 in 10 simulated outcomes was lower" in content
    assert "If markets deliver 612,000 € 1 in 10 simulated outcomes was higher" in content
    assert "You paid in 186,000 € over 40 years (121,000 € in today's money)" in content
    assert "Pension a month 1,495 €" in content
    assert "First-year payout" in content and "Withdrawal" not in content and "withdrawals" not in content
    assert "paths" not in content and "today's euros" not in content
    assert ("First-year payout: the share of the capital paid out in the first year, a rate that lasted to age 85 "
            "in 90% of the simulated retirements.") in content
    assert ("72,000 € paid in became 208,000 € in the fund, 244,000 € in MSCI World and 187,000 € in the "
            "75/25 mix") in content
    assert "the fund 16% below, MSCI World 38% below, 75/25 mix 27% below." in content


def test_lowest_point_reads_as_on_the_savings_plan_tab():
    assert fs.lowest_point(0.8227) == "18% below"
    assert fs.lowest_point(0.996) == "less than 1% below"
    assert fs.lowest_point(1.0) == "never below"
    assert fs.lowest_point(float("nan")) == "–"


def test_printable_text_keeps_the_euro_and_prints_the_minus_as_an_en_dash():
    assert fs.pdf_text(ex.percent(-0.2504)) == "–25.04%"
    assert fs.pdf_text(f"<b>{ex.euros(63_896)}</b>") == "63,896 €"
    assert fs.pdf_text("x · y – z").encode("cp1252")


# ------------------------------------------------------------------ the page's download

@pytest.mark.usefixtures("offline")
def test_the_download_has_the_pages_figures(monkeypatch):
    downloads = factsheet_download(monkeypatch)
    page = open_page("Overview")
    assert not page.exception
    pages, content = read(downloads["factsheet"]())
    assert pages == 2
    for figure in ("Maximum drawdown −25.1% MSCI World −49.1%", "Return a year i 9.6% MSCI World 9.1%"):
        assert figure in hero(page), figure
    assert "Maximum drawdown –25.1% MSCI World –49.1%" in content and "Return a year 9.6% MSCI World 9.1%" in content
    assert "Average return a year 9.77%" in content
    assert f"Savings plan: {strategy.PLAN}".upper() in content                  # the plan of the prospectus
    assert "The fund 185,000 € 329,000 € 612,000 €" in content


@pytest.mark.usefixtures("offline")
def test_the_download_follows_the_savings_plan_set_up_on_the_page(monkeypatch):
    downloads = factsheet_download(monkeypatch)
    plan_a = next(name for name in strategy.PLANS if name != strategy.PLAN)
    page = open_page("Savings plan", p_plan=plan_a, p_age=35, p_saved=5_000)
    assert not page.exception
    _, content = read(downloads["factsheet"]())
    assert f"Savings plan: {plan_a}".upper() in content
    assert "age 35 to 65, then a monthly pension to 85" in content and "5,000 € already saved" in content
    assert "You paid in 77,000 € over 30 years, 5,000 € of it at the start (" in content      # 200 € a month for 30 years and 5,000 €


def test_the_last_years_sentence_names_a_single_year_and_leaves_out_a_missing_lowest_point():
    def run(ratio):
        return {"value": [0.0] * 12, "paid_in": [600.0], "end_value": 653.0, "lowest_ratio": ratio}

    missing = {variant: run(float("nan")) for variant in (plan.LIFECYCLE, plan.EQUITY, plan.STATIC)}
    sentence = " ".join(part for part, _, _ in fs._history_runs(missing))
    assert sentence.startswith("The last year as this plan") and "Lowest point" not in sentence and "–" not in sentence
    present = {variant: run(0.9) for variant in missing}
    assert "Lowest point against the money paid in: the fund 10% below," in " ".join(
        part for part, _, _ in fs._history_runs(present))
    longer = {variant: {**run(0.9), "value": [0.0] * 240} for variant in missing}
    assert fs._history_runs(longer)[0][0].startswith("The last 20 years as this plan")
