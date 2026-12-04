"""The page itself, run headless with Streamlit's test harness.

The live sources are switched off, so the page uses the saved copy of the market data
and the tests need no network.
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import data
import explain as ex
import plan
import strategy
from pagetools import (APP, TABS, block, chart_lines, chart_specs, factsheet_download, group, hero, open_page, overview, plain, read_pdf,
                       small_cells, tab_text, text, widget_keys)

pytestmark = pytest.mark.usefixtures("offline")
STRATEGY = "Gewählte Strategie (Filter, Basis 100 %)"
MARKET = "Benchmark: 100 % MSCI World TR*"


# ------------------------------------------------------------------ the page runs, with few controls

@pytest.mark.parametrize("tab", TABS)
def test_every_tab_runs_without_an_error(tab):
    page = open_page(tab)
    assert not page.exception
    assert [t.label for t in page.tabs] == TABS


def test_the_page_opens_on_the_overview():
    page = open_page()
    assert "What the fund aims for" in plain(text(page))
    assert page.get("vega_lite_chart") and widget_keys(page) == set()


def test_only_the_plan_and_the_performance_period_can_be_changed():
    """No trading cost, life stage or benchmark to choose: the plan's inputs and the dates of one chart."""
    plan_inputs = {"p_plan", "p_age", "p_saved", "p_retire", "p_kind", "p_until"}
    assert widget_keys(open_page("Overview")) == set()
    assert widget_keys(open_page("Savings plan")) == plan_inputs
    assert widget_keys(open_page("Savings plan", p_plan="Own amount")) == plan_inputs | {"p_amount"}
    assert widget_keys(open_page("Fund data")) == {"perf_from_month", "perf_from_year", "perf_to_month",
                                                   "perf_to_year", "perf_view"}
    assert widget_keys(open_page("Documents")) == set()
    whole = plain(text(open_page()))
    for gone in ("life stage", "Life stage", "Change an assumption", "Your scenario", "Prospectus settings",
                 "Trading cost, bps", "Compare with", "What-if"):
        assert gone not in whole, gone


@pytest.mark.parametrize("address", [
    {"tab": "Track record"}, {"tab": "Method & data"}, {"tab": "Nonsense"},
    {"tab": "Savings plan", "p_plan": "Own plan", "p_first": "200", "p_step": "50", "p_every": "5"},
    {"tab": "Track record", "filter": "6"}, {"filter": "Off"}])
def test_old_addresses_open_the_overview_or_the_defaults(address):
    page = AppTest.from_file(APP, default_timeout=120)
    for key, value in address.items():
        page.query_params[key] = value
    page.run()
    assert not page.exception
    assert [t.label for t in page.tabs] == TABS
    if address.get("tab") == "Savings plan":
        assert page.selectbox(key="p_plan").value == strategy.PLAN
        assert small_cells(page)["Typical"][0] == "329,000 €"
    else:
        assert "What the fund aims for" in plain(text(page))


def test_the_page_says_nothing_about_its_data_sources_apart_from_the_footer_line():
    for tab in TABS:
        page = open_page(tab)
        assert not page.info and not page.warning and not page.error, tab
        assert "could not be reached" not in text(page) and "saved in the repository" not in text(page)
        assert plain(block(page, 'class="foot"')).endswith("Market data as of 27 Nov 2026")


@pytest.fixture
def live(monkeypatch, curve, ecb_file):
    """Switches the sources on: `live(inputs)` makes Yahoo, FRED and the ECB deliver `inputs`.

    The ECB answers with the saved 30-year rate in the form the real answer has, and the app's
    own download function reads it, so the live path runs as it does online.
    """
    def switch_on(inputs):
        answer = ecb_file("30Y", {curve["date"]: curve["spot_30y_percent"]})
        monkeypatch.setattr(data, "download_inputs", lambda: inputs)
        monkeypatch.setattr(data, "_get", lambda url, **params: answer)
    return switch_on


def test_live_data_that_equals_the_saved_copy_changes_nothing(live):
    offline = hero(open_page())
    live(data.load_snapshot()[0])
    for tab in TABS:
        st.cache_data.clear()
        page = open_page(tab)
        assert not page.exception and not page.info, tab
    assert hero(page) == offline


def test_revised_source_data_does_not_move_the_figures(live):
    """If a source changes its history, the page stays on the saved copy."""
    inputs, _ = data.load_snapshot()
    revised = inputs.copy()
    revised.loc["2015-03-31", "gold_usd"] *= 1.02
    offline = hero(open_page())
    st.cache_data.clear()
    live(revised)
    page = open_page()
    assert not page.info and hero(page) == offline


def test_a_changed_curve_keeps_the_savings_plan_on_the_saved_copy(live, monkeypatch, curve, ecb_file):
    offline = small_cells(open_page("Savings plan"))
    st.cache_data.clear()
    live(data.load_snapshot()[0])
    other_rate = ecb_file("30Y", {curve["date"]: curve["spot_30y_percent"] + 0.05})
    monkeypatch.setattr(data, "_get", lambda url, **params: other_rate)
    page = open_page("Savings plan")
    assert not page.info and small_cells(page) == offline


def test_a_failed_download_is_remembered_until_it_is_tried_again(live):
    offline = hero(open_page())                                                         # sources off
    live(data.load_snapshot()[0])
    assert hero(open_page()) == offline                                                 # the failure is remembered
    st.cache_data.clear()                                                               # as after 15 minutes
    assert hero(open_page()) == offline


# ------------------------------------------------------------------ the header: four figures of the fund

def test_the_header_shows_the_four_figures_against_msci_world(tables):
    own, market = tables["measures"][STRATEGY], tables["measures"][MARKET]
    page = open_page()
    band = hero(page)
    for part in (f"Return a year i {ex.percent(own['CAGR'], 1)} MSCI World {ex.percent(market['CAGR'], 1)} "
                 "Average yearly growth, Oct 2006 to Oct 2026",
                 f"Maximum drawdown {ex.percent(own['MaxDD'], 1)} MSCI World {ex.percent(market['MaxDD'], 1)} "
                 "Biggest fall from a peak",
                 f"Volatility {ex.percent(own['Vola p.a.'], 1)} MSCI World 13.6% How much the value swings",
                 f"Ongoing costs {ex.percent(tables['ongoing_costs']['Strategie'])} a year Fund management fee not included"):
        assert part in band, part
    assert [band.index(label) for label in ("Return a year", "Maximum drawdown", "Volatility", "Ongoing costs")] \
        == sorted(band.index(label) for label in ("Return a year", "Maximum drawdown", "Volatility", "Ongoing costs"))
    assert "9.6% MSCI World 9.1%" in band and "−25.1% MSCI World −49.1%" in band and "10.7% MSCI World 13.6%" in band
    assert 'data-tip="The compound return a year, as in the prospectus."' in block(page, 'class="hero-figs"')
    whole = plain(text(page))
    assert strategy.TAGLINE in whole and "A fund for long-term savers" in whole
    assert "One-off" not in band
    assert "a year MSCI World" not in band and "MSCI World –" not in band            # no empty comparison line


def test_the_header_is_on_every_tab_and_so_is_the_footer():
    first = hero(open_page())
    for tab in TABS:
        page = open_page(tab)
        assert hero(page) == first
        assert page.get("download_button")[0].proto.label == "Factsheet (PDF)"
        assert ex.disclaimer("2006-10", "2026-10") in plain(block(page, 'class="foot"'))


# ------------------------------------------------------------------ Overview

def test_the_overview_says_what_the_fund_aims_for_and_how_it_works(tables):
    own, market = tables["measures"][STRATEGY], tables["measures"][MARKET]
    page = open_page("Overview")
    top = overview(page)
    for title, text_ in ex.aims(own["MaxDD"], market["MaxDD"]):
        assert f"{title} {text_}" in top
    assert (f"Over 2006–2026 this kept its largest fall to {ex.percent(own['MaxDD'], 1)}, about half the market's "
            f"{ex.percent(market['MaxDD'], 1)}.") in top               # the prospectus's sentence
    steps = re.findall(r"<li><b>(.*?)</b><span>(.*?)</span></li>", block(page, 'class="rule"'))
    assert [name for name, _ in steps] == ["Core holding", "Trend filter", "Defensive sleeve", "Glide path"]
    assert [text_ for _, text_ in steps] == [text_ for _, text_ in ex.rule_steps()]
    whole = plain(text(page))
    assert ("Between switches, the fund trades back to target only when the equity share is more than 5 percentage "
            "points away: 33 reallocations since 2006.") in whole   # the notebook's count; 31 of them in the 241 months
    assert "Market trend at the end of October 2026: up. The fund holds its full equity share." in whole
    risks = re.findall(r"<b>(.*?)</b><span>(.*?)</span>", block(page, 'class="aims risks"'))   # the prospectus's four
    assert [name for name, _ in risks] == ["Model and whipsaw risk", "Concentration and recovery lag",
                                           "Interest-rate, gold and currency risk", "Data and statistical limitations"]
    assert "In 2022 the fund lost 17.5% against 13.4% for the market" in whole
    assert "re-enters only after the low, which cost 11 and 14 points in 2009 and 2020." in whole
    assert "The fund does not deliver a statistically reliable excess return." in whole


def test_the_overview_follows_the_trend_signal(monkeypatch):
    import backtest as bt

    original = bt.trend_is_down          # the rule itself keeps its signal; only the reading of today's signal changes
    monkeypatch.setattr(bt, "trend_is_down", lambda *args, **kwargs: pd.Series([True]) if kwargs.get("lag") == 0
                        else original(*args, **kwargs))
    assert ("Market trend at the end of October 2026: down. The fund holds half its equity share."
            in plain(text(open_page("Overview"))))


def test_the_overview_draws_the_equity_share_by_age():
    page = open_page("Overview")
    (spec,) = chart_specs(page)
    assert "Equity share" in str(spec) and "Trend down" in str(spec)
    assert "While the trend is up" in plain(block(page, 'class="legend"'))


def test_no_text_says_that_the_client_checks_the_signal_or_trades():
    """The fund executes the rule; the client does nothing."""
    pattern = re.compile(r"\byou (check|trade|buy|sell|switch|rebalance|watch|decide)", re.I)
    for tab in TABS:
        whole = plain(text(open_page(tab)))
        assert not pattern.search(whole), (tab, pattern.search(whole))


# ------------------------------------------------------------------ the savings plan: the visitor's own

def test_the_savings_plan_opens_on_plan_b():
    page = open_page("Savings plan")
    assert page.selectbox(key="p_plan").value == strategy.PLAN
    assert page.slider(key="p_age").value == 25 and page.slider(key="p_retire").value == 65
    assert page.number_input(key="p_saved").value == 0
    assert group(page, "p_kind").value == "cautious" and group(page, "p_until").value == 85
    assert small_cells(page) == {
        "Typical": ("329,000 €", "at 65, in today's money"),
        "If markets disappoint": ("185,000 €", "1 in 10 simulated outcomes was lower"),
        "If markets deliver": ("612,000 €", "1 in 10 simulated outcomes was higher"),
        "You paid in": ("186,000 €", "over 40 years (121,000 € in today's money)")}
    whole = plain(tab_text(page, "Savings plan"))
    assert "See what you could build by retirement." in whole
    assert "Your capital could support 1,495 € a month until" in whole
    assert "How you take your money out is up to you." in whole


def test_the_savings_plan_uses_none_of_the_analysts_words():
    whole = plain(tab_text(open_page("Savings plan"), "Savings plan")).lower()
    for word in ("paths", "percentage points", "withdrawal rate", "saving every month until 65"):
        assert word not in whole, word


def test_every_control_of_the_savings_plan_changes_the_result():
    page = open_page("Savings plan")
    assert [widget.key for widget in page.slider] == ["p_age", "p_retire"]           # no amount for a preset plan
    page.selectbox(key="p_plan").select(next(name for name in strategy.PLANS if name != strategy.PLAN)).run()
    assert small_cells(page)["You paid in"][0] == "96,000 €"                               # 200 € for 480 months
    assert small_cells(page)["You paid in"][1].startswith("over 40 years (")
    page.selectbox(key="p_plan").select("Own amount").run()
    assert page.slider(key="p_amount").value == 300
    assert small_cells(page)["You paid in"][0] == "144,000 €"
    page.slider(key="p_amount").set_value(500).run()
    assert small_cells(page)["You paid in"][0] == "240,000 €"
    page.slider(key="p_age").set_value(35).run()
    assert small_cells(page)["You paid in"][0] == "180,000 €"
    assert small_cells(page)["You paid in"][1].startswith("over 30 years (")
    page.number_input(key="p_saved").set_value(10_000).run()
    assert small_cells(page)["You paid in"][0] == "190,000 €"
    assert small_cells(page)["You paid in"][1].startswith("over 30 years, 10,000 € of it at the start (")
    page.slider(key="p_retire").set_value(67).run()
    assert small_cells(page)["Typical"][1] == "at 67, in today's money"
    assert small_cells(page)["You paid in"][0] == "202,000 €"
    cautious = small_cells(page)["Typical"][0]
    group(page, "p_kind").set_value("historical").run()
    assert small_cells(page)["Typical"][0] != cautious
    tiles = small_cells(page)
    pension = lambda: re.search(r"could support ([\d,]+) € a month until", plain(text(page))).group(1)
    before = pension()
    group(page, "p_until").set_value(95).run()
    assert pension() != before and small_cells(page) == tiles          # the age only moves the pension
    assert not page.exception


@pytest.mark.parametrize("plan_name, amount, age, saved, retire, kind", [
    (strategy.PLAN, 300, 25, 0, 65, "cautious"), (strategy.PLAN, 300, 18, 0, 60, "cautious"),
    (strategy.PLAN, 300, 59, 0, 60, "cautious"), (strategy.PLAN, 300, 35, 25_000, 70, "historical"),
    ("Own amount", 50, 25, 0, 65, "cautious"), ("Own amount", 2_000, 40, 5_000, 65, "historical"),
    ("Own amount", 50, 59, 0, 60, "cautious")])
def test_the_tiles_equal_the_engine(blocks, returns, curve, plan_name, amount, age, saved, retire, kind):
    n = (retire - age) * 12
    paid = np.full(n, float(amount)) if plan_name == "Own amount" else plan.contributions(n, age, strategy.PLANS[plan_name])
    result = plan.simulate_plan(blocks.returns, blocks.shares, blocks.fees, paid=paid, kind=kind, start_age=age,
                                start_capital=saved, retirement_age=retire, bond_return=data.expected_bond_return(curve))
    page = open_page("Savings plan", p_plan=plan_name, p_amount=amount, p_age=age, p_saved=saved, p_retire=retire,
                     p_kind=kind)
    assert not page.exception
    cells = small_cells(page)
    for label, key in (("Typical", "wealth_median"), ("If markets disappoint", "wealth_low"),
                       ("If markets deliver", "wealth_high")):
        step = -3 if result[key] >= 10_000 else -2          # small plans are rounded to hundreds, not to 0
        assert cells[label][0] == ex.euros(round(result[key], step)), label
    assert cells["You paid in"][0] == ex.euros(result["paid_in"])
    pension = round(result["pension_median"])                                         # whole euros, as in the prospectus
    expected = f"{pension:,.0f} €" if pension >= 1 else "less than 1 €"                 # a pension that rounds to 0
    assert f"Your capital could support {expected} a month until" in plain(text(page))


def test_the_chart_shows_the_fund_only():
    page = open_page("Savings plan")
    spec = next(spec for spec in chart_specs(page) if "You paid in" in str(spec))
    assert "MSCI" not in str(spec) and "Typical" in str(spec)
    legend = plain(block(page, 'class="k band"'))
    assert legend == ("Your wealth by age in today's money Typical Between “If markets disappoint” and "
                      "“If markets deliver” You paid in, in today's money")
    assert "[4, 3]" in str(spec)                                                      # the money paid in is dashed


def test_an_older_saver_runs_with_every_plan_and_assumption():
    for plan_name in (*strategy.PLANS, "Own amount"):
        for kind in ("cautious", "historical"):
            page = open_page("Savings plan", p_plan=plan_name, p_kind=kind, p_age=35, p_saved=5_000)
            assert not page.exception
            assert small_cells(page)["You paid in"][1].startswith("over 30 years, 5,000 € of it at the start (")


def test_out_of_range_values_in_the_address_fall_back_to_the_defaults():
    page = AppTest.from_file(APP, default_timeout=120)
    for key, value in dict(tab="Savings plan", p_age="99", p_retire="12", p_amount="5", p_until="70", p_kind="x",
                           p_plan="Own plan", p_saved="-5").items():
        page.query_params[key] = value
    page.run()
    assert not page.exception
    assert page.slider(key="p_age").value == 25 and page.slider(key="p_retire").value == 65
    assert group(page, "p_until").value == 85 and group(page, "p_kind").value == "cautious"
    assert page.selectbox(key="p_plan").value == strategy.PLAN


def test_the_factsheet_gets_the_plan_the_visitor_set_up(monkeypatch):
    downloads = factsheet_download(monkeypatch)
    open_page("Savings plan", p_plan="Own amount", p_amount=400, p_age=30, p_saved=5_000, p_retire=67, p_until=90)
    _, content = read_pdf(downloads["factsheet"]())
    assert "SAVINGS PLAN: 400 € A MONTH" in content
    assert "age 30 to 67, then a monthly pension to 90" in content and "5,000 € already saved" in content


@pytest.mark.parametrize("settings", [{}, {"p_saved": 20_000}, {"p_plan": "Own amount", "p_amount": 50, "p_age": 59,
                                                                   "p_retire": 60}])
def test_the_paid_in_caption_gives_the_end_of_the_dashed_line(settings):
    """The tile shows the plain sum; the caption gives the same money in today's money, which the dashed line ends on."""
    page = open_page("Savings plan", **settings)
    caption = small_cells(page)["You paid in"][1]
    end_of_line = chart_lines(page, "You paid in", by="age")["s1"].iloc[-1]
    assert caption.endswith(f"({ex.wealth(end_of_line)} in today's money)")
    assert re.search(r"\(([\d,]+) € in today's money\)", caption)
    if settings.get("p_saved"):
        assert caption.startswith("over 40 years, 20,000 € of it at the start (")
    if not settings:
        assert caption == "over 40 years (121,000 € in today's money)"


def test_the_wealth_tooltip_names_the_years_completed():
    """Age 63.75 reads 63: the tooltip field holds whole years, the line itself keeps the quarter years."""
    page = open_page("Savings plan")
    spec = next(spec for spec in chart_specs(page) if "You paid in" in str(spec))
    tooltips = [layer["encoding"]["tooltip"][0] for layer in spec["layer"] if "tooltip" in layer.get("encoding", {})]
    assert tooltips and all(tip["field"] == "completed" and tip["title"] == "Age" for tip in tooltips)
    chart = next(c for c in page.get("vega_lite_chart") if "You paid in" in c.proto.spec)
    frames = [pa.ipc.open_stream(d.data.data).read_all().to_pandas() for d in chart.proto.datasets]
    rows = pd.concat([f for f in frames if "completed" in f.columns])
    assert any(abs(age - round(age)) > 0.1 for age in rows["age"])                  # the line has quarter years
    assert (rows["completed"] == np.floor(rows["age"] + 1e-9)).all() and (rows["completed"] % 1 == 0).all()
    assert 63 in set(rows["completed"]) and 63.75 in set(rows["age"])


def test_the_pension_sentence_ends_with_the_choice_of_age():
    page = open_page("Savings plan")
    html = [element.value for element in page.get("html")]
    assert not any(value.lstrip().startswith(".") for value in html)                  # no stray full stop
    assert any("a month until</div>" in value for value in html)
    tiny = open_page("Savings plan", p_plan="Own amount", p_amount=50, p_age=59, p_retire=60)
    assert re.search(r"Your capital could support [1-9]\d* € a month until", plain(text(tiny)))
    assert " 0 € a month" not in plain(text(tiny))


def test_the_year_labels_of_a_chart_drop_the_ones_that_overlap():
    spec = next(iter(chart_specs(open_page("Fund data"))))
    axes = [layer["encoding"]["x"]["axis"] for layer in spec["layer"] if "axis" in layer.get("encoding", {}).get("x", {})]
    assert axes and all(axis["labelOverlap"] == "greedy" and axis["labelSeparation"] >= 8 for axis in axes)


def test_every_plan_reaches_the_factsheet_from_every_tab(monkeypatch):
    """The plan comes from the inputs, whichever tab is open when the file is built."""
    plan_a = next(name for name in strategy.PLANS if name != strategy.PLAN)
    settings = dict(p_plan=plan_a, p_age=40, p_retire=70, p_until=95, p_kind="historical", p_saved=50_000)
    for tab in TABS:
        downloads = factsheet_download(monkeypatch)
        page = open_page(tab, **settings)
        assert not page.exception, tab
        _, content = read_pdf(downloads["factsheet"]())
        assert f"Savings plan: {plan_a}".upper() in content, tab
        assert "age 40 to 70, then a monthly pension to 95" in content, tab
        assert "50,000 € already saved" in content and "historical returns of 2006–2026" in content, tab
        assert "You paid in 122,000 € over 30 years, 50,000 € of it at the start (" in content, tab


def test_the_factsheet_from_the_documents_tab_follows_the_address(monkeypatch):
    downloads = factsheet_download(monkeypatch)
    page = AppTest.from_file(APP, default_timeout=120)
    for key, value in dict(tab="Documents", p_plan="Plan A: 200 € a month", p_age="40").items():
        page.query_params[key] = value
    page.run()
    _, content = read_pdf(downloads["factsheet"]())
    assert "SAVINGS PLAN: PLAN A" in content and "age 40 to 65" in content


@pytest.mark.parametrize("tab", ["Documents", "Savings plan"])
def test_a_link_with_every_input_set_reaches_the_factsheet(monkeypatch, tab):
    """A shared link carries the inputs as the address writes them, the return assumption by the word on its button."""
    downloads = factsheet_download(monkeypatch)
    page = AppTest.from_file(APP, default_timeout=120)
    for key, value in dict(tab=tab, p_plan="Own amount", p_amount="400", p_age="40", p_retire="70", p_until="95",
                           p_kind="Historical", p_saved="50000").items():
        page.query_params[key] = value
    page.run()
    _, content = read_pdf(downloads["factsheet"]())
    assert "SAVINGS PLAN: 400 € A MONTH age 40 to 70, then a monthly pension to 95" in content
    assert "50,000 € already saved" in content and "historical returns of 2006–2026" in content


@pytest.mark.parametrize("tab", ["Overview", "Documents"])
@pytest.mark.parametrize("settings", [{}, {"p_plan": "Own amount", "p_amount": 400, "p_age": 30, "p_saved": 5_000,
                                          "p_retire": 67, "p_until": 90, "p_kind": "historical"}])
def test_the_page_and_the_factsheet_print_the_same_plan_figures(monkeypatch, tab, settings):
    """Wealth, money paid in and pension read the same on the Savings plan tab and in the PDF."""
    page = open_page("Savings plan", **settings)
    cells = small_cells(page)
    sentence = re.search(r"Your capital could support ([\d,]+ €|less than 1 €) a month until", plain(text(page)))
    downloads = factsheet_download(monkeypatch)
    open_page(tab, **settings)
    _, content = read_pdf(downloads["factsheet"]())
    for label in ("Typical", "If markets disappoint", "If markets deliver", "You paid in"):
        value, caption = cells[label]
        assert f"{label} {value} {caption}" in content, label
    assert f"The typical outcome pays a pension of {sentence.group(1)} a month" in content
    assert f"Pension a month {sentence.group(1)}" in content


def test_a_one_year_plan_builds_a_factsheet_without_missing_figures(monkeypatch):
    downloads = factsheet_download(monkeypatch)
    open_page("Overview", p_plan="Own amount", p_amount=50, p_age=59, p_retire=60)
    pages, content = read_pdf(downloads["factsheet"]())
    assert pages == 2 and "1 years" not in content and "over 1 year (" in content
    sentence = content[content.index("The last "):content.index("HOW IT WORKS")]
    assert sentence.startswith("The last year as this plan") and "–" not in sentence.replace("a–z", "")
    assert "Value at age 60" in content


def test_every_text_a_visitor_can_see_leaves_out_the_data_sources():
    """No tab, spinner or message names where the market data comes from."""
    names = re.compile(r"Yahoo|FRED|\bECB\b|yfinance|Euribor|Bund 10Y", re.I)
    source = Path(APP).read_text(encoding="utf-8")
    spinners = re.findall(r"show_spinner=\"([^\"]+)\"", source) + re.findall(r"st\.spinner\(\"([^\"]+)\"", source)
    assert "Loading market data…" in spinners
    for spinner in spinners:
        assert not names.search(spinner), spinner
    for tab in TABS:
        page = open_page(tab)
        assert not names.search(plain(tab_text(page, tab))) and not names.search(plain(hero(page))), tab
        assert not (page.info or page.warning or page.error or page.success or page.exception), tab


# ------------------------------------------------------------------ fund data: the performance controls

def test_every_control_of_the_performance_chart_works():
    page = open_page("Fund data")
    tables_before = [plain(e.value) for e in page.get("html") if 'class="tbl' in e.value or 'class="facts"' in e.value]
    whole = chart_lines(page)
    page.selectbox(key="perf_from_year").select(2015).run()
    assert chart_lines(page).index[0] == pd.Timestamp("2015-09-30")            # 100 at the month-end before October 2015
    page.selectbox(key="perf_from_month").select("Jan").run()
    assert chart_lines(page).index[0] == pd.Timestamp("2014-12-31") and len(chart_lines(page)) < len(whole)
    page.selectbox(key="perf_to_year").select(2024).run()
    page.selectbox(key="perf_to_month").select("Mar").run()
    lines = chart_lines(page)
    assert lines.index[-1] == pd.Timestamp("2024-03-31") and lines.iloc[0].tolist() == [100.0, 100.0]
    group(page, "perf_view").set_value("Biggest falls").run()
    falls = chart_lines(page)
    assert falls.max().max() == 0 and falls.min().min() < 0 and falls.index[-1] == pd.Timestamp("2024-03-31")
    group(page, "perf_view").set_value("Value").run()
    assert chart_lines(page).iloc[0].tolist() == [100.0, 100.0] and not page.exception
    # the dates move this chart only
    assert [plain(e.value) for e in page.get("html") if 'class="tbl' in e.value or 'class="facts"' in e.value] == tables_before


# ------------------------------------------------------------------ documents

def recorded_downloads(monkeypatch) -> dict:
    """The data of every download button the page creates, by key (st.download_button and in containers)."""
    from streamlit.delta_generator import DeltaGenerator

    downloads, original = {}, DeltaGenerator.download_button

    def record(self, *args, **kwargs):
        downloads[kwargs.get("key")] = kwargs["data"]
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DeltaGenerator, "download_button", record)
    monkeypatch.setattr(st, "download_button", lambda *args, **kwargs: record(st._main, *args, **kwargs))
    return downloads


def test_documents_say_whether_the_monthly_returns_match_the_notebook(monkeypatch):
    assert "The page's monthly returns match the notebook: 241 of 241 identical." in plain(
        text(open_page("Documents")))


def test_documents_list_the_factsheet_and_the_code_and_no_file_that_is_not_there(monkeypatch):
    """Without the prospectus and the notebook in the repository, the tab names neither of them."""
    monkeypatch.setattr(strategy, "PROSPECTUS_FILE", "documents/not-there.pdf")
    monkeypatch.setattr(strategy, "NOTEBOOK_FILE", "notebook/not-there.ipynb")
    page = open_page("Documents")
    whole = plain(tab_text(page, "Documents"))
    for entry in ("Factsheet (PDF)", "For a closer look", "Code on GitHub"):
        assert entry in whole, entry
    assert "Monthly returns" not in whole and "CSV" not in whole
    assert "Investment prospectus" not in whole and "Python notebook" not in whole and "final version" not in whole
    assert whole.index("Factsheet (PDF)") < whole.index("For a closer look") < whole.index("Code on GitHub")
    assert [button.label for button in page.get("link_button")] == ["Open on GitHub"]
    assert [button.label for button in page.get("download_button")][-1] == "Download"


def test_documents_offer_the_prospectus_and_the_notebook_once_they_exist(monkeypatch, tmp_path):
    """The two files are read from the paths set in strategy.py; here they point to files made for the test."""
    prospectus, notebook = tmp_path / "prospectus.pdf", tmp_path / "FM_Submission_Notebook.ipynb"
    prospectus.write_bytes(b"%PDF-1.4 test")
    notebook.write_text("{}")
    relative = os.path.relpath(notebook, Path(APP).parent)
    monkeypatch.setattr(strategy, "PROSPECTUS_FILE", str(prospectus))
    monkeypatch.setattr(strategy, "NOTEBOOK_FILE", relative)
    downloads = recorded_downloads(monkeypatch)
    page = open_page("Documents")
    whole = plain(tab_text(page, "Documents"))
    assert not page.exception
    assert whole.index("Investment prospectus (PDF)") < whole.index("Factsheet (PDF)") < whole.index("Notebook")
    assert downloads["prospectus_button"] == b"%PDF-1.4 test"
    assert downloads["notebook_button"] == b"{}"
    links = {button.label: button.proto.url for button in page.get("link_button")}
    assert links["View on GitHub"] == f"{strategy.REPO_URL}/blob/main/{relative}"
    assert links["Open in Colab"] == f"https://colab.research.google.com/github/justusfdr/fm-portfolio-app/blob/main/{relative}"


def test_the_notebook_links_point_to_the_submission_notebook():
    assert strategy.REPO_URL == "https://github.com/justusfdr/fm-portfolio-app"
    assert strategy.NOTEBOOK_FILE == "notebook/FM_Submission_Notebook.ipynb"
    assert strategy.PROSPECTUS_FILE == "documents/prospectus.pdf"


def test_documents_say_so_when_the_monthly_returns_differ(monkeypatch, notebook, tmp_path):
    """The page reads the notebook's export; here it reads a copy in which one month differs."""
    changed = notebook.copy()
    changed.loc["2015-03-31", "rule_100"] += 0.001
    changed.to_csv(tmp_path / "notebook_monthly.csv")
    original = pd.read_csv
    monkeypatch.setattr(pd, "read_csv", lambda path, *args, **kwargs: original(
        tmp_path / "notebook_monthly.csv" if str(path).endswith("notebook_monthly.csv") else path, *args, **kwargs))
    assert "The page's monthly returns differ from the notebook: 240 of 241 identical." in plain(
        text(open_page("Documents")))


def test_the_factsheet_is_offered_twice_and_builds_the_same_pdf(monkeypatch):
    downloads = recorded_downloads(monkeypatch)
    assert not open_page("Documents").exception
    first, second = read_pdf(downloads["factsheet_button"]()), read_pdf(downloads["factsheet_document"]())
    assert first[0] == second[0] == 2 and first[1].replace("Generated", "") == second[1].replace("Generated", "")


# ------------------------------------------------------------------ an update of the code

def test_changed_modules_are_imported_again_and_unchanged_ones_are_kept():
    """After an update Streamlit reruns the page but keeps the imported modules; the page notices that."""
    import sys

    names = ("strategy", "data", "backtest", "plan", "explain", "charts", "factsheet")
    assert not open_page().exception
    before = {name: sys.modules[name] for name in names}
    assert all(hasattr(module, "_seen_mtime") for module in before.values())
    try:
        assert not open_page().exception
        assert all(sys.modules[name] is before[name] for name in names)            # nothing changed: kept
        before["explain"]._seen_mtime -= 5                                          # as if the file were newer
        page = open_page()
        assert not page.exception
        assert all(sys.modules[name] is not before[name] for name in names)        # all imported again
        assert "What the fund aims for" in text(page)
    finally:
        before["explain"]._seen_mtime += 5
        sys.modules.update(before)              # the other tests patch these module objects
