"""The page itself, run headless with Streamlit's test harness.

The live sources are switched off, so the page uses the saved copy of the market data
and the tests need no network.
"""

import io
import os
import re
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import charts
import data
import explain as ex
import strategy
from pagetools import (APP, TABS, chart_specs, hero, intro, key_figures, open_page, plain, small_cells, table_under,
                       text, widget_keys)

pytestmark = pytest.mark.usefixtures("offline")
STRATEGY = "Gewählte Strategie (Filter, Basis 100 %)"
MARKET = "Benchmark: 100 % MSCI World TR*"


# ------------------------------------------------------------------ the page runs, with few controls

@pytest.mark.parametrize("tab", TABS)
def test_every_tab_runs_without_an_error(tab):
    page = open_page(tab)
    assert not page.exception
    assert [t.label for t in page.tabs] == TABS


def test_only_the_savings_plan_and_the_what_if_can_be_changed():
    """No trading cost, life stage or benchmark to choose: the plan's inputs, and one what-if in the track record."""
    plan_inputs = {"p_plan", "p_age", "p_saved", "p_kind"}
    assert widget_keys(open_page()) == plan_inputs
    assert widget_keys(open_page("Savings plan", p_plan="Own plan")) == plan_inputs | {"p_first", "p_step", "p_every"}
    assert widget_keys(open_page("Track record")) == {"filter"}
    assert widget_keys(open_page("Method & data")) == set()
    assert widget_keys(open_page("Documents")) == set()
    whole = plain(text(open_page()))
    for gone in ("life stage", "Life stage", "Change an assumption", "Your scenario", "Prospectus settings",
                 "Trading cost, bps", "Compare with"):
        assert gone not in whole, gone


def test_saved_copy_is_used_and_announced_when_the_sources_fail():
    page = open_page("Method & data")
    assert any("could not be reached" in note.value for note in page.info)
    assert "because a source could not be reached" in text(page)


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


def test_live_data_is_used_without_a_notice(live):
    live(data.load_snapshot()[0])
    for tab in TABS:
        st.cache_data.clear()
        page = open_page(tab)
        assert not page.exception and not page.info, tab
    assert "exactly the same monthly returns as the copy" in text(open_page("Method & data"))


def test_revised_source_data_does_not_move_the_figures(live):
    """If a source changes its history, the page stays on the saved copy and says so."""
    inputs, _ = data.load_snapshot()
    revised = inputs.copy()
    revised.loc["2015-03-31", "gold_usd"] *= 1.02
    offline = hero(open_page())
    st.cache_data.clear()
    live(revised)
    page = open_page()
    assert any("now delivers other values" in note.value and "percentage points in one monthly return)" in note.value
               for note in page.info)
    assert hero(page) == offline


def test_a_changed_curve_also_keeps_the_page_on_the_saved_copy(live, monkeypatch, curve, ecb_file):
    live(data.load_snapshot()[0])
    other_rate = ecb_file("30Y", {curve["date"]: curve["spot_30y_percent"] + 0.05})
    monkeypatch.setattr(data, "_get", lambda url, **params: other_rate)
    page = open_page("Savings plan")
    assert any("(another 30-year rate of the ECB curve)" in note.value for note in page.info)


def test_a_failed_download_is_remembered_until_it_is_tried_again(live):
    assert any("could not be reached" in note.value for note in open_page().info)       # sources off
    live(data.load_snapshot()[0])
    assert any("could not be reached" in note.value for note in open_page().info)       # the failure is remembered
    st.cache_data.clear()                                                               # as after 15 minutes
    assert not open_page().info


# ------------------------------------------------------------------ the top of the page: the fund's rule

def test_the_hero_leads_with_the_smaller_losses_and_shows_the_notebooks_figures(tables):
    own, market = tables["measures"][STRATEGY], tables["measures"][MARKET]
    band = hero(open_page())
    assert band.index("Largest loss in 20 years") < band.index("Growth a year, compounded")
    for part in (f"Largest loss in 20 years {ex.percent(own['MaxDD'], 1)} MSCI World {ex.percent(market['MaxDD'], 1)}",
                 f"Growth a year, compounded {ex.percent(own['CAGR'])} MSCI World {ex.percent(market['CAGR'])}",
                 "One-off 10,000 € from end of Sep 2006 63,034 € MSCI World 57,425 €",
                 f"Ongoing costs a year {ex.percent(tables['ongoing_costs']['Strategie'])} No extra fund fee"):
        assert part in band, part
    whole = plain(text(open_page()))
    assert strategy.TAGLINE in whole and "A fund for long-term savers" in whole


def test_the_top_of_the_page_says_what_the_fund_aims_for_and_how_its_rule_works(tables):
    own, market = tables["measures"][STRATEGY], tables["measures"][MARKET]
    page = open_page()
    top = intro(page)
    for aim in ("Build wealth for retirement", "Lose less in long downturns", "Become steadier as retirement approaches"):
        assert aim in top, aim
    assert f"{ex.percent(own['MaxDD'], 1)}, against {ex.percent(market['MaxDD'], 1)} for MSCI World" in top
    steps = re.findall(r"<li>(.*?)</li>", next(e.value for e in page.get("html") if 'class="rule"' in e.value))
    assert len(steps) == 4
    assert "100% global equities up to age 50, 90% at 60 and 80% from 65" in plain(steps[0])
    assert "halves the equity share for the next month" in plain(steps[1])
    assert "50% in 10-year German government bonds, 40% in 2-year euro government bonds and 10% in gold" in plain(steps[2])
    assert plain(steps[3]).startswith("The fund does the trading.")
    assert "about 0.18% a year, and no extra fund fee; the backtest assumes no trading cost" in plain(steps[3])
    whole = plain(text(page))
    # what the fund does not promise, from the engine's figures
    assert "No guarantee: the fund can lose money" in whole
    assert "losses were smaller than those of MSCI World in both halves of the period" in whole
    assert "Its lead in return did not hold" in whole and "It lags in sharp recoveries" in whole
    assert ("End of October 2026: the MSCI World is above its 10-month average, so in November the fund holds the "
            "full equity share (100% equities for a saver up to 50).") in re.sub(r"<[^>]+>", "", text(page))


def test_no_text_says_that_the_client_checks_the_signal_or_trades():
    """The fund executes the rule; the client does nothing."""
    pattern = re.compile(r"\byou (check|trade|buy|sell|switch|rebalance|watch|decide)", re.I)
    for tab in TABS:
        whole = plain(text(open_page(tab)))
        assert not pattern.search(whole), (tab, pattern.search(whole))


# ------------------------------------------------------------------ the savings plan: the visitor's own

def test_the_savings_plan_opens_on_plan_b_and_states_its_amounts():
    page = open_page()
    whole = text(page)
    assert "200 € a month from age 25, 300 € from 30, 400 € from 40, 500 € from 50." in whole
    assert "lasted to age 85 in 90% of the simulated retirements" in whole
    assert "chosen above" not in whole and "is laid out from age" not in whole
    assert page.number_input(key="p_age").value == 25 and page.number_input(key="p_saved").value == 0


@pytest.mark.parametrize("age", [18, 25, 35, 59, 60])
@pytest.mark.parametrize("saved", [0, 5_000])
def test_age_and_savings_at_the_edges(age, saved):
    """Every age on offer runs, the replay and the charts follow the saving years."""
    page = open_page("Savings plan", p_age=age, p_saved=saved)
    assert not page.exception
    years = 65 - age
    replayed = min(years, 20)
    whole = plain(text(page))
    paid = small_cells(page)["Paid in"][1]
    assert paid == f"Over {ex.count(years, 'year')}" + (f", {ex.euros(saved)} of it at the start" if saved else "")
    assert f"The last {ex.count(replayed, 'year')} as this savings plan" in whole
    assert (f"Your whole plan, replayed" in whole) == (years <= 20)
    assert f"Wealth in today's euros, age {age} to 65" in whole
    fan = next(spec for spec in chart_specs(page) if "Paid in (today's euros)" in str(spec))
    low, high = fan["layer"][-1]["encoding"]["x"]["scale"]["domain"]
    assert age < low < age + 0.5 and high == 65
    if age > 25:
        assert f"Plan B is laid out from age 25; starting at {age}, you pay the amounts it sets from {age} on." in whole
    if age < 25:
        assert "Plan B is laid out from age 25; until then you pay its first amount." in whole


@pytest.mark.parametrize("plan_name", [*strategy.PLANS, "Own plan"])
@pytest.mark.parametrize("kind", ["cautious", "historical"])
def test_every_plan_and_assumption_runs_for_an_older_saver(plan_name, kind):
    page = open_page("Savings plan", p_plan=plan_name, p_kind=kind, p_age=35, p_saved=5_000)
    assert not page.exception
    assert small_cells(page)["Paid in"][1] == "Over 30 years, 5,000 € of it at the start"


def test_an_own_plan_is_paid_in_as_entered():
    page = open_page("Savings plan", p_plan="Own plan", p_first=300, p_step=0)
    assert small_cells(page)["Paid in"] == (ex.euros(300 * 12 * 40), "Over 40 years")
    only_saved = open_page("Savings plan", p_plan="Own plan", p_first=0, p_step=0, p_saved=5_000, p_age=35)
    assert not only_saved.exception and not only_saved.warning
    assert "5,000 € invested at age 35 and left for 30 years." in text(only_saved)
    empty = open_page("Savings plan", p_plan="Own plan", p_first=0, p_step=0)
    assert not empty.exception
    assert any("Enter a monthly amount or an amount already saved" in note.value for note in empty.warning)


def test_an_age_outside_the_range_in_the_address_falls_back_to_the_default():
    page = AppTest.from_file(APP, default_timeout=120)
    page.query_params["p_age"] = "99"
    page.run()
    assert not page.exception and page.number_input(key="p_age").value == 25


def test_the_last_20_years_say_that_the_plan_ended_below_the_market():
    page = open_page("Savings plan")
    rows = {row[0]: row[1:] for row in table_under(page, "The last 20 years as this savings plan")[1:]}
    assert rows["The fund"][0] == "207,592 €" and rows["MSCI World"][0] == "243,890 €"
    assert "As a monthly plan the fund ended below MSCI World over these years" in text(page)
    late = open_page("Savings plan", p_age=60)          # 2021 to 2026: no crash of 2008 to explain anything
    assert "because little money was invested" not in text(late)


# ------------------------------------------------------------------ the what-if lives in the Track record tab

def test_the_what_if_changes_the_track_record_and_nothing_else():
    fund, whatif = open_page("Track record"), open_page("Track record", filter=6)
    assert key_figures(whatif) != key_figures(fund)
    assert hero(whatif) == hero(fund) and intro(whatif) == intro(fund)
    assert "What-if: 6-month filter" in text(whatif) and "What-if" not in plain(text(fund))
    header = table_under(whatif, "All measures")[0]
    assert header[:3] == ["Measure", "What-if", "The fund's rule"]
    assert table_under(fund, "All measures")[0][:3] == ["Measure", "Strategy", "MSCI World"]
    assert "The fund&#x27;s rule<b>" in text(whatif)               # the dashed line of the fund's rule in the chart
    plan_fund, plan_whatif = open_page("Savings plan"), open_page("Savings plan", filter=6)
    assert small_cells(plan_whatif) == small_cells(plan_fund)


@pytest.mark.parametrize("months", [0, 8, 12])
def test_every_filter_length_runs(months):
    page = open_page("Track record", filter=months)
    assert not page.exception
    assert f"What-if: {'No trend filter' if months == 0 else f'{months}-month filter'}" in text(page)


def test_without_a_filter_no_month_is_marked_as_trend_down():
    """The red bands mark the months in which the rule held less equity; without a filter there are none."""
    def growth(page) -> str:
        return str(next(spec for spec in chart_specs(page) if "Equity share held" in str(spec)))

    fund, off = open_page("Track record"), open_page("Track record", filter=0)
    assert charts.DOWN in growth(fund) and "Months in which the trend was down" in text(fund)
    assert "trend down in" in text(fund)
    assert charts.DOWN not in growth(off) and "trend was down" not in text(off) and "trend down in" not in text(off)
    assert "Equity share held; the rest is in the defensive part" in text(off)


def test_a_link_with_the_filter_switched_off_works():
    """The address carries the label of the choice: "Off" for the filter switched off."""
    page = AppTest.from_file(APP, default_timeout=120)
    page.query_params["tab"] = "Track record"
    page.query_params["filter"] = "Off"
    page.run()
    assert page.session_state["filter"] == 0 and "What-if: No trend filter" in text(page)


def test_a_link_with_the_what_if_works_and_the_value_survives_a_tab_switch():
    page = AppTest.from_file(APP, default_timeout=120)
    page.query_params["tab"] = "Track record"
    page.query_params["filter"] = "6"
    page.run()
    assert page.session_state["filter"] == 6 and "What-if: 6-month filter" in text(page)
    for tab in ("Savings plan", "Track record"):           # as a click on a tab: the address and the state change
        page.query_params["tab"] = page.session_state["tab"] = tab
        page.run()
        assert not page.exception
        assert ("What-if: 6-month filter" in text(page)) == (tab == "Track record"), tab
    assert page.session_state["filter"] == 6
    page.button(key="reset").click().run()
    assert page.session_state["filter"] == 10 and "What-if" not in plain(text(page))


def test_the_track_record_shows_the_four_portfolios():
    page = open_page("Track record")
    assert table_under(page, "All measures")[0][1:5] == ["Strategy", "MSCI World", "75/25 mix", "89/11 mix"]
    rows = table_under(page, "The strategy against each benchmark")
    assert [row[0] for row in rows[1:]] == ["Against MSCI World", "Against the 75/25 mix", "Against the 89/11 mix"]
    whole = plain(text(page))
    assert "The Static 89/11 mix is there to separate the timing from the amount of equities" in whole
    assert "same equity share" not in whole and "same-share" not in whole
    assert table_under(page, "Stress periods")[0][1:5] == ["Strategy", "MSCI World", "75/25 mix", "89/11 mix"]
    assert "The strategy is about loss protection, not about beating the market" in whole
    assert "about loss protection" not in plain(text(open_page("Track record", filter=6)))


def test_trades_are_also_shown_as_the_notebook_counts_them(tables):
    """The notebook counts from January 2006, when the simulation starts; the page shows both counts."""
    trades = tables["trading"]["Umschichtungen"]
    assert trades == 33
    assert f"<b>31</b> trades ({trades} counted from January 2006, when the simulation starts)" in \
        text(open_page("Track record"))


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


def test_documents_list_their_entries_and_wait_for_the_final_files():
    page = open_page("Documents")
    whole = plain(text(page))
    for entry in ("Investor prospectus (PDF)", "Notebook", "Factsheet (PDF)", "Monthly returns (CSV)",
                  "GitHub repository"):
        assert entry in whole, entry
    assert whole.count("Added with the final version") == 2          # the prospectus and the notebook
    assert [button.label for button in page.get("link_button")] == ["Open on GitHub"]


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
    assert not page.exception and "Added with the final version" not in text(page)
    assert downloads["prospectus_button"] == b"%PDF-1.4 test"
    links = {button.label: button.proto.url for button in page.get("link_button")}
    assert links["View on GitHub"] == f"{strategy.REPO_URL}/blob/main/{relative}"
    assert links["Open in Colab"] == f"https://colab.research.google.com/github/justusfdr/fm-portfolio-app/blob/main/{relative}"


def test_the_notebook_links_point_to_the_submission_notebook():
    assert strategy.REPO_URL == "https://github.com/justusfdr/fm-portfolio-app"
    assert strategy.NOTEBOOK_FILE == "notebook/FM_Submission_Notebook.ipynb"
    assert strategy.PROSPECTUS_FILE == "documents/prospectus.pdf"


def test_the_monthly_returns_say_what_each_column_holds(monkeypatch, notebook):
    downloads = recorded_downloads(monkeypatch)
    assert not open_page("Documents").exception
    frame = pd.read_csv(io.BytesIO(downloads["returns_button"]()), index_col=0, parse_dates=True)
    assert list(frame.columns) == ["strategy_net_of_all_costs", "strategy_before_all_costs", "strategy_ongoing_cost",
                                   "strategy_equity_share", "msci_world_net_of_etf_cost", "static_75_25_net_of_costs",
                                   "static_89_11_net_of_costs", "risk_free_3m_euribor"]
    assert len(frame) == 241
    mine, theirs = frame["strategy_net_of_all_costs"].align(notebook["rule_100"], join="inner")
    assert len(mine) == 241 and (mine - theirs).abs().max() < 1e-12
    # no trading cost in the base case: before all costs minus the ongoing cost is the net return
    gap = frame["strategy_before_all_costs"] - frame["strategy_ongoing_cost"] - frame["strategy_net_of_all_costs"]
    assert gap.abs().max() < 1e-12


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
