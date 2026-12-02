"""The page itself, run headless with Streamlit's test harness.

The live sources are switched off, so the page uses the saved copy of the market data
and the tests need no network.
"""

import io
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import data
import explain as ex
import plan
import strategy
from pagetools import (APP, TABS, block, chart_specs, factsheet_download, group, hero, intro, open_page, plain, read_pdf,
                       small_cells, tab_text, table_under, text, widget_keys)

pytestmark = pytest.mark.usefixtures("offline")
STRATEGY = "Gewählte Strategie (Filter, Basis 100 %)"
MARKET = "Benchmark: 100 % MSCI World TR*"


# ------------------------------------------------------------------ the page runs, with few controls

@pytest.mark.parametrize("tab", TABS)
def test_every_tab_runs_without_an_error(tab):
    page = open_page(tab)
    assert not page.exception
    assert [t.label for t in page.tabs] == TABS


def test_only_the_savings_plan_can_be_changed():
    """No trading cost, life stage or benchmark to choose: only the plan's inputs."""
    plan_inputs = {"p_plan", "p_age", "p_saved", "p_retire", "p_kind", "p_until"}
    assert widget_keys(open_page()) == plan_inputs
    assert widget_keys(open_page("Savings plan", p_plan="Own amount")) == plan_inputs | {"p_amount"}
    assert widget_keys(open_page("Documents")) == set()
    whole = plain(text(open_page()))
    for gone in ("life stage", "Life stage", "Change an assumption", "Your scenario", "Prospectus settings",
                 "Trading cost, bps", "Compare with"):
        assert gone not in whole, gone


def test_saved_copy_is_used_and_announced_when_the_sources_fail():
    assert any("could not be reached" in note.value for note in open_page().info)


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
        "You paid in": ("186,000 €", "over 40 years")}
    whole = plain(tab_text(page, "Savings plan"))
    assert "See what you could build by retirement." in whole
    assert "Your capital could support about 1,490 € a month until" in whole
    assert "How you take your money out is up to you." in whole


def test_the_savings_plan_uses_none_of_the_analysts_words():
    whole = plain(tab_text(open_page("Savings plan"), "Savings plan")).lower()
    for word in ("paths", "percentage points", "withdrawal rate", "saving every month until 65"):
        assert word not in whole, word


def test_every_control_of_the_savings_plan_changes_the_result():
    page = open_page("Savings plan")
    assert [widget.key for widget in page.slider] == ["p_age", "p_retire"]           # no amount for a preset plan
    page.selectbox(key="p_plan").select(next(name for name in strategy.PLANS if name != strategy.PLAN)).run()
    assert small_cells(page)["You paid in"] == ("96,000 €", "over 40 years")              # 200 € for 480 months
    page.selectbox(key="p_plan").select("Own amount").run()
    assert page.slider(key="p_amount").value == 300
    assert small_cells(page)["You paid in"][0] == "144,000 €"
    page.slider(key="p_amount").set_value(500).run()
    assert small_cells(page)["You paid in"][0] == "240,000 €"
    page.slider(key="p_age").set_value(35).run()
    assert small_cells(page)["You paid in"] == ("180,000 €", "over 30 years")
    page.number_input(key="p_saved").set_value(10_000).run()
    assert small_cells(page)["You paid in"] == ("190,000 €", "over 30 years, 10,000 € of it at the start")
    page.slider(key="p_retire").set_value(67).run()
    assert small_cells(page)["Typical"][1] == "at 67, in today's money"
    assert small_cells(page)["You paid in"][0] == "202,000 €"
    cautious = small_cells(page)["Typical"][0]
    group(page, "p_kind").set_value("historical").run()
    assert small_cells(page)["Typical"][0] != cautious
    tiles = small_cells(page)
    pension = lambda: re.search(r"about ([\d,]+) € a month until", plain(text(page))).group(1)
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
    assert re.search(r"about ([\d,]+) €", plain(text(page))).group(1) == f"{round(result['pension_median'], -1):,.0f}"


def test_the_chart_shows_the_fund_only():
    page = open_page("Savings plan")
    spec = next(spec for spec in chart_specs(page) if "You paid in" in str(spec))
    assert "MSCI" not in str(spec) and "Typical" in str(spec)
    legend = plain(block(page, 'class="k band"'))
    assert legend == "Your wealth by age in today's money Typical Between “If markets disappoint” and “If markets deliver” You paid in"
    assert "[4, 3]" in str(spec)                                                      # the money paid in is dashed


def test_an_older_saver_runs_with_every_plan_and_assumption():
    for plan_name in (*strategy.PLANS, "Own amount"):
        for kind in ("cautious", "historical"):
            page = open_page("Savings plan", p_plan=plan_name, p_kind=kind, p_age=35, p_saved=5_000)
            assert not page.exception
            assert small_cells(page)["You paid in"][1] == "over 30 years, 5,000 € of it at the start"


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
    assert "age 30 to 67, then withdrawals to 90" in content and "5,000 € already saved" in content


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


def test_documents_say_whether_the_monthly_returns_match_the_notebook():
    assert "The page's monthly returns match the notebook's: 241 of 241 identical." in plain(text(open_page("Documents")))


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
