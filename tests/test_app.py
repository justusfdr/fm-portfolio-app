"""The page itself, run headless with Streamlit's test harness.

The live sources are switched off, so the page uses the saved copy of the market data
and the tests need no network.
"""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import data
import explain as ex
from pagetools import TABS, key_figures, open_page, plain, small_cells, table_under, text

pytestmark = pytest.mark.usefixtures("offline")
STRATEGY = "Gewählte Strategie (Filter, Basis 100 %)"
CHOICES = {"stage": ["build", "sixty", "retired"], "filter": [0, 6, 8, 10, 12], "cost": [0, 3, 10, 25],
           "benchmark": ["market", "static", "matched"]}         # the four assumptions and what they offer


# ------------------------------------------------------------------ the page runs

@pytest.mark.parametrize("tab", TABS)
def test_every_tab_runs_without_an_error(tab):
    page = open_page(tab)
    assert not page.exception
    assert [t.label for t in page.tabs] == TABS


def test_the_page_offers_four_assumptions_and_nothing_hidden():
    """Four choices at the top; the savings plan adds its two inputs only in its own tab."""
    page = open_page()
    assert sorted(group.key for group in page.get("button_group")) == sorted(CHOICES)
    assert not page.slider and not page.select_slider and not page.expander
    plan_page = open_page("Savings plan")
    assert sorted(group.key for group in plan_page.get("button_group")) == sorted([*CHOICES, "p_kind"])
    assert [box.key for box in plan_page.selectbox] == ["p_plan"]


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
    assert "exactly the same monthly returns as the copy" in text(page)


def test_revised_source_data_does_not_move_the_figures(live):
    """If a source changes its history, the page stays on the saved copy and says so."""
    inputs, _ = data.load_snapshot()
    revised = inputs.copy()
    revised.loc["2015-03-31", "gold_usd"] *= 1.02
    offline = key_figures(open_page())
    st.cache_data.clear()
    live(revised)
    page = open_page()
    assert any("now delivers other values" in note.value and "percentage points in one monthly return)" in note.value
               for note in page.info)
    assert key_figures(page) == offline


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


# ------------------------------------------------------------------ the prospectus view shows the notebook's numbers

def test_default_view_shows_the_notebooks_required_measures(tables):
    page = open_page()
    reference = tables["measures"][STRATEGY]
    figures = key_figures(page)
    for value in (ex.percent(reference["Ø Rendite p.a."]), ex.percent(reference["Vola p.a."]),
                  ex.number(reference["Sharpe"]), ex.percent(reference["Alpha p.a."]),
                  ex.number(reference["Information Ratio"]), ex.number(reference["Beta (nicht annualisiert)"])):
        assert f'<div class="kf-v">{value}</div>' in figures, value
    whole = text(page)
    assert "Prospectus settings" in whole and "Your scenario" not in whole
    assert page.button(key="reset").disabled
    assert f"largest loss was {ex.percent(abs(reference['MaxDD']), 1)}" in whole
    assert f"compound growth {ex.percent(reference['CAGR'])} a year" in whole
    alpha = tables["alpha"]["gegen 100 % MSCI World"]
    assert (f"t {ex.number(alpha['t (Newey-West)'])} · p {ex.number(alpha['p-Wert (zweiseitig)'], 3)}" in figures)
    # the average return is level with MSCI World, the money grew faster: the page says both
    assert "About the same average yearly return as MSCI World, with smaller swings" in whole
    market = tables["measures"]["Benchmark: 100 % MSCI World TR*"]
    assert (f"Compounded, the money still grew faster ({ex.percent(reference['CAGR'])} vs "
            f"{ex.percent(market['CAGR'])} a year)") in whole


def test_the_two_halves_are_shown_in_every_scenario_with_the_notebooks_figures(tables):
    """Under the key figures: growth and largest loss in each half, strategy against the chosen benchmark."""
    halves = tables["halves"]
    names = {"market": "100 % MSCI World TR*", "static": "Statisch 75/25"}
    own = "Gewählte Strategie (10 M, 0,5, 100 %)"
    for benchmark, name in names.items():
        page = open_page(benchmark=benchmark)
        rows = table_under(page, "Does it hold in both halves of the period?")[1:]
        assert len(rows) == 2
        for row, half in zip(rows, ("1. Hälfte", "2. Hälfte")):
            mine, theirs = halves[f"{half}|{own}"], halves[f"{half}|{name}"]
            assert row[1:3] == [ex.percent(mine["CAGR"]), ex.percent(theirs["CAGR"])], (benchmark, half)
            assert row[3] == ex.points(mine["CAGR"] - theirs["CAGR"])
            assert row[4:] == [ex.percent(mine["MaxDD"], 1), ex.percent(theirs["MaxDD"], 1)]
    whole = plain(text(open_page()))
    first = halves[f"1. Hälfte|{own}"]["CAGR"] - halves[f"1. Hälfte|{names['market']}"]["CAGR"]
    second = halves[f"2. Hälfte|{own}"]["CAGR"] - halves[f"2. Hälfte|{names['market']}"]["CAGR"]
    assert first > 0 > second
    assert (f"In the first half of the period the strategy was ahead of MSCI World by "
            f"{ex.points(first).lstrip('+')} a year, in the second half behind it by "
            f"{ex.points(-second).lstrip('+')} a year. Its lead comes from the first half.") in whole
    assert "The strategy is about loss protection, not about beating the market" in whole
    changed = plain(text(open_page(cost=25, filter=6)))
    assert "Does it hold in both halves of the period?" in changed          # the table stays in a changed scenario
    assert "about loss protection" not in changed                           # the verdict is for the prospectus only


def test_static_benchmark_shows_the_notebooks_regression(tables):
    page = open_page(benchmark="static")
    reference = tables["alpha"]["gegen statisch 75/25"]
    figures = key_figures(page)
    assert f'<div class="kf-v">{ex.percent(reference["Alpha p.a."])}</div>' in figures
    assert f'<div class="kf-v">{ex.number(reference["Beta"])}</div>' in figures
    assert (f"t {ex.number(reference['t (Newey-West)'])} · p {ex.number(reference['p-Wert (zweiseitig)'], 3)}"
            in figures)
    # differences are rounded once from the unrounded values: 9.77% - 8.00% = 1.77 pp
    active = ex.points(reference["Aktive Rendite p.a."])
    assert active == "+1.77 pp"
    assert f"Active return {active}" in figures and f"▲ {active.lstrip('+')}" in figures
    assert "Your scenario · 1 change" in text(page)


def test_the_mix_with_the_same_equity_share_is_named_after_it_and_explained(tables):
    """89/11 with the prospectus settings, as in the notebook; with another life stage the share follows."""
    page = open_page("All measures", benchmark="matched")
    whole = plain(text(page))
    assert "The 89/11 mix always holds 89% equities, the strategy's average share in this scenario" in whole
    assert "against Static 89/11 mix" in whole
    rows = table_under(page, "The strategy against each benchmark")
    assert [row[0] for row in rows[1:]] == ["Against MSCI World", "Against the 75/25 mix", "Against the 89/11 mix"]
    reference = tables["matched"]
    assert rows[3][1] == ex.points(reference["Aktive Rendite p.a."]) == "+0.69 pp"      # the notebook prints +0.7%
    assert rows[3][4] == ex.number(reference["Information Ratio"]) == "0.16"           # and 0.16
    assert "Active return +0.69 pp" in key_figures(page)
    header = table_under(page, "Performance measures")[0]
    assert header[:6] == ["Measure", "Strategy", "Prospectus", "75/25 mix", "MSCI World", "89/11 mix"]
    older = plain(text(open_page(benchmark="matched", stage="retired")))
    share = round(tables["shares"]["T80"] * 100)                 # the notebook's average equity share from 65
    assert share == 72
    assert f"The {share}/{100 - share} mix always holds {share}% equities" in older and "89/11" not in older
    assert "The 89/11 mix always holds" not in plain(text(open_page()))      # explained only when it is chosen


@pytest.mark.parametrize("stage, name", [("sixty", "Filter, Basis 90 % (Alter 60)"),
                                         ("retired", "Filter, Basis 80 % (ab Alter 65)")])
def test_life_stages_show_the_notebooks_numbers(tables, stage, name):
    page = open_page(stage=stage)
    reference = tables["risk"][name]
    assert f'<div class="kf-v">{ex.percent(reference["Vola p.a."])}</div>' in key_figures(page)
    assert f"largest loss was {ex.percent(abs(reference['Max. Verlust vom Höchststand']), 1)}" in text(page)


@pytest.mark.parametrize("months", [6, 8, 12])
def test_other_filter_lengths_show_the_notebooks_grid(tables, months):
    """Every filter length on offer is a row of the notebook's parameter grid."""
    reference = tables["grid"][f"SMA {months} M, Faktor 0.5, Basis 100%"]
    page = open_page("All measures", filter=months)
    rows = {row[0]: row for row in table_under(page, "Performance measures")[1:]}
    assert rows["Compound growth p.a."][1] == ex.percent(reference["CAGR"])
    assert rows["Maximum drawdown"][1] == ex.percent(reference["MaxDD"])
    assert rows["Sharpe ratio"][1] == ex.number(reference["Sharpe"])


@pytest.mark.parametrize("bps", [0, 3, 10, 25])
def test_other_trading_costs_show_the_notebooks_cost_table(tables, bps):
    """The trading costs on offer are the rows of the notebook's sensitivity table; 0 is the base case."""
    reference = tables["costs"][f"{bps} bp"]
    page = open_page("All measures", cost=bps)
    rows = {row[0]: row for row in table_under(page, "Performance measures")[1:]}
    assert rows["Compound growth p.a."][1] == ex.percent(reference["CAGR"])
    assert rows["Sharpe ratio"][1] == ex.number(reference["Sharpe"])


def test_plan_a_and_the_historical_assumption(tables):
    cells = small_cells(open_page("Savings plan", p_plan="Plan A: 200 € a month", p_kind="historical"))
    reference = tables["plans"]["A|Strategie (Lebenszyklus)|hist"]
    assert cells["Paid in"] == (ex.euros(96_000), "Over 40 years")
    assert cells["Typical outcome at 65"][0] == ex.euros(reference["Vermögen real Median (€)"])
    assert cells["Pension a month"][0] == ex.euros(reference["Rente pro Monat real, Median-Kapital (€)"])


def test_trades_are_also_shown_as_the_notebook_counts_them(tables):
    """The notebook counts from January 2006, when the simulation starts; the page shows both counts."""
    trades = tables["trading"]["Umschichtungen"]
    assert trades == 33
    assert f"<b>31</b> trades ({trades} counted from January 2006, when the simulation starts)" in text(open_page())


# ------------------------------------------------------------------ changing assumptions

def test_changing_an_assumption_marks_the_scenario_and_reset_restores_it():
    before = key_figures(open_page())
    page = open_page(cost=10)
    whole = text(page)
    assert "Your scenario · 1 change" in whole and "With the prospectus settings" in whole
    assert "Prospectus settings<b>" in whole                      # the dashed line of the prospectus in the chart
    assert key_figures(page) != before
    assert not page.button(key="reset").disabled
    page.button(key="reset").click().run()
    assert key_figures(page) == before
    assert "Your scenario" not in text(page)


def test_every_choice_runs_on_every_tab():
    """Each option of each assumption once, the other three at their prospectus values, and all at their last."""
    defaults = {"stage": "build", "filter": 10, "cost": 0, "benchmark": "market"}
    scenarios = [{**defaults, key: value} for key, values in CHOICES.items() for value in values]
    scenarios.append({key: values[-1] for key, values in CHOICES.items()})
    for n, scenario in enumerate(scenarios):
        tab = TABS[n % len(TABS)]
        assert not open_page(tab, **scenario).exception, (tab, scenario)


def test_filter_off_equals_the_market():
    page = open_page(filter=0)
    whole = text(page)
    assert not page.exception
    assert "the trend filter is off" in whole and "trend filter is switched off" in whole
    assert '<div class="kf-v">1.00</div>' in key_figures(page)          # beta against MSCI World
    assert "Your scenario · 1 change" in whole


def test_filter_off_reads_sensibly_on_every_tab():
    """With the filter off and a base of 100% the strategy is MSCI World itself."""
    risk = text(open_page("Risk", filter=0))
    assert "on average level with MSCI World" in risk and "0.0 pp level" not in risk
    method = text(open_page("Method & data", filter=0))
    assert "Switched off in this scenario: the equity share stays at the base." in method
    assert "so the target for the next month" not in method
    plan = open_page("Savings plan", filter=0)
    assert not plan.exception and "ended below MSCI World over these years" not in text(plan)


def test_trend_filter_reads_the_same_in_the_note_and_the_tagline():
    """At 60 the base is 90%: the note under the choices adds what the cut comes to."""
    page = text(open_page(stage="sixty", filter=12))
    assert "it is cut to 50% of that, 45%." in page
    assert "with a 12-month trend filter" in page and "10-month trend filter" not in page


def test_the_band_compares_with_the_chosen_benchmark():
    page = open_page(benchmark="static")
    hero = plain(next(element.value for element in page.get("html") if 'class="hero-figs"' in element.value))
    assert "Maximum drawdown" in hero and "75/25 mix" in hero and "MSCI World" not in hero


# ------------------------------------------------------------------ the savings plan

def test_savings_plan_states_its_amounts_and_its_scope():
    whole = text(open_page("Savings plan"))
    assert "200 € a month from age 25, 300 € from 30, 400 € from 40, 500 € from 50." in whole
    assert "life stage and benchmark do not apply here" in whole
    assert "lasted to age 85 in 90% of the simulated retirements" in whole
    assert "Safe withdrawal" not in whole and "Certainty" not in whole


def test_stage_and_benchmark_do_not_move_the_savings_plan(tables):
    reference = tables["plans"]["B|Strategie (Lebenszyklus)|fwd"]
    cells = small_cells(open_page("Savings plan", benchmark="static", stage="retired"))
    assert cells["Typical outcome at 65"][0] == ex.euros(reference["Vermögen real Median (€)"])


def test_an_own_plan_is_paid_in_as_entered():
    page = open_page("Savings plan", p_plan="Own plan", p_first=300, p_step=0)
    assert not page.exception
    assert small_cells(page)["Paid in"] == (ex.euros(300 * 12 * 40), "Over 40 years")
    empty = open_page("Savings plan", p_plan="Own plan", p_first=0, p_step=0)
    assert not empty.exception and any("Enter a monthly amount" in note.value for note in empty.warning)


def test_the_last_20_years_say_that_the_plan_ended_below_the_market():
    page = open_page("Savings plan")
    rows = {row[0]: row[1:] for row in table_under(page, "The last 20 years as this savings plan")[1:]}
    assert rows["Strategy"][0] == "207,592 €" and rows["MSCI World"][0] == "243,890 €"
    assert "As a monthly plan the strategy ended below MSCI World over these years" in text(page)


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
        assert "Change an assumption" in text(page)
    finally:
        before["explain"]._seen_mtime += 5
        sys.modules.update(before)              # the other tests patch these module objects
