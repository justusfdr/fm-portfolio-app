"""The page itself, run headless with Streamlit's test harness.

The live sources are switched off, so the page uses the saved copy of the market data
and the tests need no network.
"""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import data
import explain as ex
from pagetools import APP, TABS, key_figures, open_page, plain, small_cells, table_under, text

pytestmark = pytest.mark.usefixtures("offline")
STRATEGY = "Gewählte Strategie (Filter, Basis 100 %)"


# ------------------------------------------------------------------ the page runs

@pytest.mark.parametrize("tab", TABS)
def test_every_tab_runs_without_an_error(tab):
    page = open_page(tab)
    assert not page.exception
    assert [t.label for t in page.tabs] == TABS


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


def test_static_benchmark_shows_the_notebooks_regression(tables):
    page = open_page(benchmark="static")
    reference = tables["alpha"]["gegen statisch 75/25"]
    figures = key_figures(page)
    assert f'<div class="kf-v">{ex.percent(reference["Alpha p.a."])}</div>' in figures
    assert f'<div class="kf-v">{ex.number(reference["Beta"])}</div>' in figures
    assert (f"t {ex.number(reference['t (Newey-West)'])} · p {ex.number(reference['p-Wert (zweiseitig)'], 3)}"
            in figures)
    # differences are rounded once from the unrounded values: 1.65 pp, although 9.81% - 8.15% = 1.66
    active = ex.points(reference["Aktive Rendite p.a."])
    assert active == "+1.65 pp"
    assert f"Active return {active}" in figures and f"▲ {active.lstrip('+')}" in figures
    assert "Your scenario · 1 change" in text(page)


@pytest.mark.parametrize("stage, name", [("sixty", "Filter, Basis 90 % (Alter 60)"),
                                         ("retired", "Filter, Basis 80 % (ab Alter 65)")])
def test_life_stages_show_the_notebooks_numbers(tables, stage, name):
    page = open_page(stage=stage)
    reference = tables["risk"][name]
    assert f'<div class="kf-v">{ex.percent(reference["Vola p.a."])}</div>' in key_figures(page)
    assert f"largest loss was {ex.percent(abs(reference['Max. Verlust vom Höchststand']), 1)}" in text(page)


def test_crash_test_shows_the_notebooks_numbers(tables):
    whole = text(open_page("Savings plan"))
    crash = tables["crash"]["Crash mit 60 Jahren|F GEWÄHLT"]
    assert f'<span class="neg">{ex.percent(crash["Verlust durch den Crash"], 1)}</span>' in whole
    for key in ("Vermögen 65 ohne Crash (T€)", "Vermögen 65 mit Crash (T€)"):
        assert f">{ex.euros(round(crash[key] * 1e3, -3))}</td>" in whole               # 389,000 € and 293,000 €


def test_plan_a_and_the_historical_assumption(tables):
    cells = small_cells(open_page("Savings plan", p_plan="Plan A: 200 € a month", p_kind="historical"))
    reference = tables["plans"]["A|Strategie (Lebenszyklus)|hist"]
    assert cells["Paid in"] == (ex.euros(96_000), "Over 40 years")
    assert cells["Typical outcome at 65"][0] == ex.euros(reference["Vermögen real Median (€)"])
    assert cells["Pension a month"][0] == ex.euros(reference["Rente pro Monat real, Median-Kapital (€)"])


def test_trades_and_turnover_are_also_shown_as_the_notebook_counts_them(tables):
    """The notebook counts from January 2006, when the simulation starts; the page shows both counts."""
    trades, turnover = tables["trading"]["Umschichtungen"], ex.percent(tables["trading"]["Umsatz p.a."], 0)
    assert (trades, turnover) == (33, "144%")
    robustness = text(open_page("Robustness & costs"))
    assert f">{trades} counted from January 2006<" in robustness and f">{turnover} counted from January 2006<" in robustness
    performance = text(open_page("Performance"))
    assert f"<b>31</b> trades ({trades} counted from January 2006, when the simulation starts)" in performance
    assert f"Counted from January 2006, when the simulation starts, it is {trades} resets and {turnover} a year." \
        in performance
    shorter = text(open_page("Performance", period=("Jan 2010", "Oct 2026")))
    assert "from January 2006" not in shorter                     # another period has only its own count


# ------------------------------------------------------------------ changing assumptions

def test_changing_an_assumption_marks_the_scenario_and_reset_restores_it():
    page = open_page()
    before = key_figures(page)
    page.slider(key="cost").set_value(50).run()
    whole = text(page)
    assert "Your scenario · 1 change" in whole and "was 10 bps" in whole
    assert "With the prospectus settings" in whole
    assert key_figures(page) != before
    assert not page.button(key="reset").disabled
    page.button(key="reset").click().run()
    assert key_figures(page) == before
    assert "Your scenario" not in text(page)


def test_filter_off_equals_the_market():
    page = open_page(keep=100)
    whole = text(page)
    assert not page.exception
    assert '<div class="v">Off</div>' in whole
    assert '<div class="kf-v">1.00</div>' in key_figures(page)          # beta against MSCI World


def test_a_too_short_period_is_extended_to_three_years():
    page = open_page(period=("Jan 2020", "Jun 2020"))
    assert not page.exception
    assert page.select_slider(key="period").value == ("Jan 2020", "Dec 2022")
    assert "Jan 2020 – Dec 2022" in text(page)


def test_a_link_with_a_too_short_period_also_moves_the_slider():
    page = AppTest.from_file(APP, default_timeout=120)
    page.query_params["period"] = ["Jan 2020", "Jun 2020"]
    page.run()
    assert not page.exception
    assert page.select_slider(key="period").value == ("Jan 2020", "Dec 2022")
    assert "Jan 2020 – Dec 2022" in text(page)


def test_glide_path_cannot_rise_again():
    page = open_page("Portfolio & rule", stage="retired", at60=70, at65=90)
    assert not page.exception
    assert "From 65 · base 70%" in text(page)


def test_extreme_settings_do_not_break_any_tab():
    extreme = dict(months=14, keep=0, band=0, cost=50, at60=50, at65=50, stage="retired",
                   period=("Mar 2015", "Feb 2018"), benchmark="static")
    for tab in TABS:
        assert not open_page(tab, **extreme).exception, tab
    plan = dict(p_plan="Own plan", p_first=0, p_step=0, p_capital=50_000, p_start=60, p_retire=65, p_end=76,
                p_kind="historical", p_safety=95)
    assert not open_page("Savings plan", **plan).exception


def test_a_crash_that_raises_wealth_is_not_called_a_loss():
    """With equities sold completely in a downtrend, the crash months beat the cautious assumption."""
    whole = text(open_page("Savings plan", keep=0, at60=70, at65=50))
    assert "raises the wealth at 65 by <b>2.2%</b> with the strategy" in whole
    assert '<span class="pos">+2.2%</span>' in whole
    assert '<span class="neg">−50.3%</span>' in whole


def test_a_cut_inside_the_tolerance_band_is_explained():
    """Base 100%, cut to 90%, band 10 pp: the target never moves more than the band, so nothing is traded."""
    performance = text(open_page("Performance", keep=90, band=10))
    assert "<b>0</b> trades" in performance
    assert "the equity weight was never reset" in performance
    assert "in those the equity share was cut" not in performance
    assert "never led to a trade" in text(open_page("Portfolio & rule", keep=90, band=10))


def test_filter_off_reads_sensibly_on_every_tab():
    """With the filter off and a base of 100% the strategy is MSCI World itself."""
    risk = text(open_page("Risk", keep=100))
    assert "on average level with MSCI World" in risk and "0.0 pp level" not in risk
    assert "information ratio is not defined" in text(open_page("Performance", keep=100))
    assert "The filter is off, so the target stays at the base of <b>100%</b> equities." in \
        text(open_page("Portfolio & rule", keep=100))


def test_a_period_without_a_stress_period_says_so_once():
    risk = text(open_page("Risk", period=("Jan 2012", "Dec 2014")))
    assert risk.count("No stress period") == 1


def test_a_plan_with_only_a_starting_capital():
    whole = text(open_page("Savings plan", p_plan="Own plan", p_first=0, p_step=0, p_capital=50_000))
    assert "50,000 € invested at age 25 and left for 40 years." in whole
    assert "paid in over" not in whole
    assert "At the start, age 25" in whole


def test_an_alpha_with_t_below_two_can_still_pass_at_five_percent():
    """t = 1.98 gives p = 0.047: the page decides by the p-value it shows."""
    figures = key_figures(open_page(stage="retired", at60=55, at65=55))
    assert "t 1.98 · p 0.047" in figures and "One test of several" in figures


def test_negative_sharpe_ratios_are_shown_but_not_ranked():
    page = open_page(period=("Oct 2006", "Sep 2009"))
    assert "Neither earned more than the risk-free rate in this period: Sharpe ratio −0.25 vs −0.67." in text(page)
    assert '<span class="pill neutral">▲ 0.42</span>' in key_figures(page)


def test_savings_plan_states_its_amounts_and_its_scope():
    whole = text(open_page("Savings plan"))
    assert "200 € a month from age 25, 300 € from 30, 400 € from 40, 500 € from 50." in whole
    assert "Life stage, period, benchmark and amount do not apply here" in whole
    assert "lasted to age 85 in 90% of the simulated retirements" in whole
    assert "Safe withdrawal" not in whole and "Certainty" not in whole
    late = text(open_page("Savings plan", p_start=60, p_kind="historical"))
    assert "The plan sets the amount by age" in late and "Starting at 60: 500 € a month from age 60." in late
    assert "this test uses it also when the historical assumption is chosen above" in late


def test_period_and_benchmark_do_not_move_the_savings_plan(tables):
    reference = tables["plans"]["B|Strategie (Lebenszyklus)|fwd"]
    cells = small_cells(open_page("Savings plan", period=("Jan 2012", "Dec 2014"), benchmark="static",
                                  stage="retired", amount=50_000))
    assert cells["Typical outcome at 65"][0] == ex.euros(reference["Vermögen real Median (€)"])



# ------------------------------------------------------------------ the band at the top

def hero_plan(page: AppTest) -> str:
    return plain(next(element.value for element in page.get("html") if 'class="hero-plan"' in element.value))


def test_the_band_shows_the_savings_plan_with_the_figures_of_its_tab():
    """The two plan figures in the band are those of "How it went" in the Savings plan tab."""
    page = open_page("Savings plan")
    rows = {row[0]: row[1:] for row in table_under(page, "How it went")[1:]}
    band = hero_plan(page)
    assert rows["Strategy"][0] == "203,244 €" and rows["MSCI World"][0] == "243,890 €"
    assert "72,000 € paid in became 203,244 € MSCI World 243,890 €" in band
    assert f"Lowest point against the money paid in {rows['Strategy'][2]} MSCI World {rows['MSCI World'][2]}" in band


def test_the_band_compares_with_the_chosen_benchmark():
    page = open_page("Savings plan", benchmark="static")
    rows = {row[0]: row[1:] for row in table_under(page, "How it went")[1:]}
    assert f"became 203,244 € 75/25 mix {rows['75/25 mix'][0]}" in hero_plan(page)
    hero = plain(next(element.value for element in page.get("html") if 'class="hero-figs"' in element.value))
    assert "Maximum drawdown" in hero and "75/25 mix" in hero and "MSCI World" not in hero


def test_trend_filter_reads_the_same_in_chip_text_and_tagline():
    """At 60 the base is 90%: the chip names the cut as a share of the base, the text adds the result."""
    page = text(open_page(stage="sixty", months=12))
    assert "12 months · cut to 50% of base" in page
    assert "it is cut to 50% of that, 45%." in page
    assert "with a 12-month trend filter" in page and "10-month trend filter" not in page
    assert "trend filter is switched off" in text(open_page(keep=100))
