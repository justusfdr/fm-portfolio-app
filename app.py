"""Streamlit app: change an assumption and see the strategy against its benchmarks.

Run locally:  streamlit run app.py

The page opens on the prospectus settings. data.py loads the market data,
backtest.py runs the allocation rule and measures the result, plan.py runs
the savings plan; the same formulas are used in the group's notebook. The
strategy's settings and texts live in strategy.py, charts.py draws the
charts, explain.py words the results and style.css gives the page its look.
The settings sit in the scenario card near the top of the page.
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import backtest as bt
import charts
import data
import explain as ex
import factsheet
import plan
import strategy

HERE = Path(__file__).parent
st.set_page_config(page_title=f"{strategy.NAME} · Backtest", page_icon=":material/monitoring:",
                   layout="wide")
st.html(HERE / "style.css")

BIND = "query-params"                 # settings live in the page address, so a scenario can be shared
CUR = "€"
STATIC, MARKET = "static", "market"
STAGES = {"build": "Up to 50", "sixty": "At 60", "retired": "From 65"}    # life stage -> point of the glide path
STAGE_MARK = {"build": 35, "sixty": 60, "retired": 72}                    # where the chart marks that stage
MONTH_LABELS = [f"{m:%b %Y}" for m in pd.period_range(strategy.FIRST_MONTH, strategy.LAST_MONTH, freq="M")]
CHIPS = {"Max": None, "10Y": 120, "5Y": 60, "3Y": 36}                     # months
MIN_MONTHS = 36
OWN_PLAN = "Own plan"
KINDS = {"cautious": "Cautious", "historical": "Historical"}
SERIES = ["Strategy", "Benchmark", "Second benchmark"]

PROSPECTUS = {                        # the settings of the investor prospectus
    "stage": "build",
    "months": strategy.TREND_MONTHS,
    "keep": round(strategy.RISK_OFF_FACTOR * 100),
    "band": round(strategy.TOLERANCE_BAND * 100),
    "cost": strategy.COST_BPS,
    "period": (MONTH_LABELS[0], MONTH_LABELS[-1]),
    "benchmark": strategy.BENCHMARK,
    "at60": round(strategy.GLIDE_PATH[1][1] * 100),
    "at65": round(strategy.GLIDE_PATH[2][1] * 100),
}
VIEW = {"amount": 10_000, "show_as": CUR}       # how results are shown; not a scenario change
PLAN = {"p_plan": strategy.PLAN, "p_first": 200, "p_step": 50, "p_every": 5, "p_capital": 0,
        "p_start": strategy.PLAN_START_AGE, "p_retire": strategy.RETIREMENT_AGE, "p_end": strategy.END_AGE,
        "p_kind": "cautious", "p_premium": strategy.EQUITY_RISK_PREMIUM * 100, "p_inflation": strategy.INFLATION * 100,
        "p_yield": 0.0, "p_safety": strategy.SAFETY_LEVEL}


# ==========================================================================
# Data: live from Yahoo Finance, FRED and the ECB, with the saved copy as a backup
# ==========================================================================

@st.cache_data(ttl="6h", show_spinner=False)
def download_live_data() -> tuple[pd.DataFrame, dict]:
    """The data from the live sources. A successful download is kept for six hours; a failure is not kept."""
    return data.download_inputs(), data.download_curve()


@st.cache_data(ttl="15m", show_spinner="Loading market data from Yahoo Finance, FRED and the ECB…")
def load_live_data() -> tuple[pd.DataFrame, dict] | None:
    """The data from the live sources, or None if one of them fails.

    A failure is remembered for 15 minutes for all visitors, so a slow or blocked source delays
    the page once in that time and not for everyone, and the sources are soon tried again.
    """
    try:
        return download_live_data()
    except Exception:                                  # any failure of a source: the saved copy is used
        return None


def load_data() -> dict:
    """The monthly input series and the ECB curve, with a note on where they come from.

    The live sources are tried first. The sample ends in October 2026, so they should deliver
    exactly what the saved copy holds, and the page then runs on the live data ("live"). If a
    source cannot be reached ("unreachable"), or now delivers other values than the saved copy
    ("revised"), the saved copy is used, so the figures stay those the prospectus was written from.
    """
    saved_inputs, saved_curve = data.load_snapshot()
    saved = {"inputs": saved_inputs, "curve": saved_curve, "saved_on": pd.Timestamp(saved_curve["downloaded"]),
             "difference": 0.0, "curve_changed": False}
    live = load_live_data()
    if live is None:
        return {**saved, "status": "unreachable"}
    inputs, curve = live
    difference = data.largest_difference(inputs, saved_inputs)
    same_curve = abs(curve["spot_30y_percent"] - saved_curve["spot_30y_percent"]) < 1e-9
    if difference < 1e-9 and same_curve:
        return {**saved, "inputs": inputs, "curve": curve, "status": "live"}
    return {**saved, "status": "revised", "difference": difference if difference >= 1e-9 else 0.0,
            "curve_changed": not same_curve}


@st.cache_data(show_spinner="Simulating the savings plan…", max_entries=48)
def simulate_variants(block_returns: pd.DataFrame, shares: dict, fees: dict, paid: np.ndarray, kind: str,
                      bond: float, premium: float, retirement_age: int, end_age: int, safety: int,
                      common: dict) -> dict:
    """The savings plan in all four portfolios (cached: the same inputs give the same paths)."""
    return {variant: plan.simulate_plan(block_returns, shares, fees, paid=paid, variant=variant, kind=kind,
                                        bond_return=bond, risk_premium=premium, retirement_age=retirement_age,
                                        end_age=end_age, safety=safety, **common)
            for variant in plan.VARIANTS}


market = load_data()
returns = data.building_block_returns(market["inputs"])
bond_return = data.expected_bond_return(market["curve"])


# ==========================================================================
# Settings: session state, callbacks and the scenario card
# ==========================================================================

def reset_to_prospectus():
    for key, value in PROSPECTUS.items():
        st.session_state[key] = value


def month_key(label: str) -> str:
    """'Oct 2006' -> '2006-10'."""
    return str(pd.period_range(strategy.FIRST_MONTH, strategy.LAST_MONTH, freq="M")[MONTH_LABELS.index(label)])


def fit_period(period: tuple[str, str]) -> tuple[str, str]:
    """Keep a (first month, last month) pair at least MIN_MONTHS long."""
    first, last = MONTH_LABELS.index(period[0]), MONTH_LABELS.index(period[1])
    if last - first + 1 < MIN_MONTHS:
        last = min(len(MONTH_LABELS) - 1, first + MIN_MONTHS - 1)
        first = max(0, last - MIN_MONTHS + 1)
    return MONTH_LABELS[first], MONTH_LABELS[last]


def chip_range(chip: str) -> tuple[str, str]:
    n = CHIPS[chip]
    return (MONTH_LABELS[0] if n is None else MONTH_LABELS[-n]), MONTH_LABELS[-1]


def chip_for(period: tuple[str, str]) -> str | None:
    return next((c for c in CHIPS if chip_range(c) == tuple(period)), None)


def apply_chip():
    """Period buttons above the chart: set the period (clicking the active one changes nothing)."""
    if st.session_state["chip"] is not None:
        st.session_state["period"] = chip_range(st.session_state["chip"])


def section(title: str, first: bool = False):
    st.html(f'<div class="side-h{" first" if first else ""}">{title}</div>')


def glide_path(s: dict) -> list[tuple[float, float]]:
    """The glide path of a set of settings; the share from 65 never exceeds the share at 60."""
    (age0, share0), (age1, _), (age2, _) = strategy.GLIDE_PATH
    return [(age0, share0), (age1, s["at60"] / 100), (age2, min(s["at65"], s["at60"]) / 100)]


def rule_inputs(s: dict) -> dict:
    """The rule of a set of settings, as arguments of the engine (without base and period)."""
    return dict(months=s["months"], risk_off=s["keep"] / 100, band=s["band"] / 100, cost_bps=s["cost"])


def scenario_inputs(s: dict) -> dict:
    """Turn the settings into the arguments of backtest.evaluate_scenario."""
    base = glide_path(s)[list(STAGES).index(s["stage"])][1]
    return dict(base=base, first_month=month_key(s["period"][0]), last_month=month_key(s["period"][1]),
                **rule_inputs(s))


def open_plan():
    """The "Open the savings plan" button in the band at the top: opens that tab and scrolls down to it."""
    st.session_state["tab"] = "Savings plan"
    st.session_state["scroll_to_tabs"] = True


def plan_in_words() -> str:
    """The default savings plan in one phrase, e.g. "200 € a month from 25, rising to 500 € from 50, ...". """
    steps = strategy.PLANS[strategy.PLAN]
    text = f"{eur(steps[0][1])} a month from age {steps[0][0]:.0f}"
    if len(steps) > 1:
        text += f", rising step by step to {eur(steps[-1][1])} from {steps[-1][0]:.0f}"
    return text + f", until retirement at {PLAN['p_retire']}"


@st.cache_data(show_spinner=False, max_entries=48)
def replay_default_plan(block_inputs: pd.DataFrame, rule: dict, path: list) -> dict:
    """The plan of the prospectus over the last 20 years, in the strategy and both benchmarks (after fund costs).

    The same calculation as "How it went" in the Savings plan tab with its default inputs.
    """
    blocks = bt.life_stage_blocks(block_inputs, glide_path=path, **rule)
    n_saving = int((PLAN["p_retire"] - PLAN["p_start"]) * 12)
    paid = plan.contributions(n_saving, PLAN["p_start"], strategy.PLANS[strategy.PLAN])[:240]
    return {key: plan.historical_plan(blocks.returns, blocks.fees, paid=paid, variant=variant,
                                      start_age=PLAN["p_start"], start_capital=float(PLAN["p_capital"]),
                                      inflation=PLAN["p_inflation"] / 100, glide_path=path)
            for key, variant in (("strategy", plan.LIFECYCLE), (MARKET, plan.EQUITY), (STATIC, plan.STATIC))}


def plan_assumption(kind: str, bond: float, premium: float) -> str:
    """The return assumption of the savings plan in words (bond: expected bond return, premium: as a decimal)."""
    if kind == "cautious":
        return f"cautious returns: bonds {bond:.2%}, equities {bond + premium:.2%} a year before fund costs"
    return "historical returns of 2006–2026"


def default_savings_plan(rule: dict, path: list) -> factsheet.SavingsPlan:
    """The savings plan with the inputs its tab opens with, for a factsheet downloaded while another tab is open."""
    start, retire, end = PLAN["p_start"], PLAN["p_retire"], PLAN["p_end"]
    paid = plan.contributions(int((retire - start) * 12), start, strategy.PLANS[strategy.PLAN])
    blocks = bt.life_stage_blocks(returns, glide_path=path, **rule)
    bond, premium = bond_return + PLAN["p_yield"] / 100, PLAN["p_premium"] / 100
    common = dict(start_age=start, start_capital=float(PLAN["p_capital"]), inflation=PLAN["p_inflation"] / 100,
                  glide_path=path)
    results = {variant: plan.simulate_plan(blocks.returns, blocks.shares, blocks.fees, paid=paid, variant=variant,
                                           kind=PLAN["p_kind"], bond_return=bond, risk_premium=premium,
                                           retirement_age=retire, end_age=end, safety=PLAN["p_safety"], **common)
               for variant in plan.VARIANTS}
    history = {variant: plan.historical_plan(blocks.returns, blocks.fees, paid=paid[:240], variant=variant, **common)
               for variant in (plan.LIFECYCLE, plan.EQUITY, plan.STATIC)}
    return factsheet.SavingsPlan(results, strategy.PLAN, start, retire, end, PLAN["p_safety"],
                                 start_capital=float(PLAN["p_capital"]), schedule=ex.schedule_text(paid, start),
                                 assumption=plan_assumption(PLAN["p_kind"], bond, premium), history=history)


def request_tour():
    """The "Take the tour" button: the onboarding tour reads this flag."""
    st.session_state["tour_requested"] = True
    st.session_state["tour_count"] = st.session_state.get("tour_count", 0) + 1     # each click starts it anew


# The dark band at the top is placed first and filled once the figures are known.
hero = st.container(key="tour-hero")

# The scenario card: life stage and benchmark at hand, everything else behind "Adjust assumptions".
with st.container(key="tour-scenario"):
    with st.container(horizontal=True, key="scn_head", vertical_alignment="center", gap="small"):
        st.html('<div class="scn-title"><h2>Scenario</h2><span>The assumptions behind every figure on this page. '
                'The savings plan has further inputs in its tab.</span></div>')
        badge_slot = st.container(horizontal=True, key="tour-badge", vertical_alignment="center", gap="small",
                                  width="content")         # the prospectus badge and Reset, filled below
    with st.container(horizontal=True, key="scn_row", vertical_alignment="bottom", gap="medium"):
        with st.container(key="scn_stage", width="content"):
            stage = st.segmented_control("Investor's life stage", list(STAGES), default=PROSPECTUS["stage"],
                                         format_func=STAGES.get, required=True, key="stage", bind=BIND,
                                         help="Sets the base equity share from the glide path: 100% up to 50, "
                                              "then less towards 65.")
        with st.container(key="scn_bench", width="content"):
            benchmark = st.segmented_control(
                "Compare with", list(strategy.BENCHMARKS), default=PROSPECTUS["benchmark"],
                format_func=lambda key: strategy.BENCHMARKS[key][0], required=True, key="benchmark", bind=BIND,
                help=" ".join(f"**{name}:** {text}." for name, _, text in strategy.BENCHMARKS.values()))
    scenario_notes = st.empty()                        # base share at this stage, filled once it is known
    chips_slot = st.empty()                            # the rule as read-only chips, filled below
    with st.container(key="adjust"):
        with st.expander("Adjust assumptions", icon=":material/tune:"):
            st.html('<div class="pop-sub">Trend filter, tolerance band, trading cost, glide path, period and '
                    'amount: everything else the backtest depends on. Every figure on the page follows them.</div>')
            rule_col, rest_col = st.columns(2, gap="large")
            with rule_col:
                section("Allocation rule", first=True)
                months = st.slider("Trend filter length", 6, 14, PROSPECTUS["months"], format="%d months",
                                   key="months", bind=BIND,
                                   help="At each month-end the equity index is compared with its own average "
                                        "over this many month-ends. While it is below, the equity share is cut.")
                keep = st.slider("Equity kept while the trend is down", 0, 100, PROSPECTUS["keep"], step=10,
                                 format="%d%%", key="keep", bind=BIND,
                                 help="Share of the base equity weight that stays invested while the trend is "
                                      "down. 100% switches the filter off; 0% leaves equities completely.")
                band = st.slider("Tolerance band", 0, 10, PROSPECTUS["band"], format="%d pp", key="band",
                                 bind=BIND,
                                 help="The equity weight is reset only when it is more than this many "
                                      "percentage points away from its target. A wider band means fewer trades.")
                cost = st.slider("Trading cost", 0, 50, PROSPECTUS["cost"], step=5, format="%d bps", key="cost",
                                 bind=BIND, help="Charged on every euro bought or sold when the weight is reset. "
                                                 "100 bps = 1%.")
                section("Glide path")
                at60 = st.slider("Base equity share at 60", 50, 100, PROSPECTUS["at60"], step=5, format="%d%%",
                                 key="at60", bind=BIND)
                at65 = st.slider("Base equity share from 65", 50, 100, PROSPECTUS["at65"], step=5,
                                 format="%d%%", key="at65", bind=BIND)
                st.caption("Up to 50 the base is 100%; between the ages it moves in a straight line."
                           + (f" The share from 65 cannot be above the share at 60, so {at60}% is used."
                              if at65 > at60 else ""))
            with rest_col:
                section("Period", first=True)
                if "period" in st.session_state:   # a link or the slider may ask for less than three years
                    try:
                        st.session_state["period"] = fit_period(tuple(st.session_state["period"]))
                    except (ValueError, IndexError):       # not a pair of months of the sample
                        st.session_state["period"] = PROSPECTUS["period"]
                period = st.select_slider("Period", MONTH_LABELS, PROSPECTUS["period"], key="period", bind=BIND,
                                          label_visibility="collapsed")
                if tuple(period) != fit_period(tuple(period)) and not st.session_state.get("refit"):
                    st.session_state["refit"] = True       # a link asked for less than three years:
                    st.rerun()                             # the next run widens the slider before it is drawn
                st.session_state["refit"] = False
                st.caption("At least three years. The Max, 10Y, 5Y and 3Y buttons above the chart set this "
                           "range.")
                section("Your investment")
                amount = st.number_input(f"One-off amount invested at the start ({CUR})", 100, 10_000_000,
                                         VIEW["amount"], step=1_000, key="amount", bind=BIND)
                st.caption("Changes the money figures only; the key figures stay the same. Monthly savings are "
                           "in the Savings plan tab.")
                section("Sharing")
                st.caption(f"Settings are kept in the page address, so a scenario can be shared. "
                           f"Code: [GitHub]({strategy.REPO_URL}).")

saved_on = f"{market['saved_on']:%d %B %Y}"
if market["status"] == "unreachable":
    st.info(f"A data source could not be reached, so the copy of the market data saved on {saved_on} is shown. "
            "The live sources are tried again within 15 minutes.", icon=":material/cloud_off:")
elif market["status"] == "revised":
    what = ([f"up to {market['difference'] * 100:.3f} percentage points in one monthly return"]
            if market["difference"] else []) + (["another 30-year rate of the ECB curve"]
                                                 if market["curve_changed"] else [])
    st.info(f"A data source now delivers other values than on {saved_on} ({' and '.join(what)}). The page uses "
            "the copy saved on that day, so its figures stay those of the prospectus.", icon=":material/info:")

period = fit_period(tuple(period))
settings = {"stage": stage, "months": months, "keep": keep, "band": band, "cost": cost, "period": period,
            "benchmark": benchmark, "at60": at60, "at65": at65}
changes = [key for key, value in PROSPECTUS.items() if settings[key] != value]
path = glide_path(settings)
base_share = path[list(STAGES).index(stage)][1]
risk_off = keep / 100
scenario_notes.caption(f"Base equity share at this stage: **{base_share:.0%}**"
                       + ("." if keep >= 100 else f", cut to {keep}% while the trend is down." if base_share == 1 else
                          f"; while the trend is down it is cut to {keep}% of that, {base_share * risk_off:.0%}.")
                       + " Alpha, beta and the information ratio are measured against the benchmark chosen here; "
                         "both benchmarks are always shown.")


# ==========================================================================
# Backtest
# ==========================================================================

def stop_with(message: str):
    st.warning(message, icon=":material/info:")
    st.button("Back to the prospectus settings", on_click=reset_to_prospectus, icon=":material/restart_alt:")
    st.stop()


try:
    run = bt.evaluate_scenario(returns, **scenario_inputs(settings))
    base = run if not changes else bt.evaluate_scenario(returns, **scenario_inputs(PROSPECTUS))
except ValueError as error:
    stop_with(f"These settings cannot be backtested: {error}")

bench, other = benchmark, (STATIC if benchmark == MARKET else MARKET)
short = {key: names[1] for key, names in strategy.BENCHMARKS.items()}
in_text = {STATIC: f"the {short[STATIC]}", MARKET: short[MARKET]}       # as the names read inside a sentence
bench_short, other_short = short[bench], short[other]
series, sim = run["series"], run["run"]
m, b, rel = run["metrics"]["strategy"], run["metrics"][bench], run["relative"][bench]["strategy"]
base_m, base_rel = base["metrics"]["strategy"], base["relative"][PROSPECTUS["benchmark"]]["strategy"]
trading = run["trading"]
# The simulation starts in January 2006, before the first month shown. The notebook counts trades and
# turnover from there, so both counts are shown as long as the period starts at the first month of the sample.
whole = None
if "period" not in changes and run["simulation"]["trades"] != trading["trades"]:
    whole = {**run["simulation"], "start": f"{run['simulation']['start']:%B %Y}"}
n_months = len(sim)
first_label, last_label = period
period_text = f"{first_label} – {last_label}"
start_label = f"{sim.index[0] - pd.offsets.MonthEnd(1):%B %Y}"
same_period = base["run"].index.equals(sim.index)
show_prospectus_line = bool(changes) and same_period and not np.allclose(base["run"]["net"], sim["net"])
episode = bt.drawdown_episode(series["strategy"])
labels = {"Strategy": strategy.NAME, "Benchmark": bench_short, "Second benchmark": other_short,
          "Prospectus settings": "Prospectus settings", "Paid in": "Paid in"}


def as_chart(frame: pd.DataFrame) -> pd.DataFrame:
    """Columns strategy / chosen benchmark / other benchmark, named as the charts expect them."""
    return frame[["strategy", bench, other]].set_axis(SERIES, axis=1)


# ==========================================================================
# Small HTML helpers (text from settings passes through escape())
# ==========================================================================

def pct(x: float, digits: int = 2, sign: bool = False) -> str:
    return ex.percent(x, digits, sign)


def num(x: float, digits: int = 2, sign: bool = False) -> str:
    return ex.number(x, digits, sign)


def eur(x: float) -> str:
    return ex.euros(x)


def pill(diff: float, text: str, good_when_up: bool | None = True) -> str:
    """Coloured difference pill. good_when_up=None draws it neutral."""
    if diff == 0 or good_when_up is None:
        kind = "neutral"
    else:
        kind = "good" if (diff > 0) == good_when_up else "bad"
    arrow = "▲" if diff > 0 else "▼" if diff < 0 else "="
    return f'<span class="pill {kind}">{arrow} {escape(text)}</span>'


def table(header: list[str], rows: list[list[str]], right_from: int = 1, row_classes=None,
          text_last: bool = False, css: str = "") -> str:
    """HTML table in the factsheet style. Cells are HTML built in this file.

    Columns from `right_from` on hold numbers and are right-aligned; with
    text_last=True the last column holds text and stays left-aligned.
    """
    def align(i: int) -> str:
        last_is_text = text_last and i == len(header) - 1
        return "r" if i >= right_from and not last_is_text else ""

    head = "".join(f'<th class="{align(i)}">{h}</th>' for i, h in enumerate(header))
    body = ""
    for n, row in enumerate(rows):
        cls = f' class="{row_classes[n]}"' if row_classes and row_classes[n] else ""
        if len(row) == 1:                              # a row that spans the table: a group heading
            body += f'<tr{cls}><td colspan="{len(header)}">{row[0]}</td></tr>'
            continue
        body += f"<tr{cls}>" + "".join(f'<td class="{align(i)}">{c}</td>' for i, c in enumerate(row)) + "</tr>"
    return (f'<div class="tbl-wrap"><table class="tbl {css}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def signed_pp(x: float, digits: int = 2) -> str:
    """A difference in percentage points, rounded once from the unrounded value."""
    x = round(x, digits + 2) + 0.0
    cls = "pos" if x > 0 else "neg" if x < 0 else ""
    return f'<span class="{cls}">{ex.points(x, digits)}</span>'


def legend_html(items: list[tuple[str, str, str]]) -> str:
    """items: (colour, label, css class). Draws short line keys like the chart lines."""
    return '<div class="legend">' + "".join(
        f'<span class="{cls}"><i class="k{" dash" if "dash" in cls else ""}" style="border-color:{color}"></i>{label}</span>'
        for color, label, cls in items) + "</div>"


def cells(items: list[tuple[str, str, str]], highlight: int | None = None) -> str:
    """A row of six small figure cells: (label, value, note); the cell at `highlight` is drawn in the accent."""
    return (f'<div class="kf"><div class="kf-grid{" tiles" if highlight is not None else ""}">' + "".join(
        f'<div class="kf-c short{" hl" if i == highlight else ""}"><div class="kf-l">{label}</div>'
        f'<div class="kf-v small">{value}</div><div class="kf-r">{escape(note)}</div></div>'
        for i, (label, value, note) in enumerate(items)) + "</div></div>")


def heading(title: str, note: str = "", sub: str = "", top: int = 22, level: int = 3) -> str:
    html = (f'<div class="sec-row" style="margin-top:{top}px"><h{level}>{title}</h{level}>'
            + (f'<span class="sec-note">{note}</span>' if note else "") + "</div>")
    return html + (f'<div class="sec-sub">{sub}</div>' if sub else "")


series_colors = charts.benchmark_colors(bench == MARKET)      # orange is MSCI World, green the 75/25 mix
series_legend = legend_html([(charts.STRATEGY, "Strategy", ""),
                             (series_colors["Benchmark"], escape(bench_short), ""),
                             (series_colors["Second benchmark"], escape(other_short), "")])


# ==========================================================================
# Scenario badge and rule chips, and the dark band at the top
# ==========================================================================

def filter_text(s: dict) -> str:
    return "Off" if s["keep"] >= 100 else f"{s['months']} months · cut to {s['keep']}% of base"


def stage_text(s: dict) -> str:
    return f"{STAGES[s['stage']]} · base {glide_path(s)[list(STAGES).index(s['stage'])][1]:.0%}"


stage_changed = stage_text(settings) != stage_text(PROSPECTUS)
glide_changed = "at60" in changes or "at65" in changes
facts = [  # (label, value, changed?, what the prospectus had)
    ("Period", period_text, "period" in changes, f"was {PROSPECTUS['period'][0]} – {PROSPECTUS['period'][1]}"),
    ("Life stage", stage_text(settings), stage_changed or glide_changed,
     f"was {stage_text(PROSPECTUS)}" if stage_changed else
     f"glide path was 100 / {PROSPECTUS['at60']} / {PROSPECTUS['at65']}%"),
    ("Trend filter", filter_text(settings), filter_text(settings) != filter_text(PROSPECTUS),
     f"was {filter_text(PROSPECTUS)}"),
    ("Tolerance band", f"{band} pp", "band" in changes, f"was {PROSPECTUS['band']} pp"),
    ("Cost per trade", f"{cost} bps", "cost" in changes, f"was {PROSPECTUS['cost']} bps"),
    ("Benchmark", bench_short, "benchmark" in changes, f"was {short[PROSPECTUS['benchmark']]}"),
]

with badge_slot:
    if changes:
        label = f"Your scenario · {len(changes)} change{'s' if len(changes) > 1 else ''}"
        st.html(f'<div class="scn chg"><span class="dot"></span>{label}</div>', width="content")
    else:
        st.html('<div class="scn ok"><span class="dot"></span>Prospectus settings</div>', width="content")
    st.button("Reset", icon=":material/restart_alt:", type="tertiary", disabled=not changes,
              on_click=reset_to_prospectus, key="reset", help="Back to the settings of the prospectus")
chips_slot.html('<div class="facts">' + "".join(
    f'<div class="fact{" changed" if changed else ""}"><div class="l">{label}</div>'
    f'<div class="v">{escape(value)}</div><div class="was">{escape(was) if changed else ""}</div></div>'
    for label, value, changed, was in facts) + "</div>")

pdf_parts: dict = {}     # filled by the Savings plan tab, read when the factsheet is downloaded
wealth = bt.growth_of_one(series)
growth = {key: run["metrics"][key]["Compound growth"] for key in series}
hero_figures = [  # (label, strategy, chosen benchmark, accent?)
    (f"One-off {eur(amount)} from end of {sim.index[0] - pd.offsets.MonthEnd(1):%b %Y}",
     eur(amount * wealth["strategy"].iloc[-1]), eur(amount * wealth[bench].iloc[-1]), True),
    ("Compound growth a year", pct(growth["strategy"]), pct(growth[bench]), False),
    ("Maximum drawdown", pct(m["Maximum drawdown"], 1), pct(b["Maximum drawdown"], 1), False),
    ("Sharpe ratio", num(m["Sharpe ratio"]), num(b["Sharpe ratio"]), False),
]
with hero:
    with st.container(horizontal=True, key="hero_top", vertical_alignment="center", gap="small"):
        st.html(f'<div class="brand"><img src="{charts.logo()}" alt=""><div>'
                f'<div class="brand-t">{escape(strategy.GROUP_NAME or strategy.NAME)}</div>'
                f'<div class="brand-s">{escape(strategy.COURSE)}</div></div></div>', width="stretch")
        st.download_button(
            "Factsheet (PDF)", icon=":material/picture_as_pdf:", key="factsheet_button", on_click="ignore",
            file_name="lifecycle-trend-factsheet.pdf", mime="application/pdf",
            help="A two-page PDF of the scenario shown: headline figures, charts and key figures, then the "
                 "savings plan, the rule and the stress periods. The savings plan is the one set in its tab "
                 "while that tab is open, otherwise the plan of the prospectus.",
            data=lambda: factsheet.build_factsheet(
                run, settings=settings, prospectus=PROSPECTUS, amount=amount, prospectus_scenario=base,
                savings_plan=pdf_parts.get("plan") or default_savings_plan(rule_inputs(settings), path),
                data_note=f"Market data: the copy saved in the repository on {saved_on}"
                          + (", confirmed by the live sources." if market["status"] == "live" else ".")))
        st.button("Take the tour", icon=":material/explore:", key="tour_button", on_click=request_tour)
    st.html(f'<div class="hero"><img class="hero-bg" src="{charts.hero_line(wealth["strategy"])}" alt="">'
            f'<div class="eyebrow"><span class="tag">Backtest</span><span>{period_text}</span>'
            f'<span>four building blocks</span><span>{strategy.CURRENCY} · monthly data</span></div>'
            f'<h1>{escape(strategy.NAME)}</h1><p class="promise">{escape(ex.tagline(months, keep))}.</p>'
            '<div class="hero-figs">' + "".join(
                f'<div class="hfig"><div class="hfig-l">{escape(label)}</div>'
                f'<div class="hfig-v{" accent" if accent else ""}">{value}</div>'
                f'<div class="hfig-c">{escape(bench_short)} <b>{versus}</b></div></div>'
                for label, value, versus, accent in hero_figures) + "</div></div>")
    replay = replay_default_plan(returns, rule_inputs(settings), path)
    own_replay, bench_replay = replay["strategy"], replay[bench]
    replay_years = len(own_replay["value"]) // 12
    plan_figures = [  # (label, strategy, chosen benchmark)
        (f"Last {replay_years} years as this plan: {eur(own_replay['paid_in'][-1])} paid in became",
         eur(own_replay["end_value"]), eur(bench_replay["end_value"])),
        ("Lowest point against the money paid in", ex.below_paid_in(own_replay["lowest_ratio"]),
         ex.below_paid_in(bench_replay["lowest_ratio"])),
    ]
    with st.container(horizontal=True, key="hero_plan", vertical_alignment="center", gap="medium"):
        st.html(f'<div class="hero-plan"><div class="hp-text"><span class="tag">Savings plan</span><span>Built for a '
                f'saver who puts money aside every month: {escape(plan_in_words())}. The figures above are a '
                f'one-off investment; the two below are this monthly plan over the same years, after fund '
                f'costs.</span></div><div class="hp-figs">' + "".join(
                    f'<div class="hp-fig"><div class="hfig-l">{escape(label)}</div><div class="hp-v">{value}</div>'
                    f'<div class="hfig-c">{escape(bench_short)} <b>{versus}</b></div></div>'
                    for label, value, versus in plan_figures) + '</div></div>', width="stretch")
        st.button("Open the savings plan", icon=":material/savings:", key="plan_button", on_click=open_plan)


# ==========================================================================
# Main chart: growth of the investment against both benchmarks, and the equity share
# ==========================================================================

headline, detail = ex.verdict(m, b, in_text[bench])
line1, line2 = ex.money_sentences(amount=amount, start=start_label, end=f"{sim.index[-1]:%B %Y}",
                                  values={key: amount * wealth[key].iloc[-1] for key in series}, growth=growth,
                                  names={STATIC: short[STATIC], MARKET: short[MARKET]})

st.session_state["chip"] = chip_for(period)             # the buttons follow the period
with st.container(key="tour-chart"):
    with st.container(horizontal=True, key="chart_head", vertical_alignment="bottom", gap="medium"):
        title_slot = st.empty()                        # filled after "Show as" is known
        show_as = st.segmented_control("Show as", [CUR, "Start = 1"], default=VIEW["show_as"], required=True,
                                       key="show_as", bind=BIND)
        st.segmented_control("Period", list(CHIPS), key="chip", on_change=apply_chip)
        in_money = show_as == CUR
        title = f"Growth of a one-off {eur(amount)}" if in_money else "Growth of 1 €"
        title_slot.html(f'<div class="ch-title"><div class="sub">After trading costs, before fund costs and taxes · '
                        f'{period_text}</div><h2>{escape(title)}</h2></div>')
    st.html(f'<div class="money"><span>{line1}</span> <span>{escape(line2)}</span></div>')

    scale = amount if in_money else 1.0
    lines = as_chart(wealth) * scale
    if show_prospectus_line:
        lines["Prospectus settings"] = bt.growth_of_one(base["series"]["strategy"]) * scale
    x_domain = (lines.index[0], lines.index[-1])

    def end_value(column: str) -> str:
        x = lines[column].iloc[-1]
        return eur(x) if in_money else f"{x:.2f}"

    items = [(charts.STRATEGY, f"{escape(strategy.NAME)}<b>{end_value('Strategy')}</b>", ""),
             (series_colors["Benchmark"], f"{escape(bench_short)}<b>{end_value('Benchmark')}</b>", ""),
             (series_colors["Second benchmark"], f"{escape(other_short)}<b>{end_value('Second benchmark')}</b>", ""),
             (charts.STRATEGY, "Prospectus settings<b>" +
              (end_value("Prospectus settings") if show_prospectus_line else "–") + "</b>",
              "dash" if show_prospectus_line else "dash muted")]
    with st.container(key="main_legend"):
        st.html(legend_html(items))
    st.altair_chart(charts.growth_chart(lines, sim["equity_share"], y_format=",.0f" if in_money else ".1~f",
                                        money=in_money, height=300, dashed=("Prospectus settings",), labels=labels,
                                        x_domain=x_domain, down=sim["trend_down"], colors=series_colors),
                    width="stretch")
    st.html(f'<div class="sec-row strip-head"><h3>Equity share of the strategy <span class="where">lower panel'
            f'</span></h3><span class="stat">average <b>{pct(trading["average_equity_share"], 0)}</b> · trend down in '
            f'<b>{pct(trading["share_of_months_trend_down"], 0)}</b> of the months · <b>{trading["trades"]}</b> '
            f'trade{"" if trading["trades"] == 1 else "s"}'
            + (f' ({whole["trades"]} counted from {whole["start"]}, when the simulation starts)' if whole else '') +
            '</span></div><div class="sec-sub strip-key"><span><i class="key down"></i>Months in which the trend '
            'was down</span><span><i class="key share"></i>Equity share held; the rest is in the defensive part: '
            'Bund 10Y, euro government bonds 2Y and gold</span></div>')


# ==========================================================================
# The answer: two sentences and the six required measures
# ==========================================================================

def diff_pp(key: str) -> float:
    """Strategy minus benchmark in percentage points, from the unrounded values (as the notebook reports it)."""
    return round((m[key] - b[key]) * 100, 2) + 0.0


def bars(value: float, reference: float) -> str:
    """Two thin bars, the strategy above its benchmark, scaled to the larger of the two."""
    top = max(abs(value), abs(reference), 1e-12)
    return ('<div class="kf-bars">' + "".join(
        f'<i class="{cls}{" neg" if x < 0 else ""}" style="width:{abs(x) / top * 100:.0f}%"></i>'
        for cls, x in (("s", value), ("b", reference))) + "</div>")


def spark(uri: str) -> str:
    return f'<img class="kf-spark" src="{uri}" alt="">'


ret_gap, vol_gap = diff_pp("Average return"), diff_pp("Volatility")
sharpe_gap = round(m["Sharpe ratio"] - b["Sharpe ratio"], 2) + 0.0
beta_gap = round(rel["Beta"] - 1.0, 2) + 0.0
t_alpha, p_alpha = rel["Alpha t-statistic"], rel["Alpha p-value"]
both_negative = round(m["Sharpe ratio"], 2) < 0 and round(b["Sharpe ratio"], 2) < 0   # such ratios cannot be ranked
rolling_volatility = series[["strategy", bench]].rolling(12).std() * np.sqrt(12)        # drawn only, not reported
gauge = (f'<div class="kf-gauge"><i style="width:{min(abs(t_alpha) / 3, 1) * 100:.0f}%"></i>'
         f'<b style="left:{1.96 / 3 * 100:.1f}%"></b></div>')
figures = [  # (label, value, delta, reference, picture, what the picture shows)
    ("Average return p.a.", pct(m["Average return"]), pill(ret_gap, f"{abs(ret_gap):.2f} pp"),
     f"{bench_short} {pct(b['Average return'])}", spark(charts.sparkbars(bt.calendar_year_returns(series)["strategy"])),
     "Bars: the strategy in each calendar year"),
    ("Volatility p.a.", pct(m["Volatility"]), pill(vol_gap, f"{abs(vol_gap):.2f} pp", good_when_up=False),
     f"{bench_short} {pct(b['Volatility'])}",
     spark(charts.sparkline([rolling_volatility["strategy"], rolling_volatility[bench]],
                            [charts.STRATEGY, series_colors["Benchmark"]], area_first=False)),
     "Lines: rolling 12-month volatility"),
    ("Sharpe ratio", num(m["Sharpe ratio"]),
     pill(sharpe_gap, f"{abs(sharpe_gap):.2f}", good_when_up=None if both_negative else True),
     f"{bench_short} {num(b['Sharpe ratio'])}", bars(m["Sharpe ratio"], b["Sharpe ratio"]),
     f"Bars: strategy and {bench_short}"),
    ("Alpha p.a.", pct(rel["Alpha"]), f"t {num(t_alpha)} · p {num(p_alpha, 3)}",
     "One test of several" if ex.significant(p_alpha) else "Not significant", gauge,
     "Bar: t-statistic; the mark is t = 1.96"),
    ("Information ratio", num(rel["Information ratio"]), f"Tracking error {pct(rel['Tracking error'])}",
     f"Active return {ex.points(ret_gap / 100)}",
     spark(charts.sparkline([wealth["strategy"] / wealth[bench]], [charts.STRATEGY])),
     f"Line: value of the strategy ÷ value of {bench_short}"),
    ("Beta", num(rel["Beta"]), pill(beta_gap, f"{abs(beta_gap):.2f}", good_when_up=None), f"{bench_short} 1.00",
     bars(rel["Beta"], 1.0), f"Bars: strategy and {bench_short}"),
]
with st.container(key="tour-kpis"):
    st.html(f'<div class="sec-row kpi-head"><h2>Key figures</h2><span class="sec-note">{period_text} · '
            f'after trading costs · against {escape(strategy.BENCHMARKS[bench][0])}</span></div>'
            f'<div class="verdict">{escape(headline)}</div><div class="detail">{escape(detail)}</div>')
    st.html('<div class="kf"><div class="kf-grid">' + "".join(
        f'<div class="kf-c"><div class="kf-top"><div class="kf-l">{label}</div><div class="kf-d">{delta}</div></div>'
        f'<div class="kf-mid"><div class="kf-v">{value}</div>{picture}</div>'
        f'<div class="kf-r">{escape(ref)}</div><div class="kf-n">{escape(note)}</div></div>'
        for label, value, delta, ref, picture, note in figures) + "</div></div>")
    if changes:
        footnote = (f"With the prospectus settings: average return {pct(base_m['Average return'])} · volatility "
                    f"{pct(base_m['Volatility'])} · Sharpe {num(base_m['Sharpe ratio'])} · alpha "
                    f"{pct(base_rel['Alpha'])} · information ratio {num(base_rel['Information ratio'])} · beta "
                    f"{num(base_rel['Beta'])} (against {short[PROSPECTUS['benchmark']]}"
                    + ("" if same_period else ", prospectus period") + ").")
    else:
        footnote = (f"Average return is arithmetic (12 × the mean monthly return); compounded, the strategy grew "
                    f"{pct(m['Compound growth'])} a year. {n_months} monthly returns, annualised. Before fund costs "
                    "and taxes. Differences are calculated before rounding. Green means better for the investor.")
    st.html(f'<div class="footnote">{escape(footnote)}</div>')


# ==========================================================================
# Detail tabs: one function per tab (only the open tab is calculated)
# ==========================================================================

def render_performance():
    """Measures table, trailing returns and calendar years."""
    notes = ex.measure_notes(m, rel, in_text[bench], f"{episode['trough']:%b %Y}")
    rows_spec = [  # (label, source, key, kind)
        ("Average return p.a.", "metric", "Average return", "pct"),
        ("Volatility p.a.", "metric", "Volatility", "pct"),
        ("Sharpe ratio", "metric", "Sharpe ratio", "num"),
        ("Alpha p.a.", "relative", "Alpha", "pct"),
        ("Information ratio", "relative", "Information ratio", "num"),
        ("Beta", "relative", "Beta", "num"),
        ("Appraisal ratio", "relative", "Appraisal ratio", "num"),
        ("Tracking error p.a.", "relative", "Tracking error", "pct"),
        ("Maximum drawdown", "metric", "Maximum drawdown", "pct"),
        ("Worst 12 months", "metric", "Worst 12 months", "pct"),
        ("Compound growth p.a.", "metric", "Compound growth", "pct"),
    ]

    def show(value: float, kind: str) -> str:
        return pct(value) if kind == "pct" else num(value)

    def cell(result: dict, portfolio: str, source: str, key: str, kind: str, against: str) -> str:
        if source == "metric":
            return show(result["metrics"][portfolio][key], kind)
        if portfolio == against:                   # a benchmark measured against itself
            return "1.00" if key == "Beta" else "–"
        return show(result["relative"][against][portfolio][key], kind)

    header = (["Measure", "Strategy"] + (["Prospectus"] if changes else []) +
              [escape(short[STATIC]), escape(short[MARKET]), '<span class="wim">What it means</span>'])
    rows, classes = [], []
    for i, (label, source, key, kind) in enumerate(rows_spec):
        value = cell(run, "strategy", source, key, kind, bench)
        if key == "Alpha":
            value += f' <span class="tw" style="display:inline">t {num(t_alpha)}</span>'
        row = [f'<span class="tn">{label}</span>', f'<span class="v1">{value}</span>']
        if changes:
            row.append(cell(base, "strategy", source, key, kind, PROSPECTUS["benchmark"]))
        row += [cell(run, STATIC, source, key, kind, bench), cell(run, MARKET, source, key, kind, bench),
                f'<span class="wim">{escape(notes[label])}</span>']
        rows.append(row)
        classes.append("" if i < 6 else "rest")
    st.html(heading("Performance measures", f"{period_text} · {n_months} monthly returns · alpha, beta and "
                    f"information ratio against {escape(bench_short)} · risk-free rate: 3-month euro rate, "
                    f"{pct(run['rf_average'])} a year on average", top=0)
            + table(header, rows, text_last=True, row_classes=classes))
    if changes:
        st.caption("The prospectus column shows the prospectus settings"
                   + ("" if same_period else " over the prospectus period")
                   + f", measured against {in_text[PROSPECTUS['benchmark']]}.")
    with st.expander("Every measure in plain English"):
        for title, sentence in ex.interpretations(
                m, b, rel, trading, benchmark_name=in_text[bench], months=n_months, rf_average=run["rf_average"],
                cost_bps=cost, keep=risk_off, worst_month=f"{episode['trough']:%B %Y}",
                months_below=bt.longest_time_below_high(series["strategy"]), whole=whole):
            st.markdown(f"**{title}.** {sentence}")

    both = []
    for key in (MARKET, STATIC):
        r = run["relative"][key]["strategy"]
        both.append([f'<span class="tn">Against {escape(in_text[key])}</span>', signed_pp(r["Active return"]),
                     f'{pct(r["Alpha"])} <span class="tw" style="display:inline">t {num(r["Alpha t-statistic"])}</span>',
                     num(r["Beta"]), num(r["Information ratio"]), num(r["Appraisal ratio"]), pct(r["Tracking error"])])
    st.html(heading("The strategy against each benchmark", "the relative measures for both, whichever is chosen")
            + table(["", "Active return p.a.", "Alpha p.a.", "Beta", "Information ratio",
                     "Appraisal ratio", "Tracking error p.a."], both,
                    row_classes=["sel" if key == bench else "" for key in (MARKET, STATIC)]))
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        trailing = bt.trailing_returns(series, [1, 3, 5, 10])
        trows = [[label, "–", "–", "–", "–"] if row.isna().any() else
                 [label, pct(row["strategy"]), pct(row[STATIC]), pct(row[MARKET]),
                  signed_pp(row["strategy"] - row[bench])] for label, row in trailing.iterrows()]
        trows.append(["Whole period", pct(growth["strategy"]), pct(growth[STATIC]), pct(growth[MARKET]),
                      signed_pp(growth["strategy"] - growth[bench])])
        st.html(heading("Trailing returns", "compound growth a year") +
                table(["Period", "Strategy", escape(short[STATIC]), escape(short[MARKET]),
                       f"vs {escape(bench_short)}"], trows))
    with right:
        yearly = bt.calendar_year_returns(series)
        lead = (yearly["strategy"].round(3) - yearly[bench].round(3)).round(3)     # as the chart shows them
        st.html(heading("Calendar years", f"ahead of {escape(in_text[bench])} in "
                        f"{ex.count(int((lead > 0).sum()), 'year')}, level in {int((lead == 0).sum())}, behind in "
                        f"{int((lead < 0).sum())}; first and last year can be incomplete") + series_legend)
        st.altair_chart(charts.year_bars(as_chart(yearly), labels=labels, colors=series_colors), width="stretch")


def render_risk():
    """Drawdowns, stress periods and the size of possible losses."""
    bench_episode = bt.drawdown_episode(series[bench])
    st.html('<div class="sec-row"><h3>Drawdown</h3><span class="stat">Largest: strategy '
            f'<b>{pct(episode["depth"], 1)}</b> ({episode["trough"]:%b %Y}), {escape(bench_short)} '
            f'<b>{pct(bench_episode["depth"], 1)}</b> ({bench_episode["trough"]:%b %Y})</span></div>'
            '<div class="sec-sub">Loss from the previous high, at month-ends.</div>' + series_legend)
    st.altair_chart(charts.line_chart(as_chart(bt.drawdown(series)), y_format=".0%", height=240,
                                      end_points=False, zero_based=False, area=True, area_base=0.0,
                                      labels=labels, colors=series_colors), width="stretch")

    crises = bt.stress_table(series, sim["equity_share"], strategy.STRESS_PERIODS)
    recoveries = bt.stress_table(series, sim["equity_share"], strategy.RECOVERY_PERIODS)

    def stress_rows(frame: pd.DataFrame) -> list[list[str]]:
        out = []
        for name, row in frame.iterrows():
            start, end = pd.Period(row["first"], "M"), pd.Period(row["last"], "M")
            span = f"{start:%b}–{end:%b %Y}" if start.year == end.year else f"{start:%b %Y} – {end:%b %Y}"
            out.append([f'<span class="tn">{escape(name)}</span> <span class="tw" style="display:inline">· {span}'
                        f' · {int(row["months"])} months</span>',
                        pct(row["strategy"], 1), pct(row[bench], 1), pct(row[other], 1),
                        signed_pp(row["strategy"] - row[bench], 1), pct(row["equity_share"], 0)])
        return out

    srows, sclasses = stress_rows(crises), [""] * len(crises)
    if len(recoveries):
        srows += [["Recoveries: what the protection costs"]] + stress_rows(recoveries)
        sclasses += ["group"] + [""] * len(recoveries)
    gap = lambda frame: float((frame["strategy"] - frame[bench]).mean()) if len(frame) else None
    st.html(heading("Stress periods", "compound return over each period",
                    escape(ex.stress_sentence(gap(crises), gap(recoveries), len(crises), len(recoveries),
                                              in_text[bench])))
            + (table(["Period", "Strategy", escape(bench_short), escape(other_short),
                      f"vs {escape(bench_short)}", "Equity share"], srows,
                     row_classes=sclasses) if srows else ""))

    yearly = bt.calendar_year_returns(series)
    full_years = yearly[[len(g) == 12 for _, g in series.groupby(series.index.year)]]
    worst_year = full_years["strategy"].idxmin() if len(full_years) else None
    bench_worst_year = full_years[bench].idxmin() if len(full_years) else None
    volatility = m["Volatility"]
    st.html(heading("How large can losses get?", "measured values from the backtest, not a promise")
            + cells([
                ("Maximum drawdown", pct(m["Maximum drawdown"], 1),
                 f"{bench_short} {pct(b['Maximum drawdown'], 1)}"),
                ("Worst 12 months", pct(m["Worst 12 months"], 1), f"{bench_short} {pct(b['Worst 12 months'], 1)}"),
                (f"Worst calendar year ({worst_year})" if worst_year else "Worst calendar year",
                 pct(full_years.loc[worst_year, "strategy"], 1) if worst_year else "–",
                 f"{bench_short} {pct(full_years.loc[bench_worst_year, bench], 1)} ({bench_worst_year})"
                 if worst_year else "No full calendar year"),
                ("Worst month", pct(m["Worst month"], 1), f"{bench_short} {pct(b['Worst month'], 1)}"),
                ("Longest time below a high", f"{bt.longest_time_below_high(series['strategy'])} months",
                 f"{bench_short} {bt.longest_time_below_high(series[bench])} months"),
                ("Risk class", f"{bt.risk_class(volatility)} of 7", f"Volatility {pct(volatility, 1)}"),
            ]))
    st.html('<div class="note">The filter reacts to a falling trend, so it cannot help in a sudden drop within '
            'one month, and it does not help when bonds fall together with equities, as in 2022. After a crash it '
            'returns to equities only once the index is back above its average.</div>')


def render_portfolio():
    """The rule, the glide path, what the portfolio held and its building blocks."""
    down = base_share * risk_off
    defensive = bt.defensive_weights()
    block_names = {key: names[0] for key, names in strategy.BLOCKS.items()}
    level = bt.equity_level(returns["equity"]).loc[:sim.index[-1]]
    signal_down = bool(bt.trend_is_down(level, months, lag=0).iloc[-1])
    next_share = base_share * (risk_off if signal_down else 1.0)
    held = float(sim["equity_share"].iloc[-1])
    never_traded = trading["trades"] == 0 and 0 < trading["share_of_months_trend_down"] < 1
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.html(heading("The rule", "decided at each month-end, held during the next month", top=0)
                + '<ol class="rule">'
                f'<li><b>Base equity share by age.</b> 100% up to age 50, then in a straight line to '
                f'{path[1][1]:.0%} at 60 and {path[2][1]:.0%} from 65. Life stage shown: '
                f'{STAGES[stage].lower()}, base <b>{base_share:.0%}</b>.</li>'
                + (f'<li><b>Trend filter.</b> If the MSCI World (in euros, with dividends) ends a month below '
                   f'its average of the last {months} month-ends, the equity share for the next month is cut to '
                   f'{keep}% of the base, here <b>{down:.0%}</b>. Above the average it returns to the base.'
                   + (f' In the period shown this cut never led to a trade, because it stayed inside the '
                      f'tolerance band of {band} percentage points.' if never_traded else '') + '</li>'
                   if keep < 100 else
                   '<li><b>Trend filter.</b> Switched off in this scenario: the equity share stays at the base.</li>')
                + f'<li><b>Defensive part.</b> Whatever is not in equities: {defensive["bund_10y"]:.0%} Bund 10Y, '
                f'{defensive["euro_2y"]:.0%} euro government bonds 2Y and {defensive["gold"]:.0%} gold, all in '
                'euros.</li>'
                f'<li><b>Trading.</b> The equity weight drifts with prices and is reset only when it is more than '
                f'{band} percentage points from its target. A reset costs {cost} bps per euro traded.</li></ol>'
                f'<div class="now">End of {sim.index[-1]:%B %Y}: the index is <b>'
                f'{"below" if signal_down else "above"}</b> its {months}-month average'
                + (f', so the target for the next month is <b>{next_share:.0%}</b> equities.' if keep < 100 else
                   f'. The filter is off, so the target stays at the base of <b>{next_share:.0%}</b> equities.')
                + f' Held in {sim.index[-1]:%B}: {held:.0%} equities, '
                f'{(1 - held) * defensive["bund_10y"]:.0%} Bund 10Y, {(1 - held) * defensive["euro_2y"]:.0%} euro 2Y, '
                f'{(1 - held) * defensive["gold"]:.0%} gold.</div>')
    with right:
        st.html(heading("Equity share by age", "the glide path", top=0)
                + legend_html([(charts.STRATEGY, "While the trend is up (base)", ""),
                               (charts.STRATEGY, "While the trend is down", "dash"),
                               (charts.STRATEGY, f"Life stage shown: {STAGES[stage].lower()}", "dot")]))
        st.altair_chart(charts.glide_chart(path, risk_off, marked_age=STAGE_MARK[stage], height=236),
                        width="stretch")

    weights = pd.DataFrame({"equity": sim["equity_share"]})
    for key, share in defensive.items():
        weights[key] = (1 - sim["equity_share"]) * share
    st.html(heading("What the portfolio held", period_text,
                    "Weights during each month, after any reset at the month start.")
            + '<div class="legend">' + "".join(
                f'<span><i class="sw" style="background:{charts.BLOCK_COLORS[key]}"></i>{escape(block_names[key])}'
                f'<b>{pct(weights[key].mean(), 0)}</b></span>' for key in weights) + "</div>")
    st.altair_chart(charts.allocation_area(weights, block_names, height=200), width="stretch")

    window_args = dict(first_month=month_key(first_label), last_month=month_key(last_label))
    rf = run["rf"]
    stage_rows, stage_classes = [], []
    for key, (age, share) in zip(STAGES, path):
        stage_run = sim if key == stage else bt.window(bt.run_rule(returns, base=share, **rule_inputs(settings)),
                                                      **window_args)
        stats = bt.performance(stage_run["net"], rf)
        stage_rows.append([f'<span class="tn">{STAGES[key]}</span>', pct(share, 0),
                           pct(stage_run["equity_share"].mean(), 0), pct(stats["Compound growth"]),
                           pct(stats["Volatility"]), num(stats["Sharpe ratio"]), pct(stats["Maximum drawdown"], 1),
                           pct(stats["Worst 12 months"], 1), str(bt.risk_class(stats["Volatility"]))])
        stage_classes.append("sel" if key == stage else "")
    for key in (STATIC, MARKET):
        stats = run["metrics"][key]
        share = run["static_run"]["equity_share"].mean() if key == STATIC else 1.0
        stage_rows.append([f'<span class="tn">{escape(strategy.BENCHMARKS[key][0])}</span>', "–", pct(share, 0),
                           pct(stats["Compound growth"]), pct(stats["Volatility"]), num(stats["Sharpe ratio"]),
                           pct(stats["Maximum drawdown"], 1), pct(stats["Worst 12 months"], 1),
                           str(bt.risk_class(stats["Volatility"]))])
        stage_classes.append("rest")
    st.html(heading("The strategy at three life stages", f"{period_text} · after trading costs",
                    "The same rule with the base equity share of each stage. The highlighted row is the one "
                    "shown on this page.")
            + table(["Life stage", "Base equity share", "Average held", "Compound growth p.a.", "Volatility p.a.",
                     "Sharpe ratio", "Maximum drawdown", "Worst 12 months", "Risk class"], stage_rows,
                    row_classes=stage_classes))

    blocks_in_period = bt.window(returns, **window_args)
    block_stats = bt.block_statistics(blocks_in_period)
    block_rows = []
    for key, (name, source, role) in strategy.BLOCKS.items():
        up = base_share if key == "equity" else (1 - base_share) * defensive[key]
        cut = down if key == "equity" else (1 - down) * defensive[key]
        in_2022 = bt.period_return(blocks_in_period[key], "2022-01", "2022-12")
        block_rows.append([f'<div class="tn">{escape(name)} <span class="tw" style="display:inline;'
                           f'font-weight:400">· {escape(role.lower())}</span></div>'
                           f'<div class="tw" style="white-space:normal">{escape(source)}</div>',
                           pct(up, 0), pct(cut, 0),
                           pct(block_stats.loc[key, "Compound growth"], 1), pct(block_stats.loc[key, "Volatility"], 1),
                           "–" if key == "equity" else num(block_stats.loc[key, "Correlation with equities"]),
                           "–" if in_2022 is None else pct(in_2022, 1)])
    st.html(heading("The four building blocks", f"{period_text} · in euros, before costs",
                    "Growth, volatility and correlation are measured over all months of the period shown, so "
                    "they change with the period.")
            + table(["Building block", "Weight, trend up", "Weight, trend down", "Compound growth p.a.",
                     "Volatility p.a.", "Correlation with equities", "Return in 2022"], block_rows))


def render_plan():
    """The savings plan: simulation, the last 20 years and the crash test."""
    st.html(heading("A savings plan with this strategy", "saving every month, then living off the capital",
                    "The glide path is applied as the saver gets older. All results after fund costs "
                    f"({strategy.FEE_EQUITY:.2%} a year on equities, {strategy.FEE_DEFENSIVE:.2%} on the "
                    "defensive part), before taxes. The rule and the glide path are those of the scenario above. Life "
                    f"stage, period, benchmark and amount do not apply here: the plan always draws on "
                    f"{MONTH_LABELS[0]} to {MONTH_LABELS[-1]}.", top=0))
    with st.container(border=True, key="plan_inputs"):
        one, two, three = st.columns(3, gap="large")
        with one:
            plan_name = st.selectbox("Monthly savings", list(strategy.PLANS) + [OWN_PLAN],
                                     (list(strategy.PLANS) + [OWN_PLAN]).index(PLAN["p_plan"]), key="p_plan",
                                     bind=BIND)
            if plan_name == OWN_PLAN:
                a, b_, c = st.columns(3)
                first_amount = a.number_input("First amount (€)", 0, 10_000, PLAN["p_first"], step=25,
                                              key="p_first", bind=BIND)
                step_amount = b_.number_input("Raise by (€)", 0, 2_000, PLAN["p_step"], step=25, key="p_step",
                                              bind=BIND)
                step_years = c.number_input("Every (years)", 1, 20, PLAN["p_every"], key="p_every", bind=BIND)
            schedule_note = st.empty()                 # the amounts by age, filled once the ages are known
            start_capital = st.number_input("Starting capital (€)", 0, 5_000_000, PLAN["p_capital"], step=1_000,
                                            key="p_capital", bind=BIND)
        with two:
            start_age = st.slider("Start saving at age", 18, 60, PLAN["p_start"], key="p_start", bind=BIND)
            retirement_age = st.slider("Retire at age", 55, 70, PLAN["p_retire"], key="p_retire", bind=BIND)
            end_age = st.slider("The money has to last until age", 75, 100, PLAN["p_end"], key="p_end", bind=BIND)
        with three:
            kind = st.segmented_control("Return assumption", list(KINDS), default=PLAN["p_kind"], required=True,
                                        format_func=KINDS.get, key="p_kind", bind=BIND,
                                        help="Cautious: returns are shifted down to today's bond yield plus a "
                                             "risk premium for equities. Historical: the returns of the last "
                                             "20 years as they were, an unusually good period for equities.")
            premium = st.slider("Equity risk premium", 0.0, 8.0, PLAN["p_premium"], step=0.5, format="%.1f%%",
                                key="p_premium", bind=BIND, disabled=kind != "cautious",
                                help="Expected yearly return of equities above the long bond yield.")
            inflation = st.slider("Inflation", 0.0, 4.0, PLAN["p_inflation"], step=0.5, format="%.1f%%",
                                  key="p_inflation", bind=BIND,
                                  help="Turns future euros into today's purchasing power and raises the pension "
                                       "every year. The savings amounts are not raised.")
        with st.expander("More assumptions"):
            more1, more2 = st.columns(2, gap="large")
            yield_shift = more1.slider("Long bond yield, change in percentage points", -2.0, 2.0, PLAN["p_yield"],
                                       step=0.5, format="%+.1f", key="p_yield", bind=BIND,
                                       disabled=kind != "cautious",
                                       help=f"The cautious assumption starts from the 30-year euro government "
                                            f"yield of {strategy.CURVE_DATE} ({bond_return:.2%}). Equities are "
                                            "expected to earn this yield plus the risk premium.")
            safety = more2.select_slider("The pension has to last in", [80, 90, 95], PLAN["p_safety"],
                                         format_func=lambda x: f"{x}% of retirements", key="p_safety", bind=BIND,
                                         help="Share of the simulated retirements in which the pension, raised "
                                              "with inflation, lasts to the end age. The pension is stated for "
                                              "the typical capital at retirement; a saver who ends with less "
                                              "gets less.")

    if retirement_age - start_age < 5 or end_age <= retirement_age:
        st.warning("Choose at least five years of saving and an end age after retirement.", icon=":material/info:")
        return
    n_saving = int((retirement_age - start_age) * 12)
    if plan_name == OWN_PLAN:
        paid = plan.stepped_contributions(n_saving, float(first_amount), float(step_amount), step_years)
    else:
        paid = plan.contributions(n_saving, start_age, strategy.PLANS[plan_name])
    if paid.sum() + start_capital <= 0:
        st.warning("Enter a monthly amount or a starting capital.", icon=":material/info:")
        return
    amounts = ex.schedule_text(paid, start_age)
    schedule = strategy.PLANS.get(plan_name, [])
    if len(schedule) > 1 and start_age > schedule[0][0]:          # the plan sets the amount by age
        by_age = ", ".join(f"{eur(amount)} from {age:g}" for age, amount in schedule)
        amounts = f"The plan sets the amount by age ({by_age}). Starting at {start_age}: {amounts}"
    schedule_note.caption(amounts + " The amounts are not raised with inflation.")
    blocks = bt.life_stage_blocks(returns, glide_path=path, **rule_inputs(settings))
    expected_bond = bond_return + yield_shift / 100
    common = dict(start_age=start_age, start_capital=float(start_capital), inflation=inflation / 100,
                  glide_path=path)

    results = simulate_variants(blocks.returns, blocks.shares, blocks.fees, paid, kind, expected_bond,
                                premium / 100, retirement_age, end_age, safety, common)
    mine, equity_plan = results[plan.LIFECYCLE], results[plan.EQUITY]
    sentence1, sentence2 = ex.plan_sentences(mine, years=n_saving / 12, start_age=start_age,
                                             retirement_age=retirement_age, end_age=end_age, safety=safety,
                                             start_capital=float(start_capital))
    st.html(f'<div class="plan-text"><span>{sentence1}</span> <span>{sentence2}</span></div>')
    assumption = plan_assumption(kind, expected_bond, premium / 100)
    pdf_parts["plan"] = factsheet.SavingsPlan(results, plan_name, start_age, retirement_age, end_age, safety,
                                              start_capital=float(start_capital), schedule=amounts,
                                              assumption=assumption)
    ages = mine["ages"]
    keep_rows = np.unique(np.append(np.arange(2, n_saving, 3), n_saving - 1))      # every third month
    fan_col, outcome_col = st.columns([7, 5], gap="large")
    with fan_col:
        st.html(heading(f"Wealth in today's euros, age {start_age} to {retirement_age}",
                        f"{strategy.PLAN_PATHS:,} simulated paths · {assumption} · inflation {inflation:.1f}%", top=0)
                + legend_html([(charts.STRATEGY, "Strategy with glide path: typical outcome", ""),
                               (charts.BENCHMARK, f"{escape(short[MARKET])}: typical outcome", ""),
                               (charts.PAID_IN, "Paid in, in today's euros", "dash")])
                + '<div class="sec-sub">Each shaded band holds 8 of 10 simulated paths. The dashed line is the '
                  'money paid in, also in today\'s purchasing power.</div>')
        fan = pd.DataFrame({"Strategy": mine["bands"][:, 1], "Benchmark": equity_plan["bands"][:, 1],
                            "Paid in": mine["paid_real_path"]}, index=ages).iloc[keep_rows]
        bands = {name: pd.DataFrame({"low": result["bands"][:, 0], "high": result["bands"][:, 2]},
                                    index=ages).iloc[keep_rows]
                 for name, result in (("Benchmark", equity_plan), ("Strategy", mine))}
        st.altair_chart(charts.age_chart(fan, height=300, bands=bands, dashed=("Paid in",),
                                         labels={"Strategy": "Strategy, typical",
                                                 "Benchmark": f"{short[MARKET]}, typical",
                                                 "Paid in": "Paid in (today's euros)"}), width="stretch")
    with outcome_col:
        st.html(heading(f"The strategy at {retirement_age}", "today's euros", top=0)
                + cells([
                    (f"Typical outcome at {retirement_age}", eur(mine["wealth_median"]), "Half the paths end higher"),
                    ("Weak outcome", eur(mine["wealth_low"]), "1 in 10 paths ends lower"),
                    ("Strong outcome", eur(mine["wealth_high"]), "1 in 10 paths ends higher"),
                    ("Paid in", eur(mine["paid_in"]),
                     f"Over {n_saving // 12} years" if paid.sum() > 0 else f"At the start, age {start_age}"),
                    ("Pension a month", eur(mine["pension_median"]), "From the typical outcome"),
                    ("Ends below paid in", pct(mine["probability_below_paid_in"], 1), "Share of simulated paths"),
                ], highlight=0))

    below = ex.below_paid_in

    variant_names = {plan.LIFECYCLE: plan.VARIANTS[plan.LIFECYCLE], plan.CONSTANT: plan.VARIANTS[plan.CONSTANT],
                     plan.STATIC: strategy.BENCHMARKS[STATIC][0], plan.EQUITY: strategy.BENCHMARKS[MARKET][0]}
    narrow_names = {plan.LIFECYCLE: "Strategy", plan.STATIC: short[STATIC], plan.EQUITY: short[MARKET]}
    vrows = [[f'<span class="tn">{escape(variant_names[v])}</span>', eur(r["wealth_low"]), eur(r["wealth_median"]),
              eur(r["wealth_high"]), pct(r["probability_below_paid_in"], 1), below(r["lowest_ratio_low"]),
              pct(r["safe_rate"], 1), eur(r["pension_low"]), eur(r["pension_median"])] for v, r in results.items()]
    st.html(heading("The same plan in four portfolios", "today's euros · the same simulated paths for all",
                    "Ends below paid in: share of paths that end with less purchasing power than was paid in. "
                    "Lowest point: how far the portfolio stood below the money paid in so far at its worst "
                    "month-end during the saving years; 1 in 10 paths fell further. "
                    f"Withdrawal rate: the first-year share of the capital that lasted to age {end_age} in "
                    f"{safety}% of the simulated retirements; a pension is this rate applied to the outcome "
                    "named in its column.")
            + table(["Portfolio", "Weak<br>outcome", "Typical<br>outcome", "Strong<br>outcome", "Ends below<br>paid in",
                     "Lowest<br>point", "Withdrawal<br>rate", "Pension,<br>weak", "Pension,<br>typical"], vrows,
                    row_classes=["sel", "", "rest", "rest"]))       # nine columns: every header takes two lines

    n_history = min(240, n_saving)
    history = {v: plan.historical_plan(blocks.returns, blocks.fees, paid=paid[:n_history], variant=v, **common)
               for v in (plan.LIFECYCLE, plan.EQUITY, plan.STATIC)}
    own, eq_hist = history[plan.LIFECYCLE], history[plan.EQUITY]
    pdf_parts["plan"].history = history
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.html(heading(f"The last {n_history // 12} years as a savings plan",
                        f"{own['index'][0]:%b %Y} – {own['index'][-1]:%b %Y} · euros of each date",
                        f"The first {n_history // 12} years of the plan, replayed with the returns as they were.")
                + legend_html([(charts.STRATEGY, "Strategy with glide path", ""),
                               (charts.BENCHMARK, escape(short[MARKET]), ""), (charts.PAID_IN, "Paid in", "dash")]))
        replay = pd.DataFrame({"Strategy": own["value"], "Benchmark": eq_hist["value"],
                               "Paid in": own["paid_in"]}, index=own["index"])
        st.altair_chart(charts.line_chart(replay, y_format=",.0f", money=True, height=250, dashed=("Paid in",),
                                          labels={"Strategy": "Strategy", "Benchmark": short[MARKET],
                                                  "Paid in": "Paid in"}, year_step=2), width="stretch")
    with right:
        hrows = [[f'<span class="tn">{escape(narrow_names[v])}</span>', eur(h["end_value"]),
                  pct(h["money_weighted_return"], 1), below(h["lowest_ratio"])] for v, h in history.items()]
        st.html(heading("How it went", f"paid in {eur(own['paid_in'][-1])}")
                + table(["Portfolio", "End value", "Return a year", "Lowest point"], hrows,
                        row_classes=["sel", "rest", "rest"])
                + '<div class="note">Return a year is money-weighted: the constant yearly return at which the '
                  'payments grow to the end value. Lowest point: how far the portfolio stood below the money '
                  'paid in at its worst month-end, after the first year.</div>')

    st.html(heading("What if a crash hits at the wrong time?", "a stress test, not a forecast",
                    f"Every month earns the cautious expected return (bonds {expected_bond:.2%}, equities "
                    f"{expected_bond + premium / 100:.2%} a year before fund costs"
                    + ("" if kind == "cautious" else "; this test uses it also when the historical assumption "
                                                     "is chosen above")
                    + "), except for 18 months in which the portfolio earns what it earned from October 2007 "
                      "to March 2009."))
    crash_min, crash_max = start_age + 1, retirement_age - 2
    if "p_crash" in st.session_state:              # the range moves with the ages of the plan
        st.session_state["p_crash"] = min(max(st.session_state["p_crash"], crash_min), crash_max)
    crash_age = st.slider("The crash starts at age", crash_min, crash_max, min(max(60, crash_min), crash_max),
                          key="p_crash", bind=BIND)
    crash = {v: plan.crash_scenario(blocks.returns, blocks.held_shares, blocks.held_fees, paid=paid,
                                    crash_age=crash_age, variant=v, bond_return=expected_bond,
                                    risk_premium=premium / 100, **common)
             for v in (plan.LIFECYCLE, plan.EQUITY, plan.STATIC)}
    own_crash, eq_crash = crash[plan.LIFECYCLE], crash[plan.EQUITY]
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.html(f'<div class="plan-text" style="margin-top:0">'
                f'{ex.crash_sentence(own_crash["change"], eq_crash["change"], crash_age, retirement_age, short[MARKET])}'
                '</div>' + legend_html([(charts.STRATEGY, "Strategy with glide path", ""),
                                        (charts.BENCHMARK, escape(short[MARKET]), ""),
                                        (charts.AXIS_TEXT, "Without the crash", "dash")]))
        paths = pd.DataFrame({"Strategy": own_crash["crash"], "Benchmark": eq_crash["crash"],
                              "Strategy, no crash": own_crash["calm"], "Benchmark, no crash": eq_crash["calm"]},
                             index=own_crash["ages"]).iloc[keep_rows]
        st.altair_chart(charts.age_chart(paths, height=250, dashed=("Strategy, no crash", "Benchmark, no crash"),
                                         mark_age=crash_age, mark_until=crash_age + own_crash["crash_months"] / 12,
                                         labels={"Strategy": "Strategy, with crash",
                                                 "Benchmark": f"{short[MARKET]}, with crash",
                                                 "Strategy, no crash": "Strategy, no crash",
                                                 "Benchmark, no crash": f"{short[MARKET]}, no crash"}),
                        width="stretch")
    with right:
        def effect(change: float) -> str:
            change = round(change, 3) + 0.0
            return f'<span class="{"neg" if change < 0 else "pos" if change > 0 else ""}">{pct(change, 1, sign=True)}</span>'

        crows = [[f'<span class="tn">{escape(narrow_names[v])}</span>', eur(round(c["wealth_calm"], -3)),
                  eur(round(c["wealth_crash"], -3)), effect(c["change"])] for v, c in crash.items()]
        st.html(heading(f"Wealth at {retirement_age}, today's euros", "rounded to 1,000 €", top=0)
                + table(["Portfolio", "Without crash", "With crash", "Effect of the crash"], crows,
                        row_classes=["sel", "rest", "rest"])
                + '<div class="note">An early crash costs little, because little money is invested yet. Shortly '
                  'before retirement it costs the most, and that is where the filter and the lower equity share '
                  'count. Without crash is higher than the typical outcome of the simulation above: here every '
                  'month earns the expected return with no ups and downs, and uneven returns pull the middle '
                  'path below that.</div>')
    st.html(f'<div class="note"><b>How to read the simulation.</b> {strategy.PLAN_PATHS:,} paths are built from '
            f'{strategy.PLAN_BLOCK}-month blocks of the monthly returns of {MONTH_LABELS[0]} to {MONTH_LABELS[-1]}, '
            'drawn at random; all four portfolios see the same draws. The cautious assumption keeps the ups and '
            'downs of history but lowers the average return: every portfolio is expected to earn only what its '
            'average equity share earns, so the trend filter gets no extra return for its timing. The smaller '
            'losses it had in 2008 stay in the paths, because the ups and downs are those of history. '
            'The result is a range of outcomes under these assumptions, not a forecast.</div>')


def render_robustness():
    """Trading costs, the parameter grid, the look-ahead check and the two halves."""
    window_args = dict(first_month=month_key(first_label), last_month=month_key(last_label))
    rule = dict(base=base_share, **rule_inputs(settings))
    # MSCI World pays no trading costs; the static mix pays the same cost per euro traded as the strategy
    breakeven = bt.breakeven_cost_bps(sim, run["static_run"] if bench == STATIC else series[bench])

    def breakeven_text(value: float | None) -> str:
        if not trading["trades"]:
            return "–"
        if value is None:
            return "behind at 0 bps"
        return "above 500 bps" if value == float("inf") else f"{value:,.0f} bps"

    fund_cost = bt.fund_costs({"strategy": trading["average_equity_share"]})["strategy"]
    st.html(heading("Trading and costs", f"{period_text} · {cost} bps per euro traded · turnover is bought plus "
                    "sold, as a share of the portfolio", top=0)
            + cells([
                ("Trades", str(trading["trades"]),
                 f"{whole['trades']} counted from {whole['start']}" if whole else f"{trading['trades_per_year']:.1f} a year"),
                ("Turnover p.a.", pct(trading["turnover_per_year"], 0),
                 f"{pct(whole['turnover_per_year'], 0)} counted from {whole['start']}" if whole else "Bought plus sold"),
                ("Trading cost p.a.", pct(trading["cost_per_year"]), "Growth lost to trading"),
                (f"Breakeven vs {bench_short}", breakeven_text(breakeven),
                 "Lead gone if both pay it" if bench == STATIC else "Where the lead is gone"),
                ("Fund costs p.a.", pct(fund_cost), "Not in the backtest"),
                ("Trend down", pct(trading["share_of_months_trend_down"], 0), "Share of all months"),
            ]))

    lengths = sorted({6, 8, 10, 12, months})
    factors = sorted({0.0, 0.5, 1.0, risk_off})
    grid = bt.parameter_grid(returns, base=base_share, band=band / 100, cost_bps=cost, months_list=lengths,
                             risk_off_list=factors, **window_args)

    def grid_table(column: str, good_high: bool, fmt) -> str:
        values = grid[column].astype(float).unstack("risk_off")
        low, high = float(values.min().min()), float(values.max().max())
        head = "".join(f'<th class="r" style="text-align:center">{"Filter off" if f >= 1 else f"Cut to {f:.0%}"}</th>'
                       for f in values.columns)
        body = ""
        for length in values.index:
            body += f'<tr><td class="tn">{length} months</td>'
            for factor, value in values.loc[length].items():
                strength = 0.0 if high - low < 1e-12 else (value - low) / (high - low)
                strength = strength if good_high else 1 - strength
                style = f"background:rgba(79,70,229,{0.04 + 0.30 * strength:.2f});color:#0E1525;"
                if length == months and abs(factor - risk_off) < 1e-9:
                    style += "outline:2px solid #0E1525;outline-offset:-4px;font-weight:700;"
                elif changes and length == PROSPECTUS["months"] and abs(factor - PROSPECTUS["keep"] / 100) < 1e-9:
                    style += "outline:2px dashed #0E1525;outline-offset:-4px;"
                body += f'<td class="grid-cell" style="{style}">{fmt(value)}</td>'
            body += "</tr>"
        return (f'<table class="tbl grid"><thead><tr><th>Filter length</th>{head}</tr></thead>'
                f'<tbody>{body}</tbody></table>')

    on = grid[grid.index.get_level_values("risk_off") < 1]
    st.html(heading(f"Does the result hang on the {months} months?",
                    "filter length × equity kept while the trend is down",
                    f"With the filter on, compound growth ranges from {pct(on['Compound growth'].min(), 1)} to "
                    f"{pct(on['Compound growth'].max(), 1)} a year and the largest loss from "
                    f"{pct(on['Maximum drawdown'].max(), 1)} to {pct(on['Maximum drawdown'].min(), 1)}. "
                    "Solid outline: your settings" + ("; dashed: the prospectus." if changes else ".")))
    left, right = st.columns(2, gap="large")
    with left:
        st.html('<div class="sec-row"><h3 style="font-size:14.5px">Compound growth a year</h3></div>'
                + grid_table("Compound growth", True, lambda v: pct(v, 1)))
    with right:
        st.html('<div class="sec-row"><h3 style="font-size:14.5px">Maximum drawdown</h3></div>'
                + grid_table("Maximum drawdown", True, lambda v: pct(v, 1)))
    st.caption("A robustness check, not an optimiser: choosing the best cell after looking is data snooping, and "
               f"its result would not be expected to repeat. The prospectus setting of {PROSPECTUS['months']} months "
               "comes from the literature (Faber, 2007).")

    left, right = st.columns(2, gap="large")
    with left:
        costs = bt.variation(returns, "cost_bps", sorted({0, 10, 25, 50, cost}), **{**rule, **window_args})
        crow = [[f'<span class="tn">{bps:g} bps</span>', pct(row["Compound growth"]),
                 ex.points(row["Compound growth"] - costs.loc[0, "Compound growth"]),
                 num(row["Sharpe ratio"])] for bps, row in costs.iterrows()]
        st.html(heading("Higher trading costs", "per euro bought or sold")
                + table(["Trading cost", "Growth p.a.", "Lost to trading", "Sharpe ratio"], crow,
                        row_classes=["sel" if bps == cost else "" for bps in costs.index]))
    with right:
        lags = bt.variation(returns, "lag", [0, 1, 2], **{**rule, **window_args})
        lag_names = {0: "Same month-end (looks ahead)", 1: "Previous month-end (the rule)", 2: "One month older"}
        lrow = [[f'<div class="tn">{lag_names[lag]}</div>', pct(row["Compound growth"]),
                 pct(row["Maximum drawdown"], 1), num(row["Sharpe ratio"])] for lag, row in lags.iterrows()]
        st.html(heading("Does the backtest look ahead?", "which month-end the signal comes from")
                + table(["Signal from", "Growth p.a.", "Max. drawdown", "Sharpe ratio"], lrow,
                        row_classes=["rest", "sel", ""])
                + '<div class="note">The first row is a deliberate error: it uses the month-end at which the '
                  'return is already known. The gap to the second row shows how much such a mistake would '
                  'flatter the result, and that the rule does not make it.</div>')

    if changes:
        conclusion = ('<div class="note">These checks are calculated for your scenario. The conclusions of the '
                      'prospectus refer to the prospectus settings.</div>')
    else:
        conclusion = ('<div class="note"><b>What the statistics allow us to say.</b> The alpha is one test among '
                      'the variants that were tried, and twenty years contain one very large crash. After allowing '
                      'for the number of variants, the notebook finds no reliable alpha. What holds across filter '
                      'lengths and trading costs is a loss far smaller than that of the equity market. The return '
                      'lead comes from the first half of the period: in the second half the strategy trailed MSCI '
                      'World and was level with the static mix. The strategy is about loss protection, not about '
                      'beating the market.</div>')
    halves = bt.two_halves(series, run["rf"])
    hrows, hclasses = [], []
    for half in ("First half", "Second half"):
        part = halves.loc[half]
        hrows.append([f"{half}: {part['first'].iloc[0]:%b %Y} – {part['last'].iloc[0]:%b %Y}"])
        hclasses.append("group")
        for key, name in (("strategy", "Strategy"), (STATIC, strategy.BENCHMARKS[STATIC][0]),
                          (MARKET, strategy.BENCHMARKS[MARKET][0])):
            row = part.loc[key]
            hrows.append([f'<span class="tn">{escape(name)}</span>', pct(row["Compound growth"]),
                          pct(row["Volatility"]), num(row["Sharpe ratio"]), pct(row["Maximum drawdown"], 1)])
            hclasses.append("sel" if key == "strategy" else "rest")
    st.html(heading("Does it hold in both halves of the period?", "the period split in the middle",
                    "A rule that only worked in one crisis would show it here.")
            + table(["Portfolio", "Compound growth p.a.", "Volatility p.a.", "Sharpe ratio", "Maximum drawdown"],
                    hrows, row_classes=hclasses)
            + conclusion)


def render_method():
    """How the backtest works, its limits and the data."""
    left, right = st.columns([5, 4], gap="large")
    with left:
        st.markdown(f"""
#### How the backtest works
- **Timing.** The trend signal of a month-end sets the equity share held during the following month, so no decision uses information from the month in which the return is earned. The simulation starts in January 2006; results are reported from {MONTH_LABELS[0]}.
- **Portfolio.** Two parts: global equities and the defensive part (50% Bund 10Y, 40% euro government bonds 2Y, 10% gold, reset to these shares every month).
- **Trading.** The equity weight drifts with prices and is reset to its target only when it is more than {band} percentage points away. A reset costs {cost} bps of every euro sold and of every euro bought; the first purchase is free, as for the benchmarks.
- **Benchmarks.** 100% MSCI World, and a static {strategy.STATIC_EQUITY_SHARE:.0%} / {1 - strategy.STATIC_EQUITY_SHARE:.0%} mix of the same building blocks with the same band and costs, which has a similar volatility.
- **Risk-free rate.** 3-month Euribor (ECB, monthly average) ÷ 12 for each month.
- **Risk class.** The volatility bands of the EU's former fund risk indicator (SRRI, classes 1 to 7), applied to the volatility of the backtest. An approximation, not an official classification.
- **Measures.** Monthly simple returns in euros. Average return = 12 × mean monthly return; volatility = √12 × standard deviation. Sharpe ratio = annualised mean return above the risk-free rate ÷ annualised volatility. Beta and alpha come from regressing the strategy's return above the risk-free rate on the benchmark's; alpha × 12, beta not annualised, t-statistic with Newey-West standard errors (4 lags) and its two-sided p-value; below 0.05 the alpha would pass a single test. Information ratio = annualised mean return above the benchmark ÷ tracking error, the definition the prospectus uses. The appraisal ratio (alpha ÷ the annualised residual risk of that regression) is shown next to it; some textbooks call that one the information ratio too, and the two can differ in sign, because alpha allows for the lower beta and the active return does not. Differences between two figures are calculated before rounding, so they can deviate by one unit in the last digit from the difference of the rounded figures.
- **Drawdowns.** Measured at month-ends from the highest value reached since the start of the period, the starting value included, so a loss in the first month counts.

#### Limitations
- **Approximated building blocks.** The MSCI World series is a price index with a flat 2% dividend yield added. Bond returns are approximated from yields with a constant duration and convexity, not taken from traded funds. The yields are monthly averages, not month-end values, which smooths the bond returns and understates their swings a little.
- **One sample, and its start matters.** The period is the last twenty years up to the data cut-off, with one very large crash close to its start. With the prospectus settings the lead over MSCI World comes from 2008: in the second half of the period the strategy trailed it; see *Robustness & costs*. As a monthly savings plan over the same years it also ended below MSCI World, because little money was invested in 2008; see *Savings plan*.
- **Chosen with hindsight.** The rule was selected after comparing variants on the same data, and the building blocks are markets known today to have come through these twenty years: a form of survivorship bias. Both flatter the backtest.
- **No fund costs, spreads or taxes** in the backtest; the savings plan deducts fund costs.
- **Month-end data.** Losses within a month are larger than month-end values show.
""")
    with right:
        last_rate = market["inputs"]["euribor_3m"].last_valid_index()
        st.markdown(f"""
#### Data
All series are downloaded through free APIs, from {strategy.DATA_START} to {strategy.DATA_END}, and turned into monthly euro returns. Sample shown: **{period_text}**, {n_months} monthly returns.
""")
        source_rows = [
            ["MSCI World price index, USD", "Yahoo Finance <code>^990100-USD-STRD</code>", "monthly bar, close"],
            ["Gold future, USD", "Yahoo Finance <code>GC=F</code>", "last daily close of the month"],
            ["EUR/USD", "Yahoo Finance <code>EURUSD=X</code>", "monthly bar, close"],
            ["Bund 10Y yield", "FRED <code>IRLTLT01DEM156N</code>", "monthly average"],
            ["Euro 2Y yield", "ECB yield curve, AAA governments", "average of daily values"],
            ["3-month Euribor", "ECB <code>FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA</code>",
             f"monthly average; published to {last_rate:%b %Y}"],
            ["Euro 30Y spot rate", "ECB yield curve", f"on {market['curve']['date']}"],
        ]
        st.html(table(["Series", "Source", "Value used"], source_rows, right_from=9))
        status = {
            "live": "Loaded live from the sources. They deliver exactly the same monthly returns as the copy "
                    f"saved in the repository on {saved_on}.",
            "revised": f"The copy saved in the repository on {saved_on} is shown, because a source now delivers "
                       "other values.",
            "unreachable": f"The copy saved in the repository on {saved_on} is shown, because a source could "
                           "not be reached.",
        }[market["status"]]
        st.caption(status)
        export = pd.DataFrame({"strategy_after_trading_costs": sim["net"], "strategy_before_costs": sim["gross"],
                               "equity_share": sim["equity_share"], "static_mix": series[STATIC],
                               "msci_world": series[MARKET], "risk_free": run["rf"]}).rename_axis("month")
        st.download_button("Monthly returns (CSV)", export.to_csv().encode(), file_name="monthly_returns.csv",
                           mime="text/csv", icon=":material/download:", on_click="ignore")
        links = f"[GitHub repository]({strategy.REPO_URL})" + (
            f" · [Notebook]({strategy.NOTEBOOK_URL})" if strategy.NOTEBOOK_URL else "")
        st.markdown(f"#### Source code\n{links}")
        st.caption("The app was built with AI coding assistance (Claude Code). Its calculations are checked by "
                   "the tests in the repository: against numbers worked out by hand and against the monthly "
                   "returns and tables of the group's notebook.")


TABS = {"Performance": render_performance, "Savings plan": render_plan, "Risk": render_risk,
        "Portfolio & rule": render_portfolio, "Robustness & costs": render_robustness, "Method & data": render_method}
PANELS = {"Performance": "panel-performance", "Risk": "panel-risk", "Portfolio & rule": "panel-portfolio",
          "Savings plan": "tour-plan", "Robustness & costs": "panel-robustness", "Method & data": "panel-method"}
with st.container(key="tour-nav"):
    for name, tab, render in zip(TABS, st.tabs(list(TABS), key="tab", on_change="rerun", bind=BIND), TABS.values()):
        with tab:
            if tab.open:
                with st.container(key=PANELS[name]):
                    render()
if st.session_state.pop("scroll_to_tabs", False):       # set by the savings-plan button in the band at the top
    components.html("""<script>
setTimeout(function () {
  var el = window.parent.document.querySelector(".st-key-tour-nav");
  if (el) el.scrollIntoView({behavior: "smooth", block: "start"});
}, 150);
</script>""", height=0)

st.html(f'<div class="foot">Backtest on historical data, after trading costs and before fund costs and taxes; the savings plan is '
        f'after fund costs. Past performance does not '
        f'predict future returns. This page is a university project, not investment advice.'
        + (f' · {escape(strategy.GROUP_NAME)}' if strategy.GROUP_NAME else '') + f' · {escape(strategy.COURSE)}</div>')


# ---------------------------------------------------------------- onboarding tour
TOUR_DIR = Path(__file__).parent / "tour"
TOUR_STEPS = [
    {"title": "Welcome to the Lifecycle Trend Portfolio",
     "body": "A short look around: where the settings are, what the chart shows and where to find the savings "
             "plan. It takes about a minute."},
    {"target": ".st-key-hero_plan", "title": "Saving every month",
     "body": "The product is a savings plan from 25 to 65. The figures at the top show a one-off investment; "
             "this box shows the monthly plan over the same 20 years. <b>Open the savings plan</b> shows what "
             "it may grow to and pay out in retirement."},
    {"target": ".st-key-tour-badge", "title": "Prospectus settings",
     "body": "The page opens on the settings of the investor prospectus. Change anything and this badge counts "
             "the changes; <b>Reset</b> brings back the prospectus in one click."},
    {"target": ".st-key-tour-scenario", "title": "Your scenario",
     "body": "Choose the investor's life stage and the benchmark here. <b>Adjust assumptions</b> holds the rest: "
             "trend filter, tolerance band, trading cost, period and the glide path. Every figure follows."},
    {"target": ".st-key-tour-chart", "title": "Growth of the investment",
     "body": "The strategy against both benchmarks, in euros or starting at 1. Shaded months are those in which "
             "the trend was down; the strip underneath shows the equity share the rule held."},
    {"target": ".st-key-tour-kpis", "title": "Key figures",
     "body": "The required measures: average return, volatility, Sharpe ratio, alpha, information ratio and "
             "beta, each compared with the benchmark. Green means better for the investor."},
    {"target": ".st-key-tour-nav", "title": "More detail",
     "body": "Performance, the savings plan from 25 to 65, risk, the rule step by step, robustness and costs, "
             "and the method and data sources."},
    {"target": ".st-key-factsheet_button", "title": "Take it with you",
     "body": "Download the scenario shown as a two-page PDF factsheet. <b>Take the tour</b> next to it starts "
             "this tour again."},
]


def render_tour():
    """Inject the tour engine into the page once and start it on the first visit or on request."""
    force = bool(st.session_state.pop("tour_requested", False))
    engine = (TOUR_DIR / "tour.js").read_text(encoding="utf-8")
    css = (TOUR_DIR / "tour.css").read_text(encoding="utf-8")
    config = {"steps": TOUR_STEPS, "force": force, "count": st.session_state.get("tour_count", 0), "css": css,
              "storageKey": "ltp-tour-seen-v1",
              "vars": {"--tour-accent": "#2A4BDE", "--tour-font": "'Plus Jakarta Sans', sans-serif"}}
    components.html("""<script>
(function () {
  var P = window.parent, D = P.document, cfg = %s, engine = %s;
  if (!P.LTPTour) { var s = D.createElement("script"); s.id = "ltp-tour-js"; s.textContent = engine; D.head.appendChild(s); }
  var tries = 0, wait = setInterval(function () {
    tries += 1;
    if (D.querySelector(".st-key-tour-nav") || tries > 100) {
      clearInterval(wait);
      if (!D.querySelector(".st-key-tour-nav")) return;
      // offsetTop 0: Streamlit's header is transparent and click-through here, and the factsheet and tour
      // buttons sit underneath it, so the spotlight must not be cut off there
      P.LTPTour.start(cfg.steps, {root: D, force: cfg.force, css: cfg.css, vars: cfg.vars,
                                  storageKey: cfg.storageKey, offsetTop: 0});
    }
  }, 100);
})();
</script>""" % (json.dumps(config), json.dumps(engine)), height=0)


render_tour()
