"""Streamlit app: the Lifecycle Trend Portfolio, presented to the saver it is made for.

Run locally:  streamlit run app.py

The page always shows the fund's rule as the prospectus describes it; nothing about the rule can be
changed. Top to bottom: the dark band with the headline figures, then tabs: the savings plan, the
track record of the backtest against its three benchmarks, and method and data.
data.py loads the market data, backtest.py runs the allocation rule and measures the result, plan.py
runs the savings plan; the same formulas are used in the group's notebook. The strategy's settings and
texts live in strategy.py, charts.py draws the charts, explain.py words the results, factsheet.py
builds the PDF and style.css gives the page its look.
"""

from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
MODULES = ("strategy", "data", "backtest", "plan", "explain", "charts", "factsheet")


def forget_changed_modules() -> bool:
    """Make an update of the code take effect without a restart of the app.

    After new code arrives, Streamlit runs this file again but keeps the modules it has already
    imported, so the new page would call the old modules. A module counts as changed if its file
    is no longer the one this page saw at its last run. If one has changed, all are imported again,
    because they import each other. Returns whether that happened.
    """
    def changed(module) -> bool:
        seen = getattr(module, "_seen_mtime", None)
        return seen is not None and Path(module.__file__).stat().st_mtime != seen

    if not any(changed(sys.modules[name]) for name in MODULES if name in sys.modules):
        return False
    for name in MODULES:
        sys.modules.pop(name, None)
    return True


forget_changed_modules()

import backtest as bt          # noqa: E402  (imported after the check above on purpose)
import charts                  # noqa: E402
import data                    # noqa: E402
import explain as ex           # noqa: E402
import factsheet               # noqa: E402
import plan                    # noqa: E402
import strategy                # noqa: E402

for _name in MODULES:          # remember which version of each file this run has seen
    sys.modules[_name]._seen_mtime = Path(sys.modules[_name].__file__).stat().st_mtime

st.set_page_config(page_title=strategy.NAME, page_icon=":material/monitoring:", layout="wide")
st.html(HERE / "style.css")

BIND = "query-params"                 # the savings plan lives in the page address, so it can be shared by link
AMOUNT = 10_000                       # the one-off investment the money figures refer to
STATIC, MARKET, MATCHED = "static", "market", "matched"
PORTFOLIOS = ["strategy", MARKET, STATIC, MATCHED]     # the order of the columns and lines on the page
MONTH_LABELS = [f"{m:%b %Y}" for m in pd.period_range(strategy.FIRST_MONTH, strategy.LAST_MONTH, freq="M")]
FUND_MONTHS = strategy.TREND_MONTHS
FILTERS = sorted({0, 6, 8, 10, 12, FUND_MONTHS})        # what-if lengths of the trend filter; 0 switches it off
GLIDE = strategy.GLIDE_PATH
BASE = GLIDE[0][1]                    # the equity share of a saver up to 50, the one the backtest runs with
OWN_PLAN = "Own plan"
KINDS = {"cautious": "Cautious", "historical": "Historical"}
PLAN = {"p_plan": strategy.PLAN, "p_age": strategy.PLAN_START_AGE, "p_saved": 0, "p_first": 200, "p_step": 50,
        "p_every": 5, "p_kind": "cautious"}         # the savings plan as the tab opens: the prospectus's Plan B
YOUNGEST, OLDEST = 18, 60                             # ages a visitor can enter: at least five years of saving
RETIREMENT_AGE, END_AGE = strategy.RETIREMENT_AGE, strategy.END_AGE
REFERENCE = HERE / "tests" / "notebook_reference"      # what the notebook exported: monthly returns and tables
FACTSHEET_SETTINGS = {                # the fund's rule in the form the factsheet reads it
    "stage": "build", "months": FUND_MONTHS, "keep": round(strategy.RISK_OFF_FACTOR * 100),
    "band": round(strategy.TOLERANCE_BAND * 100), "cost": strategy.COST_BPS,
    "period": (MONTH_LABELS[0], MONTH_LABELS[-1]), "benchmark": MARKET,
    "at60": round(GLIDE[1][1] * 100), "at65": round(GLIDE[2][1] * 100),
}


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


def rule(months: int) -> dict:
    """The fund's rule as arguments of the engine. Another `months` is a what-if; 0 switches the filter off."""
    return dict(months=months or FUND_MONTHS, risk_off=strategy.RISK_OFF_FACTOR if months else 1.0,
                band=strategy.TOLERANCE_BAND, cost_bps=strategy.COST_BPS)


@st.cache_data(show_spinner=False, max_entries=12)
def backtest(block_returns: pd.DataFrame, months: int) -> dict:
    """The rule and its three benchmarks over the sample (cached: one run per filter length)."""
    return bt.evaluate_scenario(block_returns, base=BASE, **rule(months))


@st.cache_data(show_spinner=False, max_entries=4)
def plan_blocks(block_returns: pd.DataFrame) -> bt.Blocks:
    """The return series the savings plan mixes by age, always with the fund's rule."""
    return bt.life_stage_blocks(block_returns, glide_path=GLIDE, **rule(FUND_MONTHS))


@st.cache_data(show_spinner="Simulating the savings plan…", max_entries=24)
def simulate_variants(block_returns: pd.DataFrame, shares: dict, fees: dict, paid: np.ndarray, kind: str,
                      bond: float, common: dict) -> dict:
    """The savings plan in all four portfolios (cached: the same inputs give the same paths)."""
    return {variant: plan.simulate_plan(block_returns, shares, fees, paid=paid, variant=variant, kind=kind,
                                        bond_return=bond, risk_premium=strategy.EQUITY_RISK_PREMIUM,
                                        retirement_age=RETIREMENT_AGE, end_age=END_AGE,
                                        safety=strategy.SAFETY_LEVEL, **common)
            for variant in plan.VARIANTS}


market = load_data()
returns = data.building_block_returns(market["inputs"])
bond_return = data.expected_bond_return(market["curve"])
fund = backtest(returns, FUND_MONTHS)                  # the fund's rule: the hero, the intro, the factsheet
saved_on = f"{market['saved_on']:%d %B %Y}"
period_text = f"{MONTH_LABELS[0]} – {MONTH_LABELS[-1]}"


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


# ==========================================================================
# The savings plan: always the fund's rule, with the saver's own age, savings and assumption
# ==========================================================================

def plan_assumption(kind: str, bond: float) -> str:
    """The return assumption of the savings plan in words (bond: expected bond return a year)."""
    if kind == "cautious":
        return (f"cautious returns: bonds {bond:.2%}, equities {bond + strategy.EQUITY_RISK_PREMIUM:.2%} "
                "a year before ongoing costs")
    return "historical returns of 2006–2026"


def plan_common(age: int, saved: float) -> dict:
    return dict(start_age=age, start_capital=float(saved), inflation=strategy.INFLATION, glide_path=GLIDE)


def savings_plan(name: str, paid: np.ndarray, age: int, saved: float, kind: str) -> factsheet.SavingsPlan:
    """The plan simulated in all four portfolios, and replayed over the last years as they were.

    The replay uses the last 240 months of history at most (the sample has 241), fewer if the
    saving years are fewer: the plan's first months, as far as history reaches.
    """
    blocks = plan_blocks(returns)
    common = plan_common(age, saved)
    results = simulate_variants(blocks.returns, blocks.shares, blocks.fees, paid, kind, bond_return, common)
    replayed = paid[:min(len(paid), 240)]
    history = {variant: plan.historical_plan(blocks.returns, paid=replayed, variant=variant, **common)
               for variant in (plan.LIFECYCLE, plan.EQUITY, plan.STATIC)}
    return factsheet.SavingsPlan(results, name, age, RETIREMENT_AGE, END_AGE, strategy.SAFETY_LEVEL,
                                 start_capital=float(saved), schedule=ex.schedule_text(paid, age),
                                 assumption=plan_assumption(kind, bond_return), history=history)


def default_savings_plan() -> factsheet.SavingsPlan:
    """The savings plan of the prospectus, for a factsheet downloaded while another tab is open."""
    age = PLAN["p_age"]
    paid = plan.contributions((RETIREMENT_AGE - age) * 12, age, strategy.PLANS[strategy.PLAN])
    return savings_plan(strategy.PLAN, paid, age, PLAN["p_saved"], PLAN["p_kind"])


def preset_note(name: str, age: int) -> str:
    """What a preset plan means for a saver who is younger or older than the age its schedule starts at."""
    schedule = sorted(strategy.PLANS[name])
    first = schedule[0][0]
    label = name.split(":")[0]
    if len(schedule) == 1 or age == first:
        return ""
    if age > first:
        return f" {label} is laid out from age {first:g}; starting at {age}, you pay the amounts it sets from {age} on."
    return f" {label} is laid out from age {first:g}; until then you pay its first amount."


# ==========================================================================
# The dark band at the top: always the fund's rule, against MSCI World
# ==========================================================================

pdf_parts: dict = {}     # filled by the Savings plan tab, read when the factsheet is downloaded


def factsheet_pdf() -> bytes:
    return factsheet.build_factsheet(
        fund, settings=FACTSHEET_SETTINGS, prospectus=FACTSHEET_SETTINGS, amount=AMOUNT, prospectus_scenario=fund,
        savings_plan=pdf_parts.get("plan") or default_savings_plan(),
        data_note=f"Market data: the copy saved in the repository on {saved_on}"
                  + (", confirmed by the live sources." if market["status"] == "live" else "."))


fund_wealth = bt.growth_of_one(fund["series"])
fund_m, fund_b = fund["metrics"]["strategy"], fund["metrics"][MARKET]
hero_figures = [  # (label, strategy, comparison, accent?)
    ("Largest loss in 20 years", pct(fund_m["Maximum drawdown"], 1),
     f'MSCI World <b>{pct(fund_b["Maximum drawdown"], 1)}</b>', True),
    ("Growth a year, compounded", pct(fund_m["Compound growth"]),
     f'MSCI World <b>{pct(fund_b["Compound growth"])}</b>', False),
    (f"One-off {eur(AMOUNT)} from end of {fund['run'].index[0] - pd.offsets.MonthEnd(1):%b %Y}",
     eur(AMOUNT * fund_wealth["strategy"].iloc[-1]), f'MSCI World <b>{eur(AMOUNT * fund_wealth[MARKET].iloc[-1])}</b>',
     False),
    ("Ongoing costs a year", pct(fund["trading"]["ongoing_cost_per_year"]), "No extra fund fee", False),
]
with st.container(key="tour-hero"):
    with st.container(horizontal=True, key="hero_top", vertical_alignment="center", gap="small"):
        st.html(f'<div class="brand"><img src="{charts.logo()}" alt=""><div>'
                f'<div class="brand-t">{escape(strategy.GROUP_NAME or strategy.NAME)}</div>'
                f'<div class="brand-s">{escape(strategy.COURSE)}</div></div></div>', width="stretch")
        st.download_button(
            "Factsheet (PDF)", icon=":material/picture_as_pdf:", key="factsheet_button", on_click="ignore",
            file_name="lifecycle-trend-factsheet.pdf", mime="application/pdf",
            help="Two pages: the headline figures, the track record against MSCI World, the savings plan, "
                 "the rule and the stress periods.", data=factsheet_pdf)
    st.html(f'<div class="hero"><img class="hero-bg" src="{charts.hero_line(fund_wealth["strategy"])}" alt="">'
            f'<div class="eyebrow"><span>A fund for long-term savers</span><span>Backtest {period_text}</span>'
            f'<span>{strategy.CURRENCY}</span></div>'
            f'<h1>{escape(strategy.NAME)}</h1><p class="promise">{escape(strategy.TAGLINE)}.</p>'
            '<div class="hero-figs">' + "".join(
                f'<div class="hfig"><div class="hfig-l">{escape(label)}</div>'
                f'<div class="hfig-v{" accent" if accent else ""}">{value}</div>'
                f'<div class="hfig-c">{versus}</div></div>'
                for label, value, versus, accent in hero_figures) + "</div></div>")

# ==========================================================================
# What the fund is for and how it works: always visible, always the fund's rule
# ==========================================================================

def render_intro():
    """Three aims in plain words, what the fund does not promise, the rule in four steps and the glide path."""
    series, sim, trading = fund["series"], fund["run"], fund["trading"]
    halves = bt.two_halves(series[["strategy", MARKET]], fund["rf"])
    parts = ("First half", "Second half")
    smaller = tuple(halves.loc[(h, "strategy"), "Maximum drawdown"] > halves.loc[(h, MARKET), "Maximum drawdown"]
                    for h in parts)
    growth_gaps = tuple(halves.loc[(h, "strategy"), "Compound growth"] - halves.loc[(h, MARKET), "Compound growth"]
                        for h in parts)
    recoveries = bt.stress_table(series, sim["equity_share"], strategy.RECOVERY_PERIODS)
    recovery_gap = float((recoveries["strategy"] - recoveries[MARKET]).mean()) if len(recoveries) else None
    at60, at65 = GLIDE[1][1], GLIDE[2][1]
    aims = [
        ("Build wealth for retirement",
         "Your savings are invested mainly in global equities, the MSCI World, for the decades until you retire."),
        ("Lose less in long downturns",
         f"A trend filter halves the equity share while the market is in a longer downturn. Largest loss in the backtest: "
         f"{pct(fund_m['Maximum drawdown'], 1)}, against {pct(fund_b['Maximum drawdown'], 1)} for MSCI World."),
        ("Become steadier as retirement approaches",
         f"From 50 the fund moves part of the money into bonds and gold, step by step: {at60:.0%} equities at 60, "
         f"{at65:.0%} from 65."),
    ]
    st.html(heading("What the fund aims for", top=0, level=2)
            + '<div class="aims">' + "".join(f'<div class="aim"><b>{title}</b><span>{escape(text)}</span></div>'
                                             for title, text in aims) + "</div>"
            + f'<div class="note limits">{escape(ex.limits_sentence(smaller, growth_gaps, recovery_gap, len(recoveries)))}'
            "</div>")

    defensive = bt.defensive_weights()
    level = bt.equity_level(returns["equity"]).loc[:sim.index[-1]]
    signal_down = bool(bt.trend_is_down(level, FUND_MONTHS, lag=0).iloc[-1])
    next_month = sim.index[-1] + pd.offsets.MonthEnd(1)
    steps, picture = st.columns([3, 2], gap="large")
    with steps:
        st.html(heading("How it works", "the fund decides at each month-end and does the trading for you", level=2)
                + '<ol class="rule">'
                f'<li><b>Mostly equities while retirement is far away.</b> 100% global equities up to age 50, '
                f'{at60:.0%} at 60 and {at65:.0%} from 65, in a straight line in between.</li>'
                f'<li><b>A trend filter for long downturns.</b> At the end of every month the fund compares the MSCI '
                f'World with its average over the last {FUND_MONTHS} months. If the index is below that average, the '
                'trend counts as down and the fund halves the equity share for the next month; once the index is '
                'back above, the full share returns.</li>'
                f'<li><b>A defensive part.</b> Whatever is not in equities is held {defensive["bund_10y"]:.0%} in '
                f'10-year German government bonds, {defensive["euro_2y"]:.0%} in 2-year euro government bonds and '
                f'{defensive["gold"]:.0%} in gold.</li>'
                f'<li><b>The fund does the trading.</b> It buys or sells only when the equity share is more than '
                f'{strategy.TOLERANCE_BAND * 100:.0f} percentage points away from its target: {trading["trades"]} times '
                f'from {MONTH_LABELS[0]} to {MONTH_LABELS[-1]} in the backtest. You pay the ongoing costs of what it '
                f'holds, about {trading["ongoing_cost_per_year"]:.2%} a year, and no extra fund fee; the backtest '
                'assumes no trading cost.</li></ol>'
                f'<div class="now">End of {sim.index[-1]:%B %Y}: the MSCI World is <b>'
                f'{"below" if signal_down else "above"}</b> its {FUND_MONTHS}-month average, so in {next_month:%B} '
                f'the fund holds {"half the" if signal_down else "the full"} equity share '
                f'(<b>{BASE * (strategy.RISK_OFF_FACTOR if signal_down else 1.0):.0%}</b> equities for a saver up '
                f'to {GLIDE[0][0]}).</div>')
    with picture:
        st.html(heading("Equity share by age", "the band shows what the trend filter can cut", level=2)
                + legend_html([(charts.STRATEGY, "While the trend is up", ""),
                               (charts.STRATEGY, "While the trend is down", "dash")]))
        st.altair_chart(charts.glide_chart(GLIDE, strategy.RISK_OFF_FACTOR, height=250), width="stretch")


with st.container(key="intro"):
    render_intro()

if market["status"] == "unreachable":
    st.info(f"A data source could not be reached, so the copy of the market data saved on {saved_on} is shown. "
            "The live sources are tried again within 15 minutes.", icon=":material/cloud_off:")
elif market["status"] == "revised":
    what = ([f"up to {market['difference'] * 100:.3f} percentage points in one monthly return"]
            if market["difference"] else []) + (["another 30-year rate of the ECB curve"]
                                                 if market["curve_changed"] else [])
    st.info(f"A data source now delivers other values than on {saved_on} ({' and '.join(what)}). The page uses "
            "the copy saved on that day, so its figures stay those of the prospectus.", icon=":material/info:")


# ==========================================================================
# Savings plan
# ==========================================================================

def render_plan():
    """The visitor's savings plan: simulated to retirement and through the withdrawal years, and replayed."""
    st.html(heading("Your savings plan", f"saving every month until {RETIREMENT_AGE}, then living off the capital "
                    f"until {END_AGE}", "The fund's rule is applied as you get older. All results are net of the "
                    "fund's ongoing costs and before taxes.", top=0))
    plans = list(strategy.PLANS) + [OWN_PLAN]
    with st.container(border=True, key="plan_inputs"):
        one, two = st.columns(2, gap="large")
        with one:
            plan_name = st.selectbox("Monthly savings", plans, plans.index(PLAN["p_plan"]), key="p_plan", bind=BIND)
            if plan_name == OWN_PLAN:
                a, b_, c = st.columns(3)
                first_amount = a.number_input("First amount (€)", 0, 10_000, PLAN["p_first"], step=25,
                                              key="p_first", bind=BIND)
                step_amount = b_.number_input("Raise by (€)", 0, 2_000, PLAN["p_step"], step=25, key="p_step",
                                              bind=BIND)
                step_years = c.number_input("Every (years)", 1, 20, PLAN["p_every"], key="p_every", bind=BIND)
            schedule_note = st.empty()
        with two:
            a, b_ = st.columns(2)
            age = a.number_input("Your age", YOUNGEST, OLDEST, PLAN["p_age"], step=1, key="p_age", bind=BIND,
                                 help=f"Your age today in whole years. You save every month until {RETIREMENT_AGE}.")
            saved = b_.number_input("Already saved (€)", 0, 5_000_000, PLAN["p_saved"], step=1_000, key="p_saved",
                                    bind=BIND, help="Money you already have and put into the fund at the start.")
            kind = st.segmented_control("Return assumption", list(KINDS), default=PLAN["p_kind"], required=True,
                                        format_func=KINDS.get, key="p_kind", bind=BIND,
                                        help="Cautious: returns are shifted down to today's bond yield plus a "
                                             "risk premium for equities. Historical: the returns of the last "
                                             "20 years as they were, an unusually good period for equities.")
            st.caption(f"Cautious: bonds {bond_return:.2%} a year (30-year euro government yield of "
                       f"{strategy.CURVE_DATE}), equities {strategy.EQUITY_RISK_PREMIUM:.0%} more. Inflation "
                       f"{strategy.INFLATION:.0%}; the pension has to last to age {END_AGE} in "
                       f"{strategy.SAFETY_LEVEL}% of the simulated retirements.")

    age, saved = int(age), float(saved)
    n_saving = (RETIREMENT_AGE - age) * 12
    years = n_saving // 12
    if plan_name == OWN_PLAN:
        paid = plan.stepped_contributions(n_saving, float(first_amount), float(step_amount), step_years)
    else:
        paid = plan.contributions(n_saving, age, strategy.PLANS[plan_name])
    if paid.sum() <= 0 and saved <= 0:
        st.warning("Enter a monthly amount or an amount already saved.", icon=":material/info:")
        return
    schedule_note.caption(ex.schedule_text(paid, age)
                          + (preset_note(plan_name, age) if plan_name != OWN_PLAN else "")
                          + " The amounts are not raised with inflation.")
    pdf_parts["plan"] = savings = savings_plan(plan_name, paid, age, saved, kind)
    results, history = savings.results, savings.history
    mine, equity_plan = results[plan.LIFECYCLE], results[plan.EQUITY]
    sentence1, sentence2 = ex.plan_sentences(mine, years=years, start_age=age, retirement_age=RETIREMENT_AGE,
                                             end_age=END_AGE, safety=strategy.SAFETY_LEVEL, start_capital=saved)
    st.html(f'<div class="plan-text"><span>{sentence1}</span> <span>{sentence2}</span></div>')
    ages = mine["ages"]
    keep_rows = np.unique(np.append(np.arange(2, n_saving, 3), n_saving - 1))      # every third month
    fan_col, outcome_col = st.columns([7, 5], gap="large")
    with fan_col:
        st.html(heading(f"Wealth in today's euros, age {age} to {RETIREMENT_AGE}",
                        f"{strategy.PLAN_PATHS:,} simulated paths · {savings.assumption} · inflation "
                        f"{strategy.INFLATION * 100:.1f}%", top=0)
                + legend_html([(charts.STRATEGY, "The fund: typical outcome", ""),
                               (charts.MARKET, "MSCI World: typical outcome", ""),
                               (charts.PAID_IN, "Paid in, in today's euros", "dash")])
                + '<div class="sec-sub">Each shaded band holds 8 of 10 simulated paths. The dashed line is the '
                  'money paid in, also in today\'s purchasing power.</div>')
        fan = pd.DataFrame({"strategy": mine["bands"][:, 1], MARKET: equity_plan["bands"][:, 1],
                            "paid": mine["paid_real_path"]}, index=ages).iloc[keep_rows]
        bands = {name: pd.DataFrame({"low": result["bands"][:, 0], "high": result["bands"][:, 2]},
                                    index=ages).iloc[keep_rows]
                 for name, result in ((MARKET, equity_plan), ("strategy", mine))}
        st.altair_chart(charts.age_chart(fan, height=300, bands=bands, dashed=("paid",),
                                         labels={"strategy": "The fund, typical", MARKET: "MSCI World, typical",
                                                 "paid": "Paid in (today's euros)"}), width="stretch")
    with outcome_col:
        st.html(heading(f"The fund at {RETIREMENT_AGE}", "today's euros", top=0)
                + cells([
                    (f"Typical outcome at {RETIREMENT_AGE}", eur(mine["wealth_median"]), "Half the paths end higher"),
                    ("Weak outcome", eur(mine["wealth_low"]), "1 in 10 paths ends lower"),
                    ("Strong outcome", eur(mine["wealth_high"]), "1 in 10 paths ends higher"),
                    ("Paid in", eur(mine["paid_in"]),
                     f"Over {ex.count(years, 'year')}" + (f", {eur(saved)} of it at the start" if saved > 0 else "")),
                    ("Pension a month", eur(mine["pension_median"]), "From the typical outcome"),
                    ("Ends below paid in", pct(mine["probability_below_paid_in"], 1), "Share of simulated paths"),
                ], highlight=0))

    below = ex.below_paid_in
    short = ex.benchmark_names()[1]
    variant_names = {plan.LIFECYCLE: plan.VARIANTS[plan.LIFECYCLE], plan.CONSTANT: plan.VARIANTS[plan.CONSTANT],
                     plan.STATIC: strategy.BENCHMARKS[STATIC][0], plan.EQUITY: strategy.BENCHMARKS[MARKET][0]}
    narrow_names = {plan.LIFECYCLE: "Strategy", plan.STATIC: short[STATIC], plan.EQUITY: short[MARKET]}
    vrows = [[f'<span class="tn">{escape(variant_names[v])}</span>', eur(r["wealth_low"]), eur(r["wealth_median"]),
              eur(r["wealth_high"]), pct(r["probability_below_paid_in"], 1), below(r["lowest_ratio_low"]),
              pct(r["safe_rate"], 1), eur(r["pension_low"]), eur(r["pension_median"])] for v, r in results.items()]
    st.html(heading("The same plan in four portfolios", "today's euros · the same simulated paths for all",
                    "Ends below paid in: share of paths that end with less purchasing power than was paid in. "
                    "Lowest point: how far the portfolio stood below the money paid in so far at its worst "
                    "month-end while saving; 1 in 10 paths fell further. "
                    f"Withdrawal rate: the first-year share of the capital that lasted to age {END_AGE} in "
                    f"{strategy.SAFETY_LEVEL}% of the simulated retirements; a pension is this rate applied to "
                    "the outcome named in its column.")
            + table(["Portfolio", "Weak<br>outcome", "Typical<br>outcome", "Strong<br>outcome", "Ends below<br>paid in",
                     "Lowest<br>point", "Withdrawal<br>rate", "Pension,<br>weak", "Pension,<br>typical"], vrows,
                    row_classes=["sel", "", "rest", "rest"]))       # nine columns: every header takes two lines

    own = history[plan.LIFECYCLE]
    replayed = len(own["value"])
    span = f"{own['index'][0]:%b %Y} to {own['index'][-1]:%b %Y}"
    hrows = [[f'<span class="tn">{escape(narrow_names[v])}</span>', eur(h["end_value"]),
              pct(h["money_weighted_return"], 1), below(h["lowest_ratio"])] for v, h in history.items()]
    reason = (own["end_value"] < history[plan.EQUITY]["end_value"]
              and own["index"][0] <= pd.Timestamp("2008-12-31") and saved == 0)   # monthly money only, 2008 inside
    st.html(heading(f"The last {ex.count(replayed // 12, 'year')} as this savings plan",
                    f"{span.replace(' to ', ' – ')} · paid in {eur(own['paid_in'][-1])} · euros of each date",
                    (f"The first {ex.count(replayed // 12, 'year')} of your plan, replayed with the returns of "
                     f"{span} as they were." if replayed < n_saving else
                     f"Your whole plan, replayed with the returns of {span} as they were."))
            + table(["Portfolio", "End value", "Return a year", "Lowest point"], hrows,
                    row_classes=["sel", "rest", "rest"])
            + '<div class="note">Return a year is money-weighted: the constant yearly return at which the '
              'payments grow to the end value. Lowest point: how far the portfolio stood below the money '
              'paid in at its worst month-end, after the first year.'
            + (' As a monthly plan the strategy ended below MSCI World over these years, because little money '
               'was invested when the filter helped most, in 2008.' if reason else '') + '</div>')
    st.html(f'<div class="note"><b>How to read the simulation.</b> {strategy.PLAN_PATHS:,} paths are built from '
            f'{strategy.PLAN_BLOCK}-month blocks of the monthly returns of {MONTH_LABELS[0]} to {MONTH_LABELS[-1]}, '
            'drawn at random; all four portfolios see the same draws. The cautious assumption keeps the ups and '
            'downs of history but lowers the average return: every portfolio is expected to earn only what its '
            'average equity share earns, so the trend filter gets no extra return for its timing. The result is '
            'a range of outcomes under these assumptions, not a forecast.</div>')


# ==========================================================================
# Track record: the backtest of 2006 to 2026 against the three benchmarks
# ==========================================================================

def bars(value: float, reference: float) -> str:
    """Two thin bars, the strategy above its benchmark, scaled to the larger of the two."""
    top = max(abs(value), abs(reference), 1e-12)
    return ('<div class="kf-bars">' + "".join(
        f'<i class="{cls}{" neg" if x < 0 else ""}" style="width:{abs(x) / top * 100:.0f}%"></i>'
        for cls, x in (("s", value), ("b", reference))) + "</div>")


def spark(uri: str) -> str:
    return f'<img class="kf-spark" src="{uri}" alt="">'


def reset_filter():
    st.session_state["filter"] = FUND_MONTHS


def filter_name(months: int) -> str:
    return "Without the trend filter" if months == 0 else f"With a {months}-month filter"


def render_track_record():
    """Growth, the six required measures, all measures of the four portfolios, losses and stress periods.

    One what-if at the top: another length of the trend filter. Everything in this tab follows it,
    nothing outside the tab does; the fund's rule stays visible next to it as a dashed line and a column.
    """
    with st.container(horizontal=True, key="whatif", vertical_alignment="bottom", gap="medium"):
        months = st.segmented_control(
            "Trend filter, months", FILTERS, default=FUND_MONTHS, required=True, key="filter", bind=BIND,
            format_func=lambda n: "Off" if n == 0 else str(n), width="content",
            help="At each month-end the MSCI World is compared with its average over this many month-ends; "
                 "while it is below, the equity share is halved. Off keeps the full share at all times.")
        st.html(f'<div class="whatif-text">The fund uses {FUND_MONTHS} months. Try another length to see how much '
                'the result depends on it.</div>', width="stretch")
        if months != FUND_MONTHS:
            with st.container(horizontal=True, vertical_alignment="center", gap="small", width="content"):
                st.html(f'<div class="scn chg"><span class="dot"></span>What-if: {filter_name(months).lower()}'
                        '</div>', width="content")
                st.button("Reset", icon=":material/restart_alt:", type="tertiary", on_click=reset_filter,
                          key="reset", help=f"Back to the fund's rule: {FUND_MONTHS} months")
    view = backtest(returns, months)
    whatif = months != FUND_MONTHS
    series, sim, trading = view["series"], view["run"], view["trading"]
    full, short, in_text = ex.benchmark_names(view["matched_share"])
    m, b, rel = view["metrics"]["strategy"], view["metrics"][MARKET], view["relative"][MARKET]["strategy"]
    wealth = bt.growth_of_one(series)
    growth = {key: view["metrics"][key]["Compound growth"] for key in series}
    show_fund = whatif and not np.allclose(fund["run"]["net"], sim["net"])
    own_name = strategy.NAME if not whatif else filter_name(months)
    labels = {"strategy": own_name, MARKET: short[MARKET], STATIC: short[STATIC], MATCHED: short[MATCHED],
              "fund": "The fund's rule"}
    n_months = len(sim)
    start_label = f"{sim.index[0] - pd.offsets.MonthEnd(1):%B %Y}"
    # The simulation starts in January 2006, before the first month shown. The notebook counts trades
    # from there, so both counts are shown.
    whole = None
    if view["simulation"]["trades"] != trading["trades"]:
        whole = {**view["simulation"], "start": f"{view['simulation']['start']:%B %Y}"}
    episode = bt.drawdown_episode(series["strategy"])
    legend = legend_html([(charts.SERIES_COLORS[key], escape(labels[key]), "") for key in PORTFOLIOS])

    # ---------------------------------------------------------------- growth of 1 €
    line1, line2 = ex.money_sentences(amount=AMOUNT, start=start_label, end=f"{sim.index[-1]:%B %Y}",
                                      values={key: AMOUNT * wealth[key].iloc[-1] for key in series}, growth=growth,
                                      names={STATIC: short[STATIC], MARKET: short[MARKET]})
    st.html(f'<div class="ch-title"><div class="sub">Net of ongoing costs, no trading cost, before taxes · '
            f'{period_text}</div><h2>Growth of 1 €</h2></div>'
            f'<div class="money"><span>{line1}</span> <span>{escape(line2)}</span></div>')
    lines = wealth[PORTFOLIOS].copy()
    if show_fund:
        lines["fund"] = bt.growth_of_one(fund["series"]["strategy"])
    items = [(charts.SERIES_COLORS[key], f"{escape(labels[key])}<b>{lines[key].iloc[-1]:.2f}</b>",
              "dash" if key == "fund" else "") for key in lines]
    with st.container(key="main_legend"):
        st.html(legend_html(items))
    st.altair_chart(charts.growth_chart(lines, sim["equity_share"], y_format=".1~f", money=False, height=300,
                                        dashed=("fund",), labels=labels, x_domain=(lines.index[0], lines.index[-1]),
                                        down=sim["trend_down"]), width="stretch")
    st.html(f'<div class="sec-row strip-head"><h3>Equity share of the strategy <span class="where">lower panel'
            f'</span></h3><span class="stat">average <b>{pct(trading["average_equity_share"], 0)}</b> · trend down in '
            f'<b>{pct(trading["share_of_months_trend_down"], 0)}</b> of the months · <b>{trading["trades"]}</b> '
            f'trade{"" if trading["trades"] == 1 else "s"}'
            + (f' ({whole["trades"]} counted from {whole["start"]}, when the simulation starts)' if whole else '') +
            '</span></div><div class="sec-sub strip-key"><span><i class="key down"></i>Months in which the trend '
            'was down</span><span><i class="key share"></i>Equity share held; the rest is in the defensive part: '
            'Bund 10Y, euro government bonds 2Y and gold</span></div>')

    # ---------------------------------------------------------------- the six required measures
    def diff_pp(key: str) -> float:
        """Strategy minus MSCI World in percentage points, from the unrounded values (as the notebook reports it)."""
        return round((m[key] - b[key]) * 100, 2) + 0.0

    ret_gap, vol_gap = diff_pp("Average return"), diff_pp("Volatility")
    sharpe_gap = round(m["Sharpe ratio"] - b["Sharpe ratio"], 2) + 0.0
    beta_gap = round(rel["Beta"] - 1.0, 2) + 0.0
    t_alpha, p_alpha = rel["Alpha t-statistic"], rel["Alpha p-value"]
    both_negative = round(m["Sharpe ratio"], 2) < 0 and round(b["Sharpe ratio"], 2) < 0   # cannot be ranked
    rolling_volatility = series[["strategy", MARKET]].rolling(12).std() * np.sqrt(12)       # drawn only
    gauge = (f'<div class="kf-gauge"><i style="width:{min(abs(t_alpha) / 3, 1) * 100:.0f}%"></i>'
             f'<b style="left:{1.96 / 3 * 100:.1f}%"></b></div>')
    msci = short[MARKET]
    figures = [  # (label, value, delta, reference, picture, what the picture shows)
        ("Average return p.a.", pct(m["Average return"]), pill(ret_gap, f"{abs(ret_gap):.2f} pp"),
         f"{msci} {pct(b['Average return'])}", spark(charts.sparkbars(bt.calendar_year_returns(series)["strategy"])),
         "Bars: the strategy in each calendar year"),
        ("Volatility p.a.", pct(m["Volatility"]), pill(vol_gap, f"{abs(vol_gap):.2f} pp", good_when_up=False),
         f"{msci} {pct(b['Volatility'])}",
         spark(charts.sparkline([rolling_volatility["strategy"], rolling_volatility[MARKET]],
                                [charts.STRATEGY, charts.MARKET], area_first=False)),
         "Lines: rolling 12-month volatility"),
        ("Sharpe ratio", num(m["Sharpe ratio"]),
         pill(sharpe_gap, f"{abs(sharpe_gap):.2f}", good_when_up=None if both_negative else True),
         f"{msci} {num(b['Sharpe ratio'])}", bars(m["Sharpe ratio"], b["Sharpe ratio"]), f"Bars: strategy and {msci}"),
        ("Alpha p.a.", pct(rel["Alpha"]), f"t {num(t_alpha)} · p {num(p_alpha, 3)}",
         "One test of several" if ex.significant(p_alpha) else "Not significant", gauge,
         "Bar: t-statistic; the mark is t = 1.96"),
        ("Information ratio", num(rel["Information ratio"]), f"Tracking error {pct(rel['Tracking error'])}",
         f"Active return {ex.points(ret_gap / 100)}",
         spark(charts.sparkline([wealth["strategy"] / wealth[MARKET]], [charts.STRATEGY])),
         f"Line: value of the strategy ÷ value of {msci}"),
        ("Beta", num(rel["Beta"]), pill(beta_gap, f"{abs(beta_gap):.2f}", good_when_up=None), f"{msci} 1.00",
         bars(rel["Beta"], 1.0), f"Bars: strategy and {msci}"),
    ]
    headline, detail = ex.verdict(m, b, in_text[MARKET])
    st.html(f'<div class="sec-row kpi-head" style="margin-top:26px"><h2>Key figures</h2><span class="sec-note">'
            f'{period_text} · net of costs · against {escape(full[MARKET])}</span></div>'
            f'<div class="verdict">{escape(headline)}</div><div class="detail">{escape(detail)}</div>')
    with st.container(key="kpis"):
        st.html('<div class="kf"><div class="kf-grid">' + "".join(
            f'<div class="kf-c"><div class="kf-top"><div class="kf-l">{label}</div><div class="kf-d">{delta}</div></div>'
            f'<div class="kf-mid"><div class="kf-v">{value}</div>{picture}</div>'
            f'<div class="kf-r">{escape(ref)}</div><div class="kf-n">{escape(note)}</div></div>'
            for label, value, delta, ref, picture, note in figures) + "</div></div>")
    footnote = (f"Average return is arithmetic (12 × the mean monthly return); compounded, the strategy grew "
                f"{pct(m['Compound growth'])} a year. {n_months} monthly returns, annualised. Differences are "
                "calculated before rounding. Green means better for the investor.")
    st.html(f'<div class="footnote">{escape(footnote)}</div>')

    # ---------------------------------------------------------------- every measure of the four portfolios
    notes = ex.measure_notes(m, rel, in_text[MARKET], f"{episode['trough']:%b %Y}")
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

    def cell(result: dict, portfolio: str, source: str, key: str, kind: str) -> str:
        show = pct if kind == "pct" else num
        if source == "metric":
            return show(result["metrics"][portfolio][key])
        if portfolio == MARKET:                        # MSCI World measured against itself
            return "1.00" if key == "Beta" else "–"
        return show(result["relative"][MARKET][portfolio][key])

    header = (["Measure", "What-if" if whatif else "Strategy"] + (["The fund's rule"] if whatif else [])
              + [escape(short[key]) for key in (MARKET, STATIC, MATCHED)] + ['<span class="wim">What it means</span>'])
    rows, classes = [], []
    for i, (label, source, key, kind) in enumerate(rows_spec):
        value = cell(view, "strategy", source, key, kind)
        if key == "Alpha":
            value += f' <span class="tw" style="display:inline">t {num(t_alpha)}</span>'
        row = [f'<span class="tn">{label}</span>', f'<span class="v1">{value}</span>']
        if whatif:
            row.append(cell(fund, "strategy", source, key, kind))
        row += [cell(view, name, source, key, kind) for name in (MARKET, STATIC, MATCHED)]
        rows.append(row + [f'<span class="wim">{escape(notes[label])}</span>'])
        classes.append("" if i < 6 else "rest")
    st.html(heading("All measures", f"{n_months} monthly returns · alpha, beta and information ratio against "
                    f"{escape(msci)} · risk-free rate: 3-month euro rate, {pct(view['rf_average'])} a year on average")
            + table(header, rows, text_last=True, row_classes=classes))

    against = []
    for key in (MARKET, STATIC, MATCHED):
        r = view["relative"][key]["strategy"]
        against.append([f'<span class="tn">Against {escape(in_text[key])}</span>', signed_pp(r["Active return"]),
                        f'{pct(r["Alpha"])} <span class="tw" style="display:inline">t {num(r["Alpha t-statistic"])}</span>',
                        num(r["Beta"]), num(r["Information ratio"]), num(r["Appraisal ratio"]),
                        pct(r["Tracking error"])])
    st.html(heading("The strategy against each benchmark", "relative measures",
                    f"The {escape(full[MATCHED])} is there to separate the timing from the amount of equities: it "
                    f"always holds {view['matched_share']:.0%} equities, the strategy's average, with the same band "
                    "and costs. The active return against it is what the timing of the trend filter added; against "
                    "the other two, part of the difference comes from holding a different share of equities.")
            + table(["", "Active return p.a.", "Alpha p.a.", "Beta", "Information ratio", "Appraisal ratio",
                     "Tracking error p.a."], against))

    halves = bt.two_halves(series[["strategy", MARKET]], view["rf"])
    gaps, half_rows = [], []
    for half in ("First half", "Second half"):
        own, ref = halves.loc[(half, "strategy")], halves.loc[(half, MARKET)]
        gaps.append(own["Compound growth"] - ref["Compound growth"])
        half_rows.append([f'<span class="tn">{half}</span> <span class="tw" style="display:inline">· '
                          f'{own["first"]:%b %Y} – {own["last"]:%b %Y}</span>',
                          pct(own["Compound growth"]), pct(ref["Compound growth"]), signed_pp(gaps[-1]),
                          pct(own["Maximum drawdown"], 1), pct(ref["Maximum drawdown"], 1)])
    st.html(heading("Does it hold in both halves of the period?", "the period split in the middle",
                    escape(ex.halves_sentence(gaps[0], gaps[1], in_text[MARKET])))
            + table(["Period", "Strategy, growth p.a.", f"{escape(msci)}, growth p.a.", "Difference",
                     "Strategy, largest loss", f"{escape(msci)}, largest loss"], half_rows))

    # ---------------------------------------------------------------- losses
    market_episode = bt.drawdown_episode(series[MARKET])
    st.html(heading("Loss from the previous high", f'Largest: strategy <b>{pct(episode["depth"], 1)}</b> '
                    f'({episode["trough"]:%b %Y}), {escape(msci)} <b>{pct(market_episode["depth"], 1)}</b> '
                    f'({market_episode["trough"]:%b %Y})', "Measured at month-ends.", top=26) + legend)
    st.altair_chart(charts.line_chart(bt.drawdown(series)[PORTFOLIOS], y_format=".0%", height=240, end_points=False,
                                      zero_based=False, area=True, area_base=0.0, labels=labels), width="stretch")

    crises = bt.stress_table(series, sim["equity_share"], strategy.STRESS_PERIODS)
    recoveries = bt.stress_table(series, sim["equity_share"], strategy.RECOVERY_PERIODS)

    def stress_rows(frame: pd.DataFrame) -> list[list[str]]:
        out = []
        for name, row in frame.iterrows():
            start, end = pd.Period(row["first"], "M"), pd.Period(row["last"], "M")
            span = f"{start:%b}–{end:%b %Y}" if start.year == end.year else f"{start:%b %Y} – {end:%b %Y}"
            out.append([f'<span class="tn">{escape(name)}</span> <span class="tw" style="display:inline">· {span}'
                        f' · {int(row["months"])} months</span>']
                       + [pct(row[key], 1) for key in PORTFOLIOS]
                       + [signed_pp(row["strategy"] - row[MARKET], 1), pct(row["equity_share"], 0)])
        return out

    srows, sclasses = stress_rows(crises), [""] * len(crises)
    if len(recoveries):
        srows += [["Recoveries: what the protection costs"]] + stress_rows(recoveries)
        sclasses += ["group"] + [""] * len(recoveries)
    gap = lambda frame: float((frame["strategy"] - frame[MARKET]).mean()) if len(frame) else None
    st.html(heading("Stress periods", "compound return over each period",
                    escape(ex.stress_sentence(gap(crises), gap(recoveries), len(crises), len(recoveries),
                                              in_text[MARKET])))
            + (table(["Period", "Strategy"] + [escape(short[key]) for key in (MARKET, STATIC, MATCHED)]
                     + [f"vs {escape(msci)}", "Equity share"], srows, row_classes=sclasses) if srows else ""))

    yearly = bt.calendar_year_returns(series)
    full_years = yearly[[len(g) == 12 for _, g in series.groupby(series.index.year)]]
    worst_year, market_worst_year = full_years["strategy"].idxmin(), full_years[MARKET].idxmin()
    volatility = m["Volatility"]
    st.html(heading("How large can losses get?", "measured values from the backtest, not a promise")
            + cells([
                ("Maximum drawdown", pct(m["Maximum drawdown"], 1), f"{msci} {pct(b['Maximum drawdown'], 1)}"),
                ("Worst 12 months", pct(m["Worst 12 months"], 1), f"{msci} {pct(b['Worst 12 months'], 1)}"),
                (f"Worst calendar year ({worst_year})", pct(full_years.loc[worst_year, "strategy"], 1),
                 f"{msci} {pct(full_years.loc[market_worst_year, MARKET], 1)} ({market_worst_year})"),
                ("Worst month", pct(m["Worst month"], 1), f"{msci} {pct(b['Worst month'], 1)}"),
                ("Longest time below a high", f"{bt.longest_time_below_high(series['strategy'])} months",
                 f"{msci} {bt.longest_time_below_high(series[MARKET])} months"),
                ("Risk class", f"{bt.risk_class(volatility)} of 7", f"Volatility {pct(volatility, 1)}"),
            ]))
    if not whatif:
        st.html('<div class="note"><b>What these figures allow us to say.</b> The strategy is about loss '
                'protection, not about beating the market: the smaller losses hold in both halves, the lead in '
                'return does not. The alpha is one test among the variants that were tried, and after allowing '
                'for their number the notebook finds no reliable alpha.</div>')
    st.html('<div class="note">The filter reacts to a falling trend, so it cannot help in a sudden drop within '
            'one month, and it does not help when bonds fall together with equities, as in 2022. After a crash it '
            'returns to equities only once the index is back above its average.</div>')


# ==========================================================================
# Method & data
# ==========================================================================

def notebook_check() -> tuple[list[list[str]], int, int] | None:
    """The fund's rule as the notebook exported it, against what this page calculates.

    Returns the rows of the comparison table, the number of monthly returns compared and how many
    of them are identical; None if the reference files are not there.
    """
    try:
        tables = json.loads((REFERENCE / "notebook_tables.json").read_text(encoding="utf-8"))
        monthly = pd.read_csv(REFERENCE / "notebook_monthly.csv", index_col=0, parse_dates=True)
        theirs = tables["measures"]["Gewählte Strategie (Filter, Basis 100 %)"]
    except (OSError, KeyError, ValueError):
        return None
    own, own_rel = fund["metrics"]["strategy"], fund["relative"][MARKET]["strategy"]
    pairs = [("Average return p.a.", theirs["Ø Rendite p.a."], own["Average return"], True),
             ("Volatility p.a.", theirs["Vola p.a."], own["Volatility"], True),
             ("Sharpe ratio", theirs["Sharpe"], own["Sharpe ratio"], False),
             ("Alpha p.a.", theirs["Alpha p.a."], own_rel["Alpha"], True),
             ("Information ratio", theirs["Information Ratio"], own_rel["Information ratio"], False),
             ("Beta", theirs["Beta (nicht annualisiert)"], own_rel["Beta"], False)]
    rows = [[f'<span class="tn">{label}</span>', pct(a, 4) if percent else num(a, 4),
             pct(b_, 4) if percent else num(b_, 4), "identical" if abs(a - b_) < 1e-9 else "differs"]
            for label, a, b_, percent in pairs]
    mine, theirs_monthly = fund["run"]["net"].align(monthly["rule_100"].dropna(), join="inner")
    return rows, len(mine), int((abs(mine - theirs_monthly) < 1e-9).sum())


def check_sentence(rows: list[list[str]], n_compared: int, n_same: int) -> str:
    """What the comparison with the notebook found, in one sentence."""
    same = sum(row[-1] == "identical" for row in rows)
    measures = ("and so are the six required measures" if same == len(rows) else
                f"and {same} of the {len(rows)} required measures")
    return f"{n_same} of {n_compared} monthly returns of the strategy are identical to the notebook's, {measures}."


def render_method():
    """How the backtest works, what trading would cost, its limits, the data and the check against the notebook."""
    sim = fund["run"]
    window = dict(first_month=strategy.FIRST_MONTH, last_month=strategy.LAST_MONTH)
    left, right = st.columns([5, 4], gap="large")
    with left:
        st.markdown(f"""
#### How the backtest works
- **Timing.** The trend signal of a month-end sets the equity share held during the following month, so no decision uses information from the month in which the return is earned. The simulation starts in January 2006; results are reported from {MONTH_LABELS[0]}.
- **Benchmarks.** 100% MSCI World, held as the same ETF as the fund's equities; a static {strategy.STATIC_EQUITY_SHARE:.0%} / {1 - strategy.STATIC_EQUITY_SHARE:.0%} mix of the same building blocks, which has a similar volatility; and a static mix at the strategy's average equity share ({fund["matched_share"]:.0%}), which separates the timing of the filter from the effect of holding fewer equities. Both mixes trade within the same band and pay their own ongoing costs.
- **Risk-free rate.** 3-month Euribor (ECB, monthly average) ÷ 12 for each month.
- **Measures.** Monthly simple returns in euros. Average return = 12 × mean monthly return; volatility = √12 × standard deviation. Sharpe ratio = annualised mean return above the risk-free rate ÷ annualised volatility. Beta and alpha come from regressing the strategy's return above the risk-free rate on the benchmark's; alpha × 12, beta not annualised, t-statistic with Newey-West standard errors (4 lags). Information ratio = annualised mean return above the benchmark ÷ tracking error; the appraisal ratio (alpha ÷ residual risk) is shown next to it.
- **Costs.** Every return is net of the ongoing costs of its building blocks at the weights held: {strategy.ONGOING_COST_EQUITY:.2%} a year for the MSCI World ETF, {strategy.ONGOING_COST_GOLD:.2%} for the gold ETC, nothing for the bonds held directly; about {fund["trading"]["ongoing_cost_per_year"]:.2%} a year for the strategy. No fund fee on top, no trading cost in the base case, no taxes.
""")
        costs = bt.variation(returns, "cost_bps", strategy.COST_SENSITIVITY_BPS, base=BASE, **rule(FUND_MONTHS),
                             **window)
        free = costs.loc[0, "Compound growth"]
        crow = [[f'<span class="tn">{bps:g} bp</span>' + (' <span class="tw" style="display:inline">· base case'
                                                         '</span>' if bps == strategy.COST_BPS else ''),
                 pct(row["Compound growth"]), pct(free - row["Compound growth"]), num(row["Sharpe ratio"]),
                 pct(row["Maximum drawdown"], 1)] for bps, row in costs.iterrows()]
        st.html(heading("What if trading cost money?", "per euro bought or sold · 100 bp = 1%",
                        f"The backtest assumes no trading cost. The strategy trades {int(costs.iloc[0]['Trades'])} "
                        f"times from {MONTH_LABELS[0]} to {MONTH_LABELS[-1]}; this is what a cost per trade would have "
                        "taken from its growth.")
                + table(["Trading cost", "Growth p.a.", "Growth lost a year", "Sharpe ratio", "Max. drawdown"],
                        crow, row_classes=["sel" if bps == strategy.COST_BPS else "" for bps in costs.index]))

        lags = bt.variation(returns, "lag", [0, 1, 2], base=BASE, **rule(FUND_MONTHS), **window)
        lag_names = {0: "Same month-end (looks ahead)", 1: "Previous month-end (the rule)", 2: "One month older"}
        lrow = [[f'<div class="tn">{lag_names[lag]}</div>', pct(row["Compound growth"]),
                 pct(row["Maximum drawdown"], 1), num(row["Sharpe ratio"])] for lag, row in lags.iterrows()]
        st.html(heading("Does the backtest look ahead?", "which month-end the signal comes from")
                + table(["Signal from", "Growth p.a.", "Max. drawdown", "Sharpe ratio"], lrow,
                        row_classes=["rest", "sel", ""])
                + '<div class="note">The first row is a deliberate error: it uses the month-end at which the '
                  'return is already known. The gap to the second row shows how much such a mistake would '
                  'flatter the result, and that the rule does not make it.</div>')
        st.markdown("""
#### Limitations
- **Approximated building blocks.** The MSCI World series is a price index with a flat 2% dividend yield added. Bond returns are approximated from yields with a constant duration and convexity, not taken from traded funds.
- **One sample, and its start matters.** Twenty years with one very large crash close to the start. The lead over MSCI World comes from 2008; in the second half of the period the strategy trailed it.
- **Chosen with hindsight.** The rule was selected after comparing variants on the same data, and the building blocks are markets known today to have come through these twenty years. Both flatter the backtest.
- **Month-end data.** Losses within a month are larger than month-end values show.
""")
    with right:
        check = notebook_check()
        if check:
            rows, n_compared, n_same = check
            st.html(heading("Checked against the notebook", "the fund's rule, recalculated on this page",
                            check_sentence(rows, n_compared, n_same), top=0)
                    + table(["Measure", "Notebook", "This page", ""], rows, text_last=True))
        last_rate = market["inputs"]["euribor_3m"].last_valid_index()
        st.markdown(f"""
#### Data
All series are downloaded through free APIs, from {strategy.DATA_START} to {strategy.DATA_END}, and turned into monthly euro returns. Sample shown: **{period_text}**, {len(sim)} monthly returns.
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
        st.markdown(f"#### Source code\n[GitHub repository]({strategy.REPO_URL})")
        st.caption("The app was built with AI coding assistance (Claude Code). Its calculations are checked by "
                   "the tests in the repository: against numbers worked out by hand and against the monthly "
                   "returns and tables of the group's notebook.")


# ==========================================================================
# Documents
# ==========================================================================

NOTEBOOK_ON_GITHUB = f"{strategy.REPO_URL}/blob/main/{strategy.NOTEBOOK_FILE}"
NOTEBOOK_IN_COLAB = (strategy.REPO_URL.replace("https://github.com/", "https://colab.research.google.com/github/")
                     + f"/blob/main/{strategy.NOTEBOOK_FILE}")


def monthly_returns_csv() -> bytes:
    """The fund's rule and its benchmarks month by month, each column named by what it holds."""
    sim, series = fund["run"], fund["series"]
    share = round(fund["matched_share"] * 100)
    return pd.DataFrame({
        "strategy_net_of_all_costs": sim["net"],
        "strategy_before_all_costs": sim["gross"],
        "strategy_ongoing_cost": sim["ongoing"],
        "strategy_equity_share": sim["equity_share"],
        "msci_world_net_of_etf_cost": series[MARKET],
        "static_75_25_net_of_costs": series[STATIC],
        f"static_{share}_{100 - share}_net_of_costs": series[MATCHED],
        "risk_free_3m_euribor": fund["rf"],
    }).rename_axis("month").to_csv().encode()


def document(key: str, title: str, text: str):
    """One row of the list: what the document is on the left, a container for its buttons on the right."""
    row = st.container(horizontal=True, key=key, vertical_alignment="center", gap="medium")
    row.html(f'<div class="doc"><b>{title}</b><span>{escape(text)}</span></div>', width="stretch")
    return row.container(horizontal=True, gap="small", width="content")


def later(where):
    where.html('<span class="doc-later">Added with the final version</span>', width="content")


def render_documents():
    """What a visitor can open: the prospectus, the notebook, the factsheet, the monthly returns and the code."""
    st.html(heading("Documents", "everything behind this page", top=0))
    prospectus, notebook = HERE / strategy.PROSPECTUS_FILE, HERE / strategy.NOTEBOOK_FILE
    where = document("doc_prospectus", "Investor prospectus (PDF)",
                     "The fund's offering document for investors: strategy, risks and costs.")
    if prospectus.is_file():
        where.download_button("Download", data=prospectus.read_bytes(), file_name="prospectus.pdf",
                              mime="application/pdf", icon=":material/download:", on_click="ignore",
                              key="prospectus_button")
    else:
        later(where)
    where = document("doc_notebook", "Notebook",
                     "The group's Python notebook: the data, the backtest and the savings plan, step by step.")
    if notebook.is_file():
        where.link_button("View on GitHub", NOTEBOOK_ON_GITHUB, icon=":material/code:")
        where.link_button("Open in Colab", NOTEBOOK_IN_COLAB, icon=":material/open_in_new:")
    else:
        later(where)
    document("doc_factsheet", "Factsheet (PDF)",
             "Two pages: the headline figures, the track record, the savings plan, the rule and the stress "
             "periods. The same download as at the top of the page.").download_button(
        "Download", data=factsheet_pdf, file_name="lifecycle-trend-factsheet.pdf", mime="application/pdf",
        icon=":material/download:", on_click="ignore", key="factsheet_document")
    document("doc_returns", "Monthly returns (CSV)",
             f"The fund's rule and the three benchmarks month by month, {period_text}, with the equity share, "
             "the ongoing cost and the risk-free rate.").download_button(
        "Download", data=monthly_returns_csv, file_name="monthly_returns.csv", mime="text/csv",
        icon=":material/download:", on_click="ignore", key="returns_button")
    document("doc_code", "GitHub repository",
             "The code of this page and its tests, on GitHub.").link_button(
        "Open on GitHub", strategy.REPO_URL, icon=":material/open_in_new:")


# ==========================================================================
# Tabs: one function per tab (only the open tab is calculated)
# ==========================================================================

TABS = {"Savings plan": render_plan, "Track record": render_track_record, "Method & data": render_method,
        "Documents": render_documents}
PANELS = {"Savings plan": "panel-plan", "Track record": "panel-track", "Method & data": "panel-method",
          "Documents": "panel-documents"}
with st.container(key="tour-nav"):
    for name, tab, render in zip(TABS, st.tabs(list(TABS), key="tab", on_change="rerun", bind=BIND), TABS.values()):
        with tab:
            if tab.open:
                with st.container(key=PANELS[name]):
                    render()

st.html(f'<div class="foot">Backtest on historical data, net of ongoing costs and before taxes; the savings plan '
        f'too. Past performance does not predict future returns. This page is a university project, not '
        f'investment advice.'
        + (f' · {escape(strategy.GROUP_NAME)}' if strategy.GROUP_NAME else '') + f' · {escape(strategy.COURSE)}</div>')
