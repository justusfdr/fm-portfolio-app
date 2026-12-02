"""Streamlit app: the Lifecycle Trend Portfolio, presented to the saver it is made for.

Run locally:  streamlit run app.py

The page always shows the fund's rule as the prospectus describes it; nothing about the rule can be
changed. Top to bottom: the dark band with the headline figures, what the fund aims for and how its
rule works, then four tabs: the visitor's savings plan, the track record of the backtest against its
three benchmarks (with the length of the trend filter as the one what-if), method and data, and the
documents. Only the open tab is calculated.
data.py loads the market data, backtest.py runs the allocation rule and measures the result, plan.py
runs the savings plan; the same formulas are used in the group's notebook. The strategy's settings and
texts live in strategy.py, charts.py draws the charts, explain.py words the results, factsheet.py
builds the PDF and style.css gives the page its look.
"""

from __future__ import annotations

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
RULE = dict(months=strategy.TREND_MONTHS, risk_off=strategy.RISK_OFF_FACTOR, band=strategy.TOLERANCE_BAND,
            cost_bps=strategy.COST_BPS)       # the fund's rule as arguments of the engine
GLIDE = strategy.GLIDE_PATH
BASE = GLIDE[0][1]                    # the equity share of a saver up to 50, the one the backtest runs with
OWN_AMOUNT = "Own amount"
KINDS = {"cautious": "Cautious", "historical": "Historical"}
PLAN = {"p_plan": strategy.PLAN, "p_age": strategy.PLAN_START_AGE, "p_saved": 0, "p_amount": 300, "p_kind": "cautious",
        "p_retire": strategy.RETIREMENT_AGE, "p_until": strategy.END_AGE}    # the plan as the tab opens: Plan B
YOUNGEST, OLDEST = 18, 59                             # ages a visitor can enter: they save at least one year
RETIRE_FROM, RETIRE_TO = 60, 70                       # ages at which retirement can start
UNTIL_AGES = [85, 90, 95]                             # ages the pension is calculated to
REFERENCE = HERE / "tests" / "notebook_reference"      # what the notebook exported: monthly returns and tables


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
    return dict(months=months or strategy.TREND_MONTHS, risk_off=strategy.RISK_OFF_FACTOR if months else 1.0,
                band=strategy.TOLERANCE_BAND, cost_bps=strategy.COST_BPS)


@st.cache_data(show_spinner=False, max_entries=4)
def backtest(block_returns: pd.DataFrame, base: float) -> dict:
    """The fund's rule and its benchmarks over the sample; `base` is the equity share while the trend is up."""
    return bt.evaluate_scenario(block_returns, base=base, **RULE)


@st.cache_data(show_spinner=False, max_entries=4)
def plan_blocks(block_returns: pd.DataFrame) -> bt.Blocks:
    """The return series the savings plan mixes by age."""
    return bt.life_stage_blocks(block_returns, glide_path=GLIDE, **RULE)


@st.cache_data(show_spinner="Simulating the savings plan…", max_entries=24)
def simulate(block_returns: pd.DataFrame, shares: dict, fees: dict, paid: np.ndarray, kind: str, bond: float,
             common: dict, retire: int, until: int, variant: str = plan.LIFECYCLE) -> dict:
    """One portfolio of the savings plan (cached: the same inputs give the same simulated paths)."""
    return plan.simulate_plan(block_returns, shares, fees, paid=paid, variant=variant, kind=kind, bond_return=bond,
                              risk_premium=strategy.EQUITY_RISK_PREMIUM, retirement_age=retire, end_age=until,
                              safety=strategy.SAFETY_LEVEL, **common)


market = load_data()
returns = data.building_block_returns(market["inputs"])
bond_return = data.expected_bond_return(market["curve"])
fund = backtest(returns, BASE)                  # the fund's rule: the hero, the intro, the factsheet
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


def legend_html(items: list[tuple[str, str, str]]) -> str:
    """items: (colour, label, css class). Draws short keys like the chart's lines; class "band" draws a shaded box."""
    def key(color: str, cls: str) -> str:
        if "band" in cls:
            return f'<i class="k band" style="background:{color}30"></i>'
        return f'<i class="k{" dash" if "dash" in cls else ""}" style="border-color:{color}"></i>'

    return '<div class="legend">' + "".join(f'<span class="{cls}">{key(color, cls)}{label}</span>'
                                            for color, label, cls in items) + "</div>"


def tip(text: str) -> str:
    """A small round "i" that shows `text` when hovered or focused."""
    text = escape(text)
    return f'<span class="tip" tabindex="0" role="note" aria-label="{text}" data-tip="{text}">i</span>'


def cells(items: list[tuple[str, str, str]], highlight: int | None = None) -> str:
    """A row of four figure tiles: (label, value, caption); the tile at `highlight` is drawn in the accent."""
    return ('<div class="kf"><div class="kf-grid four">' + "".join(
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


def savings_plan(name: str, paid: np.ndarray, age: int, saved: float, kind: str, retire: int,
                 until: int) -> factsheet.SavingsPlan:
    """The plan simulated in all four portfolios, and replayed over the last years as they were (for the factsheet).

    The replay uses the last 240 months of history at most (the sample has 241), fewer if the
    saving years are fewer: the plan's first months, as far as history reaches.
    """
    blocks = plan_blocks(returns)
    common = plan_common(age, saved)
    results = {variant: simulate(blocks.returns, blocks.shares, blocks.fees, paid, kind, bond_return, common, retire,
                                 until, variant)
               for variant in plan.VARIANTS}
    replayed = paid[:min(len(paid), 240)]
    history = {variant: plan.historical_plan(blocks.returns, paid=replayed, variant=variant, **common)
               for variant in (plan.LIFECYCLE, plan.EQUITY, plan.STATIC)}
    return factsheet.SavingsPlan(results, name, age, retire, until, strategy.SAFETY_LEVEL,
                                 start_capital=float(saved), schedule=ex.schedule_text(paid, age),
                                 assumption=plan_assumption(kind, bond_return), history=history)


# ==========================================================================
# The dark band at the top: always the fund's rule, against MSCI World
# ==========================================================================

plan_inputs: dict = {}   # the plan set up on the Savings plan tab; the factsheet is built from it when downloaded


def default_plan_inputs() -> dict:
    """The prospectus's plan, for a factsheet downloaded before the Savings plan tab was opened."""
    age, retire = PLAN["p_age"], PLAN["p_retire"]
    paid = plan.contributions((retire - age) * 12, age, strategy.PLANS[strategy.PLAN])
    return dict(name=strategy.PLAN, paid=paid, age=age, saved=PLAN["p_saved"], kind=PLAN["p_kind"], retire=retire,
                until=PLAN["p_until"])


def factsheet_pdf() -> bytes:
    return factsheet.build_factsheet(
        fund, amount=AMOUNT, savings_plan=savings_plan(**(plan_inputs or default_plan_inputs())),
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
    signal_down = bool(bt.trend_is_down(level, strategy.TREND_MONTHS, lag=0).iloc[-1])
    next_month = sim.index[-1] + pd.offsets.MonthEnd(1)
    steps, picture = st.columns([3, 2], gap="large")
    with steps:
        st.html(heading("How it works", "the fund decides at each month-end and does the trading for you", level=2)
                + '<ol class="rule">'
                f'<li><b>Mostly equities while retirement is far away.</b> 100% global equities up to age 50, '
                f'{at60:.0%} at 60 and {at65:.0%} from 65, in a straight line in between.</li>'
                f'<li><b>A trend filter for long downturns.</b> At the end of every month the fund compares the MSCI '
                f'World with its average over the last {strategy.TREND_MONTHS} months. If the index is below that average, the '
                'trend counts as down and the fund halves the equity share for the next month; once the index is '
                'back above, the full share returns.</li>'
                f'<li><b>A defensive part.</b> Whatever is not in equities is held {defensive["bund_10y"]:.0%} in '
                f'10-year German government bonds, {defensive["euro_2y"]:.0%} in 2-year euro government bonds and '
                f'{defensive["gold"]:.0%} in gold.</li>'
                f'<li><b>The fund does the trading.</b> It buys or sells only when the equity share is more than '
                f'{strategy.TOLERANCE_BAND * 100:.0f} percentage points away from its target, about '
                f'{trading["trades_per_year"]:.1f} times a year in the backtest. You pay the ongoing costs of what it '
                f'holds, about {trading["ongoing_cost_per_year"]:.2%} a year, and no extra fund fee; the backtest '
                'assumes no trading cost.</li></ol>'
                f'<div class="now">End of {sim.index[-1]:%B %Y}: the MSCI World is <b>'
                f'{"below" if signal_down else "above"}</b> its {strategy.TREND_MONTHS}-month average, so in {next_month:%B} '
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

def round_wealth(value: float) -> float:
    """Wealth to the nearest thousand euros; below 10,000 € to the nearest hundred, so small plans do not read 0."""
    return round(float(value), -3 if value >= 10_000 else -2)


def render_plan():
    """The visitor's savings plan: what the fund could build by retirement, and the pension it could support."""
    st.html(heading("Your savings plan", sub="See what you could build by retirement.", top=0))
    plans = list(strategy.PLANS) + [OWN_AMOUNT]
    with st.container(border=True, key="plan_inputs"):
        one, two = st.columns(2, gap="large")
        with one:
            plan_name = st.selectbox("Monthly savings", plans, plans.index(PLAN["p_plan"]), key="p_plan", bind=BIND)
            if plan_name == OWN_AMOUNT:
                amount = st.slider("Monthly amount (€)", 50, 2_000, PLAN["p_amount"], step=50, key="p_amount",
                                   bind=BIND, help="The same amount every month.")
            age = st.slider("Your age", YOUNGEST, OLDEST, PLAN["p_age"], key="p_age", bind=BIND)
        with two:
            saved = st.number_input("Already saved (€)", 0, 5_000_000, PLAN["p_saved"], step=1_000, key="p_saved",
                                    bind=BIND, help="Money you already have and put into the fund at the start.")
            retire = st.slider("Retirement start", RETIRE_FROM, RETIRE_TO, PLAN["p_retire"], key="p_retire",
                               bind=BIND, help="You save every month until then.")
            kind = st.segmented_control(
                "Return assumption", list(KINDS), default=PLAN["p_kind"], required=True, format_func=KINDS.get,
                key="p_kind", bind=BIND,
                help=f"Cautious: returns are shifted down to today's bond yield ({bond_return:.2%} a year) plus a "
                     f"risk premium of {strategy.EQUITY_RISK_PREMIUM:.0%} for equities. Historical: the returns of "
                     "the last 20 years as they were, an unusually good period for equities. Inflation is "
                     f"{strategy.INFLATION:.0%} a year; all amounts are in today's money.")

    age, saved, retire = int(age), float(saved), int(retire)
    n_saving = (retire - age) * 12
    years = n_saving // 12
    if plan_name == OWN_AMOUNT:
        paid, name = np.full(n_saving, float(amount)), f"{eur(amount)} a month"
    else:
        paid, name = plan.contributions(n_saving, age, strategy.PLANS[plan_name]), plan_name
    blocks = plan_blocks(returns)
    common = plan_common(age, saved)

    def fund_plan(until: int) -> dict:
        return simulate(blocks.returns, blocks.shares, blocks.fees, paid, kind, bond_return, common, retire, until)

    mine = fund_plan(PLAN["p_until"])                # the wealth does not depend on the age the pension runs to
    paid_text = ex.count(years, "year") + (f", {eur(saved)} of it at the start" if saved > 0 else "")
    st.html(cells([
        ("Typical", eur(round_wealth(mine["wealth_median"])), f"at {retire}, in today's money"),
        ("If markets disappoint", eur(round_wealth(mine["wealth_low"])), "1 in 10 simulated outcomes was lower"),
        ("If markets deliver", eur(round_wealth(mine["wealth_high"])), "1 in 10 simulated outcomes was higher"),
        ("You paid in", eur(mine["paid_in"]), f"over {paid_text}"),
    ], highlight=0))

    ages = mine["ages"]
    keep_rows = np.unique(np.append(np.arange(2, n_saving, 3), n_saving - 1))      # every third month
    fan = pd.DataFrame({"strategy": mine["bands"][:, 1], "paid": mine["paid_real_path"]}, index=ages).iloc[keep_rows]
    band = pd.DataFrame({"low": mine["bands"][:, 0], "high": mine["bands"][:, 2]}, index=ages).iloc[keep_rows]
    st.html(heading("Your wealth by age", "in today's money", top=18)
            + legend_html([(charts.STRATEGY, "Typical", ""),
                           (charts.STRATEGY, "Between “If markets disappoint” and “If markets deliver”", "band"),
                           (charts.PAID_IN, "You paid in", "dash")]))
    st.altair_chart(charts.age_chart(fan, height=300, bands={"strategy": band}, dashed=("paid",),
                                     labels={"strategy": "Typical", "paid": "You paid in"}), width="stretch")

    with st.container(horizontal=True, key="pension", vertical_alignment="center", gap="small"):
        sentence = st.empty()
        until = st.segmented_control("Pension until age", UNTIL_AGES, default=PLAN["p_until"], required=True,
                                     key="p_until", bind=BIND, label_visibility="collapsed", width="content")
        pension = fund_plan(int(until))["pension_median"]
        sentence.html(f'<div class="pension-text">Your capital could support about <b>{eur(round(pension, -1))}</b> '
                      'a month until</div>', width="content")
        st.html("." + tip("In today's money and raised with inflation every year. In "
                          f"{strategy.SAFETY_LEVEL // 10} of 10 simulated retirements the capital lasted to that age."),
                width="content")
    st.html('<div class="note">How you take your money out is up to you.</div>')
    plan_inputs.update(name=name, paid=paid, age=age, saved=saved, kind=kind, retire=retire, until=int(until))


# ==========================================================================
# Documents
# ==========================================================================

def notebook_check() -> tuple[int, int] | None:
    """The fund's monthly returns as the notebook exported them, against what this page calculates.

    Returns the number of monthly returns compared and how many of them are identical;
    None if the reference file is not there.
    """
    try:
        theirs = pd.read_csv(REFERENCE / "notebook_monthly.csv", index_col=0, parse_dates=True)["rule_100"].dropna()
    except (OSError, KeyError, ValueError):
        return None
    mine, theirs = fund["run"]["net"].align(theirs, join="inner")
    return len(mine), int((abs(mine - theirs) < 1e-9).sum())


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
    check = notebook_check()
    if check:
        compared, identical = check
        st.html(f'<div class="note">The page\'s monthly returns {"match" if identical == compared else "differ from"} '
                f'the notebook\'s: {identical} of {compared} identical.</div>')


# ==========================================================================
# Tabs: one function per tab (only the open tab is calculated)
# ==========================================================================

TABS = {"Savings plan": render_plan, "Documents": render_documents}
PANELS = {"Savings plan": "panel-plan", "Documents": "panel-documents"}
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
