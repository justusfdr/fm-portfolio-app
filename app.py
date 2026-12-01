"""Streamlit app: change an assumption and see the strategy against its benchmarks.

Run locally:  streamlit run app.py

The page opens on the prospectus settings. Four assumptions can be changed: the
investor's life stage, the trend filter, the trading cost and the benchmark.
data.py loads the market data, backtest.py runs the allocation rule and measures
the result, plan.py runs the savings plan; the same formulas are used in the
group's notebook. The strategy's settings and texts live in strategy.py, charts.py
draws the charts, explain.py words the results and style.css gives the page its look.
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

st.set_page_config(page_title=f"{strategy.NAME} · Backtest", page_icon=":material/monitoring:",
                   layout="wide")
st.html(HERE / "style.css")

BIND = "query-params"                 # settings live in the page address, so a scenario can be shared
CUR = "€"
AMOUNT = 10_000                       # the one-off investment the money figures refer to
STATIC, MARKET, MATCHED = "static", "market", "matched"
BENCH_LABELS = {MARKET: "100% MSCI World", STATIC: "Static 75/25 mix", MATCHED: "Same equity share"}
STAGES = {"build": "Up to 50", "sixty": "At 60", "retired": "From 65"}    # life stage -> point of the glide path
MONTH_LABELS = [f"{m:%b %Y}" for m in pd.period_range(strategy.FIRST_MONTH, strategy.LAST_MONTH, freq="M")]
FILTERS = sorted({0, 6, 8, 10, 12, strategy.TREND_MONTHS})                # months; 0 switches the filter off
COSTS = strategy.COST_SENSITIVITY_BPS                                     # basis points per euro traded
OWN_PLAN = "Own plan"
KINDS = {"cautious": "Cautious", "historical": "Historical"}
SERIES = ["Strategy", "Benchmark", "Second benchmark"]
REFERENCE = HERE / "tests" / "notebook_reference"      # what the notebook exported: monthly returns and tables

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
CHOICES = {"stage": PROSPECTUS["stage"], "filter": PROSPECTUS["months"], "cost": PROSPECTUS["cost"],
           "benchmark": PROSPECTUS["benchmark"]}       # the four assumptions a visitor can change
PLAN = {"p_plan": strategy.PLAN, "p_first": 200, "p_step": 50, "p_every": 5, "p_kind": "cautious"}
START_AGE, RETIREMENT_AGE, END_AGE = strategy.PLAN_START_AGE, strategy.RETIREMENT_AGE, strategy.END_AGE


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


# ==========================================================================
# Settings: four assumptions in a card, everything else as in the prospectus
# ==========================================================================

def reset_to_prospectus():
    for key, value in CHOICES.items():
        st.session_state[key] = value


def glide_path(s: dict) -> list[tuple[float, float]]:
    """The glide path of a set of settings: (age, base equity share)."""
    (age0, share0), (age1, _), (age2, _) = strategy.GLIDE_PATH
    return [(age0, share0), (age1, s["at60"] / 100), (age2, min(s["at65"], s["at60"]) / 100)]


def rule_inputs(s: dict) -> dict:
    """The rule of a set of settings, as arguments of the engine (without the base equity share)."""
    return dict(months=s["months"], risk_off=s["keep"] / 100, band=s["band"] / 100, cost_bps=s["cost"])


def scenario_inputs(s: dict) -> dict:
    """Turn the settings into the arguments of backtest.evaluate_scenario."""
    return dict(base=glide_path(s)[list(STAGES).index(s["stage"])][1], **rule_inputs(s))


def plan_assumption(kind: str, bond: float) -> str:
    """The return assumption of the savings plan in words (bond: expected bond return a year)."""
    if kind == "cautious":
        return (f"cautious returns: bonds {bond:.2%}, equities {bond + strategy.EQUITY_RISK_PREMIUM:.2%} "
                "a year before ongoing costs")
    return "historical returns of 2006–2026"


def plan_common(path: list) -> dict:
    return dict(start_age=START_AGE, start_capital=0.0, inflation=strategy.INFLATION, glide_path=path)


def default_savings_plan(rule: dict, path: list) -> factsheet.SavingsPlan:
    """The savings plan of the prospectus, for a factsheet downloaded while another tab is open."""
    paid = plan.contributions(int((RETIREMENT_AGE - START_AGE) * 12), START_AGE, strategy.PLANS[strategy.PLAN])
    blocks = bt.life_stage_blocks(returns, glide_path=path, **rule)
    common = plan_common(path)
    results = simulate_variants(blocks.returns, blocks.shares, blocks.fees, paid, PLAN["p_kind"], bond_return, common)
    history = {variant: plan.historical_plan(blocks.returns, paid=paid[:240], variant=variant, **common)
               for variant in (plan.LIFECYCLE, plan.EQUITY, plan.STATIC)}
    return factsheet.SavingsPlan(results, strategy.PLAN, START_AGE, RETIREMENT_AGE, END_AGE, strategy.SAFETY_LEVEL,
                                 start_capital=0.0, schedule=ex.schedule_text(paid, START_AGE),
                                 assumption=plan_assumption(PLAN["p_kind"], bond_return), history=history)


# The dark band at the top is placed first and filled once the figures are known.
hero = st.container(key="tour-hero")

with st.container(key="tour-scenario"):
    with st.container(horizontal=True, key="scn_head", vertical_alignment="center", gap="small"):
        st.html('<div class="scn-title"><h2>Change an assumption</h2><span>Four choices; every figure on this '
                'page follows them. The page opens on the settings of the prospectus.</span></div>')
        badge_slot = st.container(horizontal=True, key="tour-badge", vertical_alignment="center", gap="small",
                                  width="content")         # the prospectus badge and Reset, filled below
    with st.container(horizontal=True, key="scn_row", vertical_alignment="bottom", gap="medium"):
        with st.container(key="scn_stage", width="content"):
            stage = st.segmented_control("Investor's life stage", list(STAGES), default=CHOICES["stage"],
                                         format_func=STAGES.get, required=True, key="stage", bind=BIND,
                                         help="Sets the base equity share from the glide path: 100% up to 50, "
                                              "90% at 60, 80% from 65.")
        with st.container(key="scn_filter", width="content"):
            trend = st.segmented_control("Trend filter, months", FILTERS, default=CHOICES["filter"],
                                         format_func=lambda n: "Off" if n == 0 else str(n), required=True,
                                         key="filter", bind=BIND,
                                         help="At each month-end the equity index is compared with its own "
                                              "average over this many month-ends. While it is below, the equity "
                                              "share is halved. Off keeps the base share at all times.")
        with st.container(key="scn_cost", width="content"):
            cost = st.segmented_control("Trading cost, bps", COSTS, default=CHOICES["cost"], required=True,
                                        key="cost", bind=BIND,
                                        help="Charged on every euro bought or sold when the weight is reset. None in the "
                                             "base case; 3, 10 and 25 bps are the notebook's sensitivity. "
                                             "100 bps = 1%.")
        with st.container(key="scn_bench", width="content"):
            benchmark = st.segmented_control(
                "Compare with", list(strategy.BENCHMARKS), default=CHOICES["benchmark"],
                format_func=BENCH_LABELS.get, required=True, key="benchmark", bind=BIND,
                help="  \n".join(f"**{BENCH_LABELS[key]}:** {text}."
                                 for key, (_, _, text) in strategy.BENCHMARKS.items()))
    scenario_notes = st.empty()                        # base share at this stage, filled once it is known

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

filter_on = trend != 0
settings = {**PROSPECTUS, "stage": stage, "months": trend if filter_on else PROSPECTUS["months"],
            "keep": PROSPECTUS["keep"] if filter_on else 100, "cost": cost, "benchmark": benchmark}
chosen = {"stage": stage, "filter": trend, "cost": cost, "benchmark": benchmark}
changes = [key for key, value in CHOICES.items() if chosen[key] != value]
months, keep, band = settings["months"], settings["keep"], settings["band"]
path = glide_path(settings)
base_share = path[list(STAGES).index(stage)][1]
risk_off = keep / 100


# ==========================================================================
# Backtest
# ==========================================================================

run = bt.evaluate_scenario(returns, **scenario_inputs(settings))
base = run if not changes else bt.evaluate_scenario(returns, **scenario_inputs(PROSPECTUS))

bench, other = benchmark, (STATIC if benchmark == MARKET else MARKET)    # the second line in the charts
full, short, in_text = ex.benchmark_names(run["matched_share"])        # in_text: as the names read in a sentence
bench_short, other_short = short[bench], short[other]
scenario_notes.caption(
    f"Base equity share at this stage: **{base_share:.0%}**"
    + ("; the trend filter is off." if not filter_on else
       f", cut to {keep}% while the trend is down." if base_share == 1 else
       f"; while the trend is down it is cut to {keep}% of that, {base_share * risk_off:.0%}.")
    + " Alpha, beta and the information ratio are measured against the benchmark chosen here."
    + (f" The {short[MATCHED]} always holds {run['matched_share']:.0%} equities, the strategy's average share in "
       "this scenario, so the comparison shows what the timing of the filter adds and not the effect of simply "
       "holding fewer equities." if bench == MATCHED else ""))
series, sim = run["series"], run["run"]
m, b, rel = run["metrics"]["strategy"], run["metrics"][bench], run["relative"][bench]["strategy"]
base_m, base_rel = base["metrics"]["strategy"], base["relative"][PROSPECTUS["benchmark"]]["strategy"]
trading = run["trading"]
# The simulation starts in January 2006, before the first month shown. The notebook counts trades and
# turnover from there, so both counts are shown.
whole = None
if run["simulation"]["trades"] != trading["trades"]:
    whole = {**run["simulation"], "start": f"{run['simulation']['start']:%B %Y}"}
n_months = len(sim)
period_text = f"{MONTH_LABELS[0]} – {MONTH_LABELS[-1]}"
start_label = f"{sim.index[0] - pd.offsets.MonthEnd(1):%B %Y}"
show_prospectus_line = bool(changes) and not np.allclose(base["run"]["net"], sim["net"])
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


series_colors = charts.benchmark_colors(bench, other)         # by what they are: orange is MSCI World
series_legend = legend_html([(charts.STRATEGY, "Strategy", ""),
                             (series_colors["Benchmark"], escape(bench_short), ""),
                             (series_colors["Second benchmark"], escape(other_short), "")])


# ==========================================================================
# Scenario badge and the dark band at the top
# ==========================================================================

with badge_slot:
    if changes:
        label = f"Your scenario · {len(changes)} change{'s' if len(changes) > 1 else ''}"
        st.html(f'<div class="scn chg"><span class="dot"></span>{label}</div>', width="content")
    else:
        st.html('<div class="scn ok"><span class="dot"></span>Prospectus settings</div>', width="content")
    st.button("Reset", icon=":material/restart_alt:", type="tertiary", disabled=not changes,
              on_click=reset_to_prospectus, key="reset", help="Back to the settings of the prospectus")

pdf_parts: dict = {}     # filled by the Savings plan tab, read when the factsheet is downloaded
wealth = bt.growth_of_one(series)
growth = {key: run["metrics"][key]["Compound growth"] for key in series}
hero_figures = [  # (label, strategy, chosen benchmark, accent?)
    (f"One-off {eur(AMOUNT)} from end of {sim.index[0] - pd.offsets.MonthEnd(1):%b %Y}",
     eur(AMOUNT * wealth["strategy"].iloc[-1]), eur(AMOUNT * wealth[bench].iloc[-1]), True),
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
                 "savings plan, the rule and the stress periods.",
            data=lambda: factsheet.build_factsheet(
                run, settings=settings, prospectus=PROSPECTUS, amount=AMOUNT, prospectus_scenario=base,
                savings_plan=pdf_parts.get("plan") or default_savings_plan(rule_inputs(settings), path),
                data_note=f"Market data: the copy saved in the repository on {saved_on}"
                          + (", confirmed by the live sources." if market["status"] == "live" else ".")))
    st.html(f'<div class="hero"><img class="hero-bg" src="{charts.hero_line(wealth["strategy"])}" alt="">'
            f'<div class="eyebrow"><span class="tag">Backtest</span><span>{period_text}</span>'
            f'<span>four building blocks</span><span>{strategy.CURRENCY} · monthly data</span></div>'
            f'<h1>{escape(strategy.NAME)}</h1><p class="promise">{escape(ex.tagline(months, keep))}.</p>'
            '<div class="hero-figs">' + "".join(
                f'<div class="hfig"><div class="hfig-l">{escape(label)}</div>'
                f'<div class="hfig-v{" accent" if accent else ""}">{value}</div>'
                f'<div class="hfig-c">{escape(bench_short)} <b>{versus}</b></div></div>'
                for label, value, versus, accent in hero_figures) + "</div></div>")


# ==========================================================================
# Main chart: growth of 1 € against both benchmarks, and the equity share
# ==========================================================================

headline, detail = ex.verdict(m, b, in_text[bench])
line1, line2 = ex.money_sentences(amount=AMOUNT, start=start_label, end=f"{sim.index[-1]:%B %Y}",
                                  values={key: AMOUNT * wealth[key].iloc[-1] for key in series}, growth=growth,
                                  names={STATIC: short[STATIC], MARKET: short[MARKET]})

with st.container(key="tour-chart"):
    st.html(f'<div class="ch-title"><div class="sub">Net of ongoing and trading costs, before taxes · '
            f'{period_text}</div><h2>Growth of 1 €</h2></div>'
            f'<div class="money"><span>{line1}</span> <span>{escape(line2)}</span></div>')
    lines = as_chart(wealth)
    if show_prospectus_line:
        lines["Prospectus settings"] = bt.growth_of_one(base["series"]["strategy"])
    items = [(charts.STRATEGY, f"{escape(strategy.NAME)}<b>{lines['Strategy'].iloc[-1]:.2f}</b>", ""),
             (series_colors["Benchmark"], f"{escape(bench_short)}<b>{lines['Benchmark'].iloc[-1]:.2f}</b>", ""),
             (series_colors["Second benchmark"],
              f"{escape(other_short)}<b>{lines['Second benchmark'].iloc[-1]:.2f}</b>", "")]
    if show_prospectus_line:
        items.append((charts.STRATEGY, f"Prospectus settings<b>{lines['Prospectus settings'].iloc[-1]:.2f}</b>",
                      "dash"))
    with st.container(key="main_legend"):
        st.html(legend_html(items))
    st.altair_chart(charts.growth_chart(lines, sim["equity_share"], y_format=".1~f", money=False, height=300,
                                        dashed=("Prospectus settings",), labels=labels,
                                        x_domain=(lines.index[0], lines.index[-1]), down=sim["trend_down"],
                                        colors=series_colors), width="stretch")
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
            f'net of costs · against {escape(full[bench])}</span></div>'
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
                    f"{num(base_rel['Beta'])} (against {short[PROSPECTUS['benchmark']]}).")
    else:
        footnote = (f"Average return is arithmetic (12 × the mean monthly return); compounded, the strategy grew "
                    f"{pct(m['Compound growth'])} a year. {n_months} monthly returns, annualised. Net of ongoing "
                    "costs, before taxes. Differences are calculated before rounding. Green means better for the investor.")
    st.html(f'<div class="footnote">{escape(footnote)}</div>')

    halves = bt.two_halves(series[["strategy", bench]], run["rf"])
    gaps, half_rows = [], []
    for half in ("First half", "Second half"):
        own, ref = halves.loc[(half, "strategy")], halves.loc[(half, bench)]
        gaps.append(own["Compound growth"] - ref["Compound growth"])
        half_rows.append([f'<span class="tn">{half}</span> <span class="tw" style="display:inline">· '
                          f'{own["first"]:%b %Y} – {own["last"]:%b %Y}</span>',
                          pct(own["Compound growth"]), pct(ref["Compound growth"]), signed_pp(gaps[-1]),
                          pct(own["Maximum drawdown"], 1), pct(ref["Maximum drawdown"], 1)])
    st.html(heading("Does it hold in both halves of the period?", "the period split in the middle",
                    escape(ex.halves_sentence(gaps[0], gaps[1], in_text[bench])))
            + table(["Period", "Strategy, growth p.a.", f"{escape(bench_short)}, growth p.a.", "Difference",
                     "Strategy, max. drawdown", f"{escape(bench_short)}, max. drawdown"], half_rows))
    if not changes:
        st.html('<div class="note"><b>What these figures allow us to say.</b> The strategy is about loss '
                'protection, not about beating the market: the smaller losses hold in both halves, the lead in '
                'return does not. The alpha is one test among the variants that were tried, and after allowing '
                'for their number the notebook finds no reliable alpha.</div>')


# ==========================================================================
# Detail tabs: one function per tab (only the open tab is calculated)
# ==========================================================================

def render_measures():
    """All measures of the three portfolios, and the strategy against each benchmark."""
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
              [escape(short[STATIC]), escape(short[MARKET]), escape(short[MATCHED]),
               '<span class="wim">What it means</span>'])
    rows, classes = [], []
    for i, (label, source, key, kind) in enumerate(rows_spec):
        value = cell(run, "strategy", source, key, kind, bench)
        if key == "Alpha":
            value += f' <span class="tw" style="display:inline">t {num(t_alpha)}</span>'
        row = [f'<span class="tn">{label}</span>', f'<span class="v1">{value}</span>']
        if changes:
            row.append(cell(base, "strategy", source, key, kind, PROSPECTUS["benchmark"]))
        row += [cell(run, STATIC, source, key, kind, bench), cell(run, MARKET, source, key, kind, bench),
                cell(run, MATCHED, source, key, kind, bench), f'<span class="wim">{escape(notes[label])}</span>']
        rows.append(row)
        classes.append("" if i < 6 else "rest")
    st.html(heading("Performance measures", f"{period_text} · {n_months} monthly returns · alpha, beta and "
                    f"information ratio against {escape(bench_short)} · risk-free rate: 3-month euro rate, "
                    f"{pct(run['rf_average'])} a year on average", top=0)
            + table(header, rows, text_last=True, row_classes=classes))
    if changes:
        st.caption("The prospectus column shows the prospectus settings, measured against "
                   f"{in_text[PROSPECTUS['benchmark']]}.")

    both = []
    for key in (MARKET, STATIC, MATCHED):
        r = run["relative"][key]["strategy"]
        both.append([f'<span class="tn">Against {escape(in_text[key])}</span>', signed_pp(r["Active return"]),
                     f'{pct(r["Alpha"])} <span class="tw" style="display:inline">t {num(r["Alpha t-statistic"])}</span>',
                     num(r["Beta"]), num(r["Information ratio"]), num(r["Appraisal ratio"]), pct(r["Tracking error"])])
    st.html(heading("The strategy against each benchmark", "the relative measures for all three, whichever is chosen",
                    f"The {short[MATCHED]} holds the strategy's average equity share at all times, so the active "
                    "return against it is what the timing of the trend filter added. Against the other two, a part "
                    "of the difference comes from holding a different share of equities.")
            + table(["", "Active return p.a.", "Alpha p.a.", "Beta", "Information ratio",
                     "Appraisal ratio", "Tracking error p.a."], both,
                    row_classes=["sel" if key == bench else "" for key in (MARKET, STATIC, MATCHED)]))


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
    worst_year, bench_worst_year = full_years["strategy"].idxmin(), full_years[bench].idxmin()
    volatility = m["Volatility"]
    st.html(heading("How large can losses get?", "measured values from the backtest, not a promise")
            + cells([
                ("Maximum drawdown", pct(m["Maximum drawdown"], 1),
                 f"{bench_short} {pct(b['Maximum drawdown'], 1)}"),
                ("Worst 12 months", pct(m["Worst 12 months"], 1), f"{bench_short} {pct(b['Worst 12 months'], 1)}"),
                (f"Worst calendar year ({worst_year})", pct(full_years.loc[worst_year, "strategy"], 1),
                 f"{bench_short} {pct(full_years.loc[bench_worst_year, bench], 1)} ({bench_worst_year})"),
                ("Worst month", pct(m["Worst month"], 1), f"{bench_short} {pct(b['Worst month'], 1)}"),
                ("Longest time below a high", f"{bt.longest_time_below_high(series['strategy'])} months",
                 f"{bench_short} {bt.longest_time_below_high(series[bench])} months"),
                ("Risk class", f"{bt.risk_class(volatility)} of 7", f"Volatility {pct(volatility, 1)}"),
            ]))
    st.html('<div class="note">The filter reacts to a falling trend, so it cannot help in a sudden drop within '
            'one month, and it does not help when bonds fall together with equities, as in 2022. After a crash it '
            'returns to equities only once the index is back above its average.</div>')


def render_plan():
    """The savings plan of the prospectus: simulated to retirement, and the last 20 years as they were."""
    st.html(heading("A savings plan with this strategy",
                    f"saving every month from {START_AGE} to {RETIREMENT_AGE}, then living off the capital",
                    "The glide path is applied as the saver gets older. All results net of the ongoing costs "
                    f"of the building blocks ({strategy.ONGOING_COST_EQUITY:.2%} a year on the equity ETF, "
                    f"{strategy.ONGOING_COST_GOLD:.2%} on the gold ETC, none on the bonds held directly), before "
                    "taxes. Trend filter and trading cost are those chosen above; life "
                    "stage and benchmark do not apply here.", top=0))
    with st.container(border=True, key="plan_inputs"):
        one, two = st.columns(2, gap="large")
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
            schedule_note = st.empty()
        with two:
            kind = st.segmented_control("Return assumption", list(KINDS), default=PLAN["p_kind"], required=True,
                                        format_func=KINDS.get, key="p_kind", bind=BIND,
                                        help="Cautious: returns are shifted down to today's bond yield plus a "
                                             "risk premium for equities. Historical: the returns of the last "
                                             "20 years as they were, an unusually good period for equities.")
            st.caption(f"Cautious: bonds {bond_return:.2%} a year (30-year euro government yield of "
                       f"{strategy.CURVE_DATE}), equities {strategy.EQUITY_RISK_PREMIUM:.0%} more. Inflation "
                       f"{strategy.INFLATION:.0%}; the pension has to last to age {END_AGE} in "
                       f"{strategy.SAFETY_LEVEL}% of the simulated retirements.")

    n_saving = int((RETIREMENT_AGE - START_AGE) * 12)
    if plan_name == OWN_PLAN:
        paid = plan.stepped_contributions(n_saving, float(first_amount), float(step_amount), step_years)
    else:
        paid = plan.contributions(n_saving, START_AGE, strategy.PLANS[plan_name])
    if paid.sum() <= 0:
        st.warning("Enter a monthly amount.", icon=":material/info:")
        return
    amounts = ex.schedule_text(paid, START_AGE)
    schedule_note.caption(amounts + " The amounts are not raised with inflation.")
    blocks = bt.life_stage_blocks(returns, glide_path=path, **rule_inputs(settings))
    common = plan_common(path)

    results = simulate_variants(blocks.returns, blocks.shares, blocks.fees, paid, kind, bond_return, common)
    mine, equity_plan = results[plan.LIFECYCLE], results[plan.EQUITY]
    sentence1, sentence2 = ex.plan_sentences(mine, years=n_saving / 12, start_age=START_AGE,
                                             retirement_age=RETIREMENT_AGE, end_age=END_AGE,
                                             safety=strategy.SAFETY_LEVEL, start_capital=0.0)
    st.html(f'<div class="plan-text"><span>{sentence1}</span> <span>{sentence2}</span></div>')
    assumption = plan_assumption(kind, bond_return)
    history = {v: plan.historical_plan(blocks.returns, paid=paid[:240], variant=v, **common)
               for v in (plan.LIFECYCLE, plan.EQUITY, plan.STATIC)}
    pdf_parts["plan"] = factsheet.SavingsPlan(results, plan_name, START_AGE, RETIREMENT_AGE, END_AGE,
                                              strategy.SAFETY_LEVEL, start_capital=0.0, schedule=amounts,
                                              assumption=assumption, history=history)
    ages = mine["ages"]
    keep_rows = np.unique(np.append(np.arange(2, n_saving, 3), n_saving - 1))      # every third month
    fan_col, outcome_col = st.columns([7, 5], gap="large")
    with fan_col:
        st.html(heading(f"Wealth in today's euros, age {START_AGE} to {RETIREMENT_AGE}",
                        f"{strategy.PLAN_PATHS:,} simulated paths · {assumption} · inflation "
                        f"{strategy.INFLATION * 100:.1f}%", top=0)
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
        st.html(heading(f"The strategy at {RETIREMENT_AGE}", "today's euros", top=0)
                + cells([
                    (f"Typical outcome at {RETIREMENT_AGE}", eur(mine["wealth_median"]), "Half the paths end higher"),
                    ("Weak outcome", eur(mine["wealth_low"]), "1 in 10 paths ends lower"),
                    ("Strong outcome", eur(mine["wealth_high"]), "1 in 10 paths ends higher"),
                    ("Paid in", eur(mine["paid_in"]), f"Over {n_saving // 12} years"),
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
                    f"Withdrawal rate: the first-year share of the capital that lasted to age {END_AGE} in "
                    f"{strategy.SAFETY_LEVEL}% of the simulated retirements; a pension is this rate applied to "
                    "the outcome named in its column.")
            + table(["Portfolio", "Weak<br>outcome", "Typical<br>outcome", "Strong<br>outcome", "Ends below<br>paid in",
                     "Lowest<br>point", "Withdrawal<br>rate", "Pension,<br>weak", "Pension,<br>typical"], vrows,
                    row_classes=["sel", "", "rest", "rest"]))       # nine columns: every header takes two lines

    own = history[plan.LIFECYCLE]
    hrows = [[f'<span class="tn">{escape(narrow_names[v])}</span>', eur(h["end_value"]),
              pct(h["money_weighted_return"], 1), below(h["lowest_ratio"])] for v, h in history.items()]
    st.html(heading(f"The last {len(own['value']) // 12} years as this savings plan",
                    f"{own['index'][0]:%b %Y} – {own['index'][-1]:%b %Y} · paid in {eur(own['paid_in'][-1])} · "
                    "euros of each date",
                    "The first 20 years of the plan, replayed with the returns as they were.")
            + table(["Portfolio", "End value", "Return a year", "Lowest point"], hrows,
                    row_classes=["sel", "rest", "rest"])
            + '<div class="note">Return a year is money-weighted: the constant yearly return at which the '
              'payments grow to the end value. Lowest point: how far the portfolio stood below the money '
              'paid in at its worst month-end, after the first year.'
            + (' As a monthly plan the strategy ended below MSCI World over these years, because little money '
               'was invested when the filter helped most, in 2008.'
               if filter_on and own["end_value"] < history[plan.EQUITY]["end_value"] else '') + '</div>')
    st.html(f'<div class="note"><b>How to read the simulation.</b> {strategy.PLAN_PATHS:,} paths are built from '
            f'{strategy.PLAN_BLOCK}-month blocks of the monthly returns of {MONTH_LABELS[0]} to {MONTH_LABELS[-1]}, '
            'drawn at random; all four portfolios see the same draws. The cautious assumption keeps the ups and '
            'downs of history but lowers the average return: every portfolio is expected to earn only what its '
            'average equity share earns, so the trend filter gets no extra return for its timing. The result is '
            'a range of outcomes under these assumptions, not a forecast.</div>')


def notebook_check() -> tuple[list[list[str]], int, int] | None:
    """The prospectus settings as the notebook exported them, against what this page calculates.

    Returns the rows of the comparison table, the number of monthly returns compared and how many
    of them are identical; None if the reference files are not there.
    """
    try:
        tables = json.loads((REFERENCE / "notebook_tables.json").read_text(encoding="utf-8"))
        monthly = pd.read_csv(REFERENCE / "notebook_monthly.csv", index_col=0, parse_dates=True)
        theirs = tables["measures"]["Gewählte Strategie (Filter, Basis 100 %)"]
    except (OSError, KeyError, ValueError):
        return None
    own, own_rel = base["metrics"]["strategy"], base["relative"][MARKET]["strategy"]
    pairs = [("Average return p.a.", theirs["Ø Rendite p.a."], own["Average return"], True),
             ("Volatility p.a.", theirs["Vola p.a."], own["Volatility"], True),
             ("Sharpe ratio", theirs["Sharpe"], own["Sharpe ratio"], False),
             ("Alpha p.a.", theirs["Alpha p.a."], own_rel["Alpha"], True),
             ("Information ratio", theirs["Information Ratio"], own_rel["Information ratio"], False),
             ("Beta", theirs["Beta (nicht annualisiert)"], own_rel["Beta"], False)]
    rows = [[f'<span class="tn">{label}</span>', pct(a, 4) if percent else num(a, 4),
             pct(b_, 4) if percent else num(b_, 4), "identical" if abs(a - b_) < 1e-9 else "differs"]
            for label, a, b_, percent in pairs]
    mine, theirs_monthly = base["run"]["net"].align(monthly["rule_100"].dropna(), join="inner")
    return rows, len(mine), int((abs(mine - theirs_monthly) < 1e-9).sum())


def check_sentence(rows: list[list[str]], n_compared: int, n_same: int) -> str:
    """What the comparison with the notebook found, in one sentence."""
    same = sum(row[-1] == "identical" for row in rows)
    measures = ("and so are the six required measures" if same == len(rows) else
                f"and {same} of the {len(rows)} required measures")
    return f"{n_same} of {n_compared} monthly returns of the strategy are identical to the notebook's, {measures}."


def render_method():
    """The rule, how the backtest works, its limits, the data and the check against the notebook."""
    defensive = bt.defensive_weights()
    level = bt.equity_level(returns["equity"]).loc[:sim.index[-1]]
    signal_down = bool(bt.trend_is_down(level, months, lag=0).iloc[-1])
    next_share = base_share * (risk_off if signal_down else 1.0)
    window = dict(first_month=strategy.FIRST_MONTH, last_month=strategy.LAST_MONTH)
    left, right = st.columns([5, 4], gap="large")
    with left:
        st.html(heading("The rule", "decided at each month-end, held during the next month", top=0)
                + '<ol class="rule">'
                f'<li><b>Base equity share by age.</b> 100% up to age 50, then in a straight line to '
                f'{path[1][1]:.0%} at 60 and {path[2][1]:.0%} from 65. Life stage shown: '
                f'{STAGES[stage].lower()}, base <b>{base_share:.0%}</b>.</li>'
                + (f'<li><b>Trend filter.</b> If the MSCI World (in euros, with dividends) ends a month below '
                   f'its average of the last {months} month-ends, the equity share for the next month is cut to '
                   f'{keep}% of the base, here <b>{base_share * risk_off:.0%}</b>. Above the average it returns '
                   'to the base.</li>' if filter_on else
                   '<li><b>Trend filter.</b> Switched off in this scenario: the equity share stays at the base.</li>')
                + f'<li><b>Defensive part.</b> Whatever is not in equities: {defensive["bund_10y"]:.0%} Bund 10Y, '
                f'{defensive["euro_2y"]:.0%} euro government bonds 2Y, both held directly, and '
                f'{defensive["gold"]:.0%} gold, held as a physically backed gold ETC, all in euros.</li>'
                f'<li><b>Trading.</b> The equity weight drifts with prices and is reset only when it is more than '
                f'{band} percentage points from its target. '
                + ('There is no trading cost in the base case.' if cost == 0 else
                   f'A reset costs {cost} bps per euro traded.')
                + f' Every month the ongoing costs are deducted at the weights held: {trading["ongoing_cost_per_year"]:.2%} '
                'a year on average.</li></ol>'
                + (f'<div class="now">End of {sim.index[-1]:%B %Y}: the index is <b>'
                   f'{"below" if signal_down else "above"}</b> its {months}-month average, so the target for the '
                   f'next month is <b>{next_share:.0%}</b> equities.</div>' if filter_on else ''))

        lags = bt.variation(returns, "lag", [0, 1, 2], base=base_share, **rule_inputs(settings), **window)
        lag_names = {0: "Same month-end (looks ahead)", 1: "Previous month-end (the rule)", 2: "One month older"}
        lrow = [[f'<div class="tn">{lag_names[lag]}</div>', pct(row["Compound growth"]),
                 pct(row["Maximum drawdown"], 1), num(row["Sharpe ratio"])] for lag, row in lags.iterrows()]
        st.html(heading("Does the backtest look ahead?", "which month-end the signal comes from")
                + table(["Signal from", "Growth p.a.", "Max. drawdown", "Sharpe ratio"], lrow,
                        row_classes=["rest", "sel", ""])
                + '<div class="note">The first row is a deliberate error: it uses the month-end at which the '
                  'return is already known. The gap to the second row shows how much such a mistake would '
                  'flatter the result, and that the rule does not make it.</div>')
        st.markdown(f"""
#### How the backtest works
- **Timing.** The trend signal of a month-end sets the equity share held during the following month, so no decision uses information from the month in which the return is earned. The simulation starts in January 2006; results are reported from {MONTH_LABELS[0]}.
- **Benchmarks.** 100% MSCI World; a static {strategy.STATIC_EQUITY_SHARE:.0%} / {1 - strategy.STATIC_EQUITY_SHARE:.0%} mix of the same building blocks with the same band and costs, which has a similar volatility; and a static mix at the strategy's average equity share ({run["matched_share"]:.0%} in this scenario), with the same band and costs, which separates the timing of the filter from the effect of holding fewer equities.
- **Risk-free rate.** 3-month Euribor (ECB, monthly average) ÷ 12 for each month.
- **Measures.** Monthly simple returns in euros. Average return = 12 × mean monthly return; volatility = √12 × standard deviation. Sharpe ratio = annualised mean return above the risk-free rate ÷ annualised volatility. Beta and alpha come from regressing the strategy's return above the risk-free rate on the benchmark's; alpha × 12, beta not annualised, t-statistic with Newey-West standard errors (4 lags). Information ratio = annualised mean return above the benchmark ÷ tracking error, the definition the prospectus uses; the appraisal ratio (alpha ÷ residual risk) is shown next to it.
- **Drawdowns.** Measured at month-ends from the highest value reached since the start of the period.

#### Limitations
- **Approximated building blocks.** The MSCI World series is a price index with a flat 2% dividend yield added. Bond returns are approximated from yields with a constant duration and convexity, not taken from traded funds, and the yields are monthly averages, which understates their swings a little.
- **One sample, and its start matters.** Twenty years with one very large crash close to the start. With the prospectus settings the lead over MSCI World comes from 2008; in the second half of the period the strategy trailed it.
- **Chosen with hindsight.** The rule was selected after comparing variants on the same data, and the building blocks are markets known today to have come through these twenty years: a form of survivorship bias. Both flatter the backtest.
- **Costs.** Every return is net of the ongoing costs of its building blocks at the weights held: {strategy.ONGOING_COST_EQUITY:.2%} a year for the MSCI World ETF, {strategy.ONGOING_COST_GOLD:.2%} for the gold ETC, nothing for the bonds held directly; about {base["trading"]["ongoing_cost_per_year"]:.2%} a year for the strategy and {strategy.ONGOING_COST_EQUITY:.2%} for 100% MSCI World. No fund margin; the base case has no trading cost. Spreads and taxes are not included.
- **Month-end data.** Losses within a month are larger than month-end values show.
""")
    with right:
        check = notebook_check()
        if check:
            rows, n_compared, n_same = check
            st.html(heading("Checked against the notebook", "the prospectus settings, recalculated on this page",
                            check_sentence(rows, n_compared, n_same), top=0)
                    + table(["Measure", "Notebook", "This page", ""], rows, text_last=True))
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
        export = pd.DataFrame({"strategy_net_of_costs": sim["net"], "strategy_before_costs": sim["gross"],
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


TABS = {"All measures": render_measures, "Risk": render_risk, "Savings plan": render_plan,
        "Method & data": render_method}
PANELS = {"All measures": "panel-performance", "Risk": "panel-risk", "Savings plan": "tour-plan",
          "Method & data": "panel-method"}
with st.container(key="tour-nav"):
    for name, tab, render in zip(TABS, st.tabs(list(TABS), key="tab", on_change="rerun", bind=BIND), TABS.values()):
        with tab:
            if tab.open:
                with st.container(key=PANELS[name]):
                    render()

st.html(f'<div class="foot">Backtest on historical data, net of ongoing costs and before taxes; the savings plan '
        f'too. Past performance does not '
        f'predict future returns. This page is a university project, not investment advice.'
        + (f' · {escape(strategy.GROUP_NAME)}' if strategy.GROUP_NAME else '') + f' · {escape(strategy.COURSE)}</div>')
