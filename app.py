"""Streamlit app: change an assumption and see the strategy against its benchmark.

Run locally:  streamlit run app.py

The page opens on the prospectus settings. Every number is calculated by
backtest.py (shared with the notebook); the strategy itself lives in
strategy.py; charts.py draws the charts, explain.py words the results and
style.css gives the page its factsheet look.
"""

from __future__ import annotations

from datetime import date
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import backtest as bt
import charts
import explain as ex
import strategy

HERE = Path(__file__).parent
st.set_page_config(page_title=f"{strategy.NAME} · Backtest", page_icon=":material/monitoring:",
                   layout="wide", initial_sidebar_state=300)
st.html(HERE / "style.css")

BIND = "query-params"                 # settings live in the page address, so a scenario can be shared
TBILL, CONSTANT = "3-month T-bill", "Constant rate"
REBALANCING_LABELS = {"Monthly": "Monthly", "Quarterly": "Quarterly", "Semi-annually": "Semi-annual",
                      "Annually": "Annual", "Never (buy and hold)": "Never"}
MIN_YEARS, ROLLING_WINDOW = 3, 60
CHIPS = {"Max": None, "10Y": 10, "5Y": 5, "3Y": 3}
BENCHMARKS = strategy.BENCHMARKS      # name: (ticker, short name, description)
CUR = strategy.CURRENCY

PROSPECTUS = {                        # the settings of the investor prospectus
    "cost": strategy.COST_BPS,
    "fee": float(strategy.FEE_PERCENT),
    "rebalancing": strategy.REBALANCING,
    "years": (strategy.FIRST_YEAR, strategy.LAST_YEAR),
    "assets": list(strategy.TICKERS),
    "benchmark": next(iter(BENCHMARKS)),
    "rf_source": TBILL,
    "rf_rate": 2.0,
    **{f"p_{name}": spec["default"] for name, spec in strategy.PARAMETERS.items()},
}
VIEW = {"amount": 10_000, "savings": 0, "show_as": CUR}   # how results are shown; not a scenario change


# ==========================================================================
# Data: live from Yahoo Finance and FRED, with the saved files as a backup
# ==========================================================================

@st.cache_data(ttl="12h", show_spinner="Loading prices from Yahoo Finance…")
def load_live_prices(tickers: tuple[str, ...], start: str, today: str) -> pd.DataFrame:
    return bt.month_end_prices(bt.download_prices(list(tickers), start, today), today)


@st.cache_data(ttl="24h", show_spinner=False)
def load_live_tbill(today: str) -> pd.Series:
    return bt.download_tbill()


def load_data() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Month-end prices, the T-bill rate, and notes about any backup data used.

    After a failed download the session uses the saved files until the page is
    reloaded, so a slow or blocked source does not delay every click.
    """
    tickers = tuple(strategy.TICKERS + [b[0] for b in BENCHMARKS.values()])
    today = date.today().isoformat()
    notes = []

    monthly, problem = None, st.session_state.get("prices_problem")
    if problem is None:
        try:
            monthly = load_live_prices(tickers, strategy.DATA_FROM, today)
        except Exception as error:
            problem = st.session_state["prices_problem"] = str(error)
    if monthly is None:
        saved = pd.read_csv(HERE / "data" / "prices_monthly.csv", index_col=0, parse_dates=True)
        unknown = [ticker for ticker in tickers if ticker not in saved.columns]
        if unknown:                                    # most likely a new or mistyped ticker in strategy.py
            st.error(f"No prices for {', '.join(unknown)}. Yahoo Finance said: {problem} "
                     "Check the tickers in strategy.py, then run `python update_snapshot.py`.")
            st.stop()
        monthly = saved[list(tickers)]
        notes.append(f"Yahoo Finance did not deliver the prices ({problem}), so the copy saved up to "
                     f"{monthly.index[-1]:%B %Y} is shown. Reload the page to try again.")

    tbill = None
    if not st.session_state.get("tbill_problem"):
        try:
            tbill = load_live_tbill(today)
        except Exception:
            st.session_state["tbill_problem"] = True
    if tbill is None:
        tbill = pd.read_csv(HERE / "data" / "tb3ms.csv", index_col=0, parse_dates=True).iloc[:, 0]
        notes.append("FRED did not answer, so the saved T-bill rates are used.")
    return monthly, tbill, notes


def full_years(monthly: pd.DataFrame, columns: list[str]) -> tuple[int, int]:
    """First and last calendar year with twelve monthly returns for all `columns`."""
    available = monthly[columns].dropna().index
    first = available[0].year + 1                      # January needs the December price before it
    last = available[-1].year if available[-1].month == 12 else available[-1].year - 1
    return first, last


def fit_period(period: tuple[int, int], lowest: int, highest: int) -> tuple[int, int]:
    """Move a (first year, last year) pair inside the available years, at least MIN_YEARS long."""
    first = min(max(period[0], lowest), highest)
    last = max(min(period[1], highest), first)
    if last - first + 1 < MIN_YEARS:
        last = min(highest, first + MIN_YEARS - 1)
        first = max(lowest, last - MIN_YEARS + 1)
    return first, last


monthly, tbill, data_notes = load_data()

# Fixed limits of the period slider: every year in which the benchmarks and at least one holding have data
SLIDER_YEARS = (min(full_years(monthly, [asset] + [b[0] for b in BENCHMARKS.values()])[0]
                    for asset in strategy.TICKERS),
                full_years(monthly, strategy.TICKERS + [b[0] for b in BENCHMARKS.values()])[1])

prospectus_bench = BENCHMARKS[PROSPECTUS["benchmark"]][0]
available = full_years(monthly, PROSPECTUS["assets"] + [prospectus_bench])
if fit_period(PROSPECTUS["years"], *available) != PROSPECTUS["years"]:
    data_notes.append(f"strategy.py sets the period {PROSPECTUS['years'][0]}–{PROSPECTUS['years'][1]}, but "
                      f"complete years of data cover {available[0]}–{available[1]}; that range is used.")
    PROSPECTUS["years"] = fit_period(PROSPECTUS["years"], *available)


# ==========================================================================
# Settings: session state, callbacks and the sidebar
# ==========================================================================

# Every widget gets its prospectus value as its default, so a link to the prospectus view stays
# clean and Reset can write the same values back.


def reset_to_prospectus():
    for key, value in PROSPECTUS.items():
        st.session_state[key] = value


def chip_range(chip: str, lowest: int, highest: int) -> tuple[int, int]:
    n = CHIPS[chip]
    return (lowest, highest) if n is None else (max(lowest, highest - n + 1), highest)


def chip_for(years: tuple[int, int], lowest: int, highest: int) -> str | None:
    return next((c for c in CHIPS if chip_range(c, lowest, highest) == tuple(years)), None)


def apply_chip():
    """Period buttons above the chart: set the year range (clicking the active one changes nothing)."""
    chip, (lowest, highest) = st.session_state["chip"], st.session_state["year_bounds"]
    if chip is not None:
        st.session_state["years"] = chip_range(chip, lowest, highest)


def section(title: str):
    st.html(f'<div class="side-h">{title}</div>')


REBALANCING_NOTES = {"Monthly": "Reset to the target weights every month-end.",
                     "Quarterly": "Reset at the end of every quarter.",
                     "Semi-annually": "Reset at the end of June and December.",
                     "Annually": "Reset at the end of every December.",
                     "Never (buy and hold)": "Bought once; the weights drift with prices."}

with st.sidebar:
    st.html('<div class="side-title">Scenario</div>'
            '<div class="side-sub">The assumptions behind every figure on this page.</div>')

    parameters = {}
    with st.container(border=True, key="strategy_slot" if strategy.IS_PLACEHOLDER else "strategy_box"):
        st.html('<div class="side-h first">Strategy settings'
                + ("<code>strategy.py</code>" if strategy.IS_PLACEHOLDER else "") + "</div>")
        for name, spec in strategy.PARAMETERS.items():
            parameters[name] = st.slider(spec["label"], spec["min"], spec["max"], spec["default"],
                                         step=spec.get("step"), key=f"p_{name}", help=spec.get("help"), bind=BIND)
        if not strategy.PARAMETERS:
            st.caption("The group's own strategy settings appear here once they are defined in strategy.py."
                       if strategy.IS_PLACEHOLDER else "This strategy has no adjustable settings.")

    section("Your investment")
    amount = st.number_input(f"Initial amount ({CUR})", 100, 10_000_000, VIEW["amount"], step=1_000,
                             key="amount", bind=BIND)
    savings = st.number_input(f"Monthly savings ({CUR})", 0, 100_000, VIEW["savings"], step=50,
                              key="savings", bind=BIND)
    st.caption("Paid at the start of every month from the second month. Changes the money figures only; "
               "the key figures stay the same.")

    section("Costs")
    cost = st.slider("Trading cost per trade", 0, 100, PROSPECTUS["cost"], step=5, format="%d bps", key="cost",
                     bind=BIND, help="Charged on every rebalancing trade as a share of the amount bought or sold. "
                                     "100 bps = 1%. The first purchase is free, as for the benchmark.")
    fee = st.slider("Annual fund fee", 0.0, 2.0, PROSPECTUS["fee"], step=0.05, format="%.2f%%", key="fee",
                    bind=BIND, help="A yearly fee on the portfolio value, taken monthly (fee ÷ 12), as a fund "
                                    "would charge.")

    section("Rebalancing")
    rebalancing = st.pills("Rebalancing", list(bt.REBALANCE_MONTHS), default=PROSPECTUS["rebalancing"],
                           format_func=REBALANCING_LABELS.get, required=True, key="rebalancing", bind=BIND,
                           label_visibility="collapsed")
    st.caption(REBALANCING_NOTES[rebalancing])

    period_slot = st.container()                       # filled once holdings and benchmark are known

    section("Benchmark")
    benchmark_name = st.radio("Benchmark", list(BENCHMARKS), list(BENCHMARKS).index(PROSPECTUS["benchmark"]),
                              captions=[b[2] for b in BENCHMARKS.values()], key="benchmark", bind=BIND,
                              label_visibility="collapsed")

    with st.expander("Holdings & risk-free rate"):
        assets = st.multiselect("Holdings included", strategy.TICKERS, PROSPECTUS["assets"], key="assets",
                                bind=BIND, help="Remove a holding to rerun the backtest without it. The "
                                                "weighting rule is applied to the holdings that remain.")
        rf_source = st.radio("Risk-free rate", [TBILL, CONSTANT], 0, key="rf_source", bind=BIND, horizontal=True,
                             help="Used for the Sharpe ratio and alpha. The T-bill rate comes from FRED (TB3MS).")
        rf_rate = st.number_input("Constant rate, % p.a.", 0.0, 10.0, PROSPECTUS["rf_rate"], step=0.25,
                                  format="%.2f", key="rf_rate", bind=BIND, disabled=rf_source != CONSTANT)

    bench_ticker, bench_short, _ = BENCHMARKS[benchmark_name]
    # The years with data for the chosen holdings and benchmark. The slider itself keeps fixed limits
    # (SLIDER_YEARS); a widget whose limits change is rebuilt by Streamlit and loses its state.
    year_min, year_max = full_years(monthly, (assets or PROSPECTUS["assets"]) + [bench_ticker])
    st.session_state["year_bounds"] = (year_min, year_max)
    if "years" in st.session_state:                    # keep the chosen period inside the available years
        fitted = fit_period(tuple(st.session_state["years"]), year_min, year_max)
        if fitted != tuple(st.session_state["years"]):
            st.session_state["years"] = fitted
    with period_slot:
        section("Period")
        years = st.slider("Years included", *SLIDER_YEARS, PROSPECTUS["years"], key="years", bind=BIND,
                          help=f"At least {MIN_YEARS} years, within the years that have data for every chosen "
                               "holding and the benchmark.")
        st.caption(f"Data for the chosen holdings: {year_min}–{year_max}. The Max, 10Y, 5Y and 3Y buttons "
                   "above the chart set this range.")

    st.html('<div class="side-h"></div>')
    st.caption(f"Settings are kept in the page address, so a scenario can be shared. "
               f"Code: [GitHub]({strategy.REPO_URL}).")

years = fit_period(tuple(years), year_min, year_max)   # a link or the slider may ask for years without data

settings = {"cost": cost, "fee": fee, "rebalancing": rebalancing, "years": tuple(years), "assets": assets,
            "benchmark": benchmark_name, "rf_source": rf_source, "rf_rate": rf_rate,
            **{f"p_{name}": value for name, value in parameters.items()}}


def changed_keys(current: dict) -> list[str]:
    """Settings that differ from the prospectus (the constant rate counts only when it is used)."""
    keys = []
    for key, before in PROSPECTUS.items():
        now = current[key]
        if key == "rf_rate" and (current["rf_source"] != CONSTANT or "rf_source" in keys):
            continue                                   # the constant rate counts only on its own
        if key == "assets":
            now, before = sorted(now), sorted(before)
        if isinstance(now, (list, tuple)):
            now, before = tuple(now), tuple(before)
        if now != before:
            keys.append(key)
    return keys


def scenario_inputs(s: dict) -> dict:
    """Turn the settings into the arguments of backtest.evaluate_scenario."""
    return dict(assets=list(s["assets"]), benchmark=BENCHMARKS[s["benchmark"]][0],
                first_month=f"{s['years'][0]}-01", last_month=f"{s['years'][1]}-12",
                rebalancing=s["rebalancing"], cost_bps=s["cost"], fee_annual=s["fee"] / 100,
                rf_annual=s["rf_rate"] / 100, tbill=tbill if s["rf_source"] == TBILL else None,
                parameters={name: s[f"p_{name}"] for name in strategy.PARAMETERS})


changes = changed_keys(settings)


# ==========================================================================
# Backtest
# ==========================================================================

def stop_with(message: str):
    st.warning(message, icon=":material/info:")
    st.button("Back to the prospectus settings", on_click=reset_to_prospectus, icon=":material/restart_alt:")
    st.stop()


if not assets:
    stop_with("Choose at least one holding under *Holdings & risk-free rate*.")
try:
    run = bt.evaluate_scenario(monthly, strategy.target_weights, **scenario_inputs(settings))
    base = run if not changes else bt.evaluate_scenario(monthly, strategy.target_weights,
                                                        **scenario_inputs(PROSPECTUS))
except ValueError as error:
    stop_with(f"These settings cannot be backtested: {error}")

m, b, se = run["metrics"], run["metrics_benchmark"], run["errors"]
returns, result, bench = run["returns"], run["result"], run["benchmark"]
start_date, trading = run["prices"].index[0], run["trading"]
n_months, n_years = len(returns), len(returns) / 12
first_label, last_label = f"{returns.index[0]:%b %Y}", f"{returns.index[-1]:%b %Y}"
period_text = f"{first_label} – {last_label}"
same_period = bool(changes) and base["returns"].index.equals(returns.index)
show_prospectus_line = same_period and not np.allclose(base["result"]["net"], result["net"])
episode = bt.drawdown_episode(result["net"])
no_trades_reason = ("the portfolio is bought once and never rebalanced" if rebalancing == "Never (buy and hold)"
                    else "a single holding never needs rebalancing" if len(assets) == 1
                    else "the weights never moved away from their targets")


# ==========================================================================
# Small HTML helpers (text from settings passes through escape())
# ==========================================================================

def pct(x: float, digits: int = 2, sign: bool = False) -> str:
    return ex.percent(x, digits, sign)


def num(x: float, digits: int = 2, sign: bool = False) -> str:
    return ex.number(x, digits, sign)


def pill(diff: float, text: str, good_when_up: bool | None = True) -> str:
    """Coloured difference pill. good_when_up=None draws it neutral."""
    if diff == 0 or good_when_up is None:
        kind = "neutral"
    else:
        kind = "good" if (diff > 0) == good_when_up else "bad"
    arrow = "▲" if diff > 0 else "▼" if diff < 0 else "="
    return f'<span class="pill {kind}">{arrow} {escape(text)}</span>'


def diff_pp(key: str) -> float:
    """Strategy minus benchmark in percentage points, from the values as displayed."""
    return round(round(m[key] * 100, 2) - round(b[key] * 100, 2), 2)


def diff_ratio(key: str, reference: float | None = None) -> float:
    other = b[key] if reference is None else reference
    return round(round(m[key], 2) - round(other, 2), 2)


def table(header: list[str], rows: list[list[str]], right_from: int = 1, row_classes=None,
          text_last: bool = False) -> str:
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
        body += f"<tr{cls}>" + "".join(f'<td class="{align(i)}">{c}</td>' for i, c in enumerate(row)) + "</tr>"
    return f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def signed_pp(x: float) -> str:
    x = round(x, 4) + 0.0
    cls = "pos" if x > 0 else "neg" if x < 0 else ""
    return f'<span class="{cls}">{ex.points(x)}</span>'


def legend_html(items: list[tuple[str, str, str]]) -> str:
    """items: (colour, label, css class). Draws short line keys like the chart lines."""
    return '<div class="legend">' + "".join(
        f'<span class="{cls}"><i class="k" style="border-color:{color}"></i>{label}</span>'
        for color, label, cls in items) + "</div>"


# ==========================================================================
# Header band: title, scenario indicator, facts strip
# ==========================================================================

n_assets = len(assets)
holdings_text = (f"{n_assets} holdings" if sorted(assets) == sorted(PROSPECTUS["assets"])
                 else f"{n_assets} of {len(PROSPECTUS['assets'])} holdings")
was = {  # what the prospectus had, for every fact that changed
    "years": f"was {PROSPECTUS['years'][0]}–{PROSPECTUS['years'][1]}",
    "benchmark": f"was {BENCHMARKS[PROSPECTUS['benchmark']][1]}",
    "rebalancing": f"was {REBALANCING_LABELS[PROSPECTUS['rebalancing']]}",
    "cost": f"was {PROSPECTUS['cost']} bps",
    "fee": f"was {PROSPECTUS['fee']:.2f}%",
    "rf_source": "was 3M T-bill", "rf_rate": "was 3M T-bill",
}
facts = [
    ("Period", period_text, "years"),
    ("Benchmark", bench_short, "benchmark"),
    ("Rebalancing", REBALANCING_LABELS[rebalancing], "rebalancing"),
    ("Cost per trade", f"{cost} bps", "cost"),
    ("Fund fee", f"{fee:.2f}% p.a.", "fee"),
    ("Risk-free rate", "3M T-bill" if rf_source == TBILL else f"Constant {rf_rate:.2f}%",
     "rf_rate" if "rf_rate" in changes else "rf_source"),
]

with st.container(key="band"):
    with st.container(horizontal=True, key="band_top", vertical_alignment="bottom", gap="small"):
        st.html(f'<div class="title"><h1>{escape(strategy.NAME)}</h1>'
                f'<div class="ident">Backtest · {holdings_text} · {CUR} · monthly data'
                + (f' · {escape(strategy.GROUP_NAME)}' if strategy.GROUP_NAME else '') + '</div>'
                f'<div class="tagline">{escape(strategy.TAGLINE)}</div></div>')
        if changes:
            label = f"Your scenario · {len(changes)} change{'s' if len(changes) > 1 else ''}"
            st.html(f'<div class="scn chg"><span class="dot"></span>{label}</div>', width=212)
        else:
            st.html('<div class="scn ok"><span class="dot"></span>Prospectus settings</div>', width=212)
        st.button("Reset to prospectus", icon=":material/restart_alt:", type="tertiary", width=172,
                  disabled=not changes, on_click=reset_to_prospectus, key="reset")
    st.html('<div class="facts">' + "".join(
        f'<div class="fact{" changed" if key in changes else ""}"><div class="l">{label}</div>'
        f'<div class="v">{escape(value)}</div>'
        f'<div class="was">{escape(was[key]) if key in changes else ""}</div></div>'
        for label, value, key in facts) + "</div>")

for note in data_notes:
    st.info(note, icon=":material/cloud_off:")


# ==========================================================================
# The answer: two sentences and the six required measures
# ==========================================================================

headline, detail = ex.verdict(m, b)
plan = bt.savings_plan(result["net"], amount, savings, start_date)
bench_plan = bt.savings_plan(bench, amount, savings, start_date)
line1, line2 = ex.money_sentences(
    initial=amount, monthly=savings, currency=CUR, start=first_label, end=last_label,
    strategy_value=plan["value"].iloc[-1], benchmark_value=bench_plan["value"].iloc[-1],
    paid_in=plan["paid_in"].iloc[-1], strategy_growth=m["Compound growth per year"],
    benchmark_growth=b["Compound growth per year"], benchmark_name=bench_short)
st.html(f'<div class="verdict"><span>{escape(headline)}</span> <span>{escape(detail)}</span></div>'
        f'<div class="money"><span>{line1}</span> <span>{escape(line2)}</span></div>')

alpha_clear = abs(m["Alpha (annualized)"]) > 2 * se["Alpha (annualized)"]
ret_gap, vol_gap = diff_pp("Annualized average return"), diff_pp("Annualized volatility")
sharpe_gap, beta_gap = diff_ratio("Sharpe ratio"), diff_ratio("Beta", 1.0)
cells = [
    ("Average return p.a.", pct(m["Annualized average return"]), pill(ret_gap, f"{abs(ret_gap):.2f} pp"),
     f"Benchmark {pct(b['Annualized average return'])}"),
    ("Volatility p.a.", pct(m["Annualized volatility"]),
     pill(vol_gap, f"{abs(vol_gap):.2f} pp", good_when_up=False), f"Benchmark {pct(b['Annualized volatility'])}"),
    ("Sharpe ratio", num(m["Sharpe ratio"]), pill(sharpe_gap, f"{abs(sharpe_gap):.2f}"),
     f"Benchmark {num(b['Sharpe ratio'])}"),
    ("Alpha p.a.", pct(m["Alpha (annualized)"]), f"± {se['Alpha (annualized)'] * 100:.2f} pp std. error",
     "Significant (> 2 s.e.)" if alpha_clear else "Not significant"),
    ("Information ratio", num(m["Information ratio"]), f"Tracking error {pct(m['Tracking error (annualized)'])}",
     f"Active return {ex.points(ret_gap / 100)}"),
    ("Beta", num(m["Beta"]), pill(beta_gap, f"{abs(beta_gap):.2f}", good_when_up=None),
     "Benchmark 1.00"),
]
st.html(f'<div class="sec-row" style="margin-top:18px"><h2>Key figures</h2><span class="sec-note">{period_text} · '
        'after costs and fees · annualized from monthly returns</span></div>'
        '<div class="kf"><div class="kf-grid">' + "".join(
            f'<div class="kf-c"><div class="kf-l">{label}</div><div class="kf-v">{value}</div>'
            f'<div class="kf-d">{delta}</div><div class="kf-r">{escape(ref)}</div></div>'
            for label, value, delta, ref in cells) + "</div></div>")
if changes:
    bm = base["metrics"]
    footnote = (f"With the prospectus settings: average return {pct(bm['Annualized average return'])} · volatility "
                f"{pct(bm['Annualized volatility'])} · Sharpe {num(bm['Sharpe ratio'])} · alpha "
                f"{pct(bm['Alpha (annualized)'])} · information ratio {num(bm['Information ratio'])} · beta "
                f"{num(bm['Beta'])}" + ("" if same_period else " (prospectus period)"))
else:
    footnote = (f"Average return is arithmetic (12 × the mean monthly return); compounded, the strategy grew "
                f"{pct(m['Compound growth per year'])} a year. {n_months} monthly returns.")
st.html(f'<div class="footnote">{escape(footnote)}</div>')


# ==========================================================================
# Main chart: growth of the investment against the benchmark
# ==========================================================================

st.session_state["chip"] = chip_for(tuple(years), year_min, year_max)   # the buttons follow the year range
with st.container(horizontal=True, key="chart_head", vertical_alignment="bottom", gap="medium"):
    title_slot = st.empty()                            # filled after "Show as" is known
    show_as = st.segmented_control("Show as", [CUR, "Start = 1"], default=VIEW["show_as"], required=True,
                                   key="show_as", bind=BIND)
    st.segmented_control("Period", list(CHIPS), key="chip", on_change=apply_chip)
    in_money = show_as == CUR
    if not in_money:
        title = f"Growth of 1 {CUR}"
    elif savings:
        title = f"Value of {amount:,.0f} {CUR} + {savings:,.0f} {CUR} a month"
    else:
        title = f"Growth of {amount:,.0f} {CUR}"
    sub = (f"Includes every payment · {period_text}" if in_money and savings else
           f"Total return after costs and fees · {period_text}")
    title_slot.html(f'<div class="ch-title"><h2>{escape(title)}</h2><div class="sub">{escape(sub)}</div></div>')

if show_as == CUR:
    lines = pd.DataFrame({"Strategy": plan["value"], "Benchmark": bench_plan["value"]})
    if savings:
        lines["Paid in"] = plan["paid_in"]
    if show_prospectus_line:
        lines["Prospectus settings"] = bt.savings_plan(base["result"]["net"], amount, savings, start_date)["value"]
else:
    lines = bt.growth_of_one(pd.DataFrame({"Strategy": result["net"], "Benchmark": bench}), start_date)
    if show_prospectus_line:
        lines["Prospectus settings"] = bt.growth_of_one(base["result"]["net"], start_date)


def end_value(column: str) -> str:
    x = lines[column].iloc[-1]
    return f"{x:,.0f} {CUR}" if show_as == CUR else f"{x:.2f}"


items = [(charts.STRATEGY, f"{escape(strategy.NAME)}<b>{end_value('Strategy')}</b>", ""),
         (charts.BENCHMARK, f"{escape(bench_short)}<b>{end_value('Benchmark')}</b>", "")]
items.append((charts.PAID_IN, "Paid in<b>" + (f"{plan['paid_in'].iloc[-1]:,.0f} {CUR}" if show_as == CUR else "–")
              + "</b>", "" if savings and show_as == CUR else "muted"))
items.append((charts.STRATEGY, "Prospectus settings<b>" +
              (end_value("Prospectus settings") if show_prospectus_line else "–") + "</b>",
              "" if show_prospectus_line else "muted"))
with st.container(key="main_legend"):
    st.html(legend_html(items).replace('<i class="k" style="border-color:' + charts.STRATEGY + '"></i>Prospectus',
                                       '<i class="k dash" style="border-color:' + charts.STRATEGY + '"></i>Prospectus'))
labels = {"Strategy": strategy.NAME, "Benchmark": bench_short, "Paid in": "Paid in",
          "Prospectus settings": "Prospectus settings"}
st.altair_chart(charts.line_chart(lines, y_format=",.0f" if show_as == CUR else ".1~f", money=show_as == CUR,
                                  area=True, height=320, dashed=("Prospectus settings",), labels=labels),
                width="stretch")


# ==========================================================================
# Detail tabs (only the open tab is calculated)
# ==========================================================================

tab_perf, tab_risk, tab_costs, tab_hold, tab_method = st.tabs(
    ["Performance", "Risk", "Costs", "Holdings", "Method & data"], key="tab", on_change="rerun", bind=BIND)
series_legend = legend_html([(charts.STRATEGY, "Strategy", ""), (charts.BENCHMARK, escape(bench_short), "")])

with tab_perf:
    if tab_perf.open:
        notes = ex.measure_notes(m, episode)
        gross = run["metrics_gross"]
        rows_spec = [  # (label, key, kind)
            ("Average return p.a.", "Annualized average return", "pct"),
            ("Volatility p.a.", "Annualized volatility", "pct"),
            ("Sharpe ratio", "Sharpe ratio", "num"),
            ("Alpha p.a.", "Alpha (annualized)", "pct"),
            ("Information ratio", "Information ratio", "num"),
            ("Beta", "Beta", "num"),
            ("Tracking error p.a.", "Tracking error (annualized)", "pct"),
            ("Maximum drawdown", "Maximum drawdown", "pct"),
            ("Compound growth p.a.", "Compound growth per year", "pct"),
        ]

        def show(value: float, kind: str) -> str:
            return pct(value) if kind == "pct" else num(value)

        header = (["Measure", "Strategy"] + (["Prospectus"] if changes else []) +
                  ["Before costs &amp; fees", "Benchmark", '<span class="wim">What it means</span>'])
        rows = []
        for label, key, kind in rows_spec:
            value = show(m[key], kind)
            if key == "Alpha (annualized)":
                value += f' <span class="tw" style="display:inline">± {se[key] * 100:.2f}</span>'
            not_for_benchmark = key in ("Alpha (annualized)", "Information ratio", "Tracking error (annualized)")
            row = [f'<span class="tn">{label}</span>', f'<span class="v1">{value}</span>']
            if changes:
                row.append(show(base["metrics"][key], kind))
            row += [show(gross[key], kind), "–" if not_for_benchmark else show(b[key], kind),
                    f'<span class="wim">{escape(notes[label])}</span>']
            rows.append(row)
        rf_text = (f"3M T-bill, {pct(run['rf_average'])} a year on average" if rf_source == TBILL
                   else f"constant {rf_rate:.2f}%")
        st.html(f'<div class="sec-row"><h3>Performance measures</h3><span class="sec-note">{period_text} · '
                f'{n_months} monthly returns · risk-free rate {rf_text}</span></div>' + table(header, rows, text_last=True))
        if changes and not same_period:
            st.caption("The prospectus column covers the prospectus period.")
        with st.expander("Every measure in plain English"):
            for title, sentence in ex.interpretations(
                    m, b, se, trading, years=n_years, rf_average=run["rf_average"], cost_bps=cost, fee_percent=fee,
                    worst_month=f"{episode['trough']:%B %Y}", months_below=bt.longest_time_below_high(result["net"]),
                    trades_reason=no_trades_reason):
                st.markdown(f"**{title}.** {sentence}")

        left, right = st.columns([1, 1.35], gap="large")
        with left:
            trailing = bt.trailing_returns(pd.DataFrame({"s": result["net"], "b": bench}), [1, 3, 5, 10])
            trows = [[label, "–", "–", "–"] if row.isna().any() else
                     [label, pct(row["s"]), pct(row["b"]), signed_pp(row["s"] - row["b"])]
                     for label, row in trailing.iterrows()]
            trows.append(["Since start", pct(m["Compound growth per year"]), pct(b["Compound growth per year"]),
                          signed_pp(m["Compound growth per year"] - b["Compound growth per year"])])
            st.html('<div class="sec-row" style="margin-top:22px"><h3>Trailing returns</h3>'
                    '<span class="sec-note">annualized, compounded</span></div>' +
                    table(["Period", "Strategy", escape(bench_short), "vs benchmark"], trows))
        with right:
            yearly = bt.calendar_year_returns(pd.DataFrame({"Strategy": result["net"], "Benchmark": bench}))
            ahead = int((yearly["Strategy"] > yearly["Benchmark"]).sum())
            st.html(f'<div class="sec-row" style="margin-top:22px"><h3>Calendar years</h3><span class="sec-note">'
                    f'ahead of the benchmark in {ahead} of {len(yearly)} years</span></div>' + series_legend)
            st.altair_chart(charts.year_bars(yearly), width="stretch")

with tab_risk:
    if tab_risk.open:
        left, right = st.container(key="risk_top").columns([1.3, 1], gap="large")   # stacked below 1340 px
        with left:
            bench_episode = bt.drawdown_episode(bench)
            st.html('<div class="sec-row"><h3>Drawdown</h3><span class="stat">Max: strategy '
                    f'<b>{pct(episode["depth"])}</b> ({episode["trough"]:%b %Y}), benchmark '
                    f'<b>{pct(bench_episode["depth"])}</b> ({bench_episode["trough"]:%b %Y})</span></div>'
                    '<div class="sec-sub">Loss from the previous high, at month-ends.</div>' + series_legend)
            losses = bt.drawdown(pd.DataFrame({"Strategy": result["net"], "Benchmark": bench}))
            st.altair_chart(charts.line_chart(losses, y_format=".1~%", height=236, end_points=False, zero_based=False,
                                              area=True, area_base=0.0, labels=labels), width="stretch")
        with right:
            srows, classes = [], []
            for name, (first, last) in strategy.STRESS_PERIODS.items():
                if pd.Period(first, "M").year < year_min or pd.Period(last, "M").year > year_max:
                    continue                               # no data for this window
                s, bb = bt.period_return(result["net"], first, last), bt.period_return(bench, first, last)
                start, end = pd.Period(first, "M"), pd.Period(last, "M")
                window = (f"{start:%b}–{end:%b %Y}" if start.year == end.year else f"{start:%b %Y} – {end:%b %Y}")
                label = f'<div class="tn">{escape(name)}</div><div class="tw">{window}</div>'
                if s is None:
                    srows.append([label, "", "", '<span class="tw out-note">not in period</span>'])
                    classes.append("out")
                else:
                    srows.append([label, pct(s), pct(bb), signed_pp(s - bb)])
                    classes.append("")
            st.html('<div class="sec-row"><h3>Stress periods</h3></div>'
                    '<div class="sec-sub">Compound return over each crisis window.</div>' +
                    (table(["Period", "Strategy", escape(bench_short), "vs bench."], srows, row_classes=classes)
                     .replace('<table class="tbl">', '<table class="tbl stress">')
                     if srows else '<div class="empty" style="height:120px">No crisis window in the data.</div>'))

        rolling = bt.rolling_alpha_beta(result["net"], bench, run["rf"], ROLLING_WINDOW)
        left, right = st.columns(2, gap="large")
        for column, key, title, fmt, ref, note, sub in [
                (left, "beta", "Rolling 60-month beta", ".2f", 1.0, f"Full period {num(m['Beta'])}",
                 "Sensitivity to the benchmark over the previous five years."),
                (right, "alpha", "Rolling 60-month alpha", ".1~%", 0.0, f"Full period {pct(m['Alpha (annualized)'])}",
                 "Return not explained by beta, a year, over the previous five years.")]:
            with column:
                legend = "" if len(rolling) < 12 else legend_html(
                    [(charts.STRATEGY, "Strategy, previous 60 months", ""),
                     (charts.AXIS_TEXT, "Benchmark beta 1.0" if key == "beta" else "Zero", "dot")])
                st.html(f'<div class="sec-row" style="margin-top:20px"><h3>{title}</h3><span class="stat">{note}'
                        f'</span></div><div class="sec-sub">{sub}</div>' + legend)
                if len(rolling) < 12:
                    st.html(f'<div class="empty">Needs at least {ROLLING_WINDOW + 12} months of data; '
                            f'this period has {n_months}.</div>')
                else:
                    st.altair_chart(charts.line_chart(rolling[[key]].set_axis(["Strategy"], axis=1), y_format=fmt,
                                                      height=196, reference=ref, zero_based=False,
                                                      labels={"Strategy": "Strategy"}), width="stretch")

        st.html('<div class="sec-row" style="margin-top:20px"><h3>Does the result hang on one holding?</h3>'
                '<span class="sec-note">each holding left out once</span></div>')
        if len(assets) < 3:
            st.html('<div class="answer"><b>Needs at least three holdings.</b></div>')
        else:
            dropped = bt.leave_one_out(monthly, strategy.target_weights, **scenario_inputs(settings))
            average = dropped["Annualized average return"].astype(float)
            change = (average - m["Annualized average return"]).sort_values()
            lead = average - b["Annualized average return"]
            if lead.min() > 0:
                answer = ("<b>No single holding carries the result.</b>Without any one of them, the strategy still "
                          f"beats the benchmark's average return by at least {lead.min() * 100:.2f} pp a year.")
            else:
                answer = (f"<b>The result depends on single holdings.</b>Without {escape(lead.idxmin())} the "
                          f"strategy's average return trails the benchmark by {abs(lead.min()) * 100:.2f} pp a year.")
            st.html(f'<div class="answer">{answer}</div>')
            st.altair_chart(charts.ranked_bars(change * 100, value_format="+.2f"), width="stretch")
            st.caption("Change in the average return a year, in percentage points, when that holding is left out. "
                       "Navy bars: leaving it out lowers the return, so the result relies on it.")

with tab_costs:
    if tab_costs.open:
        fee_annual = fee / 100
        hold = bt.evaluate_scenario(monthly, strategy.target_weights,
                                    **{**scenario_inputs(settings), "rebalancing": "Never (buy and hold)"})
        breakeven_hold = bt.breakeven_cost_bps(result, hold["result"]["net"], fee_annual)
        breakeven_bench = bt.breakeven_cost_bps(result, bench, fee_annual)

        def breakeven_text(value: float | None) -> str:
            if not trading["trades"]:
                return "–"
            if value is None:
                return "behind at 0 bps"
            return "above 1,000 bps" if value == float("inf") else f"{value:,.0f} bps"

        cost_cells = [
            ("Turnover p.a.", pct(trading["turnover_per_year"], 1), "Share of holdings replaced"),
            ("Trading costs p.a.", pct(trading["cost_per_year"]), f"At {cost} bps per trade"),
            ("Fund fee p.a.", pct(trading["fee_per_year"]), f"At {fee:.2f}% a year"),
            ("Breakeven vs buy & hold", breakeven_text(breakeven_hold), "Where rebalancing stops paying"),
            ("Breakeven vs benchmark", breakeven_text(breakeven_bench), "Where the lead disappears"),
        ]
        st.html('<div class="sec-row"><h3>Trading and fees</h3><span class="sec-note">'
                f'{REBALANCING_LABELS[rebalancing]} rebalancing · '
                + (f'trades on {trading["trades"]} rebalancing dates' if trading["trades"] else "no rebalancing trades")
                + '</span></div>'
                '<div class="kf"><div class="kf-grid five">' +
                "".join(f'<div class="kf-c short"><div class="kf-l">{label}</div><div class="kf-v small">{value}</div>'
                        f'<div class="kf-r">{escape(note)}</div></div>' for label, value, note in cost_cells) +
                "</div></div>")
        if trading["trades"] == 0:
            sentence = f"<b>No rebalancing trades.</b>Because {no_trades_reason}, trading costs play no role here."
        else:
            verdict_hold = ("rebalancing does not pay off even without costs" if breakeven_hold is None else
                            "rebalancing stays ahead even at 1,000 bps per trade" if breakeven_hold == float("inf")
                            else f"rebalancing stays ahead up to {breakeven_hold:,.0f} bps per trade")
            sentence = (f"<b>Costs and fees take {pct(trading['cost_per_year'] + trading['fee_per_year'])} of "
                        f"return a year.</b>Compared with buying the same holdings once and never trading, "
                        f"{verdict_hold}.")
        st.html(f'<div class="answer" style="margin-top:14px">{sentence}</div>')

        costs = sorted({0, 10, 25, 50, 100, cost, PROSPECTUS["cost"]})
        grid = bt.sensitivity_grid(returns[assets], run["targets"], run["rf"], bench, costs, fee_annual)
        values = (grid["Annualized average return"].astype(float).unstack("cost_bps")
                  .reindex(list(bt.REBALANCE_MONTHS)) - b["Annualized average return"]) * 100

        def grid_cell(value: float, row: str, column: float) -> str:
            strength = min(abs(value) / 5.0, 1.0)                 # strongest tint at 5 pp
            rgb = "23,64,109" if value >= 0 else "180,35,24"
            alpha = 0.05 + 0.33 * strength                      # a tint, so the numbers stay the focus
            ink = "#0F1A2A"
            style = f"background:rgba({rgb},{alpha:.2f});color:{ink};"
            if row == rebalancing and column == cost:
                style += f"outline:2px solid {ink};outline-offset:-4px;font-weight:700;"
            elif changes and row == PROSPECTUS["rebalancing"] and column == PROSPECTUS["cost"]:
                style += f"outline:2px dashed {ink};outline-offset:-4px;"
            return f'<td class="grid-cell" style="{style}">{round(value, 2) + 0.0:+.2f}</td>'

        head = "".join(f'<th class="r" style="text-align:center">{c:g} bps</th>' for c in values.columns)
        body = "".join(f'<tr><td class="tn">{REBALANCING_LABELS[row]}</td>' +
                       "".join(grid_cell(v, row, c) for c, v in values.loc[row].items()) + "</tr>"
                       for row in values.index)
        ahead = int((values.round(2) > 0).sum().sum())
        st.html('<div class="sec-row" style="margin-top:22px"><h3>Robustness: rebalancing × trading cost</h3>'
                f'<span class="sec-note">ahead of the benchmark in {ahead} of {values.size} combinations</span></div>'
                "<div class=\"sec-sub\">Average return minus the benchmark's, in percentage points a year. "
                "Solid outline: your settings" + ("; dashed: the prospectus." if changes else ".") + "</div>"
                f'<table class="tbl grid"><thead><tr><th>Rebalancing</th>{head}</tr></thead><tbody>{body}</tbody></table>')
        st.caption("A robustness check, not an optimiser: choosing the best cell after looking is data snooping, "
                   f"and its result would not be expected to repeat. With {n_years:.0f} years of data the average "
                   f"return is uncertain by about ±{se['Annualized average return'] * 100:.1f} pp a year.")

with tab_hold:
    if tab_hold.open:
        summary = bt.asset_summary(returns[assets], run["weights"], run["targets"])
        hrows = [[f'<span class="tn">{escape(t)}</span>', pct(r["Target (latest)"], 1), pct(r["Lowest held"], 1),
                  pct(r["Highest held"], 1), pct(r["Average return p.a."], 1), pct(r["Volatility p.a."], 1)]
                 for t, r in summary.iterrows()]
        st.html(f'<div class="sec-row"><h3>Holdings</h3><span class="sec-note">{n_assets} holdings · '
                f'{REBALANCING_LABELS[rebalancing]} rebalancing</span></div>'
                '<div class="sec-sub">Weights at month-ends before rebalancing: between rebalancing dates they '
                'drift with prices. Returns of the single holdings are before costs.</div>' +
                table(["Holding", "Target weight", "Lowest held", "Highest held", "Average return p.a.",
                       "Volatility p.a."], hrows))

with tab_method:
    if tab_method.open:
        left, right = st.columns([5, 4], gap="large")
        with left:
            rf_line = ("The 3-month US Treasury bill rate (FRED, TB3MS) ÷ 12 for each month" if rf_source == TBILL
                       else f"A constant {rf_rate:.2f}% a year ÷ 12")
            st.markdown(f"""
#### How the backtest works
- **Timing.** Weights are decided at a month-end from prices up to that day and held from the next month on, so no decision uses information from the month it earns.
- **Rebalancing.** On rebalancing dates the holdings are reset to their target weights; in between, the weights drift with prices.
- **Costs and fees.** {cost} bps of the amount bought or sold on each rebalancing trade, paid out of the portfolio; the first purchase is free, as for the benchmark. A fund fee of {fee:.2f}% a year is taken monthly. Taxes are not included.
- **Risk-free rate.** {rf_line}.
- **Measures.** Monthly simple returns. Average return = 12 × mean monthly return; volatility = √12 × standard deviation. Sharpe ratio = annualized mean return above the risk-free rate ÷ annualized volatility of that excess return. Beta and alpha come from regressing the strategy's excess return on the benchmark's; alpha × 12, beta not annualized. Information ratio = annualized mean return above the benchmark ÷ tracking error. Maximum drawdown at month-ends.

#### Limitations
- **Survivorship and hindsight.** The holdings exist today and were chosen with today's knowledge; firms that failed are missing, which biases results upward.
- **One sample.** The result depends on the period; see the period buttons and the calendar years.
- **Concentration.** A few holdings or one sector can drive the result; see *Risk*.
- **Statistics.** With {n_years:.0f} years of data, alpha and the Sharpe ratio are uncertain by roughly the ± shown.
- **Simplified costs.** One proportional cost and a flat fee; no spreads that vary over time, market impact or taxes.
""")
        with right:
            st.markdown(f"""
#### Data
Prices: Yahoo Finance through the `yfinance` API, daily closes adjusted for splits and dividends, sampled on the last trading day of each month. Benchmark: {benchmark_name} (`{bench_ticker}`). Sample: **{period_text}**, {n_months} monthly returns; only months in which every holding and the benchmark have a price are used.
""")
            checks = monthly[assets + [bench_ticker]]
            st.html(table(["Ticker", "First price", "Last price"],
                          [[escape(t), f"{s.first_valid_index():%b %Y}", f"{s.last_valid_index():%b %Y}"]
                           for t, s in checks.items()]))
            export = pd.DataFrame({"strategy_after_costs_and_fees": result["net"], "strategy_before_costs": result["gross"],
                                   "benchmark": bench, "risk_free": run["rf"]}).rename_axis("month")
            st.download_button("Monthly returns (CSV)", export.to_csv().encode(), file_name="monthly_returns.csv",
                               mime="text/csv", icon=":material/download:", on_click="ignore")
            links = f"[GitHub repository]({strategy.REPO_URL})" + (
                f" · [Notebook]({strategy.NOTEBOOK_URL})" if strategy.NOTEBOOK_URL else "")
            st.markdown(f"#### Source code\n{links}")
            st.caption("Built with AI coding assistance (Claude Code). The strategy was chosen by the group; the "
                       "calculations are checked by test_backtest.py"
                       + (" and against the notebook." if strategy.NOTEBOOK_URL else "."))

st.html(f'<div class="foot">Backtest on historical data, before taxes. Past performance does not predict future '
        f'returns.' + (f' · {escape(strategy.GROUP_NAME)}' if strategy.GROUP_NAME else '') +
        f' · {escape(strategy.COURSE)}</div>')
