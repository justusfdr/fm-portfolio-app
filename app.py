"""Streamlit app: change an assumption and see the strategy against its benchmark.

Run locally:  streamlit run app.py

The page opens on the prospectus settings. Every number is calculated by
backtest.py (shared with the notebook); the strategy itself lives in
strategy.py; charts.py draws and explain.py words the results.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

import backtest as bt
import charts
import explain as ex
import strategy

st.set_page_config(page_title=f"{strategy.NAME} · Backtest", page_icon=":material/monitoring:",
                   layout="wide", initial_sidebar_state=330)

DATA = Path(__file__).parent / "data"
BIND = "query-params"                 # every setting is kept in the address bar, so a view can be shared
TBILL, CONSTANT = "3-month T-bill", "Constant"
SHORT_REBALANCING = {"Monthly": "1M", "Quarterly": "3M", "Semi-annually": "6M",
                     "Annually": "12M", "Never (buy and hold)": "Never"}
REBALANCING_WORDS = {"Monthly": "monthly", "Quarterly": "quarterly", "Semi-annually": "every six months",
                     "Annually": "once a year", "Never (buy and hold)": "never (buy and hold)"}
MIN_YEARS, ROLLING_WINDOW = 3, 60
COLORS = {"Strategy": charts.STRATEGY, "Benchmark": charts.BENCHMARK,
          "Prospectus settings": charts.STRATEGY}

PROSPECTUS = {
    "cost": strategy.COST_BPS,
    "rebalancing": strategy.REBALANCING,
    "years": (strategy.FIRST_YEAR, strategy.LAST_YEAR),
    "assets": list(strategy.TICKERS),
    "benchmark": next(iter(strategy.BENCHMARKS)),
    "rf_source": TBILL,
    "rf_rate": 2.0,
    **{f"p_{name}": spec["default"] for name, spec in strategy.PARAMETERS.items()},
}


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
    """Month-end prices, the T-bill rate, and notes about any backup data used."""
    tickers = tuple(strategy.TICKERS + list(strategy.BENCHMARKS.values()))
    today = date.today().isoformat()
    notes = []
    try:
        monthly = load_live_prices(tickers, strategy.DATA_FROM, today)
    except Exception:
        monthly = pd.read_csv(DATA / "prices_monthly.csv", index_col=0, parse_dates=True)
        missing = [ticker for ticker in tickers if ticker not in monthly.columns]
        if missing:
            st.error(f"Yahoo Finance cannot be reached and the saved prices lack {', '.join(missing)}. "
                     "Run `python update_snapshot.py` after changing the tickers in strategy.py.")
            st.stop()
        monthly = monthly[list(tickers)]
        notes.append(f"Yahoo Finance did not answer, so the prices saved up to "
                     f"{monthly.index[-1]:%B %Y} are shown. Reload the page to try again.")
    try:
        tbill = load_live_tbill(today)
    except Exception:
        tbill = pd.read_csv(DATA / "tb3ms.csv", index_col=0, parse_dates=True).iloc[:, 0]
        notes.append("FRED did not answer, so the saved T-bill rates are used.")
    return monthly, tbill, notes


def full_years(monthly: pd.DataFrame, columns: list[str]) -> tuple[int, int]:
    """First and last calendar year with twelve monthly returns for all `columns`."""
    available = monthly[columns].dropna().index
    first = available[0].year + 1                      # January needs the December price before it
    last = available[-1].year if available[-1].month == 12 else available[-1].year - 1
    return first, last


monthly, tbill, data_notes = load_data()


# ==========================================================================
# Settings: the sidebar, the starter buttons and the reset
# ==========================================================================

def reset_to_prospectus():
    for key, value in PROSPECTUS.items():
        st.session_state[key] = value


def apply(**changes):
    for key, value in changes.items():
        st.session_state[key] = value


# The period slider depends on which holdings and benchmark are chosen (they are set lower down,
# so their latest values are read from the session state here).
chosen_assets = st.session_state.get("assets", PROSPECTUS["assets"]) or PROSPECTUS["assets"]
chosen_benchmark = strategy.BENCHMARKS[st.session_state.get("benchmark", PROSPECTUS["benchmark"])]
year_min, year_max = full_years(monthly, chosen_assets + [chosen_benchmark])
if "years" in st.session_state:                       # keep the chosen period inside what is available
    low, high = st.session_state["years"]
    st.session_state["years"] = (min(max(low, year_min), year_max), max(min(high, year_max), year_min))

with st.sidebar:
    st.header("Assumptions")
    st.caption("Change one and every number on the page updates.")

    parameters = {}
    for name, spec in strategy.PARAMETERS.items():
        parameters[name] = st.slider(spec["label"], spec["min"], spec["max"], spec["default"],
                                     spec.get("step", 1), key=f"p_{name}", help=spec.get("help"), bind=BIND)

    cost = st.slider(
        "Transaction cost", 0, 100, PROSPECTUS["cost"], 5, format="%d bps", key="cost", bind=BIND,
        help="Charged on every rebalancing trade, as a share of the amount bought or sold. "
             "100 bps = 1%. The first purchase is not charged, as for the benchmark.")
    rebalancing = st.segmented_control(
        "Rebalancing", list(bt.REBALANCE_MONTHS), default=PROSPECTUS["rebalancing"], required=True,
        format_func=SHORT_REBALANCING.get, key="rebalancing", bind=BIND, width="stretch",
        help="How often the holdings are reset to their target weights: every month-end (1M), "
             "quarter-end (3M), June and December (6M) or December (12M). Never: buy once and let "
             "the weights drift with prices.")
    years = st.slider(
        "Period", year_min, year_max,
        (max(PROSPECTUS["years"][0], year_min), min(PROSPECTUS["years"][1], year_max)),
        key="years", bind=BIND,
        help="Calendar years of monthly returns. The data allow "
             f"{year_min} to {year_max} for the chosen holdings and benchmark.")

    with st.expander("More assumptions", icon=":material/tune:"):
        assets = st.multiselect(
            "Holdings", strategy.TICKERS, default=PROSPECTUS["assets"], key="assets", bind=BIND,
            help="Remove holdings to see how much the result depends on them. "
                 "The weighting rule is applied to the holdings that remain.")
        benchmark_name = st.selectbox(
            "Benchmark", list(strategy.BENCHMARKS), key="benchmark", bind=BIND,
            help="Alpha, beta, information ratio and every comparison are measured against it.")
        rf_source = st.segmented_control(
            "Risk-free rate", [TBILL, CONSTANT], default=TBILL, required=True, key="rf_source",
            bind=BIND, width="stretch",
            help="Used for the Sharpe ratio and alpha. The T-bill rate comes from FRED (series TB3MS).")
        rf_rate = PROSPECTUS["rf_rate"]
        if rf_source == CONSTANT:
            rf_rate = st.number_input("Constant rate (% per year)", 0.0, 10.0, PROSPECTUS["rf_rate"], 0.25,
                                      key="rf_rate", bind=BIND)

    st.space("small")
    st.caption(f"Data: Yahoo Finance and FRED, month-end values. Calculations: "
               f"[backtest.py]({strategy.REPO_URL}/blob/main/backtest.py).")

settings = {"cost": cost, "rebalancing": rebalancing, "years": tuple(years), "assets": assets,
            "benchmark": benchmark_name, "rf_source": rf_source, "rf_rate": rf_rate,
            **{f"p_{name}": value for name, value in parameters.items()}}


def describe_changes(current: dict) -> list[str]:
    """One phrase per assumption that differs from the prospectus."""
    p = PROSPECTUS
    changes = []
    for name, spec in strategy.PARAMETERS.items():
        if current[f"p_{name}"] != p[f"p_{name}"]:
            changes.append(f"{spec['label']} **{current[f'p_{name}']}** (prospectus {p[f'p_{name}']})")
    if current["cost"] != p["cost"]:
        changes.append(f"Cost **{current['cost']} bps** (prospectus {p['cost']})")
    if current["rebalancing"] != p["rebalancing"]:
        changes.append(f"Rebalanced **{REBALANCING_WORDS[current['rebalancing']]}** "
                       f"(prospectus {REBALANCING_WORDS[p['rebalancing']]})")
    if current["years"] != p["years"]:
        changes.append(f"Period **{current['years'][0]}–{current['years'][1]}** "
                       f"(prospectus {p['years'][0]}–{p['years'][1]})")
    if sorted(current["assets"]) != sorted(p["assets"]):
        removed = [a for a in p["assets"] if a not in current["assets"]]
        changes.append(f"Without **{', '.join(removed)}**" if removed else "Holdings changed")
    if current["benchmark"] != p["benchmark"]:
        changes.append(f"Benchmark **{current['benchmark']}**")
    if (current["rf_source"], current["rf_rate"] if current["rf_source"] == CONSTANT else None) != \
            (p["rf_source"], None):
        changes.append(f"Risk-free rate **{current['rf_rate']:.2f}%**")
    return changes


def scenario_inputs(s: dict) -> dict:
    """Turn the settings into the arguments of backtest.evaluate_scenario."""
    return dict(assets=list(s["assets"]), benchmark=strategy.BENCHMARKS[s["benchmark"]],
                first_month=f"{s['years'][0]}-01", last_month=f"{s['years'][1]}-12",
                rebalancing=s["rebalancing"], cost_bps=s["cost"],
                rf_annual=s["rf_rate"] / 100, tbill=tbill if s["rf_source"] == TBILL else None,
                parameters={name: s[f"p_{name}"] for name in strategy.PARAMETERS})


# ==========================================================================
# Header and scenario strip
# ==========================================================================

st.title(strategy.NAME)
st.caption(f"{strategy.TAGLINE} · {strategy.GROUP_NAME} · 2270 Financial Modeling")
for note in data_notes:
    st.info(note, icon=":material/cloud_off:")

changes = describe_changes(settings)
with st.container(horizontal=True, vertical_alignment="center", gap="small"):
    if changes:
        st.badge("Your scenario", icon=":material/science:", color="violet")
        st.markdown(" · ".join(changes), width="content")
        st.button("Reset to prospectus", icon=":material/restart_alt:", on_click=reset_to_prospectus,
                  type="tertiary")
    else:
        st.badge("Prospectus settings", icon=":material/description:", color="gray")
        st.caption("Try a what-if:", width="content")
        higher_cost = min(100, max(25, 5 * PROSPECTUS["cost"]))
        other_rebalancing = "Annually" if PROSPECTUS["rebalancing"] != "Annually" else "Monthly"
        recent = (max(year_min, year_max - 4), year_max)
        st.button(f"Costs of {higher_cost} bps", on_click=apply, kwargs={"cost": higher_cost},
                  type="tertiary", icon=":material/payments:")
        st.button(f"Rebalance {REBALANCING_WORDS[other_rebalancing]}", on_click=apply,
                  kwargs={"rebalancing": other_rebalancing}, type="tertiary", icon=":material/sync:")
        if recent != PROSPECTUS["years"]:
            st.button(f"Only {recent[0]}–{recent[1]}", on_click=apply, kwargs={"years": recent},
                      type="tertiary", icon=":material/date_range:")


# ==========================================================================
# Backtest
# ==========================================================================

def stop_with(message: str):
    st.warning(message, icon=":material/info:")
    st.button("Back to the prospectus settings", on_click=reset_to_prospectus, icon=":material/restart_alt:")
    st.stop()


if not assets:
    stop_with("Choose at least one holding under *More assumptions*.")
if years[1] - years[0] + 1 < MIN_YEARS:
    stop_with(f"Choose a period of at least {MIN_YEARS} years. With fewer monthly returns the "
              "measures are mostly noise.")

try:
    run = bt.evaluate_scenario(monthly, strategy.target_weights, **scenario_inputs(settings))
    base = (run if not changes else
            bt.evaluate_scenario(monthly, strategy.target_weights, **scenario_inputs(PROSPECTUS)))
except ValueError as error:
    stop_with(f"These settings cannot be backtested: {error}")

m, b, se = run["metrics"], run["metrics_benchmark"], run["errors"]
returns, result, bench = run["returns"], run["result"], run["benchmark"]
start_date = run["prices"].index[0]
n_months, n_years = len(returns), len(returns) / 12
theme = "dark" if getattr(st.context.theme, "type", None) == "dark" else "light"
period_text = f"{returns.index[0]:%b %Y} – {returns.index[-1]:%b %Y}"
bench_ticker = strategy.BENCHMARKS[benchmark_name]


# ==========================================================================
# The answer: one sentence, six tiles, one chart
# ==========================================================================

headline, detail = ex.verdict(m, b)
st.markdown(f"##### {headline}")
st.markdown(f"{detail} After costs, {period_text}, against the {benchmark_name}.")


def tile(label: str, value: str, delta: float | None = None, unit: str = "pp", digits: int = 1,
         inverse: bool = False, help: str | None = None):
    """A metric card. `delta` is the difference to the benchmark, already rounded."""
    if delta is None:
        st.metric(label, value, help=help, border=True, height="stretch", width="stretch")
        return
    text = f"{delta:+.{digits}f} {unit}".strip() if delta != 0 else f"±{0:.{digits}f} {unit}".strip()
    color = "off" if delta == 0 else ("inverse" if inverse else "normal")
    st.metric(label, value, text, delta_color=color, help=help, border=True, height="stretch",
              width="stretch")


def diff(measure: str, digits: int, scale: float = 100) -> float:
    """Difference strategy - benchmark of `measure`, from the values as displayed."""
    return round(round(m[measure] * scale, digits) - round(b[measure] * scale, digits), digits)


with st.grid(6, min_column_width=138, gap="small"):
    tile("Return p.a.", ex.percent(m["Annualized average return"]), diff("Annualized average return", 1),
         help="12 × the average monthly return, after transaction costs. "
              f"Benchmark: {ex.percent(b['Annualized average return'])}.")
    tile("Volatility p.a.", ex.percent(m["Annualized volatility"]), diff("Annualized volatility", 1),
         inverse=True, help="√12 × the standard deviation of monthly returns: the typical yearly swing. "
                            f"Benchmark: {ex.percent(b['Annualized volatility'])}.")
    tile("Sharpe ratio", ex.number(m["Sharpe ratio"]), diff("Sharpe ratio", 2, 1), unit="", digits=2,
         help="Average return above the risk-free rate per unit of volatility. "
              f"Benchmark: {ex.number(b['Sharpe ratio'])}.")
    tile("Max drawdown", ex.percent(m["Maximum drawdown"]), diff("Maximum drawdown", 1),
         help="Largest fall from a previous high, at month-ends. "
              f"Benchmark: {ex.percent(b['Maximum drawdown'])}.")
    st.metric("Alpha p.a.", ex.percent(m["Alpha (annualized)"], sign=True),
              f"± {ex.percent(se['Alpha (annualized)'])} s.e.", delta_color="off", delta_arrow="off",
              border=True, height="stretch", width="stretch",
              help="Return a year not explained by market exposure (beta). "
                   "The ± is one standard error of the estimate.")
    st.metric("Beta", ex.number(m["Beta"]), border=True, height="stretch", width="stretch",
              help="Average move of the strategy when the benchmark moves by 1% (the benchmark's beta is 1). "
                   "Not annualised.")

st.caption(f"Arrows: difference to the benchmark, whose average return was "
           f"{ex.percent(b['Annualized average return'])}, volatility {ex.percent(b['Annualized volatility'])}, "
           f"Sharpe ratio {ex.number(b['Sharpe ratio'])} and maximum drawdown "
           f"{ex.percent(b['Maximum drawdown'])}. {n_months} monthly returns.")
if changes:
    bm = base["metrics"]
    st.caption(":material/description: With the prospectus settings: "
               f"average return {ex.percent(bm['Annualized average return'])} · "
               f"volatility {ex.percent(bm['Annualized volatility'])} · Sharpe ratio {ex.number(bm['Sharpe ratio'])} · "
               f"max drawdown {ex.percent(bm['Maximum drawdown'])} · alpha "
               f"{ex.percent(bm['Alpha (annualized)'], sign=True)} · beta {ex.number(bm['Beta'])}")

st.subheader("Growth of 1 invested")
growth = bt.growth_of_one(pd.DataFrame({"Strategy": result["net"], "Benchmark": bench}), start_date)
same_period = changes and base["returns"].index.equals(returns.index)
if same_period:
    growth["Prospectus settings"] = bt.growth_of_one(base["result"]["net"], start_date)
st.altair_chart(charts.line_chart(growth, COLORS, y_title="Value of 1 invested", y_format=".2f",
                                  dashed=("Prospectus settings",), end_points=True, height=340),
                width="stretch")
caption = (f"Both start at 1 on {start_date:%d %b %Y} and end at {ex.number(growth['Strategy'].iloc[-1])} "
           f"(strategy, after costs) and {ex.number(growth['Benchmark'].iloc[-1])} (benchmark, an index "
           "that pays no costs).")
if same_period:
    caption += " Dashed: the strategy with the prospectus settings."
elif changes and not base["returns"].index.equals(returns.index):
    caption += " The prospectus line is not drawn because your period differs."
st.caption(caption)


# ==========================================================================
# Tabs: the evidence behind the answer
# ==========================================================================

tab_measures, tab_investor, tab_costs, tab_risk, tab_method = st.tabs(
    [":material/table_chart: Measures", ":material/person: Investor view",
     ":material/payments: Costs & rebalancing", ":material/stacked_line_chart: Risk & exposure",
     ":material/fact_check: Method & data"])

MEASURES = [  # (row label, key in the metrics, format)
    ("Average return p.a.", "Annualized average return", "pct"),
    ("Volatility p.a.", "Annualized volatility", "pct"),
    ("Sharpe ratio", "Sharpe ratio", "num"),
    ("Beta", "Beta", "num"),
    ("Alpha p.a.", "Alpha (annualized)", "pct+"),
    ("Information ratio", "Information ratio", "num"),
    ("Tracking error p.a.", "Tracking error (annualized)", "pct"),
    ("Maximum drawdown", "Maximum drawdown", "pct"),
    ("Compound growth p.a.", "Compound growth per year", "pct"),
    ("Final value of 1", "Final value of 1 invested", "num"),
]


def show(value: float, kind: str) -> str:
    return {"pct": ex.percent(value), "pct+": ex.percent(value, sign=True), "num": ex.number(value)}[kind]


with tab_measures:
    columns = {"Strategy": m}
    if cost > 0:
        columns["Before costs"] = bt.performance_metrics(result["gross"], bench, run["rf"])
    if changes:
        columns["Prospectus settings"] = base["metrics"]
    columns["Benchmark"] = b
    table = pd.DataFrame({name: [show(values[key], kind) for _, key, kind in MEASURES]
                          for name, values in columns.items()},
                         index=[label for label, _, _ in MEASURES])
    table.loc[["Alpha p.a.", "Information ratio", "Tracking error p.a."], "Benchmark"] = "–"
    if changes and not base["returns"].index.equals(returns.index):
        st.caption("The prospectus column covers the prospectus period, the others your period.")
    st.table(table, border="horizontal")
    st.caption(f"{period_text}, {n_months} monthly returns. Averages × 12, volatilities × √12; beta is not "
               f"annualised. Risk-free rate: {'3-month T-bill' if rf_source == TBILL else f'{rf_rate:.2f}%'} "
               f"({ex.percent(run['rf_average'])} a year on average).")

    st.subheader("What the numbers mean")
    worst_month = bt.drawdown(result["net"]).idxmin()
    with st.container(width=880):
        for title, sentence in ex.interpretations(
                m, b, se, run["trading"], years=n_years, rf_average=run["rf_average"], cost_bps=cost,
                worst_month=f"{worst_month:%B %Y}", months_below=bt.longest_time_below_high(result["net"])):
            st.markdown(f"**{title}.** {sentence}")

with tab_investor:
    amount = 10_000
    yearly = bt.calendar_year_returns(pd.DataFrame({"Strategy": result["net"], "Benchmark": bench}))
    worst_year = yearly["Strategy"].idxmin()
    with st.grid(4, min_column_width=190, gap="small"):
        st.metric(f"{ex.money(amount, strategy.CURRENCY)} became",
                  ex.money(amount * m["Final value of 1 invested"], strategy.CURRENCY),
                  f"benchmark {ex.money(amount * b['Final value of 1 invested'], strategy.CURRENCY)}",
                  delta_color="off", delta_arrow="off", border=True, height="stretch", width="stretch")
        st.metric("Growth per year (compound)", ex.percent(m["Compound growth per year"]),
                  f"benchmark {ex.percent(b['Compound growth per year'])}", delta_color="off",
                  delta_arrow="off", border=True, height="stretch", width="stretch")
        st.metric("Worst calendar year", f"{ex.percent(yearly['Strategy'].min())} in {worst_year}",
                  f"benchmark {ex.percent(yearly.loc[worst_year, 'Benchmark'])}", delta_color="off",
                  delta_arrow="off", border=True, height="stretch", width="stretch")
        st.metric("Longest time below a high", f"{bt.longest_time_below_high(result['net'])} months",
                  f"benchmark {bt.longest_time_below_high(bench)} months", delta_color="off",
                  delta_arrow="off", border=True, height="stretch", width="stretch")

    st.subheader("Return in each calendar year")
    st.altair_chart(charts.year_bars(yearly, COLORS, y_title="Return in the year"), width="stretch")
    partial = [str(y) for y in yearly.index if (returns.index.year == y).sum() < 12]
    st.caption("After costs. " + (f"{', '.join(partial)} {'is' if len(partial) == 1 else 'are'} not complete."
                                  if partial else "Every year has twelve monthly returns."))

    st.subheader("Loss from the previous high")
    st.altair_chart(charts.line_chart(bt.drawdown(pd.DataFrame({"Strategy": result["net"], "Benchmark": bench})),
                                      COLORS, y_title="Below previous high", y_format=".0%", height=260),
                    width="stretch")
    st.caption("Measured at month-ends; within a month the falls were deeper. Hypothetical results of "
               "applying the rule to past data, before fund fees and taxes. The holdings were chosen with "
               "today's knowledge. Past performance does not predict future returns.")

with tab_costs:
    trading = run["trading"]
    hold = bt.evaluate_scenario(monthly, strategy.target_weights,
                                **{**scenario_inputs(settings), "rebalancing": "Never (buy and hold)"})
    breakeven_hold = bt.breakeven_cost_bps(result, hold["result"]["net"])
    breakeven_bench = bt.breakeven_cost_bps(result, bench)

    def breakeven_text(value: float | None) -> str:
        if value is None:
            return "behind even without costs"
        if value == float("inf"):
            return "above 1,000 bps"
        return f"{value:,.0f} bps"

    with st.grid(4, min_column_width=190, gap="small"):
        st.metric("Turnover per year", ex.percent(trading["turnover_per_year"], 0), border=True,
                  height="stretch", width="stretch", help="Share of the portfolio sold and replaced per year (one way).")
        st.metric("Return lost to costs p.a.", ex.percent(trading["cost_per_year"], 2), border=True,
                  height="stretch", width="stretch")
        st.metric("Breakeven vs. buy and hold", breakeven_text(breakeven_hold) if trading["trades"] else "–",
                  border=True, height="stretch", width="stretch",
                  help="Cost per trade at which rebalancing ends level with buying the same holdings once "
                       "and never trading again.")
        st.metric("Breakeven vs. benchmark", breakeven_text(breakeven_bench), border=True,
                  height="stretch", width="stretch",
                  help="Cost per trade at which the strategy's final value falls to the benchmark's.")

    if trading["trades"] == 0:
        st.markdown("Without rebalancing the portfolio is bought once and never traded, so trading costs "
                    "play no role. Its weights drift with prices (see *Risk & exposure*).")
    else:
        st.markdown(
            f"Rebalancing {REBALANCING_WORDS[rebalancing]} at **{cost} bps** per trade, the strategy trades "
            f"**{ex.percent(trading['turnover_per_year'], 0)}** of the portfolio a year and gives up "
            f"**{ex.percent(trading['cost_per_year'], 2)}** of return a year to costs. Compared with buying "
            f"the same holdings once and never rebalancing, the rule "
            + ("does not pay off even without costs." if breakeven_hold is None else
               "stays ahead even at 1,000 bps per trade." if breakeven_hold == float("inf") else
               f"stays ahead up to **{breakeven_hold:,.0f} bps** per trade.")
        )

    st.subheader("Robustness: rebalancing × cost")
    measure = st.segmented_control(
        "Show", ["Return vs benchmark", "Sharpe ratio vs benchmark", "Alpha"],
        default="Return vs benchmark", required=True, key="grid_measure", label_visibility="collapsed")
    costs = sorted({0, 10, 25, 50, 100, cost, PROSPECTUS["cost"]})
    grid = bt.sensitivity_grid(returns[assets], run["targets"], run["rf"], bench, costs)
    key, fmt, limit = {
        "Return vs benchmark": ("Annualized average return", "+.1%", 0.05),
        "Sharpe ratio vs benchmark": ("Sharpe ratio", "+.2f", 0.3),
        "Alpha": ("Alpha (annualized)", "+.1%", 0.05),
    }[measure]
    values = grid[key].astype(float).unstack("cost_bps").reindex(list(bt.REBALANCE_MONTHS))
    if measure != "Alpha":
        values = values - b[key]
    values = values.round(2 if fmt.endswith("f") else 3) + 0.0     # + 0.0 turns -0.00 into 0.00
    values.index = [SHORT_REBALANCING[r] for r in values.index]
    values.columns = [f"{c:g} bps" for c in values.columns]
    st.altair_chart(charts.heatmap(
        values, theme, value_format=fmt, limit=limit, x_title="Cost per trade", y_title="Rebalancing",
        current=(SHORT_REBALANCING[rebalancing], f"{cost:g} bps"),
        reference=(SHORT_REBALANCING[PROSPECTUS["rebalancing"]], f"{PROSPECTUS['cost']:g} bps")
        if same_period or not changes else None), width="stretch")
    ahead = int((values > 0).sum().sum())
    st.caption(f"Ahead of the benchmark in {ahead} of {values.size} combinations. Blue: ahead, red: behind. "
               "Solid outline: your settings; dashed: the prospectus. This is a robustness check, not an "
               "optimiser: picking the best cell after the fact is data snooping, and its result would not "
               f"be expected to repeat. With {n_years:.0f} years of data a Sharpe ratio is uncertain by about "
               f"±{ex.number(se['Sharpe ratio'])}.")

with tab_risk:
    st.markdown(ex.return_split(m, b, run["rf_average"]))

    st.subheader(f"Beta and alpha over time ({ROLLING_WINDOW}-month windows)")
    rolling = bt.rolling_alpha_beta(result["net"], bench, run["rf"], ROLLING_WINDOW)
    if len(rolling) < 12:
        st.caption(f"Needs at least {ROLLING_WINDOW + 12} months; this period has {n_months}.")
    else:
        left, right = st.columns(2)
        left.altair_chart(charts.line_chart(rolling[["beta"]].rename(columns={"beta": "Strategy"}), COLORS,
                                            y_title="Beta", y_format=".2f", zero=False, reference=1.0,
                                            height=220), width="stretch")
        right.altair_chart(charts.line_chart(rolling[["alpha"]].rename(columns={"alpha": "Strategy"}), COLORS,
                                             y_title="Alpha p.a.", y_format="+.0%", reference=0.0,
                                             height=220), width="stretch")
        st.caption(f"Each point uses the previous {ROLLING_WINDOW} months, so neighbouring points share "
                   f"{ROLLING_WINDOW - 1} of them and the lines move slowly. Read the level and the range, "
                   "not the latest move.")

    st.subheader("Does the result hang on one holding?")
    if len(assets) < 3:
        st.caption("Needs at least three holdings.")
    else:
        dropped = bt.leave_one_out(monthly, strategy.target_weights, **scenario_inputs(settings))
        change = (dropped["Annualized average return"].astype(float) - m["Annualized average return"])
        st.altair_chart(charts.ranked_bars(change.sort_values(), x_title="Change in average return p.a.",
                                           x_format="+.1%"), width="stretch")
        st.caption("Average return of the strategy without each holding, minus the full portfolio's. A long "
                   "bar to the left means the result relies on that holding.")

    st.subheader("Weights")
    held = run["weights"]
    weights = pd.DataFrame({
        "Target (latest)": run["targets"].iloc[-1],
        "Lowest held": held.min(),
        "Highest held": held.max(),
        "Average return p.a.": 12 * returns[assets].mean(),
        "Volatility p.a.": 12 ** 0.5 * returns[assets].std(),
    })
    st.dataframe(weights.style.format("{:.1%}"), width="stretch")
    st.caption("Lowest and highest weight at month-ends, before rebalancing: between rebalancing dates the "
               "weights drift with prices. Asset returns are before costs.")

with tab_method:
    left, right = st.columns([5, 4], gap="large")
    with left:
        st.subheader("How the backtest works")
        st.markdown(f"""
- **Timing.** Weights are decided at a month-end from prices up to that day and held from the next month on, so no decision uses information from the month it earns.
- **Rebalancing.** On rebalancing dates the holdings are reset to their target weights; in between, the weights drift with prices.
- **Costs.** {cost} bps of the amount bought or sold on each rebalancing trade, paid out of the portfolio. The first purchase is free, as for the benchmark. Fund fees and taxes are not included.
- **Risk-free rate.** {"The 3-month US Treasury bill rate (FRED, TB3MS) ÷ 12 for each month" if rf_source == TBILL else f"A constant {rf_rate:.2f}% a year ÷ 12"}; {ex.percent(run['rf_average'])} a year on average.
- **Measures.** Average return = 12 × mean monthly return. Volatility = √12 × standard deviation. Sharpe ratio = annualised mean return above the risk-free rate ÷ annualised volatility of that excess return. Beta and alpha come from regressing the strategy's excess return on the benchmark's; alpha × 12, beta not annualised. Information ratio = annualised mean return above the benchmark ÷ tracking error (√12 × standard deviation of that difference). Maximum drawdown at month-ends.
""")
        st.subheader("Limitations")
        st.markdown(f"""
- **Survivorship and hindsight.** The holdings are companies that exist today and were chosen with today's knowledge; firms that failed are missing, which biases results upward.
- **One sample.** The result depends on the period; see the period slider and the year-by-year bars.
- **Concentration.** A few holdings or one sector can drive the result; see *Risk & exposure*.
- **Statistics.** With {n_years:.0f} years of data, alpha and the Sharpe ratio are uncertain by roughly the ± shown; small differences can be chance.
- **Simplified costs.** One proportional cost; no spreads that vary over time, market impact, fees or taxes.
""")
    with right:
        st.subheader("Data")
        st.markdown(f"""
Prices: Yahoo Finance through the `yfinance` API, daily closes adjusted for splits and dividends, sampled on the last trading day of each month. Benchmark: {benchmark_name} (`{bench_ticker}`). Sample: **{period_text}**, {n_months} monthly returns; only months in which every holding and the benchmark have a price are used.
""")
        checks = monthly[assets + [bench_ticker]]
        st.dataframe(pd.DataFrame({
            "First price": checks.apply(lambda s: f"{s.first_valid_index():%b %Y}"),
            "Last price": checks.apply(lambda s: f"{s.last_valid_index():%b %Y}"),
            "Months in sample": returns[assets + [bench_ticker]].notna().sum(),
        }), width="stretch", height=280)
        export = pd.DataFrame({"strategy_after_costs": result["net"], "strategy_before_costs": result["gross"],
                               "benchmark": bench, "risk_free": run["rf"]}).rename_axis("month")
        st.download_button("Monthly returns (CSV)", export.to_csv().encode(), file_name="monthly_returns.csv",
                           mime="text/csv", icon=":material/download:", on_click="ignore")
        st.subheader("Source code")
        links = [f"[GitHub repository]({strategy.REPO_URL})"]
        if strategy.NOTEBOOK_URL:
            links.append(f"[Notebook]({strategy.NOTEBOOK_URL})")
        st.markdown(" · ".join(links))
        st.caption("Built with AI coding assistance (Claude Code). The strategy was chosen by the group; the "
                   "calculations are checked by test_backtest.py and against the notebook.")

st.divider()
st.caption(f"Backtest on historical data, before fund fees and taxes. Past performance does not predict future "
           f"returns. · {strategy.GROUP_NAME} · 2270 Financial Modeling")
