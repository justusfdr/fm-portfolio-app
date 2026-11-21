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
    """Month-end prices, the T-bill rate, and notes about any backup data used.

    After a failed download the session uses the saved files until the page is reloaded,
    so a slow or blocked source does not delay every click.
    """
    tickers = tuple(strategy.TICKERS + list(strategy.BENCHMARKS.values()))
    today = date.today().isoformat()
    notes = []

    monthly, problem = None, st.session_state.get("prices_problem")
    if problem is None:
        try:
            monthly = load_live_prices(tickers, strategy.DATA_FROM, today)
        except Exception as error:
            problem = st.session_state["prices_problem"] = str(error)
    if monthly is None:
        saved = pd.read_csv(DATA / "prices_monthly.csv", index_col=0, parse_dates=True)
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
        tbill = pd.read_csv(DATA / "tb3ms.csv", index_col=0, parse_dates=True).iloc[:, 0]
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

# The prospectus period must lie inside the data (for example, a year that has not ended yet)
available = full_years(monthly, PROSPECTUS["assets"] + [strategy.BENCHMARKS[PROSPECTUS["benchmark"]]])
if fit_period(PROSPECTUS["years"], *available) != PROSPECTUS["years"]:
    data_notes.append(f"strategy.py sets the period {PROSPECTUS['years'][0]}–{PROSPECTUS['years'][1]}, but "
                      f"complete years of data cover {available[0]}–{available[1]}; that range is used.")
    PROSPECTUS["years"] = fit_period(PROSPECTUS["years"], *available)


# ==========================================================================
# Settings: the sidebar, the starter buttons and the reset
# ==========================================================================

for key, value in PROSPECTUS.items():                 # start from the prospectus settings
    st.session_state.setdefault(key, value)


def reset_to_prospectus():
    for key, value in PROSPECTUS.items():
        st.session_state[key] = value


def apply(**changes):
    for key, value in changes.items():
        st.session_state[key] = value


with st.sidebar:
    st.header("Assumptions")
    st.caption("Change one and every number on the page updates.")

    parameters = {}
    for name, spec in strategy.PARAMETERS.items():
        parameters[name] = st.slider(spec["label"], spec["min"], spec["max"], step=spec.get("step"),
                                     key=f"p_{name}", help=spec.get("help"), bind=BIND)

    cost = st.slider(
        "Transaction cost", 0, 100, step=5, format="%d bps", key="cost", bind=BIND,
        help="Charged on every rebalancing trade, as a share of the amount bought or sold. "
             "100 bps = 1%. The first purchase is not charged, as for the benchmark.")
    rebalancing = st.segmented_control(
        "Rebalancing", list(bt.REBALANCE_MONTHS), required=True, format_func=SHORT_REBALANCING.get,
        key="rebalancing", bind=BIND, width="stretch",
        help="How often the holdings are reset to their target weights: every month-end (1M), "
             "quarter-end (3M), June and December (6M) or December (12M). Never: buy once and let "
             "the weights drift with prices.")
    period_slot = st.container()                       # filled below, once holdings and benchmark are known

    with st.expander("More assumptions", icon=":material/tune:"):
        assets = st.multiselect(
            "Holdings", strategy.TICKERS, key="assets", bind=BIND,
            help="Remove holdings to see how much the result depends on them. "
                 "The weighting rule is applied to the holdings that remain.")
        benchmark_name = st.selectbox(
            "Benchmark", list(strategy.BENCHMARKS), key="benchmark", bind=BIND,
            help="Alpha, beta, information ratio and every comparison are measured against it.")
        rf_source = st.segmented_control(
            "Risk-free rate", [TBILL, CONSTANT], required=True, key="rf_source", bind=BIND, width="stretch",
            help="Used for the Sharpe ratio and alpha. The T-bill rate comes from FRED (series TB3MS).")
        rf_rate = PROSPECTUS["rf_rate"]
        if rf_source == CONSTANT:
            rf_rate = st.number_input("Constant rate (% per year)", 0.0, 10.0, step=0.25, key="rf_rate",
                                      bind=BIND)

    # The available years depend on the holdings and the benchmark
    year_min, year_max = full_years(monthly, (assets or PROSPECTUS["assets"]) + [strategy.BENCHMARKS[benchmark_name]])
    st.session_state["years"] = fit_period(tuple(st.session_state["years"]), year_min, year_max)
    with period_slot:
        years = st.slider(
            "Period", year_min, year_max, key="years", bind=BIND,
            help=f"Calendar years of monthly returns, at least {MIN_YEARS}. The data allow {year_min} to "
                 f"{year_max} for the chosen holdings and benchmark.")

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
        if len(current["assets"]) <= len(removed):
            changes.append(f"Only **{', '.join(current['assets'])}**")
        else:
            changes.append(f"Without **{', '.join(removed)}**")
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
trading = run["trading"]
if trading["trades"] > 0:
    no_trades_reason = None
elif rebalancing == "Never (buy and hold)":
    no_trades_reason = "the portfolio is bought once and never rebalanced"
elif len(assets) == 1:
    no_trades_reason = "a single holding never needs rebalancing"
else:
    no_trades_reason = "the weights never moved away from their targets"
same_period = bool(changes) and base["returns"].index.equals(returns.index)
same_strategy = same_period and (base["result"]["net"] - result["net"]).abs().max() < 1e-12
other_benchmark = benchmark_name != PROSPECTUS["benchmark"]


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
    if delta == 0:
        st.metric(label, value, f"±{0:.{digits}f} {unit}".strip(), delta_color="off", delta_arrow="off",
                  help=help, border=True, height="stretch", width="stretch")
        return
    st.metric(label, value, f"{delta:+.{digits}f} {unit}".strip(), delta_color="inverse" if inverse else "normal",
              help=help, border=True, height="stretch", width="stretch")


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
    st.metric("Alpha p.a.", ex.percent(m["Alpha (annualized)"], sign=True),
              f"± {ex.percent(se['Alpha (annualized)'])} s.e.", delta_color="off", delta_arrow="off",
              border=True, height="stretch", width="stretch",
              help="Return a year not explained by market exposure (beta). "
                   "The ± is one standard error of the estimate.")
    st.metric("Beta", ex.number(m["Beta"]), border=True, height="stretch", width="stretch",
              help="Average move of the strategy when the benchmark moves by 1% (the benchmark's beta is 1). "
                   "Not annualised.")
    st.metric("Information ratio", ex.number(m["Information ratio"]), border=True, height="stretch",
              width="stretch",
              help="Average return above the benchmark ÷ tracking error (how far the strategy's returns "
                   f"deviate from the benchmark's: {ex.percent(m['Tracking error (annualized)'])} a year).")

st.caption(f"Arrows: difference to the benchmark, whose average return was "
           f"{ex.percent(b['Annualized average return'])}, volatility {ex.percent(b['Annualized volatility'])} "
           f"and Sharpe ratio {ex.number(b['Sharpe ratio'])}. Maximum drawdown "
           f"{ex.percent(m['Maximum drawdown'])} (benchmark {ex.percent(b['Maximum drawdown'])}). "
           f"{n_months} monthly returns.")
if changes:
    bm = base["metrics"]
    st.caption(":material/description: With the prospectus settings"
               + (f" (against the {PROSPECTUS['benchmark']})" if other_benchmark else "") + ": "
               f"average return {ex.percent(bm['Annualized average return'])} · "
               f"volatility {ex.percent(bm['Annualized volatility'])} · Sharpe ratio {ex.number(bm['Sharpe ratio'])} · "
               f"alpha {ex.percent(bm['Alpha (annualized)'], sign=True)} · beta {ex.number(bm['Beta'])} · "
               f"information ratio {ex.number(bm['Information ratio'])}")

st.subheader("Growth of 1 invested")
growth = bt.growth_of_one(pd.DataFrame({"Strategy": result["net"], "Benchmark": bench}), start_date)
if same_period and not same_strategy:
    growth["Prospectus settings"] = bt.growth_of_one(base["result"]["net"], start_date)
st.altair_chart(charts.line_chart(growth, COLORS, y_title="Value of 1 invested", y_format=".2f",
                                  dashed=("Prospectus settings",), end_points=True, height=340),
                width="stretch")
caption = (f"Both start at 1 on {start_date:%d %b %Y} and end at {ex.number(growth['Strategy'].iloc[-1])} "
           f"(strategy, after costs) and {ex.number(growth['Benchmark'].iloc[-1])} (benchmark, no trading "
           "costs charged).")
if same_period and not same_strategy:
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
    if changes and not same_period:
        st.caption("The prospectus column covers the prospectus period, the others your period.")
    if changes and other_benchmark:
        st.caption(f"The prospectus column is measured against the {PROSPECTUS['benchmark']}.")
    st.table(table, border="horizontal")
    st.caption(f"{period_text}, {n_months} monthly returns. Averages × 12, volatilities × √12; beta is not "
               "annualised. Risk-free rate: " + (f"3-month T-bill, {ex.percent(run['rf_average'])} a year on "
                                                 "average." if rf_source == TBILL else f"{rf_rate:.2f}% a year."))

    st.subheader("What the numbers mean")
    worst_month = bt.drawdown(result["net"]).idxmin()
    with st.container(width=880):
        for title, sentence in ex.interpretations(
                m, b, se, run["trading"], years=n_years, rf_average=run["rf_average"], cost_bps=cost,
                worst_month=f"{worst_month:%B %Y}", months_below=bt.longest_time_below_high(result["net"]),
                trades_reason=no_trades_reason):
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
                  f"benchmark that year {ex.percent(yearly.loc[worst_year, 'Benchmark'])}", delta_color="off",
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
        st.metric("Breakeven vs. benchmark", breakeven_text(breakeven_bench) if trading["trades"] else "–",
                  border=True,
                  height="stretch", width="stretch",
                  help="Cost per trade at which the strategy's final value falls to the benchmark's.")

    if trading["trades"] == 0:
        st.markdown(f"There are no rebalancing trades because {no_trades_reason}, so trading costs play no "
                    "role here.")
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
    key, scale, digits, limit = {                     # cells in pp (returns, alpha) or in Sharpe units
        "Return vs benchmark": ("Annualized average return", 100, 1, 5.0),
        "Sharpe ratio vs benchmark": ("Sharpe ratio", 1, 2, 0.3),
        "Alpha": ("Alpha (annualized)", 100, 1, 5.0),
    }[measure]
    fmt = f"+.{digits}f"
    values = grid[key].astype(float).unstack("cost_bps").reindex(list(bt.REBALANCE_MONTHS))
    if measure != "Alpha":
        values = values - b[key]
    values = (values * scale).round(digits) + 0.0     # + 0.0 turns -0.0 into 0.0
    values.index = [SHORT_REBALANCING[r] for r in values.index]
    values.columns = [f"{c:g} bps" for c in values.columns]
    st.altair_chart(charts.heatmap(
        values, theme, value_format=fmt, limit=limit, x_title="Cost per trade", y_title="Rebalancing",
        current=(SHORT_REBALANCING[rebalancing], f"{cost:g} bps"),
        reference=(SHORT_REBALANCING[PROSPECTUS["rebalancing"]], f"{PROSPECTUS['cost']:g} bps")
        if same_period or not changes else None), width="stretch")
    positive = int((values > 0).sum().sum())
    reading = {
        "Return vs benchmark": f"Average return minus the benchmark's, in percentage points a year. Higher in "
                               f"{positive} of {values.size} combinations.",
        "Sharpe ratio vs benchmark": f"Sharpe ratio minus the benchmark's. Higher in {positive} of {values.size} "
                                     f"combinations; a Sharpe ratio is uncertain by about "
                                     f"±{ex.number(se['Sharpe ratio'])} here.",
        "Alpha": f"Alpha in percent a year (positive in {positive} of {values.size} combinations); one standard "
                 f"error is about {ex.percent(se['Alpha (annualized)'])}.",
    }[measure]
    st.caption(f"{reading} Blue: above zero, red: below. Solid outline: your settings; dashed: the prospectus. "
               "This is a robustness check, not an optimiser: picking the best cell after the fact is data "
               "snooping, and its result would not be expected to repeat.")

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
    weights = bt.asset_summary(returns[assets], run["weights"], run["targets"])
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
Prices: Yahoo Finance through the `yfinance` API, daily closes adjusted for splits and dividends, sampled on the last trading day of each month; monthly simple returns (not log returns). Benchmark: {benchmark_name} (`{bench_ticker}`). Sample: **{period_text}**, {n_months} monthly returns; only months in which every holding and the benchmark have a price are used.
""")
        checks = monthly[assets + [bench_ticker]]
        st.dataframe(pd.DataFrame({
            "First price": checks.apply(lambda s: f"{s.first_valid_index():%b %Y}"),
            "Last price": checks.apply(lambda s: f"{s.last_valid_index():%b %Y}"),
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
                   "calculations are checked by test_backtest.py"
                   + (" and against the notebook." if strategy.NOTEBOOK_URL else "."))

st.divider()
st.caption(f"Backtest on historical data, before fund fees and taxes. Past performance does not predict future "
           f"returns. · {strategy.GROUP_NAME} · 2270 Financial Modeling")
