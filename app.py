"""Streamlit app: change an assumption and see the strategy against its benchmark.

Run locally:  streamlit run app.py
All calculations live in backtest.py (shared with the notebook); the strategy
itself is defined in strategy.py.
"""

from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

import backtest as bt
import strategy

STRATEGY = "Strategy"
GROSS = "Strategy before costs"
TBILL = "US 3-month T-bill (FRED)"
CONSTANT = "Constant rate"
FALLBACK_RF = 0.02

# Colours follow the series, never its position: strategy, benchmark, strategy before costs.
SERIES_COLORS = {"light": ["#2a78d6", "#eb6834", "#1baf7a"],
                 "dark": ["#3987e5", "#d95926", "#199e70"]}
MUTED = "#898781"

PERCENT_ROWS = {"Annualized average return", "Annualized volatility", "Alpha (annualized)",
                "Tracking error (annualized)", "Maximum drawdown"}

st.set_page_config(page_title="Portfolio Strategy Backtest", layout="wide")


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

@st.cache_data(ttl=6 * 3600, show_spinner="Downloading prices from Yahoo Finance…")
def load_prices(tickers: tuple[str, ...], start: str, end: str) -> pd.DataFrame:
    return bt.download_prices(list(tickers), start, end)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def load_tbill() -> pd.Series:
    return bt.download_tbill()


def parse_tickers(text: str) -> list[str]:
    names = [name.strip().upper() for name in text.replace("\n", ",").replace(";", ",").split(",")]
    return list(dict.fromkeys(name for name in names if name))


def line_chart(wide: pd.DataFrame, colors: dict[str, str], y_title: str, y_format: str) -> alt.LayerChart:
    """Line chart with one line per column and a crosshair tooltip listing every series."""
    names = list(wide.columns)
    keys = [f"s{i}" for i in range(len(names))]        # plain field names: tickers may contain '.' or '^'
    data = wide.set_axis(keys, axis=1).rename_axis("date").reset_index()
    long = data.melt("date", var_name="key", value_name="value")
    long["series"] = long["key"].map(dict(zip(keys, names)))

    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover",
                                clear="pointerout", empty=False)
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("value:Q", title=y_title, axis=alt.Axis(format=y_format)),
        color=alt.Color("series:N", sort=names, legend=alt.Legend(title=None, orient="top"),
                        scale=alt.Scale(domain=names, range=[colors[name] for name in names])),
    )
    points = lines.mark_circle(size=64).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)))
    crosshair = alt.Chart(data).mark_rule(color=MUTED).encode(
        x="date:T",
        opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("date:T", title="Month", format="%b %Y")]
                + [alt.Tooltip(f"{key}:Q", title=name, format=y_format) for key, name in zip(keys, names)],
    ).add_params(hover)
    return alt.layer(lines, points, crosshair).properties(height=360)


def format_metrics(table: pd.DataFrame) -> pd.DataFrame:
    def show(value: float, row: str) -> str:
        if pd.isna(value):
            return "–"
        return f"{value:.2%}" if row in PERCENT_ROWS else f"{value:.2f}"
    return pd.DataFrame({column: [show(table.loc[row, column], row) for row in table.index]
                         for column in table.columns}, index=table.index)


# --------------------------------------------------------------------------
# Sidebar: the assumptions the user can change
# --------------------------------------------------------------------------

with st.sidebar:
    st.header("Assumptions")

    st.subheader("Portfolio")
    tickers = parse_tickers(st.text_area("Assets (Yahoo Finance tickers)",
                                         ", ".join(strategy.TICKERS), height=110))
    rule = st.selectbox("Weighting rule", strategy.WEIGHTING_RULES)
    custom_weights = None
    if rule == strategy.CUSTOM and tickers:
        start_table = pd.DataFrame({"Ticker": tickers, "Weight %": round(100 / len(tickers), 1)})
        edited = st.data_editor(start_table, hide_index=True, disabled=["Ticker"],
                                key="weights_" + "_".join(tickers))
        custom_weights = dict(zip(edited["Ticker"], edited["Weight %"].fillna(0).clip(lower=0)))
        st.caption("Weights are rescaled so they sum to 100%.")

    st.subheader("Implementation")
    rebalance = st.selectbox("Rebalancing", list(bt.REBALANCE_MONTHS),
                             index=list(bt.REBALANCE_MONTHS).index(strategy.REBALANCING))
    cost_bps = st.slider("Transaction cost (basis points of value traded)", 0, 100,
                         strategy.COST_BPS, step=5)

    st.subheader("Evaluation")
    benchmark = st.text_input("Benchmark (Yahoo Finance ticker)", strategy.BENCHMARK).strip().upper()
    left, right = st.columns(2)
    start = left.date_input("Start", date.fromisoformat(strategy.START),
                            min_value=date(1990, 1, 1), max_value=date.today())
    end = right.date_input("End", min(date.fromisoformat(strategy.END), date.today()),
                           min_value=date(1990, 1, 1), max_value=date.today())
    rf_source = st.radio("Risk-free rate", [TBILL, CONSTANT])
    rf_percent = (st.number_input("Constant rate (% per year)", 0.0, 15.0, 100 * FALLBACK_RF, step=0.25)
                  if rf_source == CONSTANT else None)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

st.title("Portfolio Strategy Backtest")
st.caption(f"{strategy.GROUP_NAME} · 2270 Financial Modeling · "
           "placeholder strategy from Lecture 3, to be replaced by the group's own")

if not tickers or not benchmark:
    st.error("Enter at least one asset ticker and a benchmark ticker.")
    st.stop()
if rule == strategy.CUSTOM and sum(custom_weights.values()) <= 0:
    st.error("Give at least one asset a weight above zero.")
    st.stop()
if start >= end:
    st.error("The start date must be before the end date.")
    st.stop()

universe = list(dict.fromkeys(tickers + [benchmark]))
try:
    daily = load_prices(tuple(universe), start.isoformat(), end.isoformat())
except Exception as error:
    st.error(f"Could not download prices from Yahoo Finance: {error}")
    st.stop()

monthly = bt.month_end_prices(daily, end.isoformat())
no_data = [ticker for ticker in universe if monthly[ticker].notna().sum() == 0]
if no_data:
    st.error(f"No Yahoo Finance prices in this period for: {', '.join(no_data)}. "
             "Check the ticker spelling or remove it.")
    st.stop()

prices = monthly.dropna()                       # common sample: every asset and the benchmark has a price
if len(prices) < 13:
    st.error("Fewer than 12 monthly returns are available for all tickers together. "
             "Choose a longer period or remove tickers with a short history.")
    st.stop()

if len(prices) < len(monthly):
    incomplete = monthly.columns[monthly.isna().any()]
    st.warning(f"The sample runs {prices.index[0]:%b %Y} to {prices.index[-1]:%b %Y}, shorter than "
               f"requested, because these tickers have missing months: {', '.join(incomplete)}. "
               "Only months with a price for every ticker are used (see Data checks).")

returns = prices.pct_change().dropna()
bench_returns = returns[benchmark]

if rf_source == TBILL:
    try:
        rf = bt.monthly_risk_free(returns.index, tbill=load_tbill())
    except Exception:
        rf = bt.monthly_risk_free(returns.index, annual_rate=FALLBACK_RF)
        st.warning(f"FRED could not be reached, so a constant {FALLBACK_RF:.0%} risk-free rate is used.")
else:
    rf = bt.monthly_risk_free(returns.index, annual_rate=rf_percent / 100)


# --------------------------------------------------------------------------
# Backtest
# --------------------------------------------------------------------------

targets = strategy.target_weights(prices[tickers], rule, custom_weights)
result, weights = bt.run_backtest(returns[tickers], targets, rf,
                                  bt.REBALANCE_MONTHS[rebalance], cost_bps)

bench_label = f"Benchmark ({benchmark})"
show_gross = cost_bps > 0
metrics = pd.DataFrame({STRATEGY: bt.performance_metrics(result["net"], bench_returns, rf)})
if show_gross:
    metrics[GROSS] = bt.performance_metrics(result["gross"], bench_returns, rf)
metrics[bench_label] = bt.performance_metrics(bench_returns, bench_returns, rf)
trading = bt.trading_summary(result)

theme = "dark" if getattr(getattr(st.context, "theme", None), "type", "light") == "dark" else "light"
colors = dict(zip([STRATEGY, bench_label, GROSS], SERIES_COLORS[theme]))


# --------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------

st.markdown(
    f"**{rule}** in {len(tickers)} asset{'s' if len(tickers) > 1 else ''}, rebalanced "
    f"**{rebalance.lower()}**, after costs of **{cost_bps} bps** per trade. "
    f"{returns.index[0]:%b %Y} to {returns.index[-1]:%b %Y} ({len(returns)} monthly returns)."
)

mine, bench = metrics[STRATEGY], metrics[bench_label]
tiles = st.columns(6)
tiles[0].metric("Average return p.a.", f"{mine['Annualized average return']:.1%}",
                f"{100 * (mine['Annualized average return'] - bench['Annualized average return']):+.1f} pp vs benchmark")
tiles[1].metric("Volatility p.a.", f"{mine['Annualized volatility']:.1%}",
                f"{100 * (mine['Annualized volatility'] - bench['Annualized volatility']):+.1f} pp vs benchmark",
                delta_color="inverse")
tiles[2].metric("Sharpe ratio", f"{mine['Sharpe ratio']:.2f}",
                f"{mine['Sharpe ratio'] - bench['Sharpe ratio']:+.2f} vs benchmark")
tiles[3].metric("Alpha p.a.", f"{mine['Alpha (annualized)']:+.1%}")
tiles[4].metric("Beta", f"{mine['Beta']:.2f}")
tiles[5].metric("Information ratio", f"{mine['Information ratio']:.2f}")

st.subheader("Growth of 1 invested")
growth_returns = pd.DataFrame({STRATEGY: result["net"], bench_label: bench_returns})
if show_gross:
    growth_returns[GROSS] = result["gross"]
st.altair_chart(line_chart(bt.growth_of_one(growth_returns, prices.index[0]), colors,
                           "Value of 1 invested", ".2f"), width="stretch")
st.caption(f"Both series start at 1 on {prices.index[0]:%d %b %Y}. The strategy is shown after "
           "transaction costs; the benchmark is an index and pays none.")

st.subheader("Performance measures")
st.dataframe(format_metrics(metrics), width="stretch")

tab_drawdown, tab_holdings, tab_data, tab_method = st.tabs(
    ["Drawdown", "Holdings and trading", "Data checks", "Method and assumptions"])

with tab_drawdown:
    drawdowns = bt.drawdown(growth_returns[[STRATEGY, bench_label]], prices.index[0])
    st.altair_chart(line_chart(drawdowns, colors, "Loss from previous high", ".0%"), width="stretch")
    st.caption("How far the investment sat below its highest value so far. 0% means a new high.")

with tab_holdings:
    cells = st.columns(3)
    cells[0].metric("Turnover per year (one-way)", f"{trading['turnover_per_year']:.0%}")
    cells[1].metric("Return lost to costs per year", f"{trading['cost_drag_per_year']:.2%}")
    cells[2].metric("Rebalancing dates with trades", trading["rebalancing_dates"])
    holdings = pd.DataFrame({
        "Target weight": targets.iloc[-1],
        "Average weight held": weights.mean(),
        "Lowest weight held": weights.min(),
        "Highest weight held": weights.max(),
        "Average return p.a.": bt.MONTHS_PER_YEAR * returns[tickers].mean(),
        "Volatility p.a.": bt.MONTHS_PER_YEAR ** 0.5 * returns[tickers].std(),
    })
    st.dataframe(holdings.style.format("{:.1%}"), width="stretch")
    st.caption("Between rebalancing dates the weights drift with prices; lowest and highest show how far.")

with tab_data:
    st.markdown(
        f"Source: Yahoo Finance through the `yfinance` API. Daily closing prices adjusted for splits "
        f"and dividends, sampled on the last trading day of each month. Downloaded "
        f"{daily.shape[0]:,} trading days for {daily.shape[1]} tickers; sample used: "
        f"**{prices.index[0]:%d %b %Y} to {prices.index[-1]:%d %b %Y}**, {len(returns)} monthly returns."
    )
    checks = pd.DataFrame({
        "First month with a price": monthly.apply(lambda s: f"{s.first_valid_index():%b %Y}"),
        "Last month with a price": monthly.apply(lambda s: f"{s.last_valid_index():%b %Y}"),
        "Months with a price": monthly.notna().sum(),
        "Missing months": monthly.isna().sum(),
    })
    st.dataframe(checks, width="stretch")

with tab_method:
    st.markdown(f"""
- **Timing.** Weights are decided at a month-end and held from the next month on, so a decision never uses information from the month it earns.
- **Rebalancing.** On a rebalancing date the holdings are reset to the target weights. In between, weights drift with prices.
- **Transaction costs.** Cost = basis points × the value traded (sum of absolute weight changes), paid out of the portfolio at the trade, including the first purchase.
- **Risk-free rate.** {"3-month US Treasury bill rate from FRED (TB3MS), divided by 12 for each month." if rf_source == TBILL else f"Constant {rf_percent:.2f}% per year, divided by 12."} Average over the sample: {12 * rf.mean():.2%} per year.
- **Average return** = 12 × mean monthly return. **Volatility** = √12 × standard deviation of monthly returns.
- **Sharpe ratio** = annualized mean excess return over the risk-free rate ÷ annualized volatility of excess returns.
- **Beta** = covariance of strategy and benchmark excess returns ÷ variance of benchmark excess returns. Not annualized.
- **Alpha** = 12 × (mean excess return − beta × mean benchmark excess return).
- **Information ratio** = annualized mean of (strategy − benchmark) ÷ tracking error, where tracking error = √12 × standard deviation of (strategy − benchmark).
- **Maximum drawdown** = largest fall of the growth-of-1 series from a previous high.
- **Sample.** Only months in which every asset and the benchmark have a price. The ticker list is chosen today, so companies that disappeared are not in it (survivorship bias).
""")

export = pd.DataFrame({"strategy_net": result["net"], "strategy_gross": result["gross"],
                       "benchmark": bench_returns, "risk_free": rf}).rename_axis("month")
st.download_button("Download monthly returns (CSV)", export.to_csv().encode(),
                   file_name="monthly_returns.csv", mime="text/csv")
