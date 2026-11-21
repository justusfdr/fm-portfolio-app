"""Backtest engine: data, portfolio returns and performance measures.

This module has no Streamlit code, so the app and the Colab notebook can use
exactly the same functions and therefore report exactly the same numbers.

Conventions
- Prices: daily closes from Yahoo Finance, adjusted for splits and dividends,
  sampled on the last trading day of each month.
- Returns: monthly simple returns.
- Timing: weights decided at the end of month t are held during month t+1.
- Costs: a share of the amount bought or sold, charged on rebalancing trades.
  The first purchase is not charged, for the strategy or for the benchmark,
  so both start on equal terms. An optional annual fund fee is deducted
  monthly (fee / 12 of the portfolio value at each month-end).
- Annualisation: mean x 12, volatility x sqrt(12). Beta is not annualised.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MONTHS_PER_YEAR = 12

# Months between two rebalancing dates (0 = never rebalance after the first purchase).
REBALANCE_MONTHS = {
    "Monthly": 1,
    "Quarterly": 3,
    "Semi-annually": 6,
    "Annually": 12,
    "Never (buy and hold)": 0,
}

FRED_TBILL_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=TB3MS"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def download_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Daily adjusted closing prices from Yahoo Finance; start and end inclusive."""
    import yfinance as yf

    day_after_end = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    data = yf.download(tickers, start=start, end=day_after_end, interval="1d",
                       auto_adjust=True, progress=False)
    if data.empty:
        raise ValueError("Yahoo Finance returned no data for this request.")
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    close.index = pd.DatetimeIndex(close.index).tz_localize(None)
    close = close.reindex(columns=tickers).dropna(how="all")
    missing = [ticker for ticker in tickers if close[ticker].notna().sum() == 0]
    if missing:
        raise ValueError(f"Yahoo Finance returned no prices for: {', '.join(missing)}.")
    return close


def month_end_prices(daily: pd.DataFrame, end: str) -> pd.DataFrame:
    """Last available price of each calendar month, labelled with the month-end date.

    A final month that had not finished by `end` is dropped, so every return
    covers one complete month.
    """
    monthly = daily.groupby(daily.index.to_period("M")).last()
    monthly.index = monthly.index.to_timestamp(how="end").normalize()
    return monthly[monthly.index <= pd.Timestamp(end)]


def sample_prices(monthly: pd.DataFrame, first_month: str, last_month: str) -> pd.DataFrame:
    """Month-end prices for a sample whose returns run from `first_month` to `last_month`.

    Months are written like "2011-01". The month-end before `first_month` is
    included, because it is the starting value of the first monthly return.
    """
    months = monthly.index.to_period("M")
    first, last = pd.Period(first_month, "M"), pd.Period(last_month, "M")
    return monthly[(months >= first - 1) & (months <= last)]


def download_tbill() -> pd.Series:
    """3-month US Treasury bill rate from FRED (series TB3MS), in percent per year."""
    data = pd.read_csv(FRED_TBILL_URL, index_col=0, parse_dates=True)
    return data.iloc[:, 0]


def monthly_risk_free(index: pd.DatetimeIndex, annual_rate: float = 0.0,
                      tbill: pd.Series | None = None) -> pd.Series:
    """Risk-free return per month: a constant annual rate / 12, or the T-bill rate / 12."""
    if tbill is None:
        return pd.Series(annual_rate / MONTHS_PER_YEAR, index=index)
    by_month = tbill.copy()
    by_month.index = by_month.index.to_period("M")
    rate = by_month.reindex(index.to_period("M")).ffill()   # newest months may not be published yet
    return pd.Series(rate.to_numpy() / 100 / MONTHS_PER_YEAR, index=index)


# --------------------------------------------------------------------------
# Backtest
# --------------------------------------------------------------------------

def rebalancing_dates(index: pd.DatetimeIndex, rebalance_every: int) -> np.ndarray:
    """True for every month whose holdings were reset at the preceding month-end.

    Rebalancing follows the calendar: quarterly means at the end of March, June,
    September and December; annually means at the end of December. Use 1, 3, 6
    or 12 months (or 0 for never). The first month is always a trading date,
    because that is when the portfolio is bought.
    """
    trade_month = (index.month - 2) % 12 + 1          # calendar month in which the trade is made
    if rebalance_every > 0:
        is_rebalancing = np.array(trade_month % rebalance_every == 0)
    else:
        is_rebalancing = np.zeros(len(index), dtype=bool)
    is_rebalancing[0] = True
    return is_rebalancing


def run_backtest(returns: pd.DataFrame, target_weights: pd.DataFrame, rf: pd.Series,
                 rebalance_every: int = 1, cost_bps: float = 0.0, fee_annual: float = 0.0
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate the portfolio month by month.

    returns          monthly simple returns; row t is the return earned during month t
    target_weights   weights decided at the END of month t, from information up to t
    rf               monthly risk-free return; any weight not invested earns it
    rebalance_every  months between rebalancing dates (0 = buy and hold)
    cost_bps         cost in basis points of the amount bought or sold when rebalancing
    fee_annual       annual fund fee as a decimal (0.005 = 0.5% a year), charged monthly

    Row t of `target_weights` is first held during month t+1. This one-month lag
    is what keeps future information out of the investment decision.

    Returns (result, weights). `result` has the monthly return before costs
    ("gross"), after trading costs ("after_costs") and after costs and fees
    ("net"), the trading cost paid and the amount traded.
    `weights` are the weights at the end of each month, after prices have
    moved and before any rebalancing trade.
    """
    held_targets = target_weights.shift(1).reindex(index=returns.index, columns=returns.columns)
    cash_returns = rf.reindex(returns.index)
    if returns.isna().any().any() or held_targets.isna().any().any() or cash_returns.isna().any():
        raise ValueError("Returns, target weights and the risk-free rate must be complete for every "
                         "month, and target weights must exist for the month-end before the first return.")

    asset_returns = returns.to_numpy()
    targets = held_targets.to_numpy()
    is_rebalancing = rebalancing_dates(returns.index, rebalance_every)

    weights = np.zeros(returns.shape[1])
    gross = np.zeros(len(returns))
    traded = np.zeros(len(returns))
    end_weights = np.zeros_like(asset_returns)

    for t in range(len(returns)):
        if is_rebalancing[t]:
            if t > 0:                                  # the first purchase is not charged
                traded[t] = np.abs(targets[t] - weights).sum()
            weights = targets[t].copy()
        gross[t] = weights @ asset_returns[t] + (1 - weights.sum()) * cash_returns.iloc[t]
        weights = weights * (1 + asset_returns[t]) / (1 + gross[t])   # weights drift with prices
        end_weights[t] = weights

    result = pd.DataFrame({"gross": gross, "traded": traded}, index=returns.index)
    result["cost"] = result["traded"] * cost_bps / 10_000
    result["after_costs"] = net_returns(result, cost_bps)
    result["net"] = net_returns(result, cost_bps, fee_annual)
    return result, pd.DataFrame(end_weights, index=returns.index, columns=returns.columns)


def net_returns(result: pd.DataFrame, cost_bps: float, fee_annual: float = 0.0) -> pd.Series:
    """Monthly return after transaction costs and the fund fee, for any cost level.

    The trading cost is paid out of the portfolio when trading, before the
    month's return is earned. The fee (fee_annual / 12) is taken at the end of
    each month. The trades do not depend on either, so one backtest is enough
    to evaluate every cost level.
    """
    cost = result["traded"] * cost_bps / 10_000
    after_costs = result["gross"] - cost * (1 + result["gross"])   # = (1 - cost) x (1 + gross) - 1
    if fee_annual == 0:
        return after_costs
    return (1 + after_costs) * (1 - fee_annual / MONTHS_PER_YEAR) - 1


def evaluate_scenario(monthly: pd.DataFrame, target_weights, *, assets: list[str], benchmark: str,
                      first_month: str, last_month: str, rebalancing: str, cost_bps: float,
                      fee_annual: float = 0.0, rf_annual: float = 0.0, tbill: pd.Series | None = None,
                      parameters: dict | None = None) -> dict:
    """Run the strategy for one set of assumptions and collect the results.

    monthly          month-end prices of the assets and the benchmark
    target_weights   the strategy's rule: function(prices, **parameters) returning the
                     weights decided at each month-end
    first_month, last_month   first and last month of returns, written like "2011-01"
    rebalancing      a key of REBALANCE_MONTHS
    cost_bps, fee_annual   trading cost in basis points and annual fund fee (decimal)
    rf_annual, tbill the risk-free rate: a constant per year, or the T-bill series if given

    Only months in which every asset and the benchmark have a price are used.
    """
    columns = list(dict.fromkeys(assets + [benchmark]))
    prices = sample_prices(monthly[columns].dropna(), first_month, last_month)
    month_number = prices.index.year * 12 + prices.index.month
    if (np.diff(month_number) != 1).any():
        raise ValueError("A month is missing inside the price history of at least one ticker, "
                         "so monthly returns cannot be calculated for this sample.")

    returns = prices.pct_change().dropna()
    rf = monthly_risk_free(returns.index, rf_annual, tbill)
    # The rule sees every price of the holdings up to the end of the sample, so rules that look
    # back over past months have their history. The one-month lag in run_backtest keeps it honest.
    history = monthly.loc[:prices.index[-1], assets].dropna()
    targets = target_weights(history, **(parameters or {})).reindex(prices.index)
    result, weights = run_backtest(returns[assets], targets, rf,
                                   REBALANCE_MONTHS[rebalancing], cost_bps, fee_annual)
    bench = returns[benchmark]
    return {
        "prices": prices, "returns": returns, "rf": rf, "targets": targets,
        "result": result, "weights": weights, "benchmark": bench,
        "metrics": performance_metrics(result["net"], bench, rf),
        "metrics_gross": performance_metrics(result["gross"], bench, rf),
        "metrics_benchmark": performance_metrics(bench, bench, rf),
        "errors": standard_errors(result["net"], bench, rf),
        "trading": trading_summary(result),
        "rf_average": MONTHS_PER_YEAR * rf.mean(),
    }


def growth_of_one(returns: pd.Series | pd.DataFrame, base_date: pd.Timestamp):
    """Cumulative value of 1 invested on `base_date` (the series starts at exactly 1)."""
    base_date = pd.Timestamp(base_date)
    if base_date >= returns.index[0]:
        raise ValueError("The base date must lie before the first return.")
    wealth = (1 + returns).cumprod()
    wealth.loc[base_date] = 1.0
    return wealth.sort_index()


def drawdown(returns: pd.Series | pd.DataFrame, base_date: pd.Timestamp | None = None):
    """Percentage loss from the highest month-end value reached so far (0 at a new high)."""
    if base_date is None:
        base_date = returns.index[0] - pd.offsets.MonthEnd(1)
    wealth = growth_of_one(returns, base_date)
    return wealth / wealth.cummax() - 1


# --------------------------------------------------------------------------
# Performance measures
# --------------------------------------------------------------------------

def performance_metrics(returns: pd.Series, benchmark: pd.Series, rf: pd.Series) -> pd.Series:
    """Performance measures from monthly simple returns, following the definitions of Lecture 3."""
    excess = returns - rf
    bench_excess = benchmark - rf
    active = returns - benchmark                      # return relative to the benchmark

    beta = excess.cov(bench_excess) / bench_excess.var()
    alpha = MONTHS_PER_YEAR * (excess.mean() - beta * bench_excess.mean())
    tracking_error = np.sqrt(MONTHS_PER_YEAR) * active.std()
    information_ratio = (MONTHS_PER_YEAR * active.mean() / tracking_error
                         if tracking_error > 1e-12 else np.nan)
    sharpe = (np.sqrt(MONTHS_PER_YEAR) * excess.mean() / excess.std()
              if excess.std() > 1e-12 else np.nan)

    return pd.Series({
        "Annualized average return": MONTHS_PER_YEAR * returns.mean(),
        "Annualized volatility": np.sqrt(MONTHS_PER_YEAR) * returns.std(),
        "Sharpe ratio": sharpe,
        "Beta": beta,
        "Alpha (annualized)": alpha,
        "Information ratio": information_ratio,
        "Tracking error (annualized)": tracking_error,
        "Maximum drawdown": drawdown(returns).min(),
        "Compound growth per year": (1 + returns).prod() ** (MONTHS_PER_YEAR / len(returns)) - 1,
        "Final value of 1 invested": (1 + returns).prod(),
    })


def standard_errors(returns: pd.Series, benchmark: pd.Series, rf: pd.Series) -> pd.Series:
    """Rough statistical uncertainty (one standard error) of three annualised measures.

    Average return: volatility / sqrt(years).
    Sharpe ratio:   sqrt((1 + monthly Sharpe^2 / 2) / months) x sqrt(12), which assumes
                    independent monthly returns (Lo, 2002).
    Alpha:          standard error of the intercept in the regression of the strategy's
                    excess return on the benchmark's excess return, x 12.
    """
    months = len(returns)
    excess = returns - rf
    bench_excess = benchmark - rf

    beta = excess.cov(bench_excess) / bench_excess.var()
    alpha = excess.mean() - beta * bench_excess.mean()
    residual = excess - alpha - beta * bench_excess
    residual_variance = (residual ** 2).sum() / (months - 2) if months > 2 else np.nan
    benchmark_spread = ((bench_excess - bench_excess.mean()) ** 2).sum()
    alpha_error = np.sqrt(residual_variance * (1 / months + bench_excess.mean() ** 2 / benchmark_spread))
    monthly_sharpe = excess.mean() / excess.std()

    return pd.Series({
        "Annualized average return": np.sqrt(MONTHS_PER_YEAR) * returns.std() / np.sqrt(months / MONTHS_PER_YEAR),
        "Sharpe ratio": np.sqrt(MONTHS_PER_YEAR) * np.sqrt((1 + monthly_sharpe ** 2 / 2) / months),
        "Alpha (annualized)": MONTHS_PER_YEAR * alpha_error,
    })


def rolling_alpha_beta(returns: pd.Series, benchmark: pd.Series, rf: pd.Series,
                       window: int = 60) -> pd.DataFrame:
    """Alpha (annualised) and beta estimated on a moving window of `window` months."""
    excess = returns - rf
    bench_excess = benchmark - rf
    beta = excess.rolling(window).cov(bench_excess) / bench_excess.rolling(window).var()
    alpha = MONTHS_PER_YEAR * (excess.rolling(window).mean()
                               - beta * bench_excess.rolling(window).mean())
    return pd.DataFrame({"beta": beta, "alpha": alpha}).dropna()


def asset_summary(returns: pd.DataFrame, weights: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Per holding: latest target weight, range of month-end weights, average return and volatility."""
    return pd.DataFrame({
        "Target (latest)": targets.iloc[-1],
        "Lowest held": weights.min(),
        "Highest held": weights.max(),
        "Average return p.a.": MONTHS_PER_YEAR * returns.mean(),
        "Volatility p.a.": np.sqrt(MONTHS_PER_YEAR) * returns.std(),
    })


def savings_plan(returns: pd.Series, initial: float, monthly: float,
                 base_date: pd.Timestamp) -> pd.DataFrame:
    """Value of an investment with a monthly savings plan, and the money paid in.

    `initial` is invested on `base_date`. From the second month on, `monthly` is
    paid in at the start of each month and earns that month's return.
    """
    value, paid = float(initial), float(initial)
    rows = {pd.Timestamp(base_date): (value, paid)}
    for i, (month, r) in enumerate(returns.items()):
        if i > 0:
            value += monthly
            paid += monthly
        value *= 1 + r
        rows[month] = (value, paid)
    return pd.DataFrame.from_dict(rows, orient="index", columns=["value", "paid_in"])


def period_return(returns: pd.Series | pd.DataFrame, first_month: str, last_month: str):
    """Compound return from the start of `first_month` to the end of `last_month`.

    Returns None if the window is not completely inside the sample.
    """
    months = returns.index.to_period("M")
    first, last = pd.Period(first_month, "M"), pd.Period(last_month, "M")
    if first < months[0] or last > months[-1]:
        return None
    window = returns[(months >= first) & (months <= last)]
    return (1 + window).prod() - 1


def trailing_returns(returns: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """Compound return a year over the last N years of the sample (NaN if the sample is shorter)."""
    rows = {}
    for n in years:
        months = n * MONTHS_PER_YEAR
        if len(returns) >= months:
            rows[f"{n}Y"] = (1 + returns.iloc[-months:]).prod() ** (1 / n) - 1
        else:
            rows[f"{n}Y"] = pd.Series(np.nan, index=returns.columns)
    return pd.DataFrame(rows).T


def drawdown_episode(returns: pd.Series) -> dict:
    """Peak, trough and recovery month of the largest drawdown (recovery None if not regained)."""
    wealth = growth_of_one(returns, returns.index[0] - pd.offsets.MonthEnd(1))
    losses = wealth / wealth.cummax() - 1
    trough = losses.idxmin()
    peak = wealth.loc[:trough].idxmax()
    after = wealth.loc[trough:]
    recovered = after[after >= wealth.loc[peak]]
    return {"peak": peak, "trough": trough, "depth": losses.min(),
            "recovery": recovered.index[0] if len(recovered) else None}


def calendar_year_returns(returns: pd.Series | pd.DataFrame):
    """Compounded return of each calendar year. A year at the edge of the sample can be incomplete."""
    return (1 + returns).groupby(returns.index.year).prod() - 1


def longest_time_below_high(returns: pd.Series) -> int:
    """Longest run of consecutive month-ends below a previous high."""
    longest = current = 0
    for is_below in drawdown(returns) < -1e-12:
        current = current + 1 if is_below else 0
        longest = max(longest, current)
    return longest


# --------------------------------------------------------------------------
# Trading, costs and robustness
# --------------------------------------------------------------------------

def trading_summary(result: pd.DataFrame) -> dict:
    """Turnover, trading costs and fees.

    Turnover is one-way: the share of the portfolio sold and replaced per year.
    Costs are charged on both sides, on what is sold and on what is bought.
    cost_per_year and fee_per_year are the average return lost a year to each.
    """
    years = len(result) / MONTHS_PER_YEAR
    after_costs = result.get("after_costs", result["net"])
    return {
        "turnover_per_year": result["traded"].sum() / 2 / years,
        "cost_per_year": MONTHS_PER_YEAR * (result["gross"].mean() - after_costs.mean()),
        "fee_per_year": MONTHS_PER_YEAR * (after_costs.mean() - result["net"].mean()),
        "trades": int((result["traded"] > 1e-12).sum()),
    }


def breakeven_cost_bps(result: pd.DataFrame, comparison: pd.Series, fee_annual: float = 0.0,
                       upper_bps: float = 1000.0) -> float | None:
    """Cost level at which the strategy's final value falls to that of `comparison`.

    `comparison` holds the monthly returns of the alternative, for example the
    benchmark, or the same assets bought once and never rebalanced.
    Returns None if the strategy is behind even without costs, and infinity if
    it is still ahead at `upper_bps`.
    """
    comparison_value = (1 + comparison).prod()

    def final_value(cost_bps: float) -> float:
        return (1 + net_returns(result, cost_bps, fee_annual)).prod()

    if final_value(0.0) <= comparison_value:
        return None
    if final_value(upper_bps) > comparison_value:
        return np.inf
    low, high = 0.0, upper_bps
    for _ in range(50):                               # halve the interval until it is tiny
        middle = (low + high) / 2
        if final_value(middle) > comparison_value:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def sensitivity_grid(returns: pd.DataFrame, target_weights: pd.DataFrame, rf: pd.Series,
                     benchmark: pd.Series, costs_bps: list[float], fee_annual: float = 0.0) -> pd.DataFrame:
    """Performance measures for every combination of rebalancing frequency and cost level."""
    rows = {}
    for name, months in REBALANCE_MONTHS.items():
        result, _ = run_backtest(returns, target_weights, rf, months)
        for cost in costs_bps:
            rows[(name, cost)] = performance_metrics(net_returns(result, cost, fee_annual), benchmark, rf)
    grid = pd.DataFrame(rows).T
    grid.index.names = ["rebalancing", "cost_bps"]
    return grid


def leave_one_out(monthly: pd.DataFrame, target_weights, **scenario) -> pd.DataFrame:
    """Performance measures of the strategy with one asset removed at a time.

    Takes the same arguments as `evaluate_scenario`. One row per removed asset:
    it shows how much the result depends on a single holding.
    """
    rows = {}
    for asset in scenario["assets"]:
        others = [name for name in scenario["assets"] if name != asset]
        rows[asset] = evaluate_scenario(monthly, target_weights,
                                        **{**scenario, "assets": others})["metrics"]
    return pd.DataFrame(rows).T
