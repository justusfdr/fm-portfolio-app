"""Backtest engine: data, portfolio returns and performance measures.

This module has no Streamlit code, so the app and the Colab notebook can use
exactly the same functions and therefore report exactly the same numbers.

Conventions
- Prices: daily closes from Yahoo Finance, adjusted for splits and dividends,
  sampled on the last trading day of each month.
- Returns: monthly simple returns.
- Timing: weights decided at the end of month t are held during month t+1.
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
    return close.reindex(columns=tickers).dropna(how="all")


def month_end_prices(daily: pd.DataFrame, end: str) -> pd.DataFrame:
    """Last available price of each calendar month, labelled with the month-end date.

    A final month that had not finished by `end` is dropped, so every return
    covers one complete month.
    """
    monthly = daily.groupby(daily.index.to_period("M")).last()
    monthly.index = monthly.index.to_timestamp(how="end").normalize()
    return monthly[monthly.index <= pd.Timestamp(end)]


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

def run_backtest(returns: pd.DataFrame, target_weights: pd.DataFrame, rf: pd.Series,
                 rebalance_every: int = 1, cost_bps: float = 0.0
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate the portfolio month by month.

    returns          monthly simple returns; row t is the return earned during month t
    target_weights   weights decided at the END of month t, from information up to t
    rf               monthly risk-free return; any weight not invested earns it
    rebalance_every  months between rebalancing dates (0 = buy and hold)
    cost_bps         cost per unit of portfolio value traded, in basis points

    Row t of `target_weights` is first held during month t+1. This one-month lag
    is what keeps future information out of the investment decision.

    Returns (result, weights): `result` has the monthly gross and net return,
    the cost paid and the value traded; `weights` are the weights held each month.
    """
    held_targets = target_weights.shift(1).reindex(returns.index)   # the one-month lag
    if held_targets.iloc[0].isna().any():
        raise ValueError("Target weights must exist for the month-end before the first return.")

    cost_rate = cost_bps / 10_000
    weights = pd.Series(0.0, index=returns.columns)   # the investor starts in cash
    rows, held = [], []

    for i, month in enumerate(returns.index):
        is_rebalancing_date = i == 0 or (rebalance_every > 0 and i % rebalance_every == 0)
        traded = 0.0
        if is_rebalancing_date:
            traded = (held_targets.loc[month] - weights).abs().sum()
            weights = held_targets.loc[month].copy()

        cost = traded * cost_rate
        gross = (weights * returns.loc[month]).sum() + (1 - weights.sum()) * rf.loc[month]
        net = (1 - cost) * (1 + gross) - 1            # the cost is paid before the month starts
        rows.append({"gross": gross, "net": net, "cost": cost, "traded": traded})
        held.append(weights)

        weights = weights * (1 + returns.loc[month]) / (1 + gross)   # weights drift with prices

    result = pd.DataFrame(rows, index=returns.index)
    return result, pd.DataFrame(held, index=returns.index)


def growth_of_one(returns: pd.Series | pd.DataFrame, base_date: pd.Timestamp):
    """Cumulative value of 1 invested on `base_date` (the series starts at exactly 1)."""
    wealth = (1 + returns).cumprod()
    wealth.loc[pd.Timestamp(base_date)] = 1.0
    return wealth.sort_index()


def drawdown(returns: pd.Series | pd.DataFrame, base_date: pd.Timestamp):
    """Percentage loss from the highest value reached so far (0 at a new high)."""
    wealth = growth_of_one(returns, base_date)
    return wealth / wealth.cummax() - 1


# --------------------------------------------------------------------------
# Performance measures
# --------------------------------------------------------------------------

def performance_metrics(returns: pd.Series, benchmark: pd.Series, rf: pd.Series) -> pd.Series:
    """Performance measures from monthly returns, as defined in Lecture 3."""
    excess = returns - rf
    bench_excess = benchmark - rf
    active = returns - benchmark                      # return relative to the benchmark

    beta = excess.cov(bench_excess) / bench_excess.var()
    alpha = MONTHS_PER_YEAR * (excess.mean() - beta * bench_excess.mean())
    tracking_error = np.sqrt(MONTHS_PER_YEAR) * active.std()
    information_ratio = (MONTHS_PER_YEAR * active.mean() / tracking_error
                         if tracking_error > 1e-12 else np.nan)

    return pd.Series({
        "Annualized average return": MONTHS_PER_YEAR * returns.mean(),
        "Annualized volatility": np.sqrt(MONTHS_PER_YEAR) * returns.std(),
        "Sharpe ratio": np.sqrt(MONTHS_PER_YEAR) * excess.mean() / excess.std(),
        "Beta": beta,
        "Alpha (annualized)": alpha,
        "Information ratio": information_ratio,
        "Tracking error (annualized)": tracking_error,
        "Maximum drawdown": drawdown(returns, returns.index[0] - pd.offsets.MonthEnd(1)).min(),
        "Final value of 1 invested": (1 + returns).prod(),
    })


def trading_summary(result: pd.DataFrame) -> dict:
    """Turnover and cost figures. Turnover is one-way and excludes the first purchase."""
    years = len(result) / MONTHS_PER_YEAR
    later_trades = result["traded"].iloc[1:]
    return {
        "turnover_per_year": later_trades.sum() / 2 / years,
        "cost_drag_per_year": MONTHS_PER_YEAR * (result["gross"].mean() - result["net"].mean()),
        "rebalancing_dates": int((later_trades > 1e-12).sum()),
    }
