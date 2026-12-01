"""Backtest engine: the allocation rule, the month-by-month simulation and the performance measures.

This module has no Streamlit code. Its formulas are the ones of the group's
notebook, so the app and the notebook report the same numbers.

Conventions
- Returns: monthly simple returns in euros (see data.py).
- The portfolio has two parts: global equities and a defensive part
  (50% Bund 10Y, 40% euro government bonds 2Y, 10% gold, reset to these
  shares every month).
- Timing: the trend signal of a month-end sets the equity weight held during
  the following month, so no decision uses information from the month in
  which the return is earned.
- Trading: the equity weight drifts with prices and is reset to its target
  only when it is more than the tolerance band away from it. Each reset costs
  `cost` per euro sold and per euro bought; the base case has no trading cost.
- Ongoing costs: every month the yearly ongoing costs of the building blocks
  (0.20% for the equity ETF, 0.12% for the gold ETC, nothing for the bonds held
  directly) are deducted at the weights actually held, a twelfth each month.
  Every return series of the page is net of them, the market too.
- Annualisation: mean x 12, volatility x sqrt(12). Beta is not annualised.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import pandas as pd

import strategy

MONTHS_PER_YEAR = 12


# --------------------------------------------------------------------------
# The allocation rule
# --------------------------------------------------------------------------

def defensive_return(returns: pd.DataFrame) -> pd.Series:
    """Monthly return of the defensive part: 50% Bund 10Y, 40% euro 2Y, 10% gold."""
    short, gold = strategy.DEFENSIVE_SHORT_SPLIT
    return (strategy.DEFENSIVE_BUND * returns["bund_10y"]
            + (1 - strategy.DEFENSIVE_BUND) * (short * returns["euro_2y"] + gold * returns["gold"]))


def defensive_weights() -> dict[str, float]:
    """Shares of the three defensive building blocks inside the defensive part."""
    short, gold = strategy.DEFENSIVE_SHORT_SPLIT
    rest = 1 - strategy.DEFENSIVE_BUND
    return {"bund_10y": strategy.DEFENSIVE_BUND, "euro_2y": rest * short, "gold": rest * gold}


def defensive_ongoing_cost() -> float:
    """Yearly ongoing cost of the defensive part: its shares times the costs of the blocks (0.012% a year)."""
    costs = {"bund_10y": strategy.ONGOING_COST_BONDS, "euro_2y": strategy.ONGOING_COST_BONDS,
             "gold": strategy.ONGOING_COST_GOLD}
    return sum(share * costs[block] for block, share in defensive_weights().items())


def ongoing_cost(equity_share: float) -> float:
    """Yearly ongoing cost of a portfolio with this equity share and the defensive part for the rest."""
    return equity_share * strategy.ONGOING_COST_EQUITY + (1 - equity_share) * defensive_ongoing_cost()


def market_return(returns: pd.DataFrame) -> pd.Series:
    """Monthly return of 100% MSCI World, held as the equity ETF: the index return less its ongoing cost."""
    return returns["equity"] - strategy.ONGOING_COST_EQUITY / MONTHS_PER_YEAR


def equity_level(equity: pd.Series) -> pd.Series:
    """Index level of the equity series (total return in euros), starting at its first month."""
    return (1 + equity.dropna()).cumprod()


def trend_is_down(level: pd.Series, months: int = 10, lag: int = 1) -> pd.Series:
    """True in the months in which the trend filter is active.

    The index is compared with its own average over the last `months` month-ends.
    lag=1 uses the comparison of the previous month-end, which is what an investor
    can know when the month starts. lag=0 would look ahead.
    """
    below = (level < level.rolling(months).mean()).to_numpy()
    if lag:
        below = np.concatenate([np.zeros(lag, dtype=bool), below[:-lag]])
    return pd.Series(below, index=level.index)


def target_equity_share(level: pd.Series, index: pd.DatetimeIndex, base: float = 1.0, months: int = 10,
                        risk_off: float = 0.5, lag: int = 1) -> pd.Series:
    """Target equity weight for every month in `index`: the base share, cut to base x risk_off while the trend is down."""
    multiplier = pd.Series(np.where(trend_is_down(level, months, lag), risk_off, 1.0), index=level.index)
    return pd.Series(base, index=index) * multiplier.reindex(index)


def simulate(equity: pd.Series, defensive: pd.Series, target: pd.Series, band: float = 0.05,
             cost: float = 0.0, ongoing_equity: float = strategy.ONGOING_COST_EQUITY,
             ongoing_defensive: float | None = None) -> pd.DataFrame:
    """Month-by-month simulation of the two-part portfolio.

    equity, defensive   monthly returns of the two parts, before any cost
    target              target equity weight, known at the start of each month
    band                trade only if the held weight is more than `band` away from the target
    cost                cost per euro traded; a reset from weight a to weight b trades |b - a| of the
                        portfolio on each side, so it costs cost x 2 x |b - a|
    ongoing_equity,     yearly ongoing costs of the two parts (None: the defensive part's own cost);
    ongoing_defensive   a twelfth is deducted every month at the weights held in that month

    Returns one row per month:
    "gross"         the return of the holdings before any cost
    "ongoing"       the ongoing cost deducted in the month
    "net"           the return after all costs: gross - ongoing - cost x traded
    "equity_share"  the equity weight held during the month, and "target" its target
    "traded"        the amount traded as a share of the portfolio (both sides, 0 in months without a trade)
    The weight drifts with the gross return. run_rule and run_static add "trend_down": whether the
    trend filter was active in that month.
    """
    if ongoing_defensive is None:
        ongoing_defensive = defensive_ongoing_cost()
    data = pd.concat([equity, defensive, target], axis=1, keys=["e", "d", "w"]).dropna()
    e, d, w = data["e"].to_numpy(), data["d"].to_numpy(), data["w"].to_numpy()
    n = len(data)
    net, gross, ongoing, held, traded = np.empty(n), np.empty(n), np.empty(n), np.empty(n), np.zeros(n)

    current = None
    for i in range(n):
        wanted = float(w[i])
        if current is None:                            # the first purchase is not charged
            current = wanted
        elif abs(current - wanted) > band + 1e-12:
            traded[i] = 2 * abs(wanted - current)
            current = wanted
        g = current * e[i] + (1 - current) * d[i]
        gross[i], held[i] = g, current
        ongoing[i] = (current * ongoing_equity + (1 - current) * ongoing_defensive) / MONTHS_PER_YEAR
        net[i] = g - cost * traded[i] - ongoing[i]
        current = current * (1 + e[i]) / (1 + g)       # the weight drifts with prices

    return pd.DataFrame({"net": net, "gross": gross, "ongoing": ongoing, "equity_share": held, "target": w,
                         "traded": traded}, index=data.index)


def run_rule(returns: pd.DataFrame, *, base: float = 1.0, months: int = strategy.TREND_MONTHS,
             risk_off: float = strategy.RISK_OFF_FACTOR, band: float = strategy.TOLERANCE_BAND,
             cost_bps: float = strategy.COST_BPS, lag: int = 1) -> pd.DataFrame:
    """Simulate the trend-filter rule from SIMULATION_START to the end of the data."""
    index = returns.index[returns.index >= pd.Timestamp(strategy.SIMULATION_START)]
    level = equity_level(returns["equity"])
    target = target_equity_share(level, index, base, months, risk_off, lag)
    run = simulate(returns["equity"], defensive_return(returns), target, band, cost_bps / 1e4)
    run["trend_down"] = trend_is_down(level, months, lag).reindex(run.index)
    return run


def run_static(returns: pd.DataFrame, equity_share: float = strategy.STATIC_EQUITY_SHARE,
               band: float = strategy.TOLERANCE_BAND, cost_bps: float = strategy.COST_BPS) -> pd.DataFrame:
    """Simulate a fixed mix of equities and the defensive part with the same band and costs.

    With the strategy's average equity share this is the benchmark that holds as many equities as
    the strategy does on average, but never times them.
    """
    index = returns.index[returns.index >= pd.Timestamp(strategy.SIMULATION_START)]
    run = simulate(returns["equity"], defensive_return(returns), pd.Series(equity_share, index=index),
                   band, cost_bps / 1e4)
    run["trend_down"] = False
    return run


def window(data, first_month: str, last_month: str):
    """Rows whose month lies between first_month and last_month (written like "2006-10"), both included."""
    months = data.index.to_period("M")
    return data[(months >= pd.Period(first_month, "M")) & (months <= pd.Period(last_month, "M"))]


# --------------------------------------------------------------------------
# Performance measures
# --------------------------------------------------------------------------

def growth_of_one(returns: pd.Series | pd.DataFrame):
    """Cumulative value of 1 invested at the month-end before the first return (the series starts at exactly 1)."""
    wealth = (1 + returns).cumprod()
    wealth.loc[returns.index[0] - pd.offsets.MonthEnd(1)] = 1.0
    return wealth.sort_index()


def drawdown(returns: pd.Series | pd.DataFrame):
    """Loss from the highest month-end value reached so far (0 at a new high)."""
    wealth = growth_of_one(returns)
    return wealth / wealth.cummax() - 1


def performance(returns: pd.Series, rf: pd.Series) -> pd.Series:
    """Performance measures of one monthly return series.

    Sharpe ratio = annualised mean return above the risk-free rate / annualised volatility of the return.
    """
    r = returns.dropna()
    excess = r - rf.reindex(r.index).fillna(0)
    n = len(r)
    volatility = r.std() * np.sqrt(MONTHS_PER_YEAR)
    rolling_year = (1 + r).rolling(12).apply(np.prod, raw=True) - 1
    return pd.Series({
        "Average return": r.mean() * MONTHS_PER_YEAR,
        "Volatility": volatility,
        "Sharpe ratio": excess.mean() * MONTHS_PER_YEAR / volatility if volatility > 1e-12 else np.nan,
        "Compound growth": (1 + r).prod() ** (MONTHS_PER_YEAR / n) - 1,
        "Maximum drawdown": drawdown(r).min(),
        "Worst 12 months": rolling_year.min() if n >= 12 else np.nan,
        "Worst month": r.min(),
        "Final value of 1": (1 + r).prod(),
    })


def newey_west(y: np.ndarray, x: np.ndarray, lags: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """OLS of y on a constant and x, with Newey-West standard errors (Bartlett weights).

    Returns (coefficients, standard errors), each as [constant, slope].
    """
    X = np.column_stack([np.ones(len(x)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    n = len(y)
    Xe = X * e[:, None]
    S = Xe.T @ Xe / n
    for lag in range(1, lags + 1):
        G = Xe[lag:].T @ Xe[:-lag] / n
        S = S + (1 - lag / (lags + 1)) * (G + G.T)
    Q = np.linalg.inv(X.T @ X / n)
    V = Q @ S @ Q / n
    return b, np.sqrt(np.diag(V))


def relative(returns: pd.Series, benchmark: pd.Series, rf: pd.Series) -> pd.Series:
    """Measures of a strategy against a benchmark.

    Alpha and beta come from regressing the strategy's return above the risk-free rate on the
    benchmark's (alpha x 12, beta not annualised). The t-statistic of alpha uses Newey-West
    standard errors (4 lags).

    The information ratio is reported in both forms used in the course:
    "Information ratio"  annualised mean return above the benchmark / tracking error (as in the notebook)
    "Appraisal ratio"    alpha / annualised standard error of the regression (residuals, n - 2 degrees of freedom)
    """
    r = returns.dropna()
    b = benchmark.reindex(r.index)
    f = rf.reindex(r.index).fillna(0)
    x, y = (b - f).to_numpy(), (r - f).to_numpy()
    active = r - b
    tracking_error = active.std() * np.sqrt(MONTHS_PER_YEAR)
    if x.std() < 1e-12 or tracking_error < 1e-12:      # the benchmark against itself, or no variation
        return pd.Series({"Alpha": 0.0, "Beta": 1.0, "Tracking error": tracking_error, "Information ratio": np.nan,
                          "Appraisal ratio": np.nan, "Active return": active.mean() * MONTHS_PER_YEAR,
                          "Alpha t-statistic": np.nan, "Alpha p-value": np.nan})
    coefficients, errors = newey_west(y, x)
    t = coefficients[0] / errors[0]
    residual = y - coefficients[0] - coefficients[1] * x
    residual_risk = np.sqrt((residual ** 2).sum() / (len(y) - 2)) * np.sqrt(MONTHS_PER_YEAR)
    return pd.Series({
        "Alpha": coefficients[0] * MONTHS_PER_YEAR,
        "Beta": coefficients[1],
        "Tracking error": tracking_error,
        "Information ratio": active.mean() * MONTHS_PER_YEAR / tracking_error,
        "Appraisal ratio": coefficients[0] * MONTHS_PER_YEAR / residual_risk if residual_risk > 1e-12 else np.nan,
        "Active return": active.mean() * MONTHS_PER_YEAR,
        "Alpha t-statistic": t,
        "Alpha p-value": math.erfc(abs(t) / math.sqrt(2)),          # two-sided, normal distribution
    })


def risk_class(volatility: float) -> int:
    """Risk class 1 to 7 from yearly volatility, with the volatility bands of the EU risk indicator (SRRI)."""
    return 1 + int(np.searchsorted([0.005, 0.02, 0.05, 0.10, 0.15, 0.25], volatility, side="right"))


def period_return(returns: pd.Series | pd.DataFrame, first_month: str, last_month: str):
    """Compound return from the start of first_month to the end of last_month; None if not fully inside the sample."""
    months = returns.index.to_period("M")
    first, last = pd.Period(first_month, "M"), pd.Period(last_month, "M")
    if first < months[0] or last > months[-1]:
        return None
    return (1 + returns[(months >= first) & (months <= last)]).prod() - 1


def calendar_year_returns(returns: pd.Series | pd.DataFrame):
    """Compounded return of each calendar year. A year at the edge of the sample can be incomplete."""
    return (1 + returns).groupby(returns.index.year).prod() - 1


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


def block_statistics(returns: pd.DataFrame) -> pd.DataFrame:
    """Compound growth and volatility a year of each building block, and its correlation with equities.

    All three use every monthly return of `returns`, which is cut to the period wanted beforehand.
    """
    blocks = returns[list(strategy.BLOCKS)]
    return pd.DataFrame({
        "Compound growth": (1 + blocks).prod() ** (MONTHS_PER_YEAR / len(blocks)) - 1,
        "Volatility": blocks.std() * np.sqrt(MONTHS_PER_YEAR),
        "Correlation with equities": blocks.corrwith(blocks["equity"]),
    })


def drawdown_episode(returns: pd.Series) -> dict:
    """Peak, trough and recovery month of the largest drawdown (recovery None if not regained)."""
    wealth = growth_of_one(returns)
    losses = wealth / wealth.cummax() - 1
    trough = losses.idxmin()
    peak = wealth.loc[:trough].idxmax()
    after = wealth.loc[trough:]
    recovered = after[after >= wealth.loc[peak]]
    return {"peak": peak, "trough": trough, "depth": losses.min(),
            "recovery": recovered.index[0] if len(recovered) else None}


def longest_time_below_high(returns: pd.Series) -> int:
    """Longest run of consecutive month-ends below a previous high."""
    longest = current = 0
    for is_below in drawdown(returns) < -1e-12:
        current = current + 1 if is_below else 0
        longest = max(longest, current)
    return longest


# --------------------------------------------------------------------------
# One scenario: the rule, its benchmarks and everything the page shows
# --------------------------------------------------------------------------

def trading_summary(run: pd.DataFrame, without_costs: pd.DataFrame) -> dict:
    """Trades, turnover and cost of one simulated period.

    `without_costs` is the same simulation with a trading cost of zero; the trades are identical,
    so the difference in compound growth is what trading cost a year. The ongoing cost a year is
    the average monthly deduction x 12, at the weights actually held.
    """
    years = len(run) / MONTHS_PER_YEAR
    growth = lambda r: (1 + r).prod() ** (1 / years) - 1
    trades = run["traded"] > 0
    return {
        "trades": int(trades.sum()),
        "trades_per_year": trades.sum() / years,
        "turnover_per_year": run["traded"].sum() / years,          # bought plus sold, share of the portfolio
        "cost_per_year": growth(without_costs["net"]) - growth(run["net"]),
        "ongoing_cost_per_year": run["ongoing"].mean() * MONTHS_PER_YEAR,
        "average_equity_share": run["equity_share"].mean(),
        "lowest_equity_share": run["equity_share"].min(),
        "highest_equity_share": run["equity_share"].max(),
        "share_of_months_trend_down": run["trend_down"].mean(),
    }


def evaluate_scenario(returns: pd.DataFrame, *, base: float = 1.0, months: int = strategy.TREND_MONTHS,
                      risk_off: float = strategy.RISK_OFF_FACTOR, band: float = strategy.TOLERANCE_BAND,
                      cost_bps: float = strategy.COST_BPS, static_share: float = strategy.STATIC_EQUITY_SHARE,
                      first_month: str = strategy.FIRST_MONTH, last_month: str = strategy.LAST_MONTH) -> dict:
    """Run the rule for one set of assumptions and collect the results for the chosen period.

    base            base equity share (1.0 = 100%), the share held while the trend is up
    months          length of the trend filter in months
    risk_off        share of the base weight kept while the trend is down (0.5 = halved)
    band, cost_bps  tolerance band (0.05 = 5 percentage points) and trading cost in basis points
    static_share    equity share of the static benchmark mix
    """
    rule = dict(base=base, months=months, risk_off=risk_off, band=band)
    simulation = run_rule(returns, cost_bps=cost_bps, **rule)
    run = window(simulation, first_month, last_month)
    free = window(run_rule(returns, cost_bps=0, **rule), first_month, last_month)
    static = window(run_static(returns, static_share, band, cost_bps), first_month, last_month)
    if len(run) < 12:
        raise ValueError("The period needs at least 12 months.")
    rf = returns["risk_free"].reindex(run.index)
    matched_share = round(float(run["equity_share"].mean()), 2)      # the strategy's average equity share
    matched = window(run_static(returns, matched_share, band, cost_bps), first_month, last_month)
    series = {"strategy": run["net"], "static": static["net"], "market": market_return(returns).reindex(run.index),
              "matched": matched["net"]}
    return {
        "run": run, "static_run": static, "matched_run": matched, "series": pd.DataFrame(series), "rf": rf,
        "matched_share": matched_share,
        "metrics": {name: performance(r, rf) for name, r in series.items()},
        # relative[benchmark][portfolio]: every portfolio measured against each of the three benchmarks
        "relative": {bench: {name: relative(r, series[bench], rf) for name, r in series.items()}
                     for bench in ("static", "market", "matched")},
        "trading": trading_summary(run, free),
        "simulation": {"start": simulation.index[0], "trades": int((simulation["traded"] > 0).sum()),
                       "turnover_per_year": simulation["traded"].sum() / (len(simulation) / MONTHS_PER_YEAR)},
        "rf_average": MONTHS_PER_YEAR * rf.mean(),
    }


def life_stage_blocks(returns: pd.DataFrame, *, months: int = strategy.TREND_MONTHS,
                      risk_off: float = strategy.RISK_OFF_FACTOR, band: float = strategy.TOLERANCE_BAND,
                      cost_bps: float = strategy.COST_BPS, static_share: float = strategy.STATIC_EQUITY_SHARE,
                      glide_path: list[tuple[float, float]] | None = None) -> Blocks:
    """The return series the savings-plan calculations mix by age, over the prospectus sample.

    One series per point of the glide path (the rule run with that base equity share), plus
    100% equities and the static mix, all net of their ongoing costs.
    """
    path = strategy.GLIDE_PATH if glide_path is None else glide_path
    blocks, shares = {}, {}
    for _, base in path:
        key = block_name(base)
        if key in blocks:
            continue
        run = window(run_rule(returns, base=base, months=months, risk_off=risk_off, band=band, cost_bps=cost_bps),
                     strategy.FIRST_MONTH, strategy.LAST_MONTH)
        blocks[key], shares[key] = run["net"], float(run["equity_share"].mean())
    static = window(run_static(returns, static_share, band, cost_bps), strategy.FIRST_MONTH, strategy.LAST_MONTH)
    blocks["equity"], shares["equity"] = window(market_return(returns), strategy.FIRST_MONTH, strategy.LAST_MONTH), 1.0
    blocks["static"], shares["static"] = static["net"], static_share
    held = {**shares, "static": float(static["equity_share"].mean())}
    return Blocks(pd.DataFrame(blocks).dropna(), shares, ongoing_costs(shares), held, ongoing_costs(held))


class Blocks(NamedTuple):
    """Return series for the savings plan, with the equity share and yearly ongoing cost of each.

    The returns are already net of their ongoing costs. The costs here only set the target of the
    cautious assumption, which is a return net of costs too.
    shares / fees            the static mix counts with its target equity share (used by the simulation)
    held_shares / held_fees  the static mix counts with the share it held on average, a little above
                             the target because equities drift up inside the band (used by the crash test)
    """
    returns: pd.DataFrame
    shares: dict[str, float]
    fees: dict[str, float]
    held_shares: dict[str, float]
    held_fees: dict[str, float]


def ongoing_costs(shares: dict[str, float]) -> dict[str, float]:
    """Yearly ongoing cost of each series at its average equity share (see ongoing_cost)."""
    return {key: ongoing_cost(share) for key, share in shares.items()}


def breakeven_cost_bps(run: pd.DataFrame, comparison: pd.Series | pd.DataFrame,
                       upper_bps: float = 500.0) -> float | None:
    """Trading cost at which the strategy's final value falls to that of `comparison`.

    The trades do not depend on the cost, so the return at any cost is gross - ongoing - cost x traded.
    `comparison` is a return series that pays no trading costs (the market), or a simulated run with
    its own "gross", "ongoing" and "traded" columns (the static mix), which then pays the same cost
    per euro traded as the strategy.
    Returns None if the strategy is behind even without costs, infinity if it is ahead at `upper_bps`.
    """
    final = lambda frame, bps: (1 + frame["gross"] - frame["ongoing"] - bps / 1e4 * frame["traded"]).prod()
    if isinstance(comparison, pd.DataFrame):
        lead = lambda bps: final(run, bps) - final(comparison, bps)
    else:
        target = (1 + comparison).prod()
        lead = lambda bps: final(run, bps) - target
    if lead(0.0) <= 0:
        return None
    if lead(upper_bps) > 0:
        return np.inf
    low, high = 0.0, upper_bps
    for _ in range(50):                                # halve the interval until it is tiny
        middle = (low + high) / 2
        low, high = (middle, high) if lead(middle) > 0 else (low, middle)
    return (low + high) / 2


def two_halves(series: pd.DataFrame, rf: pd.Series) -> pd.DataFrame:
    """Key figures of every column of `series` in the first and in the second half of the sample."""
    middle = series.index[len(series) // 2]
    rows = {}
    for name, part in (("First half", series.loc[:middle]), ("Second half", series.loc[middle:].iloc[1:])):
        for column in series:
            stats = performance(part[column], rf)
            rows[(name, column)] = {"Compound growth": stats["Compound growth"], "Volatility": stats["Volatility"],
                                    "Sharpe ratio": stats["Sharpe ratio"],
                                    "Maximum drawdown": stats["Maximum drawdown"],
                                    "first": part.index[0], "last": part.index[-1]}
    return pd.DataFrame(rows).T


def block_name(base: float) -> str:
    """Name of the rule run with one base equity share, e.g. 'rule_90'."""
    return f"rule_{round(base * 100):d}"


def stress_table(series: pd.DataFrame, equity_share: pd.Series, periods: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Compound return of every column of `series` over each period, and the strategy's average equity share."""
    rows = {}
    for name, (first, last) in periods.items():
        values = period_return(series, first, last)
        if values is None:
            continue
        rows[name] = {**values.to_dict(), "equity_share": window(equity_share, first, last).mean(),
                      "months": len(window(series, first, last)), "first": first, "last": last}
    return pd.DataFrame(rows).T


def parameter_grid(returns: pd.DataFrame, *, base: float, band: float, cost_bps: float, months_list: list[int],
                   risk_off_list: list[float], first_month: str, last_month: str) -> pd.DataFrame:
    """Key figures of the rule for every combination of filter length and risk-off factor."""
    rows = {}
    for months in months_list:
        for risk_off in risk_off_list:
            run = window(run_rule(returns, base=base, months=months, risk_off=risk_off, band=band, cost_bps=cost_bps),
                         first_month, last_month)
            rf = returns["risk_free"].reindex(run.index)
            stats = performance(run["net"], rf)
            rows[(months, risk_off)] = {"Compound growth": stats["Compound growth"], "Volatility": stats["Volatility"],
                                        "Sharpe ratio": stats["Sharpe ratio"],
                                        "Maximum drawdown": stats["Maximum drawdown"],
                                        "Trades": int((run["traded"] > 0).sum()),
                                        "Average equity share": run["equity_share"].mean()}
    grid = pd.DataFrame(rows).T
    grid.index.names = ["months", "risk_off"]
    return grid


def variation(returns: pd.DataFrame, name: str, values: list, *, first_month: str, last_month: str,
              **rule) -> pd.DataFrame:
    """Key figures of the rule when one setting (`name`: cost_bps, lag, band, ...) takes each of `values`."""
    rows = {}
    for value in values:
        run = window(run_rule(returns, **{**rule, name: value}), first_month, last_month)
        rf = returns["risk_free"].reindex(run.index)
        stats = performance(run["net"], rf)
        rows[value] = {"Compound growth": stats["Compound growth"], "Volatility": stats["Volatility"],
                       "Sharpe ratio": stats["Sharpe ratio"], "Maximum drawdown": stats["Maximum drawdown"],
                       "Trades": int((run["traded"] > 0).sum()), "Turnover": run["traded"].sum() / (len(run) / 12)}
    return pd.DataFrame(rows).T
