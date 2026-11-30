"""Savings plan: what regular contributions may grow to, and what they may pay out in retirement.

The target client saves every month for decades, so the 20 years of history
are extended in two ways, both taken from the group's notebook:

- Historical run: the last 20 years replayed as a savings plan.
- Simulation: 12-month blocks of the historical monthly returns are drawn at
  random and joined into long paths (block bootstrap). Every variant sees the
  same draws. The returns are used either as they were ("historical") or
  shifted so that their compound growth equals a cautious expectation
  ("cautious": long bond yield, plus a risk premium for equities).

With the glide path, the return of a month is a mix of the rule run with the
base equity shares of the neighbouring glide-path points, weighted by age.
Contributions are fixed in euros; wealth and pensions are stated in today's
purchasing power. Fund costs are deducted, taxes are not.

This module has no Streamlit code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import strategy
from backtest import block_name

LIFECYCLE, CONSTANT, EQUITY, STATIC = "lifecycle", "constant", "equity", "static"
VARIANTS = {                          # key: name on the page
    LIFECYCLE: "Strategy with glide path",
    CONSTANT: "Strategy without glide path",
    STATIC: "Static 75/25 mix",
    EQUITY: "100% MSCI World",
}
CRASH_FIRST, CRASH_LAST = "2007-10", "2009-03"      # the 18 months of the financial crisis used as a stress


# --------------------------------------------------------------------------
# Contributions and the mix by age
# --------------------------------------------------------------------------

def contributions(n_months: int, start_age: float, schedule: list[tuple[float, float]]) -> np.ndarray:
    """Monthly contributions for n_months from start_age; schedule = [(from age, euros per month), ...]."""
    ages = start_age + np.arange(n_months) / 12.0
    paid = np.full(n_months, float(sorted(schedule)[0][1]))
    for from_age, amount in sorted(schedule):
        paid[ages >= from_age - 1e-9] = amount
    return paid


def stepped_contributions(n_months: int, first: float, step: float, step_years: float) -> np.ndarray:
    """Monthly contributions that start at `first` and rise by `step` euros every `step_years` years."""
    return first + step * (np.arange(n_months) // max(int(step_years * 12), 1))


def block_weights(age: float, variant: str, glide_path: list[tuple[float, float]]) -> dict[str, float]:
    """Weights of the return series held at a given age.

    With the glide path the weights move linearly from one glide-path point to the next;
    the other variants hold one series at every age.
    """
    names = [block_name(base) for _, base in glide_path]
    if variant == CONSTANT:
        return {names[0]: 1.0}
    if variant != LIFECYCLE:
        return {variant: 1.0}
    if age <= glide_path[0][0]:
        return {names[0]: 1.0}
    for i in range(len(glide_path) - 1):
        age0, age1 = glide_path[i][0], glide_path[i + 1][0]
        if age0 <= age <= age1:
            share = (age - age0) / (age1 - age0)
            weights = {names[i]: 1 - share}
            weights[names[i + 1]] = weights.get(names[i + 1], 0.0) + share
            return weights
    return {names[-1]: 1.0}


def weight_matrix(columns: list[str], variant: str, n_months: int, start_age: float,
                  glide_path: list[tuple[float, float]]) -> np.ndarray:
    """One row per month, one column per return series: the weights held in that month."""
    weights = np.zeros((n_months, len(columns)))
    for t in range(n_months):
        for name, value in block_weights(start_age + t / 12.0, variant, glide_path).items():
            weights[t, columns.index(name)] = value
    return weights


# --------------------------------------------------------------------------
# Return assumptions
# --------------------------------------------------------------------------

def shift_to_growth(returns: np.ndarray, target: float) -> np.ndarray:
    """Shift every monthly return by the same amount so that the compound growth a year equals `target`."""
    r = np.asarray(returns)
    gap = lambda shift: np.prod(1 + r - shift) ** (12 / len(r)) - 1 - target
    return r - brentq(gap, -0.02, 0.05)


def expected_returns(shares: dict[str, float], bond_return: float, risk_premium: float,
                     gold_return: float = strategy.GOLD_RETURN) -> dict[str, float]:
    """Cautious expected return a year of each series, before fund costs.

    Equities are expected to earn the long bond yield plus the risk premium, the defensive part
    90% bonds and 10% gold. A series is weighted with its average equity share in the backtest,
    so the trend filter gets no extra return for its timing. (Its smaller losses stay in the
    simulated paths, because calibrate() keeps the ups and downs of history.)
    """
    defensive = 0.9 * bond_return + 0.1 * gold_return
    equity = bond_return + risk_premium
    return {name: share * equity + (1 - share) * defensive for name, share in shares.items()}


def calibrate(blocks: pd.DataFrame, shares: dict[str, float], fees: dict[str, float], kind: str,
              bond_return: float, risk_premium: float = strategy.EQUITY_RISK_PREMIUM) -> np.ndarray:
    """Monthly returns after fund costs, one column per series of `blocks`.

    kind "historical": the returns as they were, less the monthly fund cost.
    kind "cautious":   the returns shifted to the cautious expectation less the fund cost;
                       the ups and downs stay those of history.
    """
    expected = expected_returns(shares, bond_return, risk_premium)
    columns = []
    for name in blocks:
        raw = blocks[name].to_numpy()
        if kind == "historical":
            columns.append(raw - fees[name] / 12)
        else:
            columns.append(shift_to_growth(raw, expected[name] - fees[name]))
    return np.column_stack(columns)


def draw_months(n_months: int, n_history: int, n_paths: int, seed: int,
                block: int = strategy.PLAN_BLOCK) -> np.ndarray:
    """Random paths of month numbers: consecutive blocks of `block` months drawn from the history."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_months / block))
    starts = rng.integers(0, n_history - block + 1, size=(n_paths, n_blocks))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_paths, -1)[:, :n_months]


def path_returns(calibrated: np.ndarray, draws: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return of every path and month: the drawn months of each series, mixed with the weights by age."""
    result = np.zeros(draws.shape)
    for k in range(calibrated.shape[1]):
        if weights[:, k].any():
            result += calibrated[draws, k] * weights[None, :, k]
    return result


# --------------------------------------------------------------------------
# Simulation of saving and withdrawing
# --------------------------------------------------------------------------

def simulate_plan(blocks: pd.DataFrame, shares: dict[str, float], fees: dict[str, float], *, paid: np.ndarray,
                  variant: str = LIFECYCLE, kind: str = "cautious", bond_return: float,
                  risk_premium: float = strategy.EQUITY_RISK_PREMIUM, inflation: float = strategy.INFLATION,
                  start_age: float = strategy.PLAN_START_AGE, retirement_age: float = strategy.RETIREMENT_AGE,
                  end_age: float = strategy.END_AGE, start_capital: float = 0.0,
                  n_paths: int = strategy.PLAN_PATHS, seed: int = strategy.PLAN_SEED,
                  safety: float = strategy.SAFETY_LEVEL,
                  glide_path: list[tuple[float, float]] | None = None) -> dict:
    """Simulate the saving years and the withdrawal years for one variant.

    paid        monthly contributions in euros, one value per month of saving (not raised with inflation)
    variant     "lifecycle", "constant" (the rule without glide path), "equity" or "static"
    kind        "cautious" or "historical" return assumption
    safety      the starting withdrawal has to last until end_age in this share of paths (in percent);
                the withdrawal is paid monthly and raised with inflation once a year

    Wealth and pensions are in today's purchasing power ("real"). Returns the key figures and, per month
    of saving, the 10th, 50th and 90th percentile of real wealth across paths.

    "lowest_ratio_low" is the lowest month-end value of the portfolio divided by the money paid in up to
    that month, both in euros of the date; of these lowest points, one per path, it is the 10th percentile.
    A value of 0.82 says: in 1 of 10 paths the portfolio stood at some point 18% or more below the money paid in.
    """
    path = strategy.GLIDE_PATH if glide_path is None else glide_path
    columns = list(blocks.columns)
    n_saving, n_retired = int((retirement_age - start_age) * 12), int((end_age - retirement_age) * 12)
    if len(paid) != n_saving:
        raise ValueError("One contribution per month of saving is needed.")
    calibrated = calibrate(blocks, shares, fees, kind, bond_return, risk_premium)
    saving = path_returns(calibrated, draw_months(n_saving, len(blocks), n_paths, seed),
                          weight_matrix(columns, variant, n_saving, start_age, path))
    retired = path_returns(calibrated, draw_months(n_retired, len(blocks), n_paths, seed + 1),
                           weight_matrix(columns, variant, n_retired, retirement_age, path))

    wealth = np.full(n_paths, float(start_capital))
    bands = np.empty((n_saving, 3))
    paid_so_far = start_capital + np.cumsum(paid)      # euros of each date, as the saver sees them on a statement
    lowest = np.full(n_paths, np.inf)                  # lowest value of the portfolio against the money paid in so far
    for t in range(n_saving):
        wealth = (wealth + paid[t]) * (1 + saving[:, t])
        bands[t] = np.percentile(wealth, [10, 50, 90]) * (1 + inflation) ** (-(t + 1) / 12)
        if paid_so_far[t] > 0:
            lowest = np.minimum(lowest, wealth / paid_so_far[t])
    real_wealth = wealth * (1 + inflation) ** (-n_saving / 12)
    paid_real = np.cumsum(paid * (1 + inflation) ** (-np.arange(n_saving) / 12))
    paid_real_total = start_capital + np.sum(paid * (1 + inflation) ** (-np.arange(n_saving) / 12))

    # Withdrawal: the highest starting rate that the capital carries to the end age in `safety` % of paths
    growth = np.cumprod(1 + retired, axis=1)
    needed = np.zeros(n_paths)
    history = np.zeros(retired.shape)
    for t in range(n_retired):
        needed = (needed + (1 + inflation) ** (t // 12) / 12.0) * (1 + retired[:, t])
        history[:, t] = needed
    safe_rate = np.percentile((growth / history).min(axis=1), 100 - safety) if n_retired else np.nan

    median, low, high = np.median(real_wealth), np.percentile(real_wealth, 10), np.percentile(real_wealth, 90)
    return {
        "paid_in": paid.sum() + start_capital,
        "wealth_median": median, "wealth_low": low, "wealth_high": high,
        "wealth_median_nominal": np.median(wealth),
        "probability_below_paid_in": float((real_wealth < paid_real_total).mean()),
        "lowest_ratio_low": float(np.percentile(lowest, 10)) if paid_so_far[-1] > 0 else np.nan,
        "safe_rate": safe_rate,
        "pension_median": median * safe_rate / 12, "pension_low": low * safe_rate / 12,
        "ages": start_age + np.arange(1, n_saving + 1) / 12,
        "bands": bands,                                 # real wealth: 10th, 50th, 90th percentile per month
        "paid_real_path": start_capital + paid_real,
    }


# --------------------------------------------------------------------------
# The last 20 years as a savings plan
# --------------------------------------------------------------------------

def historical_plan(blocks: pd.DataFrame, fees: dict[str, float], *, paid: np.ndarray, variant: str = LIFECYCLE,
                    start_age: float = strategy.PLAN_START_AGE, start_capital: float = 0.0,
                    inflation: float = strategy.INFLATION,
                    glide_path: list[tuple[float, float]] | None = None) -> dict:
    """Replay the last len(paid) months of history as a savings plan, after fund costs.

    The contribution is paid at the start of each month and earns that month's return.
    """
    path = strategy.GLIDE_PATH if glide_path is None else glide_path
    n = len(paid)
    history = blocks.iloc[-n:]
    weights = weight_matrix(list(blocks.columns), variant, n, start_age, path)
    monthly_fee = np.array([fees[name] / 12 for name in blocks.columns])
    returns = ((history.to_numpy() - monthly_fee[None, :]) * weights).sum(axis=1)

    value, values = float(start_capital), np.zeros(n)
    for t in range(n):
        value = (value + paid[t]) * (1 + returns[t])
        values[t] = value
    paid_in = start_capital + np.cumsum(paid)
    after_first_year = paid_in[12:] > 0                # compare only once money has been paid in
    gap = lambda x: start_capital * (1 + x) ** n + sum(paid[t] * (1 + x) ** (n - t) for t in range(n)) - value
    return {
        "index": history.index, "value": values, "paid_in": paid_in,
        "end_value": value, "end_value_real": value / (1 + inflation) ** (n / 12),
        "multiple": value / paid_in[-1],
        "money_weighted_return": (1 + brentq(gap, -0.05, 0.1)) ** 12 - 1,
        "lowest_ratio": (float((values[12:][after_first_year] / paid_in[12:][after_first_year]).min())
                         if after_first_year.any() else np.nan),
    }


# --------------------------------------------------------------------------
# A crash at a chosen age
# --------------------------------------------------------------------------

def crash_scenario(blocks: pd.DataFrame, shares: dict[str, float], fees: dict[str, float], *, paid: np.ndarray,
                   crash_age: float, variant: str = LIFECYCLE, bond_return: float,
                   risk_premium: float = strategy.EQUITY_RISK_PREMIUM, inflation: float = strategy.INFLATION,
                   start_age: float = strategy.PLAN_START_AGE, start_capital: float = 0.0,
                   glide_path: list[tuple[float, float]] | None = None) -> dict:
    """Wealth at the end of saving with and without a crash like 2007-09 that starts at `crash_age`.

    Outside the crash every month earns the cautious expected return; during the crash
    (18 months) the portfolio earns what it earned from October 2007 to March 2009.
    Deterministic: one path without the crash and one with it, in today's purchasing power.
    """
    path = strategy.GLIDE_PATH if glide_path is None else glide_path
    columns = list(blocks.columns)
    n = len(paid)
    weights = weight_matrix(columns, variant, n, start_age, path)
    cautious = calibrate(blocks, shares, fees, "cautious", bond_return, risk_premium)
    historical = pd.DataFrame(calibrate(blocks, shares, fees, "historical", bond_return, risk_premium),
                              index=blocks.index, columns=columns)
    crash = historical.loc[CRASH_FIRST:CRASH_LAST].to_numpy()
    calm = weights @ cautious.mean(axis=0)
    stressed = calm.copy()
    first = int(round((crash_age - start_age) * 12))
    length = max(0, min(len(crash), n - first))
    stressed[first:first + length] = (weights[first:first + length] * crash[:length]).sum(axis=1)

    deflate = (1 + inflation) ** (-np.arange(1, n + 1) / 12)
    result = {"ages": start_age + np.arange(1, n + 1) / 12, "crash_months": length}
    for name, returns in (("calm", calm), ("crash", stressed)):
        value, values = float(start_capital), np.zeros(n)
        for t in range(n):
            value = (value + paid[t]) * (1 + returns[t])
            values[t] = value
        result[name] = values * deflate
    result["wealth_calm"], result["wealth_crash"] = result["calm"][-1], result["crash"][-1]
    result["change"] = result["wealth_crash"] / result["wealth_calm"] - 1      # negative: the crash costs wealth
    return result
