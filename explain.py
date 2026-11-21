"""Plain-English sentences that explain the numbers. No calculations happen here.

Every number shown is rounded first, and comparisons use the rounded values,
so a sentence never contradicts the figures printed next to it.
"""

from __future__ import annotations

import math

MINUS = "−"


# --------------------------------------------------------------------------
# Number formats
# --------------------------------------------------------------------------

def percent(value: float, digits: int = 1, sign: bool = False) -> str:
    """0.1886 -> '18.9%'; with sign=True '+18.9%'. Uses a typographic minus."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    text = f"{value:+.{digits}%}" if sign else f"{value:.{digits}%}"
    return text.replace("-", MINUS)


def number(value: float, digits: int = 2, sign: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    text = f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"
    return text.replace("-", MINUS)


def points(difference: float, digits: int = 1) -> str:
    """Difference of two percentages in percentage points: 0.047 -> '+4.7 pp'."""
    return f"{100 * difference:+.{digits}f} pp".replace("-", MINUS)


def money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def rounded_difference(a: float, b: float, digits: int) -> float:
    """a - b computed from the values as displayed with `digits` decimals."""
    return round(round(a, digits) - round(b, digits), digits)


def compare(difference: float, more: str, less: str, same: str) -> str:
    if difference > 0:
        return more
    if difference < 0:
        return less
    return same


# --------------------------------------------------------------------------
# The one-sentence answer at the top of the page
# --------------------------------------------------------------------------

def verdict(strategy: dict, benchmark: dict) -> tuple[str, str]:
    """Headline and follow-up sentence comparing the strategy with its benchmark.

    `strategy` and `benchmark` are performance_metrics() results.
    """
    ret = rounded_difference(strategy["Annualized average return"], benchmark["Annualized average return"], 3)
    risk = rounded_difference(strategy["Annualized volatility"], benchmark["Annualized volatility"], 3)
    sharpe = rounded_difference(strategy["Sharpe ratio"], benchmark["Sharpe ratio"], 2)

    first = compare(ret, "More return than the benchmark", "Less return than the benchmark",
                    "The same return as the benchmark")
    second = compare(risk, "with more risk", "with less risk", "with the same risk")
    if abs(sharpe) <= 0.05:
        per_risk = "Per unit of risk it earned about the same"
    else:
        per_risk = "Per unit of risk it earned " + compare(sharpe, "more", "less", "the same")
    detail = (f"{per_risk}: Sharpe ratio {number(strategy['Sharpe ratio'])} against "
              f"{number(benchmark['Sharpe ratio'])}.")
    return f"{first}, {second}.", detail


# --------------------------------------------------------------------------
# What each measure means for an investor
# --------------------------------------------------------------------------

def interpretations(m: dict, b: dict, errors: dict, trading: dict, *, years: float,
                    rf_average: float, cost_bps: float, worst_month: str, months_below: int
                    ) -> list[tuple[str, str]]:
    """One sentence per measure, filled with the current numbers.

    m, b      performance_metrics() of the strategy and of the benchmark
    errors    standard_errors() of the strategy
    trading   trading_summary() of the strategy
    """
    active = m["Annualized average return"] - b["Annualized average return"]
    alpha, alpha_error = m["Alpha (annualized)"], errors["Alpha (annualized)"]
    alpha_is_clear = abs(alpha) > 2 * alpha_error
    sharpe_gap = rounded_difference(m["Sharpe ratio"], b["Sharpe ratio"], 2)
    beta = m["Beta"]

    return [
        ("Average return",
         f"In an average year the strategy returned {percent(m['Annualized average return'])} after costs, "
         f"{points(active)} {compare(active, 'above', 'below', 'level with')} the benchmark's "
         f"{percent(b['Annualized average return'])}. Because losses weigh more than gains when returns "
         f"compound, the money actually grew by {percent(m['Compound growth per year'])} a year."),
        ("Volatility",
         f"Yearly returns typically landed within about {percent(m['Annualized volatility'])} either side of "
         f"that average, against {percent(b['Annualized volatility'])} for the benchmark, so the ride was "
         f"{compare(rounded_difference(m['Annualized volatility'], b['Annualized volatility'], 3), 'rougher', 'smoother', 'just as bumpy')}. "
         "It is a typical swing in both directions, not the largest possible loss."),
        ("Sharpe ratio",
         f"For each unit of volatility the strategy earned {number(m['Sharpe ratio'])} units of return above "
         f"the risk-free rate ({percent(rf_average)} a year on average), against {number(b['Sharpe ratio'])} "
         f"for the benchmark. With {years:.0f} years of data the Sharpe ratio is uncertain by about "
         f"±{number(errors['Sharpe ratio'])}, so "
         + ("the gap is too small to tell apart from chance." if abs(sharpe_gap) < errors["Sharpe ratio"]
            else "the gap is large compared with that uncertainty.")),
        ("Beta",
         f"When the benchmark moved by 1%, the strategy moved by about {number(beta)}% in the same direction "
         f"on average, so it carried {compare(round(beta, 2) - 1, 'more', 'less', 'as much')} market risk than "
         "the benchmark. Beta is an average sensitivity, not a measure of total risk."),
        ("Alpha",
         f"After allowing for that market exposure, the strategy returned {percent(abs(alpha))} a year "
         f"{compare(round(alpha, 3), 'more', 'less', 'more or less')} than a mix of benchmark and cash with "
         "the same beta. "
         f"The estimate is uncertain by about ±{percent(alpha_error)} (one standard error), so it "
         + ("is clearly different from zero." if alpha_is_clear
            else "cannot be told apart from zero: it is no evidence of skill.")),
        ("Information ratio",
         f"The strategy {compare(active, 'beat', 'lagged', 'matched')} the benchmark by "
         f"{points(abs(active)).lstrip('+')} a year while deviating from it by {percent(m['Tracking error (annualized)'])} a year (tracking error): "
         f"an information ratio of {number(m['Information ratio'])}. "
         + (f"With a beta of {number(beta)}, part of this comes from extra market exposure rather than skill."
            if abs(beta - 1) > 0.1 else "")),
        ("Maximum drawdown",
         f"At its worst, at the end of {worst_month}, the investment stood {percent(abs(m['Maximum drawdown']))} "
         f"below its previous high (benchmark: {percent(abs(b['Maximum drawdown']))}). The longest spell below "
         f"a previous high lasted {months_below} months. Losses within a month were larger than month-end "
         "values show."),
        ("Turnover and costs",
         f"To stay with the rule, about {percent(trading['turnover_per_year'], 0)} of the portfolio was sold "
         f"and replaced each year, which cost {percent(trading['cost_per_year'], 2)} of return a year at "
         f"{cost_bps:g} bps per amount traded. Fund fees and taxes are not included."),
    ]


def return_split(m: dict, b: dict, rf_average: float) -> str:
    """Average return = risk-free rate + beta x benchmark excess return + alpha (exact, per year)."""
    bench_excess = b["Annualized average return"] - rf_average
    market_part = m["Beta"] * bench_excess
    return (f"Of the strategy's {percent(m['Annualized average return'])} average return a year, "
            f"**{percent(rf_average)}** is the risk-free rate, **{percent(market_part)}** comes from market "
            f"exposure (beta {number(m['Beta'])} × the benchmark's {percent(bench_excess)} return above "
            f"the risk-free rate) and **{percent(m['Alpha (annualized)'], sign=True)}** is alpha.")
