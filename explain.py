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

def percent(value: float, digits: int = 2, sign: bool = False) -> str:
    """0.18862 -> '18.86%'; with sign=True '+18.86%'. Uses a typographic minus."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    text = f"{value:+.{digits}%}" if sign else f"{value:.{digits}%}"
    return text.replace("-", MINUS)


def number(value: float, digits: int = 2, sign: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    text = f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"
    return text.replace("-", MINUS)


def points(difference: float, digits: int = 2) -> str:
    """Difference of two percentages in percentage points: 0.0465 -> '+4.65 pp'."""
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
    ret = rounded_difference(strategy["Annualized average return"], benchmark["Annualized average return"], 4)
    risk = rounded_difference(strategy["Annualized volatility"], benchmark["Annualized volatility"], 4)
    sharpe = rounded_difference(strategy["Sharpe ratio"], benchmark["Sharpe ratio"], 2)

    first = compare(ret, "More return than the benchmark", "Less return than the benchmark",
                    "The same return as the benchmark")
    second = compare(risk, "with more risk", "with less risk", "with the same risk")
    per_risk = compare(sharpe, "more", "less", "the same")
    detail = (f"Per unit of risk it earned {per_risk}: Sharpe ratio {number(strategy['Sharpe ratio'])} "
              f"vs {number(benchmark['Sharpe ratio'])}.")
    return f"{first}, {second}.", detail


# --------------------------------------------------------------------------
# What each measure means for an investor
# --------------------------------------------------------------------------

def _average_return(m: dict, b: dict, active: float) -> str:
    text = f"In an average year the strategy returned {percent(m['Annualized average return'])} after costs"
    if active == 0:
        text += f", the same as the benchmark."
    else:
        text += (f", {points(abs(active)).lstrip('+')} {compare(active, 'above', 'below', '')} the "
                 f"benchmark's {percent(b['Annualized average return'])}.")
    compound = m["Compound growth per year"]
    if round(compound, 4) < round(m["Annualized average return"], 4):
        text += (f" Because losses weigh more than gains when returns compound, the money actually grew "
                 f"by {percent(compound)} a year.")
    else:
        text += f" Compounded, the money grew by {percent(compound)} a year."
    return text


def _beta(beta: float) -> str:
    rounded = round(beta, 2)
    if rounded < 0:
        return (f"When the benchmark rose by 1%, the strategy moved by about {number(abs(beta))}% in the "
                "opposite direction on average: it partly offset market moves. Beta is an average "
                "sensitivity, not a measure of total risk.")
    risk = compare(rounded - 1, "more market risk than", "less market risk than", "as much market risk as")
    return (f"When the benchmark moved by 1%, the strategy moved by about {number(beta)}% in the same "
            f"direction on average, so it carried {risk} the benchmark. Beta is an average sensitivity, "
            "not a measure of total risk.")


def _alpha(alpha: float, alpha_error: float) -> str:
    rounded = round(alpha, 4)
    if rounded == 0:
        text = "After allowing for that market exposure, nothing was left over: alpha is about zero."
    else:
        text = (f"After allowing for that market exposure, the strategy returned {percent(abs(alpha))} a year "
                f"{compare(rounded, 'more', 'less', '')} than a mix of benchmark and cash with the same beta.")
    clear = abs(alpha) > 2 * alpha_error
    return (text + f" The estimate is uncertain by about ± {100 * alpha_error:.2f} pp (one standard error), so it "
            + ("is clearly different from zero." if clear
               else "cannot be told apart from zero: it is no evidence of skill."))


def _information_ratio(m: dict, b: dict, active: float, rf_average: float) -> str:
    te = percent(m["Tracking error (annualized)"])
    if active == 0:
        text = f"The strategy matched the benchmark's average return while deviating from it by {te} a year"
    else:
        text = (f"The strategy {compare(active, 'beat', 'lagged', '')} the benchmark by "
                f"{points(abs(active)).lstrip('+')} a year while deviating from it by {te} a year")
    text += f" (tracking error): an information ratio of {number(m['Information ratio'])}."
    market_rose = b["Annualized average return"] > rf_average
    if m["Beta"] > 1.1 and active > 0 and market_rose:
        text += (f" With a beta of {number(m['Beta'])} in a rising market, part of this lead comes from "
                 "extra market exposure rather than skill; alpha shows what is left.")
    elif m["Beta"] < 0.9 and active < 0 and market_rose:
        text += (f" With a beta of {number(m['Beta'])} in a rising market, part of this gap comes from "
                 "lower market exposure; alpha shows what is left.")
    return text


def _sharpe(m: dict, b: dict, errors: dict, years: float, rf_average: float) -> str:
    gap = rounded_difference(m["Sharpe ratio"], b["Sharpe ratio"], 2)
    error = errors["Sharpe ratio"]
    text = (f"For each unit of volatility the strategy earned {number(m['Sharpe ratio'])} units of return above "
            f"the risk-free rate ({percent(rf_average)} a year on average), against {number(b['Sharpe ratio'])} "
            f"for the benchmark. With {years:.0f} years of data a Sharpe ratio is uncertain by about "
            f"±{number(error)}, so ")
    if abs(gap) < 2 * error:
        return text + "a gap of this size can easily be chance."
    return text + "the gap is large compared with that uncertainty."


def _costs(trading: dict, cost_bps: float, trades_reason: str | None, fee_percent: float) -> str:
    fee = (f" The fund fee of {fee_percent:.2f}% a year was charged on top. Taxes are not included."
           if fee_percent > 0 else " No fund fee is set; taxes are not included.")
    if trading["trades"] == 0:
        because = f" because {trades_reason}" if trades_reason else ""
        return f"There were no rebalancing trades{because}, so trading costs played no role." + fee
    text = (f"To stay with the rule, about {percent(trading['turnover_per_year'], 0)} of the portfolio was "
            "sold and replaced each year")
    if cost_bps == 0:
        return text + ". With trading costs set to 0 bps, none of the return was lost to them." + fee
    return (text + f", which cost {percent(trading['cost_per_year'], 2)} of return a year at {cost_bps:g} bps "
            "per amount traded." + fee)


def interpretations(m: dict, b: dict, errors: dict, trading: dict, *, years: float,
                    rf_average: float, cost_bps: float, worst_month: str, months_below: int,
                    trades_reason: str | None = None, fee_percent: float = 0.0) -> list[tuple[str, str]]:
    """One sentence per measure, filled with the current numbers.

    m, b           performance_metrics() of the strategy and of the benchmark
    errors         standard_errors() of the strategy
    trading        trading_summary() of the strategy
    trades_reason  why there were no trades, if there were none
    """
    active = rounded_difference(m["Annualized average return"], b["Annualized average return"], 4)
    vol_gap = rounded_difference(m["Annualized volatility"], b["Annualized volatility"], 4)
    return [
        ("Average return", _average_return(m, b, active)),
        ("Volatility",
         f"Yearly returns typically landed within about {percent(m['Annualized volatility'])} either side of "
         f"that average, against {percent(b['Annualized volatility'])} for the benchmark, so the ride was "
         f"{compare(vol_gap, 'rougher', 'smoother', 'just as bumpy')}. It is a typical swing in both "
         "directions, not the largest possible loss."),
        ("Sharpe ratio", _sharpe(m, b, errors, years, rf_average)),
        ("Beta", _beta(m["Beta"])),
        ("Alpha", _alpha(m["Alpha (annualized)"], errors["Alpha (annualized)"])),
        ("Information ratio", _information_ratio(m, b, active, rf_average)),
        ("Maximum drawdown",
         f"At its worst, at the end of {worst_month}, the investment stood {percent(abs(m['Maximum drawdown']))} "
         f"below its previous high (benchmark: {percent(abs(b['Maximum drawdown']))}). The longest spell below "
         f"a previous high lasted {months_below} months. Losses within a month were larger than month-end "
         "values show."),
        ("Turnover and costs", _costs(trading, cost_bps, trades_reason, fee_percent)),
    ]


def return_split(m: dict, b: dict, rf_average: float) -> str:
    """Average return = risk-free rate + beta x benchmark excess return + alpha (exact, per year)."""
    bench_excess = b["Annualized average return"] - rf_average
    market_part = m["Beta"] * bench_excess
    return (f"Of the strategy's {percent(m['Annualized average return'])} average return a year, "
            f"**{percent(rf_average)}** is the risk-free rate, **{percent(market_part)}** comes from market "
            f"exposure (beta {number(m['Beta'])} × the benchmark's {percent(bench_excess)} return above "
            f"the risk-free rate) and **{percent(m['Alpha (annualized)'], sign=True)}** is alpha.")


# --------------------------------------------------------------------------
# Money sentences and the short notes in the measures table
# --------------------------------------------------------------------------

def money_sentences(*, initial: float, monthly: float, currency: str, start: str, end: str,
                    strategy_value: float, benchmark_value: float, paid_in: float,
                    strategy_growth: float, benchmark_growth: float, benchmark_name: str) -> tuple[str, str]:
    """Two sentences: what the investment became, and what the same money became in the benchmark."""
    grew = lambda value, paid: "grew to" if value >= paid else "fell to"
    if monthly == 0:
        first = (f"{initial:,.0f} {currency} invested in {start} {grew(strategy_value, paid_in)} "
                 f"<b>{strategy_value:,.0f} {currency}</b> by {end} (compound growth {percent(strategy_growth)} a year).")
        second = (f"{benchmark_name} {grew(benchmark_value, paid_in)} {benchmark_value:,.0f} {currency} "
                  f"({percent(benchmark_growth)} a year).")
    else:
        first = (f"{initial:,.0f} {currency} plus {monthly:,.0f} {currency} a month ({paid_in:,.0f} {currency} paid in) "
                 f"{grew(strategy_value, paid_in)} <b>{strategy_value:,.0f} {currency}</b> by {end}.")
        second = (f"The same plan in {benchmark_name} {grew(benchmark_value, paid_in)} "
                  f"{benchmark_value:,.0f} {currency}.")
    return first, second


def measure_notes(m: dict, episode: dict) -> dict:
    """One short line per measure for the 'What it means' column."""
    trough = f"{episode['trough']:%b %Y}"
    return {
        "Average return p.a.": "The average monthly return, times 12.",
        "Volatility p.a.": "How much monthly returns swing around their average, annualized.",
        "Sharpe ratio": "Return above the risk-free rate per unit of volatility.",
        "Alpha p.a.": "Return not explained by the benchmark's moves; ± one standard error.",
        "Information ratio": "Return above the benchmark per unit of tracking error.",
        "Beta": f"Moved {number(m['Beta'])}% on average for each 1% move of the benchmark.",
        "Tracking error p.a.": "How far monthly returns stray from the benchmark's, annualized.",
        "Maximum drawdown": f"Largest fall from a previous high, reached in {trough}.",
        "Compound growth p.a.": f"The yearly rate that turns 1 into {number(m['Final value of 1 invested'])} over the period.",
    }
