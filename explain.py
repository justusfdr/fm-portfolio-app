"""Plain-English sentences that explain the numbers. No calculations happen here.

A difference between two figures is calculated from the unrounded values and
rounded once, as in the notebook. Words such as "more", "less" and "the same"
follow that rounded difference, or the two rounded figures when both are
printed in the sentence, so the wording never contradicts the numbers in it.
"""

from __future__ import annotations

import math

import pandas as pd

import backtest as bt
import strategy

MINUS = "−"
ABOUT_THE_SAME = 0.0025               # differences below a quarter of a percentage point read as "about the same"
SIGNIFICANT = 0.05                    # two-sided p-value below which an alpha would pass a single test


# --------------------------------------------------------------------------
# Number formats
# --------------------------------------------------------------------------

def _unsigned_zero(text: str) -> str:
    """A rounded zero carries no sign: '-0.00%' and '+0.00' become '0.00%' and '0.00'."""
    return text if any(digit in text for digit in "123456789") else text.lstrip("+-")


def percent(value: float, digits: int = 2, sign: bool = False) -> str:
    """0.18862 -> '18.86%'; with sign=True '+18.86%'. Uses a typographic minus."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    text = f"{value:+.{digits}%}" if sign else f"{value:.{digits}%}"
    return _unsigned_zero(text).replace("-", MINUS)


def number(value: float, digits: int = 2, sign: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    text = f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"
    return _unsigned_zero(text).replace("-", MINUS)


def points(difference: float, digits: int = 2) -> str:
    """Difference of two percentages in percentage points: 0.0465 -> '+4.65 pp'."""
    return _unsigned_zero(f"{100 * difference:+.{digits}f} pp").replace("-", MINUS)


def euros(value: float) -> str:
    return f"{value:,.0f} €".replace("-", MINUS)


def count(n: int, singular: str, plural: str | None = None) -> str:
    """1 -> '1 trade', 31 -> '31 trades'."""
    return f"{n} {singular if n == 1 else plural or singular + 's'}"


def difference(a: float, b: float, digits: int) -> float:
    """a - b from the unrounded values, rounded once to `digits` decimals."""
    return round(a - b, digits) + 0.0


def compare(difference: float, more: str, less: str, same: str) -> str:
    if difference > 0:
        return more
    if difference < 0:
        return less
    return same


def benchmark_names(matched_share: float | None = None) -> tuple[dict, dict, dict]:
    """Full names, short names and the names as they read inside a sentence, by benchmark key.

    The mix with the strategy's average equity share is named after that share ("89/11 mix") once
    the share is known.
    """
    full = {key: names[0] for key, names in strategy.BENCHMARKS.items()}
    short = {key: names[1] for key, names in strategy.BENCHMARKS.items()}
    if matched_share is not None:
        split = f"{matched_share * 100:.0f}/{(1 - matched_share) * 100:.0f}"
        full["matched"], short["matched"] = f"Static {split} mix", f"{split} mix"
    in_text = {key: name if key == "market" else f"the {name}" for key, name in short.items()}
    return full, short, in_text


def who_for() -> str:
    """Who the fund is for and what it does, in two sentences."""
    return (f"A saver who pays in every month until retirement at {strategy.RETIREMENT_AGE} and wants to take part "
            "in the equity market with smaller losses on the way. The fund holds global equities while the trend "
            "is up, half of them while it is down, and less equity from age "
            f"{strategy.GLIDE_PATH[0][0]:.0f} on; it does all the trading.")


def rule_steps() -> list[tuple[str, str]]:
    """The fund's rule in four steps: (name, text). The page and the factsheet print these words."""
    defensive = bt.defensive_weights()
    (_, share0), (age1, share1), (age2, share2) = strategy.GLIDE_PATH
    return [
        ("Core holding", "While the market is in an uptrend, you are fully invested in global equities through "
                         "one MSCI World ETF."),
        ("Trend filter", f"At each month-end the fund compares the market with its {strategy.TREND_MONTHS}-month "
                         "average. If the market is below it, the equity share is halved for the next month."),
        ("Defensive part", "Whatever is not in equities is held in German and euro government bonds and a little "
                           f"gold: {defensive['bund_10y']:.0%} 10-year bonds, {defensive['euro_2y']:.0%} short-term "
                           f"bonds, {defensive['gold']:.0%} gold."),
        ("Glide path", f"The equity share stays at {share0:.0%} until age {strategy.GLIDE_PATH[0][0]:.0f}, eases to "
                       f"{share1:.0%} at {age1:.0f} and {share2:.0%} from {age2:.0f}."),
    ]


def trading_line(trades_per_year: float) -> str:
    """How often the fund trades, in one sentence."""
    return (f"The fund trades only when the mix drifts more than {strategy.TOLERANCE_BAND * 100:.0f} percentage "
            f"points from its target, about {trades_per_year:.1f} times a year.")


def signal_line(month_end, trend_down: bool) -> str:
    """The trend at the last month-end of the sample and what the fund holds because of it."""
    state = ("down. The fund holds half its equity share." if trend_down
             else "up. The fund holds its full equity share.")
    return f"Market trend at the end of {month_end:%B %Y}: {state}"


def aims(own_drawdown: float, market_drawdown: float) -> list[tuple[str, str]]:
    """The three things the fund aims for: (lead-in, text). The drawdowns are the backtest's, as decimals."""
    return [
        ("Grow your savings.", "Your money goes into an MSCI World ETF: companies from all over the world, spread "
                               "across countries and industries."),
        ("Soften the big falls.", "When markets turn down for longer, a trend filter halves the share of equities. "
                                  f"In the backtest, that held the worst fall to {percent(own_drawdown, 1)} instead "
                                  f"of {percent(market_drawdown, 1)} for MSCI World."),
        ("Calmer as retirement nears.", f"From {strategy.GLIDE_PATH[0][0]:.0f}, the fund gradually adds government "
                                        "bonds and gold, so your savings are steadier when you need them."),
    ]


def disclaimer(first_month: str, last_month: str) -> str:
    """The sentence under every tab of the page and at the foot of the factsheet (months written like "2006-10")."""
    first, last = (f"{month:%b %Y}" for month in (pd.Period(first_month, "M"), pd.Period(last_month, "M")))
    return (f"All figures are based on a historical backtest ({first} to {last}), after ongoing costs and before "
            "taxes. Past performance does not predict future returns. This page is a university project, not "
            "investment advice.")


def below_paid_in(ratio: float) -> str:
    """The lowest value of a savings plan against the money paid in, as the distance below it."""
    if ratio is None or math.isnan(ratio):
        return "–"
    if ratio >= 1:
        return "never below"
    shown = percent(1 - ratio, 0)
    return "less than 1% below" if shown == "0%" else f"{shown} below"


# --------------------------------------------------------------------------
# The answer at the top of the page
# --------------------------------------------------------------------------

def significant(p_value: float) -> bool:
    """Decided on the p-value as displayed (three decimals), so text and figure agree."""
    return not math.isnan(p_value) and round(p_value, 3) < SIGNIFICANT


def verdict(strategy: dict, benchmark: dict, benchmark_name: str) -> tuple[str, str]:
    """Headline and follow-up sentence comparing the strategy with the chosen benchmark.

    The headline compares the average yearly return, the first key figure below it. If the money
    nevertheless grew faster or more slowly than the benchmark's, the follow-up says so and why.
    """
    ret = difference(strategy["Average return"], benchmark["Average return"], 4)
    risk = difference(strategy["Volatility"], benchmark["Volatility"], 4)
    growth = difference(strategy["Compound growth"], benchmark["Compound growth"], 4)
    own, other = round(strategy["Sharpe ratio"], 2), round(benchmark["Sharpe ratio"], 2)

    if abs(ret) < ABOUT_THE_SAME:
        first = f"About the same average yearly return as {benchmark_name}"
    else:
        first = compare(ret, f"A higher average yearly return than {benchmark_name}",
                        f"A lower average yearly return than {benchmark_name}", "")
    if abs(risk) < ABOUT_THE_SAME:
        second = "with about the same swings"
    else:
        second = compare(risk, "with larger swings", "with smaller swings", "")
    loss = (f"its largest loss was {percent(abs(strategy['Maximum drawdown']), 1)} "
            f"against {percent(abs(benchmark['Maximum drawdown']), 1)}")

    if own < 0 and other < 0:                          # negative Sharpe ratios cannot be ranked
        detail = (f"Neither earned more than the risk-free rate in this period: Sharpe ratio {number(own)} vs "
                  f"{number(other)}.")
    else:
        per_risk = compare(round(own - other, 2), "more", "less", "the same")
        detail = f"Per unit of risk it earned {per_risk}: Sharpe ratio {number(own)} vs {number(other)}."
    rates = f"({percent(strategy['Compound growth'])} vs {percent(benchmark['Compound growth'])} a year)"
    if growth >= ABOUT_THE_SAME and ret < ABOUT_THE_SAME:
        detail += f" Compounded, the money still grew faster {rates}, because smaller swings cost less growth."
    elif growth <= -ABOUT_THE_SAME and ret > -ABOUT_THE_SAME:
        detail += f" Compounded, the money still grew more slowly {rates}, because larger swings cost more growth."
    return f"{first}, {second}; {loss}.", detail


def halves_sentence(first_gap: float, second_gap: float, benchmark_name: str) -> str:
    """Where the strategy stood against its benchmark in each half of the period.

    first_gap, second_gap: compound growth a year of the strategy minus the benchmark's, as decimals.
    """
    def side(gap: float) -> str:
        gap = round(gap, 4) + 0.0
        return "level with" if gap == 0 else ("ahead of" if gap > 0 else "behind")

    first, second = side(first_gap), side(second_gap)
    a, b = points(abs(first_gap)).lstrip("+"), points(abs(second_gap)).lstrip("+")
    if first == second:
        if first == "level with":
            return f"Level with {benchmark_name} in both halves of the period."
        return f"{first.capitalize()} {benchmark_name} in both halves of the period, by {a} and {b} a year."
    parts = [f"{side_} {benchmark_name if n == 0 else 'it'}" + ("" if side_ == "level with" else f" by {gap} a year")
             for n, (side_, gap) in enumerate(((first, a), (second, b)))]
    text = f"In the first half of the period the strategy was {parts[0]}, in the second half {parts[1]}."
    if first == "ahead of" and second == "behind":
        text += " Its lead comes from the first half."
    return text


def limits_sentence(smaller_losses: tuple[bool, bool], growth_gaps: tuple[float, float],
                    recovery_gap: float | None, n_recoveries: int) -> str:
    """What the fund does not promise, from the backtest against MSCI World.

    smaller_losses  for each half of the period: was the strategy's largest loss smaller than MSCI World's?
    growth_gaps     compound growth a year of the strategy minus MSCI World's, in each half (decimals)
    recovery_gap    average return of the strategy minus MSCI World's over the recoveries (decimal), or None
    """
    text = "No guarantee: the fund can lose money, and a backtest is not a forecast."
    first, second = (round(gap, 4) + 0.0 for gap in growth_gaps)
    if all(smaller_losses):
        text += " In the backtest its losses were smaller than those of MSCI World in both halves of the period"
        if first > 0 > second:
            text += (f". Its lead in return did not hold: ahead of MSCI World in the first half, it was "
                     f"{abs(second) * 100:.2f} percentage points a year behind in the second.")
        elif first > 0 and second > 0:
            text += ", and it grew faster in both."
        else:
            text += "."
    if recovery_gap is not None and round(recovery_gap, 3) < 0:
        text += (f" It lags in sharp recoveries: in the {count(n_recoveries, 'recovery', 'recoveries')} shown it "
                 f"was on average {abs(recovery_gap) * 100:.1f} percentage points behind MSCI World.")
    return text


def money_sentences(*, amount: float, start: str, end: str, values: dict[str, float], growth: dict[str, float],
                    names: dict[str, str]) -> tuple[str, str]:
    """What the investment became, and what the same money became in the two benchmarks.

    values and growth have the keys "strategy", "static" and "market"; names holds the short names.
    """
    grew = lambda value: "grew to" if value >= amount else "fell to"
    first = (f"{euros(amount)} invested once at the end of {start} {grew(values['strategy'])} "
             f"<b>{euros(values['strategy'])}</b> by {end} (compound growth {percent(growth['strategy'])} a year).")
    second = (f"The same money {grew(values['static'])} {euros(values['static'])} in the {names['static']} "
              f"({percent(growth['static'])}) and {grew(values['market'])} {euros(values['market'])} in "
              f"{names['market']} ({percent(growth['market'])}).")
    return first, second


# --------------------------------------------------------------------------
# What each measure means for an investor
# --------------------------------------------------------------------------

def measure_notes(m: dict, rel: dict, benchmark_name: str, trough: str) -> dict:
    """One short line per measure for the 'What it means' column."""
    return {
        "Average return p.a.": "The average monthly return, times 12.",
        "Volatility p.a.": "How much monthly returns swing around their average, annualised.",
        "Sharpe ratio": "Return above the risk-free rate per unit of volatility.",
        "Alpha p.a.": f"Return not explained by the moves of {benchmark_name}.",
        "Information ratio": f"Return above {benchmark_name} per unit of tracking error.",
        "Beta": f"Moved {number(rel['Beta'])}% on average for each 1% move of {benchmark_name}.",
        "Appraisal ratio": "Alpha per unit of the risk the benchmark does not explain.",
        "Tracking error p.a.": f"How far monthly returns stray from those of {benchmark_name}, annualised.",
        "Maximum drawdown": f"Largest fall from a previous high, reached in {trough}.",
        "Worst 12 months": "The weakest result over any twelve months in a row.",
        "Compound growth p.a.": f"The yearly rate that turns 1 into {number(m['Final value of 1'])} over the period.",
    }


# --------------------------------------------------------------------------
# Risk, plan and robustness
# --------------------------------------------------------------------------

def stress_sentence(crisis_gap: float | None, recovery_gap: float | None, n_crises: int, n_recoveries: int,
                    benchmark_name: str) -> str:
    """Average lead or lag against the benchmark in stress periods and in recoveries (gaps as decimals)."""
    def lead(gap: float, ahead: str, behind: str, level: str) -> tuple[float, str]:
        shown = round(100 * gap, 1) + 0.0
        return shown, level if shown == 0 else f"{abs(shown):.1f} pp {ahead if shown > 0 else behind}"

    parts, crisis, recovery = [], None, None
    if crisis_gap is not None:
        crisis, text = lead(crisis_gap, f"ahead of {benchmark_name}", f"behind {benchmark_name}",
                            f"level with {benchmark_name}")
        parts.append(f"In the {count(n_crises, 'stress period')} the strategy was on average {text}")
    if recovery_gap is not None:
        recovery, text = lead(recovery_gap, "ahead", "behind", "level")
        parts.append(f"in the {count(n_recoveries, 'recovery', 'recoveries')} it was {text}")
    if not parts:
        return "No stress period lies inside this sample."
    text = "; ".join(parts) + "."
    text = text[0].upper() + text[1:]
    if crisis is not None and recovery is not None and crisis > 0 > recovery:
        text += " Falling behind in recoveries is the price of the protection."
    return text


def schedule_text(paid, start_age: float) -> str:
    """The monthly savings in words: '200 € a month from age 25, 300 € from 30, 400 € from 40, 500 € from 50.'"""
    steps = [(start_age, float(paid[0]))]
    for t in range(1, len(paid)):
        if paid[t] != paid[t - 1]:
            steps.append((start_age + t / 12, float(paid[t])))
    if len(steps) == 1:
        return f"{euros(steps[0][1])} a month from age {start_age:g}." if steps[0][1] else "No monthly savings."
    first = f"{euros(steps[0][1])} a month from age {start_age:g}"
    if len(steps) > 6:                                 # too many steps to list
        return (f"{first}, raised in {len(steps) - 1} steps to {euros(steps[-1][1])} a month from age "
                f"{steps[-1][0]:g}.")
    return first + "".join(f", {euros(amount)} from {age:g}" for age, amount in steps[1:]) + "."


def plan_sentences(result: dict, *, years: float, start_age: float, retirement_age: float, end_age: float,
                   safety: float, start_capital: float = 0.0) -> tuple[str, str]:
    """Two sentences on the simulated savings plan (amounts in today's purchasing power)."""
    if result["paid_in"] <= start_capital:             # no monthly savings, only the starting capital
        first = f"{euros(start_capital)} invested at age {start_age:.0f} and left for {count(round(years), 'year')}."
    else:
        first = f"{euros(result['paid_in'])} paid in over {count(round(years), 'year')}"
        first += f", {euros(start_capital)} of it at the start." if start_capital > 0 else "."
    first += (f" In today's purchasing power the typical outcome at {retirement_age:.0f} is about "
              f"<b>{euros(round(result['wealth_median'], -3))}</b>; one path in ten ends below "
              f"{euros(round(result['wealth_low'], -3))}, one in ten above {euros(round(result['wealth_high'], -3))}.")
    second = (f"The typical outcome pays a pension of about <b>{euros(round(result['pension_median'], -1))} a "
              f"month</b>, raised with inflation every year: {percent(result['safe_rate'], 1)} of the capital in "
              f"the first year, a rate that lasted to age {end_age:.0f} in {safety:.0f}% of the simulated "
              f"retirements. The weak outcome pays about {euros(round(result['pension_low'], -1))}.")
    return first, second
