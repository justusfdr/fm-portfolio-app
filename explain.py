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
    """Who the fund is for, in the prospectus's two sentences on its client."""
    return ("Someone in their mid-twenties who has just started their first job in Germany and wants to put money "
            "aside every month for retirement. They do not want to pick funds or watch markets; they want one "
            "standing order and a rule that runs without them.")


def rule_steps() -> list[tuple[str, str]]:
    """The fund's four rules: (name, text), in the words of the prospectus. The page and the factsheet print them."""
    defensive = bt.defensive_weights()
    months = strategy.TREND_MONTHS
    (age0, share0), (age1, share1), (age2, share2) = strategy.GLIDE_PATH
    return [
        ("Core holding", f"As long as the index stays above its {months}-month average, which includes flat markets "
                         "and smaller setbacks, the fund holds only developed-market equities, through the MSCI "
                         "World ETF."),
        ("Trend filter", f"At each month-end the fund compares the index level with its own {months}-month average. "
                         "If the level is below the average, the equity share is halved for the following month and "
                         "the proceeds go into the defensive sleeve, the bond-and-gold part of the portfolio."),
        ("Defensive sleeve", f"Whatever is not in equities: {defensive['bund_10y']:.0%} German 10-year government "
                             f"bonds (Bund) and {defensive['euro_2y']:.0%} euro-area AAA government bonds with two "
                             f"years to maturity, both held directly by the fund, and {defensive['gold']:.0%} gold "
                             "through a physically backed ETC."),
        ("Glide path", f"The base equity share is {share0:.0%} until age {age0:.0f}, falls linearly to {share1:.0%} "
                       f"at {age1:.0f} and {share2:.0%} at {age2:.0f}, and stays at {share2:.0%} in retirement."),
    ]


def trading_line(reallocations: int, since_year: int) -> str:
    """How often the fund trades, in one sentence: the count since the rule's first month, as in the notebook."""
    return ("Between switches, the fund trades back to target only when the equity share is more than "
            f"{strategy.TOLERANCE_BAND * 100:.0f} percentage points away: {count(reallocations, 'reallocation')} "
            f"since {since_year}.")


def signal_line(month_end, trend_down: bool) -> str:
    """The trend at the last month-end of the sample and what the fund holds because of it."""
    state = ("down. The fund holds half its equity share." if trend_down
             else "up. The fund holds its full equity share.")
    return f"Market trend at the end of {month_end:%B %Y}: {state}"


def aims(own_drawdown: float, market_drawdown: float) -> list[tuple[str, str]]:
    """The three things the fund aims for: (lead-in, text). The drawdowns are the backtest's, as decimals."""
    first, last = (pd.Period(month, "M").year for month in (strategy.FIRST_MONTH, strategy.LAST_MONTH))
    (age0, _), _, (age2, share2) = strategy.GLIDE_PATH
    own, market = percent(own_drawdown, 1), percent(market_drawdown, 1)
    about_half = market_drawdown != 0 and 0.45 <= own_drawdown / market_drawdown <= 0.55
    versus = f"about half the market's {market}" if about_half else f"against {market} for the market"
    return [
        ("Capital growth", "Your money goes into a global equity ETF (MSCI World): large and mid-cap companies "
                           "across developed markets. In normal markets the fund stays fully invested in equities."),
        ("Limited losses", "When the market falls below its trend, the fund moves half into bonds and gold and "
                           f"returns once the trend recovers. Over {first}–{last} this kept its largest fall to "
                           f"{own}, {versus}. The trade-off is a slower start when markets rebound sharply."),
        ("Protection before retirement", f"From age {age0:.0f} the fund gradually reduces its equity share, to "
                                         f"{share2:.0%} at {age2:.0f}. This is insurance for the last years before "
                                         "retirement, not a source of return."),
    ]


def principal_risks(shock: tuple[float, float], recovery_gaps: tuple[float, float]) -> list[tuple[str, str]]:
    """The fund's principal risks in the prospectus's words: (name, text).

    `shock` is the return of the fund and of the market in 2022; `recovery_gaps` is what the fund
    earned less than the market in the recoveries of 2009 and 2020 (all as decimals).
    """
    own, market = (f"{abs(value):.1%}" for value in shock)
    first, second = (f"{abs(gap) * 100:.0f}" for gap in recovery_gaps)
    return [
        ("Model and whipsaw risk", "In choppy markets the filter sells after a fall and buys back after a rise. In "
                                   f"2022 the fund lost {own} against {market} for the market: euro bonds fell with "
                                   "equities, so the sleeve offered no shelter."),
        ("Concentration and recovery lag", "One equity index, one signal, no diversification across strategies. The "
                                           f"rule also re-enters only after the low, which cost {first} and {second} "
                                           "points in 2009 and 2020."),
        ("Interest-rate, gold and currency risk", "The 10-year Bunds carry real duration risk and gold can fall for "
                                                  "years without paying income. The equity ETF and gold are priced "
                                                  "in US dollars, so a stronger euro lowers their value for the "
                                                  "client."),
        ("Data and statistical limitations", "Twenty years contain two major crises: enough to watch the rule work, "
                                             "not enough to generalise. Month-end data hide moves within the month, "
                                             "so real troughs are deeper than reported."),
    ]


RISK_SUMMARY = ("The fund does not deliver a statistically reliable excess return. What the client buys is a smaller "
                "bad case.")


def disclaimer(first_month: str, last_month: str) -> str:
    """The sentence under every tab of the page and at the foot of the factsheet (months written like "2006-10")."""
    first, last = (f"{month:%b %Y}" for month in (pd.Period(first_month, "M"), pd.Period(last_month, "M")))
    return (f"All figures are based on a historical backtest ({first} to {last}), net of ongoing costs and before "
            "taxes. Coursework, not investment advice. Past performance is not a guide to future results.")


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

def verdict(strategy: dict, benchmark: dict, benchmark_name: str) -> tuple[str, str]:
    """Headline and follow-up sentence comparing the strategy with the chosen benchmark.

    The headline compares the return a year (compound growth), the figure the tile above it shows,
    and the swings; the follow-up compares the return for each unit of risk.
    """
    growth = difference(strategy["Compound growth"], benchmark["Compound growth"], 4)
    risk = difference(strategy["Volatility"], benchmark["Volatility"], 4)
    own, other = round(strategy["Sharpe ratio"], 2), round(benchmark["Sharpe ratio"], 2)

    if abs(growth) < ABOUT_THE_SAME:
        first = f"About the same return a year as {benchmark_name}"
    else:
        first = compare(growth, f"A higher return a year than {benchmark_name}",
                        f"A lower return a year than {benchmark_name}", "")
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
    return f"{first}, {second}; {loss}.", detail


# --------------------------------------------------------------------------
# What each measure means for an investor
# --------------------------------------------------------------------------

def measure_notes(m: dict, rel: dict, benchmark_name: str, trough: str) -> dict:
    """One short line per measure for the 'What it means' column."""
    return {
        "Average return a year": "The average monthly return, times 12.",
        "Volatility": "How much monthly returns swing around their average, annualised.",
        "Sharpe ratio": "Return above the risk-free rate per unit of volatility.",
        "Alpha a year": f"Return not explained by the moves of {benchmark_name}.",
        "Information ratio": f"Return above {benchmark_name} per unit of tracking error.",
        "Beta": f"Moved {number(rel['Beta'])}% on average for each 1% move of {benchmark_name}.",
        "Appraisal ratio": "Alpha per unit of the risk the benchmark does not explain.",
        "Tracking error a year": f"How far monthly returns stray from those of {benchmark_name}, annualised.",
        "Maximum drawdown": f"Largest fall from a previous high, reached in {trough}.",
        "Worst 12 months": "The weakest result over any twelve months in a row.",
        "Return a year": f"The yearly rate that turns 1 into {number(m['Final value of 1'])} over the period.",
    }


# --------------------------------------------------------------------------
# The savings plan
# --------------------------------------------------------------------------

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


def round_wealth(value: float) -> float:
    """Wealth to the nearest thousand euros; below 10,000 € to the nearest hundred, so small plans do not read 0."""
    return round(float(value), -3 if value >= 10_000 else -2)


def wealth(value: float) -> str:
    """A wealth figure of the savings plan as the page and the factsheet print it: 329,139 -> '329,000 €'."""
    return euros(round_wealth(value))


def pension(value: float) -> str:
    """A monthly pension in whole euros, as the prospectus prints it; one that rounds to nothing reads 'less than 1 €'."""
    rounded = round(float(value))
    return euros(rounded) if rounded >= 1 else "less than 1 €"


def paid_in_caption(years: int, start_capital: float, in_todays_money: float) -> str:
    """Under the tile of the money paid in: how long, how much of it at the start, and what it is worth today."""
    start = f", {euros(start_capital)} of it at the start" if start_capital > 0 else ""
    return f"over {count(years, 'year')}{start} ({wealth(in_todays_money)} in today's money)"


def pension_sentence(result: dict, *, end_age: float, safety: float) -> str:
    """One sentence on the pension of the simulated savings plan (amounts in today's purchasing power)."""
    return (f"The typical outcome pays a pension of {pension(result['pension_median'])} a month, raised with "
            f"inflation every year: {percent(result['safe_rate'], 1)} of the capital in the first year, a rate that "
            f"lasted to age {end_age:.0f} in {safety:.0f}% of the simulated retirements. If markets disappoint, it "
            f"pays {pension(result['pension_low'])}.")
