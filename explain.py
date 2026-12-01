"""Plain-English sentences that explain the numbers. No calculations happen here.

A difference between two figures is calculated from the unrounded values and
rounded once, as in the notebook. Words such as "more", "less" and "the same"
follow that rounded difference, or the two rounded figures when both are
printed in the sentence, so the wording never contradicts the numbers in it.
"""

from __future__ import annotations

import math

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


def rounded_difference(a: float, b: float, digits: int) -> float:
    """a - b computed from the values as displayed with `digits` decimals (for wording next to both figures)."""
    return round(round(a, digits) - round(b, digits), digits)


def compare(difference: float, more: str, less: str, same: str) -> str:
    if difference > 0:
        return more
    if difference < 0:
        return less
    return same


def years_text(months: int) -> str:
    years = months / 12
    return count(round(years), "year") if abs(years - round(years)) < 0.05 else f"{years:.1f} years"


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


def tagline(months: int, keep: float) -> str:
    """The line under the name of the strategy, with the trend filter of the scenario shown."""
    if keep >= 100:
        return "Global equities with an equity share that falls with age; the trend filter is switched off"
    return strategy.TAGLINE.replace(f"{strategy.TREND_MONTHS}-month", f"{months}-month")


def who_for(keep: float) -> str:
    """Who the product is for and what it does, in two sentences (keep: equity kept while the trend is down, %)."""
    saver = (f"A saver who pays in every month from {strategy.PLAN_START_AGE} until retirement at "
             f"{strategy.RETIREMENT_AGE} and wants to take part in the equity market with smaller losses on the way.")
    if keep >= 100:
        return saver + " The portfolio holds global equities, and less of them as the saver gets older."
    kept = {0: "none of them", 50: "half of them"}.get(round(keep), f"{keep:.0f}% of them")
    return (saver + f" The portfolio holds global equities while the trend is up, {kept} while it is down, and "
            "less equity as the saver gets older.")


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

def _average_return(m: dict, b: dict, name: str) -> str:
    active = difference(m["Average return"], b["Average return"], 4)
    text = f"In an average year the strategy returned {percent(m['Average return'])} net of costs"
    if active == 0:
        text += f", the same as {name}."
    else:
        text += (f", {points(abs(active)).lstrip('+')} {compare(active, 'above', 'below', '')} "
                 f"{name}'s {percent(b['Average return'])}.")
    against = f"against {percent(b['Compound growth'])} for {name}"
    if round(m["Compound growth"], 4) >= round(m["Average return"], 4):
        return text + f" Compounded month by month, the money grew by {percent(m['Compound growth'])} a year, {against}."
    text += (f" Losses weigh more than gains when returns compound, so the money actually grew by "
             f"{percent(m['Compound growth'])} a year, {against}.")
    if active < 0 and round(m["Compound growth"], 4) > round(b["Compound growth"], 4):
        text += " Smaller swings cost less of that compounding, which is why it ends ahead despite the lower average."
    return text


def _volatility(m: dict, b: dict, name: str) -> str:
    gap = rounded_difference(m["Volatility"], b["Volatility"], 4)
    return (f"Yearly returns typically landed within about {percent(m['Volatility'])} either side of that average, "
            f"against {percent(b['Volatility'])} for {name}, so the ride was "
            f"{compare(gap, 'rougher', 'smoother', 'just as bumpy')}. It is a typical swing in both directions, "
            "not the largest possible loss.")


def _sharpe(m: dict, b: dict, name: str, years: float, rf_average: float) -> str:
    own, other = number(m["Sharpe ratio"]), number(b["Sharpe ratio"])
    if round(m["Sharpe ratio"], 2) < 0:
        return (f"The strategy earned less than the risk-free rate ({percent(rf_average)} a year on average) in "
                f"this period, so its Sharpe ratio is negative: {own}, against {other} for {name}. Negative ratios "
                "should not be ranked, because more risk makes them look better.")
    return (f"For each unit of volatility the strategy earned {own} units of return above the "
            f"risk-free rate ({percent(rf_average)} a year on average), against {other} for "
            f"{name}. {years:.0f} years are a short sample for a Sharpe ratio, so a small gap between two ratios "
            "can be chance.")


def _beta(beta: float, name: str) -> str:
    size = compare(round(beta, 2) - 1, "more than", "less than", "as much as")
    return (f"When {name} moved by 1%, the strategy moved by about {number(beta)}% in the same direction on "
            f"average, {size} the benchmark itself. Beta captures only the swings that come with the benchmark, "
            "so it is not a measure of total risk. It is not annualised.")


def _alpha(rel: dict) -> str:
    alpha, t, p = rel["Alpha"], rel["Alpha t-statistic"], rel["Alpha p-value"]
    if round(alpha, 4) == 0 or math.isnan(t):
        return "After allowing for that market exposure, nothing was left over: alpha is about zero."
    text = (f"After allowing for that market exposure, the strategy returned {percent(abs(alpha))} a year "
            f"{compare(round(alpha, 4), 'more', 'less', '')} than a mix of benchmark and cash with the same beta. "
            f"Its t-statistic is {number(t)} (Newey-West), a two-sided p-value of {number(p, 3)}: ")
    if not significant(p):
        return text + "not below 0.05, so the alpha cannot be told apart from zero."
    if alpha < 0:
        return text + "below 0.05, so the shortfall is unlikely to be chance alone."
    return (text + "below 0.05, so taken alone it would pass the usual test. The rule was chosen among several "
            "variants, which makes a single test look better than it is, so it is no proof of skill.")


def _information_ratio(m: dict, b: dict, rel: dict, name: str) -> str:
    if math.isnan(rel["Information ratio"]):
        return (f"The strategy's monthly returns are those of {name} in this scenario, so there is no active "
                "return and no tracking error, and the information ratio is not defined.")
    active = difference(m["Average return"], b["Average return"], 4)
    te = percent(rel["Tracking error"])
    if active == 0:
        text = f"The strategy matched {name}'s average return while deviating from it by {te} a year"
    else:
        text = (f"The strategy {compare(active, 'beat', 'lagged', '')} {name} by "
                f"{points(abs(active)).lstrip('+')} a year while deviating from it by {te} a year")
    text += f" (tracking error): an information ratio of {number(rel['Information ratio'])}."
    return (text + f" In the regression form, alpha divided by the volatility of what the benchmark does not "
            f"explain, it is {number(rel['Appraisal ratio'])}. The two differ when the strategy carries a "
            "different amount of market risk than the benchmark.")


def _trend_filter(trading: dict, keep: float) -> str:
    share = trading["share_of_months_trend_down"]
    average = percent(trading["average_equity_share"], 0)
    months = "fewer than 1%" if 0 < share < 0.005 else percent(share, 0)
    below = f"The index was below its average in {months} of the months"
    if keep >= 1:
        return ("The filter is switched off in this scenario: the equity share stays at its base, whatever the "
                f"trend. {below}.")
    if share == 0:
        return ("The index was not below its average in any month of the period, so the filter did not cut the "
                f"equity share. It averaged {average}.")
    if share == 1:
        return (f"The index was below its average in every month of the period, so the equity share stayed cut. "
                f"It averaged {average}.")
    if trading["trades"] == 0:
        return (f"{below}, but the equity weight was never reset: the cut did not move the target more than the "
                f"tolerance band away from the weight held. The equity share averaged {average}.")
    return (f"{below}, and in those the equity share was cut. Over the period it averaged {average} and ranged from "
            f"{percent(trading['lowest_equity_share'], 0)} to {percent(trading['highest_equity_share'], 0)}.")


def _costs(trading: dict, cost_bps: float, months: int, whole: dict | None = None) -> str:
    """`whole`: start, trades and turnover of the whole simulation, if it began before the period shown."""
    closing = (f" The ongoing costs of the building blocks, {percent(trading['ongoing_cost_per_year'])} a year at the "
               "weights held, are deducted from every return; taxes are not.")
    if trading["trades"] == 0:
        return "There were no trades after the first purchase, so trading costs played no role." + closing
    times = "once" if trading["trades"] == 1 else f"{trading['trades']} times"
    text = (f"The equity weight was reset {times} in {years_text(months)}. Bought plus sold came to "
            f"{percent(trading['turnover_per_year'], 0)} of the portfolio a year")
    if cost_bps == 0:
        text += ". With no trading cost, as in the base case, none of the return was lost to trading."
    else:
        text += f", which cost {percent(trading['cost_per_year'])} of return a year at {cost_bps:g} bps per euro traded."
    if whole:
        text += (f" Counted from {whole['start']}, when the simulation starts, it is "
                 f"{count(whole['trades'], 'reset')} and {percent(whole['turnover_per_year'], 0)} a year.")
    return text + closing


def interpretations(m: dict, b: dict, rel: dict, trading: dict, *, benchmark_name: str, months: int,
                    rf_average: float, cost_bps: float, keep: float, worst_month: str,
                    months_below: int, whole: dict | None = None) -> list[tuple[str, str]]:
    """One short paragraph per measure, filled with the current numbers.

    m, b      performance of the strategy and of the chosen benchmark
    rel       the strategy's measures against that benchmark
    trading   trading summary of the strategy
    whole     start, trades and turnover of the whole simulation, if it began before the period shown
    """
    return [
        ("Average return", _average_return(m, b, benchmark_name)),
        ("Volatility", _volatility(m, b, benchmark_name)),
        ("Sharpe ratio", _sharpe(m, b, benchmark_name, months / 12, rf_average)),
        ("Beta", _beta(rel["Beta"], benchmark_name)),
        ("Alpha", _alpha(rel)),
        ("Information ratio", _information_ratio(m, b, rel, benchmark_name)),
        ("Maximum drawdown",
         f"At its worst, at the end of {worst_month}, the investment stood {percent(abs(m['Maximum drawdown']))} "
         f"below its previous high ({benchmark_name}: {percent(abs(b['Maximum drawdown']))}). The longest spell "
         f"below a previous high lasted {months_below} months. Losses within a month were larger than month-end "
         "values show."),
        ("Trend filter", _trend_filter(trading, keep)),
        ("Trading and costs", _costs(trading, cost_bps, months, whole)),
    ]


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


def crash_sentence(strategy_change: float, market_change: float, age: float, retirement_age: float,
                   market_name: str) -> str:
    """What a crash that starts at `age` does to the wealth at retirement (changes are negative for a loss)."""
    wealth = f"the wealth at {retirement_age:.0f}"
    own, market = round(strategy_change, 3) + 0.0, round(market_change, 3) + 0.0

    def effect(change: float, what: str, bold: bool = False) -> str:
        if change == 0:
            return f"leaves {what} unchanged"
        size = f"<b>{percent(abs(change), 1)}</b>" if bold else percent(abs(change), 1)
        return f"{'lowers' if change < 0 else 'raises'} {what} by {size}"

    start = f"A crash like 2007–09 that starts at age {age:.0f}"
    if own < 0 and market < 0:
        return (f"{start} {effect(own, wealth, bold=True)} with the strategy and by {percent(abs(market), 1)} "
                f"with {market_name}.")
    text = f"{start} {effect(own, wealth, bold=True)} with the strategy and {effect(market, 'it')} with {market_name}."
    if own > 0:
        text += " Over those months the strategy earned more than the cautious expected return."
    return text
