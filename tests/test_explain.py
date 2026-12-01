"""The sentences and number formats: special cases that the prospectus settings never reach."""

import explain as ex


# ------------------------------------------------------------------ number formats

def test_a_rounded_zero_has_no_sign():
    assert ex.percent(-0.00001) == "0.00%"
    assert ex.percent(0.00001, sign=True) == "0.00%"
    assert ex.number(-0.001) == "0.00"
    assert ex.points(-0.00001) == "0.00 pp"
    assert ex.points(0.0) == "0.00 pp"


def test_signs_and_the_typographic_minus():
    assert ex.percent(-0.1713) == "−17.13%"
    assert ex.percent(0.0232, sign=True) == "+2.32%"
    assert ex.points(0.0168) == "+1.68 pp"
    assert ex.points(-0.0003) == "−0.03 pp"
    assert ex.number(float("nan")) == "–" and ex.percent(None) == "–"


def test_singular_and_plural():
    assert ex.count(1, "trade") == "1 trade"
    assert ex.count(31, "trade") == "31 trades"
    assert ex.count(0, "year") == "0 years"
    assert ex.count(2, "recovery", "recoveries") == "2 recoveries"
    assert ex.years_text(12) == "1 year"
    assert ex.years_text(36) == "3 years"
    assert ex.years_text(241) == "20.1 years"


def test_a_difference_is_rounded_once_from_the_unrounded_values():
    """9.6652% - 9.3148% is 0.35 pp, although the rounded figures 9.67% and 9.31% differ by 0.36."""
    assert ex.difference(0.096652, 0.093148, 4) == 0.0035
    assert ex.rounded_difference(0.096652, 0.093148, 4) == 0.0036
    assert ex.difference(0.0983, 0.09831, 4) == 0 and str(ex.difference(0.0983, 0.09831, 4)) == "0.0"


# ------------------------------------------------------------------ the answer at the top

def measures(average, volatility, sharpe, growth, drawdown=-0.25) -> dict:
    return {"Average return": average, "Volatility": volatility, "Sharpe ratio": sharpe, "Compound growth": growth,
            "Maximum drawdown": drawdown}


STRATEGY = measures(0.0983, 0.1064, 0.82, 0.0967, -0.2504)
MARKET = measures(0.0986, 0.1362, 0.64, 0.0931, -0.4890)
STATIC = measures(0.0815, 0.1030, 0.68, 0.0790, -0.3587)


def test_headline_names_the_average_return_and_explains_a_different_growth():
    headline, detail = ex.verdict(STRATEGY, MARKET, "MSCI World")
    assert headline == ("About the same average yearly return as MSCI World, with smaller swings; its largest loss "
                        "was 25.0% against 48.9%.")
    assert detail == ("Per unit of risk it earned more: Sharpe ratio 0.82 vs 0.64. Compounded, the money still grew "
                      "faster (9.67% vs 9.31% a year), because smaller swings cost less growth.")


def test_headline_against_the_static_mix_needs_no_second_sentence_on_growth():
    headline, detail = ex.verdict(STRATEGY, STATIC, "the 75/25 mix")
    assert headline.startswith("A higher average yearly return than the 75/25 mix, with larger swings;")
    assert detail == "Per unit of risk it earned more: Sharpe ratio 0.82 vs 0.68."


def test_headline_when_the_average_is_higher_but_the_money_grew_more_slowly():
    wild = measures(0.10, 0.30, 0.25, 0.058)
    calm = measures(0.09, 0.10, 0.60, 0.085)
    headline, detail = ex.verdict(wild, calm, "MSCI World")
    assert headline.startswith("A higher average yearly return than MSCI World, with larger swings;")
    assert "the money still grew more slowly (5.80% vs 8.50% a year)" in detail


def test_negative_sharpe_ratios_are_not_ranked():
    headline, detail = ex.verdict(measures(-0.01, 0.10, -0.25, -0.02), measures(-0.08, 0.15, -0.67, -0.09), "MSCI World")
    assert detail.startswith("Neither earned more than the risk-free rate in this period: Sharpe ratio −0.25 vs −0.67.")
    assert "Per unit of risk" not in detail
    sentence = ex._sharpe({"Sharpe ratio": -0.25}, {"Sharpe ratio": -0.67}, "MSCI World", 3, 0.02)
    assert "is negative: −0.25, against −0.67 for MSCI World" in sentence and "should not be ranked" in sentence


def test_alpha_is_judged_by_its_p_value():
    assert ex.significant(0.035) and ex.significant(0.048) and not ex.significant(0.0496) and not ex.significant(0.2)
    assert not ex.significant(float("nan"))
    passed = ex._alpha({"Alpha": 0.0232, "Alpha t-statistic": 2.107, "Alpha p-value": 0.0351})
    assert "t-statistic is 2.11 (Newey-West), a two-sided p-value of 0.035: below 0.05" in passed
    assert "no proof of skill" in passed
    close = ex._alpha({"Alpha": 0.012, "Alpha t-statistic": 1.98, "Alpha p-value": 0.048})
    assert "p-value of 0.048: below 0.05" in close                 # 1.98 is below 2 but passes at the 5% level
    failed = ex._alpha({"Alpha": 0.010, "Alpha t-statistic": 1.20, "Alpha p-value": 0.230})
    assert "not below 0.05, so the alpha cannot be told apart from zero" in failed
    negative = ex._alpha({"Alpha": -0.03, "Alpha t-statistic": -2.60, "Alpha p-value": 0.009})
    assert "returned 3.00% a year less" in negative and "shortfall is unlikely to be chance alone" in negative
    assert "about zero" in ex._alpha({"Alpha": 0.0, "Alpha t-statistic": float("nan"), "Alpha p-value": float("nan")})


# ------------------------------------------------------------------ what each measure means

TRADING = {"trades": 31, "turnover_per_year": 1.3973, "cost_per_year": 0.0015, "ongoing_cost_per_year": 0.0018,
           "average_equity_share": 0.89, "lowest_equity_share": 0.5, "highest_equity_share": 1.0,
           "share_of_months_trend_down": 0.22}


def trend_filter(keep=0.5, **changed) -> str:
    return ex._trend_filter({**TRADING, **changed}, keep)


def test_trend_filter_sentence_says_what_happened():
    assert "in those the equity share was cut" in trend_filter()
    assert "ranged from 50% to 100%" in trend_filter()
    assert "switched off" in trend_filter(keep=1.0)


def test_a_filter_that_never_trades_is_not_described_as_cutting():
    """A cut that is not larger than the tolerance band never leads to a trade."""
    sentence = trend_filter(keep=0.9, trades=0, average_equity_share=1.0, lowest_equity_share=1.0)
    assert "never reset" in sentence and "tolerance band" in sentence
    assert "was cut" not in sentence
    assert "not below its average in any month" in trend_filter(share_of_months_trend_down=0.0, trades=0)
    assert "fewer than 1% of the months" in trend_filter(share_of_months_trend_down=0.004)


def test_cost_sentence():
    assert ex._costs(TRADING, 10, 241).startswith("The equity weight was reset 31 times in 20.1 years. Bought plus "
                                                 "sold came to 140% of the portfolio a year, which cost 0.15%")
    assert "reset once in 3 years" in ex._costs({**TRADING, "trades": 1}, 10, 36)
    assert "no trades after the first purchase" in ex._costs({**TRADING, "trades": 0}, 10, 36)
    whole = {"start": "January 2006", "trades": 33, "turnover_per_year": 1.4424}
    assert "Counted from January 2006, when the simulation starts, it is 33 resets and 144% a year." in \
        ex._costs(TRADING, 10, 241, whole)
    assert ex._costs(TRADING, 0, 241).endswith(
        "With no trading cost, as in the base case, none of the return was lost to trading. The ongoing costs of the "
        "building blocks, 0.18% a year at the weights held, are deducted from every return; taxes are not.")


def test_information_ratio_when_the_strategy_equals_the_benchmark():
    same = {"Average return": 0.0986, "Volatility": 0.1362, "Sharpe ratio": 0.64, "Compound growth": 0.0931}
    rel = {"Information ratio": float("nan"), "Appraisal ratio": float("nan"), "Tracking error": 0.0}
    sentence = ex._information_ratio(same, same, rel, "MSCI World")
    assert "not defined" in sentence and "–" not in sentence


def test_stress_sentence():
    ahead = ex.stress_sentence(0.1234, -0.0512, 6, 2, "MSCI World")
    assert ahead == ("In the 6 stress periods the strategy was on average 12.3 pp ahead of MSCI World; in the "
                     "2 recoveries it was 5.1 pp behind. Falling behind in recoveries is the price of the protection.")
    level = ex.stress_sentence(0.0, 0.0, 6, 1, "MSCI World")
    assert level == "In the 6 stress periods the strategy was on average level with MSCI World; in the 1 recovery it was level."
    assert "0.0 pp" not in level
    assert ex.stress_sentence(-0.02, None, 1, 0, "the 75/25 mix") == \
        "In the 1 stress period the strategy was on average 2.0 pp behind the 75/25 mix."
    assert ex.stress_sentence(None, None, 0, 0, "MSCI World") == "No stress period lies inside this sample."


# ------------------------------------------------------------------ savings plan

def test_crash_sentence_follows_the_sign():
    both = ex.crash_sentence(-0.2454, -0.5031, 60, 65, "MSCI World")
    assert both == ("A crash like 2007–09 that starts at age 60 lowers the wealth at 65 by <b>24.5%</b> with the "
                    "strategy and by 50.3% with MSCI World.")
    gain = ex.crash_sentence(0.0220, -0.5031, 60, 65, "MSCI World")
    assert "raises the wealth at 65 by <b>2.2%</b> with the strategy" in gain
    assert "lowers it by 50.3% with MSCI World" in gain
    assert "lowers the wealth" not in gain
    assert "leaves the wealth at 65 unchanged" in ex.crash_sentence(0.0001, -0.2, 60, 65, "MSCI World")


PLAN_RESULT = {"paid_in": 186_000.0, "wealth_median": 333_780.0, "wealth_low": 190_018.0, "wealth_high": 613_968.0,
               "pension_median": 1_509.0, "pension_low": 859.0, "safe_rate": 0.0543}


def plan_text(**changed) -> tuple[str, str]:
    result = {**PLAN_RESULT, **{k: v for k, v in changed.items() if k in PLAN_RESULT}}
    return ex.plan_sentences(result, years=40, start_age=25, retirement_age=65, end_age=85, safety=90,
                             start_capital=changed.get("start_capital", 0.0))


def test_plan_sentences_name_the_condition_of_the_pension():
    first, second = plan_text()
    assert first.startswith("186,000 € paid in over 40 years. In today's purchasing power the typical outcome at 65")
    assert "<b>334,000 €</b>" in first and "below 190,000 €" in first and "above 614,000 €" in first
    assert "The typical outcome pays a pension of about <b>1,510 € a month</b>" in second
    assert "5.4% of the capital in the first year" in second
    assert "lasted to age 85 in 90% of the simulated retirements" in second
    assert "The weak outcome pays about 860 €." in second


def test_plan_sentences_with_a_starting_capital():
    assert plan_text(paid_in=50_000.0, start_capital=50_000.0)[0].startswith(
        "50,000 € invested at age 25 and left for 40 years.")
    assert plan_text(paid_in=196_000.0, start_capital=10_000.0)[0].startswith(
        "196,000 € paid in over 40 years, 10,000 € of it at the start.")


def test_savings_schedule_in_words():
    import numpy as np
    import plan
    import strategy

    plan_b = strategy.PLANS[strategy.PLAN]
    assert ex.schedule_text(plan.contributions(480, 25, plan_b), 25) == \
        "200 € a month from age 25, 300 € from 30, 400 € from 40, 500 € from 50."
    assert ex.schedule_text(plan.contributions(60, 60, plan_b), 60) == "500 € a month from age 60."
    assert ex.schedule_text(plan.stepped_contributions(480, 100, 25, 1), 25) == \
        "100 € a month from age 25, raised in 39 steps to 1,075 € a month from age 64."
    assert ex.schedule_text(np.zeros(120), 30) == "No monthly savings."



def test_halves_sentence_names_who_was_ahead_in_each_half():
    assert ex.halves_sentence(0.02, -0.011, "MSCI World") == (
        "In the first half of the period the strategy was ahead of MSCI World by 2.00 pp a year, in the second "
        "half behind it by 1.10 pp a year. Its lead comes from the first half.")
    assert ex.halves_sentence(0.01, 0.005, "the 75/25 mix") == \
        "Ahead of the 75/25 mix in both halves of the period, by 1.00 pp and 0.50 pp a year."
    assert ex.halves_sentence(-0.01, -0.02, "MSCI World") == \
        "Behind MSCI World in both halves of the period, by 1.00 pp and 2.00 pp a year."
    assert ex.halves_sentence(-0.004, 0.003, "MSCI World") == (
        "In the first half of the period the strategy was behind MSCI World by 0.40 pp a year, in the second "
        "half ahead of it by 0.30 pp a year.")
    assert ex.halves_sentence(0.0, 0.00001, "MSCI World") == "Level with MSCI World in both halves of the period."
    assert ex.halves_sentence(0.0, -0.01, "MSCI World") == (
        "In the first half of the period the strategy was level with MSCI World, in the second half behind it "
        "by 1.00 pp a year.")
