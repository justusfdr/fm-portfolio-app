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


def test_a_difference_is_rounded_once_from_the_unrounded_values():
    """9.6652% - 9.3148% is 0.35 pp, although the rounded figures 9.67% and 9.31% differ by 0.36."""
    assert ex.difference(0.096652, 0.093148, 4) == 0.0035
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


def test_alpha_is_judged_by_its_p_value():
    assert ex.significant(0.035) and ex.significant(0.048) and not ex.significant(0.0496) and not ex.significant(0.2)
    assert not ex.significant(float("nan"))


# ------------------------------------------------------------------ stress periods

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


# ------------------------------------------------------------------ what the fund does not promise

def test_limits_name_what_held_and_what_did_not():
    text = ex.limits_sentence((True, True), (0.0283, -0.0266), -0.1234, 2)
    assert text == ("No guarantee: the fund can lose money, and a backtest is not a forecast. In the backtest its "
                    "losses were smaller than those of MSCI World in both halves of the period. Its lead in return did "
                    "not hold: ahead of MSCI World in the first half, it was 2.66 percentage points a year behind in "
                    "the second. It lags in sharp recoveries: in the 2 recoveries shown it was on average 12.3 "
                    "percentage points behind MSCI World.")


def test_limits_claim_nothing_the_figures_do_not_show():
    """Smaller losses in only one half, no lag in recoveries: only the line on the guarantee is left."""
    assert ex.limits_sentence((True, False), (0.01, -0.01), 0.02, 2) == \
        "No guarantee: the fund can lose money, and a backtest is not a forecast."
    both_ahead = ex.limits_sentence((True, True), (0.01, 0.005), None, 0)
    assert both_ahead.endswith("in both halves of the period, and it grew faster in both.")
    assert "recover" not in both_ahead


def test_who_for_says_that_the_fund_trades():
    assert ex.who_for().startswith("A saver who pays in every month until retirement at 65")
    assert ex.who_for().endswith("less equity from age 50 on; it does all the trading.")



# ------------------------------------------------------------------ the texts the page and the factsheet share

def test_the_rule_in_four_steps():
    steps = ex.rule_steps()
    assert [name for name, _ in steps] == ["Core holding", "Trend filter", "Defensive part", "Glide path"]
    assert steps[0][1] == ("While the market is in an uptrend, you are fully invested in global equities through "
                           "one MSCI World ETF.")
    assert steps[1][1] == ("At each month-end the fund compares the market with its 10-month average. If the market "
                           "is below it, the equity share is halved for the next month.")
    assert steps[2][1] == ("Whatever is not in equities is held in German and euro government bonds and a little "
                           "gold: 50% 10-year bonds, 40% short-term bonds, 10% gold.")
    assert steps[3][1] == "The equity share stays at 100% until age 50, eases to 90% at 60 and 80% from 65."


def test_the_numbers_in_the_steps_follow_the_settings(monkeypatch):
    import strategy

    monkeypatch.setattr(strategy, "TREND_MONTHS", 12)
    monkeypatch.setattr(strategy, "GLIDE_PATH", [(45, 1.0), (55, 0.85), (67, 0.7)])
    steps = dict(ex.rule_steps())
    assert "its 12-month average" in steps["Trend filter"]
    assert steps["Glide path"] == "The equity share stays at 100% until age 45, eases to 85% at 55 and 70% from 67."
    assert ex.aims(-0.2, -0.4)[2][1].startswith("From 45, the fund")


def test_the_aims_name_the_falls_of_the_backtest():
    grow, soften, calmer = ex.aims(-0.2512, -0.4908)
    assert grow[0] == "Grow your savings." and soften[0] == "Soften the big falls."
    assert calmer[0] == "Calmer as retirement nears."
    assert soften[1].endswith("that held the worst fall to −25.1% instead of −49.1% for MSCI World.")


def test_trading_and_signal_lines():
    import pandas as pd

    assert ex.trading_line(1.54) == ("The fund trades only when the mix drifts more than 5 percentage points from "
                                     "its target, about 1.5 times a year.")
    october = pd.Timestamp("2026-10-31")
    assert ex.signal_line(october, False) == ("Market trend at the end of October 2026: up. The fund holds its full "
                                              "equity share.")
    assert ex.signal_line(october, True) == ("Market trend at the end of October 2026: down. The fund holds half its "
                                             "equity share.")


def test_the_disclaimer_names_the_period():
    assert ex.disclaimer("2006-10", "2026-10") == (
        "All figures are based on a historical backtest (Oct 2006 to Oct 2026), after ongoing costs and before taxes. "
        "Past performance does not predict future returns. This page is a university project, not investment advice.")
