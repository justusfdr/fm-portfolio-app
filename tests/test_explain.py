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


def test_headline_compares_the_return_a_year_the_tile_shows():
    headline, detail = ex.verdict(STRATEGY, MARKET, "MSCI World")
    assert headline == ("A higher return a year than MSCI World, with smaller swings; its largest loss "
                        "was 25.0% against 48.9%.")
    assert detail == "Per unit of risk it earned more: Sharpe ratio 0.82 vs 0.64."


def test_headline_against_the_static_mix_has_larger_swings():
    headline, detail = ex.verdict(STRATEGY, STATIC, "the 75/25 mix")
    assert headline.startswith("A higher return a year than the 75/25 mix, with larger swings;")
    assert detail == "Per unit of risk it earned more: Sharpe ratio 0.82 vs 0.68."


def test_headline_when_the_return_a_year_is_lower():
    wild = measures(0.10, 0.30, 0.25, 0.058)
    calm = measures(0.09, 0.10, 0.60, 0.085)
    headline, detail = ex.verdict(wild, calm, "MSCI World")
    assert headline.startswith("A lower return a year than MSCI World, with larger swings;")
    assert detail == "Per unit of risk it earned less: Sharpe ratio 0.25 vs 0.60."


def test_headline_about_the_same_needs_a_difference_below_a_quarter_point():
    """9.67% against 9.45% is 0.22 pp: about the same; against 9.40% it is 0.27 pp: higher."""
    same_growth = measures(0.0983, 0.1064, 0.82, 0.0967)
    assert ex.verdict(same_growth, measures(0.0983, 0.1062, 0.82, 0.0945), "MSCI World")[0].startswith(
        "About the same return a year as MSCI World, with about the same swings;")
    headline, detail = ex.verdict(same_growth, measures(0.0983, 0.1062, 0.82, 0.0940), "MSCI World")
    assert headline.startswith("A higher return a year than MSCI World, with about the same swings;")
    assert detail == "Per unit of risk it earned the same: Sharpe ratio 0.82 vs 0.82."


def test_negative_sharpe_ratios_are_not_ranked():
    headline, detail = ex.verdict(measures(-0.01, 0.10, -0.25, -0.02), measures(-0.08, 0.15, -0.67, -0.09), "MSCI World")
    assert detail.startswith("Neither earned more than the risk-free rate in this period: Sharpe ratio −0.25 vs −0.67.")
    assert "Per unit of risk" not in detail


# ------------------------------------------------------------------ savings plan

PLAN_RESULT = {"paid_in": 186_000.0, "wealth_median": 333_780.0, "wealth_low": 190_018.0, "wealth_high": 613_968.0,
               "pension_median": 1_509.0, "pension_low": 859.0, "safe_rate": 0.0543}


def test_the_pension_sentence_names_the_condition_of_the_pension():
    text = ex.pension_sentence(PLAN_RESULT, end_age=85, safety=90)
    assert "The typical outcome pays a pension of about 1,510 € a month" in text
    assert "5.4% of the capital in the first year" in text
    assert "lasted to age 85 in 90% of the simulated retirements" in text
    assert "If markets disappoint, it pays about 860 €." in text


def test_wealth_is_rounded_to_thousands_and_small_wealth_to_hundreds():
    assert ex.wealth(329_139) == "329,000 €" and ex.wealth(611_704) == "612,000 €"
    assert ex.wealth(8_449) == "8,400 €" and ex.wealth(10_000) == "10,000 €" and ex.wealth(9_951) == "10,000 €"


def test_a_pension_is_rounded_to_ten_euros_and_a_tiny_one_reads_less_than_ten():
    assert ex.pension(1_495) == "1,500 €" and ex.pension(839) == "840 €"
    assert ex.pension(4.9) == "less than 10 €" and ex.pension(0) == "less than 10 €" and ex.pension(6) == "10 €"
    assert ex.pension_phrase(1_494) == "about 1,490 €" and ex.pension_phrase(3) == "less than 10 €"
    text = ex.pension_sentence({**PLAN_RESULT, "pension_median": 3.0, "pension_low": 1.0}, end_age=85, safety=90)
    assert "a pension of less than 10 € a month" in text and "If markets disappoint, it pays less than 10 €." in text


def test_the_paid_in_caption_gives_the_money_in_todays_money():
    assert ex.paid_in_caption(40, 0, 121_234) == "over 40 years (121,000 € in today's money)"
    assert ex.paid_in_caption(40, 20_000, 141_234) == \
        "over 40 years, 20,000 € of it at the start (141,000 € in today's money)"
    assert ex.paid_in_caption(1, 0, 6_000) == "over 1 year (6,000 € in today's money)"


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



# ------------------------------------------------------------------ who the fund is for

def test_who_for_names_the_client_of_the_prospectus():
    assert ex.who_for().startswith("Someone in their mid-twenties who has just started their first job in Germany")
    assert ex.who_for().endswith("they want one standing order and a rule that runs without them.")



# ------------------------------------------------------------------ the texts the page and the factsheet share

def test_the_rule_in_four_steps():
    steps = ex.rule_steps()
    assert [name for name, _ in steps] == ["Core holding", "Trend filter", "Defensive sleeve", "Glide path"]
    assert steps[0][1] == ("As long as the index stays above its 10-month average, which includes flat markets and "
                           "smaller setbacks, the fund holds only developed-market equities, through the MSCI World "
                           "ETF.")
    assert steps[1][1] == ("At each month-end the fund compares the index level with its own 10-month average. If "
                           "the level is below the average, the equity share is halved for the following month and "
                           "the proceeds go into the defensive sleeve, the bond-and-gold part of the portfolio.")
    assert steps[2][1] == ("Whatever is not in equities: 50% German 10-year government bonds (Bund) and 40% "
                           "euro-area AAA government bonds with two years to maturity, both held directly by the "
                           "fund, and 10% gold through a physically backed ETC.")
    assert steps[3][1] == ("The base equity share is 100% until age 50, falls linearly to 90% at 60 and 80% at 65, "
                           "and stays at 80% in retirement.")


def test_the_numbers_in_the_steps_follow_the_settings(monkeypatch):
    import strategy

    monkeypatch.setattr(strategy, "TREND_MONTHS", 12)
    monkeypatch.setattr(strategy, "GLIDE_PATH", [(45, 1.0), (55, 0.85), (67, 0.7)])
    steps = dict(ex.rule_steps())
    assert "its own 12-month average" in steps["Trend filter"]
    assert "above its 12-month average" in steps["Core holding"]
    assert steps["Glide path"] == ("The base equity share is 100% until age 45, falls linearly to 85% at 55 and 70% "
                                   "at 67, and stays at 70% in retirement.")
    assert ex.aims(-0.2, -0.4)[2][1].startswith("From age 45 the fund gradually reduces its equity share, to 70% at 67.")


def test_the_aims_name_the_falls_of_the_backtest():
    growth, losses, protection = ex.aims(-0.2512, -0.4908)
    assert [growth[0], losses[0], protection[0]] == ["Capital growth", "Limited losses", "Protection before retirement"]
    assert ("Over 2006–2026 this kept its largest fall to −25.1%, about half the market's −49.1%. The trade-off is "
            "a slower start when markets rebound sharply.") in losses[1]          # the prospectus's sentence
    assert "largest fall to −30.0%, against −40.0% for the market." in ex.aims(-0.30, -0.40)[1][1]   # not about half


def test_trading_and_signal_lines():
    import pandas as pd

    assert ex.trading_line(33, 2006) == ("Between switches, the fund trades back to target only when the equity "
                                         "share is more than 5 percentage points away: 33 reallocations since 2006.")
    october = pd.Timestamp("2026-10-31")
    assert ex.signal_line(october, False) == ("Market trend at the end of October 2026: up. The fund holds its full "
                                              "equity share.")
    assert ex.signal_line(october, True) == ("Market trend at the end of October 2026: down. The fund holds half its "
                                             "equity share.")


def test_the_disclaimer_names_the_period():
    assert ex.disclaimer("2006-10", "2026-10") == (
        "All figures are based on a historical backtest (Oct 2006 to Oct 2026), after ongoing costs and before taxes. "
        "Past performance does not predict future returns. This page is a university project, not investment advice.")
