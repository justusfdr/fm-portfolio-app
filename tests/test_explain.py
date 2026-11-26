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


def test_differences_use_the_displayed_values():
    assert ex.rounded_difference(0.096652, 0.093148, 4) == 0.0036          # 9.67% - 9.31%, not 0.35 pp


# ------------------------------------------------------------------ what each measure means

TRADING = {"trades": 31, "turnover_per_year": 1.3973, "cost_per_year": 0.0015, "average_equity_share": 0.89,
           "lowest_equity_share": 0.5, "highest_equity_share": 1.0, "share_of_months_trend_down": 0.22}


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
    assert ex._costs(TRADING, 0, 241).endswith("none of the return was lost to them. Fund costs and taxes are not included.")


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

