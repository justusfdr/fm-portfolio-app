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
