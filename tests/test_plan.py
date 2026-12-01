"""The savings plan: its parts by hand, and its results against the notebook."""

import numpy as np
import pandas as pd
import pytest

import backtest as bt
import data
import explain as ex
import plan
import strategy

PLAN_A, PLAN_B = [(25, 200.0)], strategy.PLANS["Plan B: 200 € rising to 500 €"]
VARIANTS = {"Strategie (Lebenszyklus)": plan.LIFECYCLE, "Strategie ohne Absenkung": plan.CONSTANT,
            "100 % Aktien": plan.EQUITY, "Statisch 75/25": plan.STATIC}
RESULTS = {"wealth_median": "Vermögen real Median (€)", "wealth_low": "Vermögen real P10 (€)",
           "wealth_high": "Vermögen real P90 (€)", "wealth_median_nominal": "Vermögen bei Rentenbeginn nominal Median (€)",
           "probability_below_paid_in": "Wkt. real unter Einzahlungen", "safe_rate": "Sichere Entnahmerate",
           "pension_median": "Rente pro Monat real, Median-Kapital (€)",
           "pension_low": "Rente pro Monat real, P10-Kapital (€)", "paid_in": "Einzahlungen gesamt (€)"}


@pytest.fixture(scope="module")
def bond_return(curve):
    return data.expected_bond_return(curve)


# ------------------------------------------------------------------ parts

def test_contributions_follow_the_schedule():
    a, b = plan.contributions(480, 25, PLAN_A), plan.contributions(480, 25, PLAN_B)
    assert a.sum() == 96_000 and b.sum() == 186_000
    assert b[59] == 200 and b[60] == 300                         # the month of the 30th birthday
    assert b[179] == 300 and b[180] == 400 and b[299] == 400 and b[300] == 500
    late = plan.contributions(120, 45, PLAN_B)                    # starting at 45: 400 until 50, then 500
    assert late[0] == 400 and late[60] == 500


def test_stepped_contributions_rise_every_few_years():
    paid = plan.stepped_contributions(60, first=200.0, step=50.0, step_years=2)
    assert paid[:24].tolist() == [200.0] * 24 and paid[24] == 250 and paid[48] == 300
    assert (plan.stepped_contributions(36, 300.0, 0.0, 2) == 300).all()


def test_weights_move_along_the_glide_path():
    path = strategy.GLIDE_PATH
    assert plan.block_weights(40, plan.LIFECYCLE, path) == {"rule_100": 1.0}
    assert plan.block_weights(55, plan.LIFECYCLE, path) == pytest.approx({"rule_100": 0.5, "rule_90": 0.5})
    assert plan.block_weights(62, plan.LIFECYCLE, path) == pytest.approx({"rule_90": 0.6, "rule_80": 0.4})
    assert plan.block_weights(70, plan.LIFECYCLE, path) == {"rule_80": 1.0}
    assert plan.block_weights(70, plan.CONSTANT, path) == {"rule_100": 1.0}
    assert plan.block_weights(70, plan.EQUITY, path) == {"equity": 1.0}
    flat = [(50, 1.0), (60, 1.0), (65, 0.8)]                       # two points with the same share
    assert plan.block_weights(55, plan.LIFECYCLE, flat) == {"rule_100": 1.0}


def test_weights_give_the_base_equity_share_of_the_glide_path():
    """Flat before the first and after the last point of the glide path, a straight line between them."""
    base = {bt.block_name(share): share for _, share in strategy.GLIDE_PATH}
    for age, share in ((25, 1.0), (50, 1.0), (55, 0.95), (60, 0.90), (62.5, 0.85), (65, 0.80), (85, 0.80)):
        weights = plan.block_weights(age, plan.LIFECYCLE, strategy.GLIDE_PATH)
        assert sum(weight * base[name] for name, weight in weights.items()) == pytest.approx(share)


def test_weight_matrix_rows_add_up_to_one(blocks):
    columns = list(blocks.returns.columns)
    for variant in plan.VARIANTS:
        weights = plan.weight_matrix(columns, variant, 480, 25, strategy.GLIDE_PATH)
        assert weights.sum(axis=1) == pytest.approx(1.0)
    lifecycle = plan.weight_matrix(columns, plan.LIFECYCLE, 480, 25, strategy.GLIDE_PATH)
    assert lifecycle[0].tolist() == [1, 0, 0, 0, 0] and lifecycle[-1, 2] == pytest.approx(1 - 1 / 60)


def test_shifted_returns_hit_the_target_growth():
    r = np.random.default_rng(2).normal(0.008, 0.04, 241)
    shifted = plan.shift_to_growth(r, 0.05)
    assert np.prod(1 + shifted) ** (12 / 241) - 1 == pytest.approx(0.05, abs=1e-10)
    assert np.std(shifted) == pytest.approx(np.std(r))             # the ups and downs are unchanged


def test_cautious_expectations(blocks, bond_return):
    expected = plan.expected_returns(blocks.shares, bond_return, 0.04)
    assert expected["equity"] == pytest.approx(bond_return + 0.04)
    defensive = 0.9 * bond_return + 0.1 * 0.02
    assert expected["static"] == pytest.approx(0.75 * (bond_return + 0.04) + 0.25 * defensive)
    assert expected["rule_100"] < expected["equity"]               # no credit for timing


def test_drawn_paths_are_blocks_of_consecutive_months():
    draws = plan.draw_months(480, 241, 50, seed=1)
    assert draws.shape == (50, 480) and draws.min() >= 0 and draws.max() <= 240
    inside_block = np.diff(draws, axis=1)[:, [i for i in range(479) if (i + 1) % 12]]
    assert (inside_block == 1).all()
    assert np.array_equal(draws, plan.draw_months(480, 241, 50, seed=1))
    assert not np.array_equal(draws, plan.draw_months(480, 241, 50, seed=2))


# ------------------------------------------------------------------ against the notebook

@pytest.mark.parametrize("schedule, name", [(PLAN_A, "A"), (PLAN_B, "B")])
def test_simulation_matches_the_notebook(blocks, bond_return, tables, schedule, name):
    """All four variants and both return assumptions against the notebook's plan function (plan_sim),
    called with the paths and the seed of the notebook's savings-plan tables."""
    paid = plan.contributions(480, 25, schedule)
    for theirs, variant in VARIANTS.items():
        for kind, key in (("cautious", "fwd"), ("historical", "hist")):
            result = plan.simulate_plan(blocks.returns, blocks.shares, blocks.fees, paid=paid, variant=variant,
                                        kind=kind, bond_return=bond_return)
            reference = tables["plans"][f"{name}|{theirs}|{key}"]
            for mine, column in RESULTS.items():
                assert result[mine] == pytest.approx(reference[column], rel=1e-9), (theirs, kind, mine)


@pytest.mark.parametrize("schedule, name", [(PLAN_A, "A: 200 € konstant"), (PLAN_B, "B: Staffel 200-500 €")])
def test_simulation_gives_the_notebooks_savings_plan_tables(blocks, bond_return, tables, schedule, name):
    """The table the prospectus quotes (Section 9: wealth at retirement and withdrawal), as the notebook
    prints them: wealth in thousands of euros, the withdrawal rate and the pensions."""
    paid = plan.contributions(480, 25, schedule)
    for theirs, variant in VARIANTS.items():
        for kind, assumption in (("cautious", "Vorsichtig (Zinskurve)"), ("historical", "Historische Renditen")):
            result = plan.simulate_plan(blocks.returns, blocks.shares, blocks.fees, paid=paid, variant=variant,
                                        kind=kind, bond_return=bond_return)
            saving = tables["plan_tables"]["saving"][f"{assumption}|{name}|{theirs}"]
            withdrawal = tables["plan_tables"]["withdrawal"][f"{assumption}|{name}|{theirs}"]
            for mine, column in (("paid_in", "Einzahlungen (T€)"), ("wealth_low", "Real P10 (T€)"),
                                 ("wealth_median", "Real Median (T€)"), ("wealth_high", "Real P90 (T€)"),
                                 ("wealth_median_nominal", "Median nominal (T€)")):
                assert result[mine] / 1e3 == pytest.approx(saving[column], rel=1e-9), (theirs, kind, mine)
            assert result["probability_below_paid_in"] == pytest.approx(saving["Wkt. real unter Einzahlungen"], abs=1e-12)
            assert result["wealth_median"] / 1e3 == pytest.approx(withdrawal["Kapital 65 Median (T€)"], rel=1e-9)
            assert result["safe_rate"] == pytest.approx(withdrawal["Sichere Rate (90 %)"], rel=1e-9)
            assert result["pension_median"] == pytest.approx(withdrawal["Rente/Monat bei Median-Kapital (€)"], rel=1e-9)
            assert result["pension_low"] == pytest.approx(withdrawal["Rente/Monat bei P10-Kapital (€)"], rel=1e-9)


def test_lowest_point_matches_the_notebook(blocks, bond_return, tables):
    """The notebook's lifecycle comparison (Section 9, lc_sim): the lowest value against the money paid in,
    one per path, and of these the 10th percentile, on the 5,000 paths of the savings-plan tables.

    lc_sim calibrates the static mix with the equity share it held on average, not with its target of 75%,
    so the app is run here with blocks.held_shares. The notebook builds the strategy's series with base 90%
    and 80% a second time for this table, with a trend filter that only starts in January 2006; its median
    with the glide path therefore differs from the app's by a few euros. The other medians agree exactly.
    """
    settings = tables["lowest_point_defaults"]
    assert (settings["paths"], settings["seed"]) == (strategy.PLAN_PATHS, strategy.PLAN_SEED)
    rules = (("F GEWÄHLT", plan.LIFECYCLE), ("Strategie ohne Absenkung", plan.CONSTANT),
             ("Referenz: 100 % Aktien", plan.EQUITY), ("Referenz: statisch 75/25", plan.STATIC))
    for schedule, name in ((PLAN_A, "Plan A"), (PLAN_B, "Plan B")):
        paid = plan.contributions(480, 25, schedule)
        for theirs, variant in rules:
            result = plan.simulate_plan(blocks.returns, blocks.held_shares, blocks.held_fees, paid=paid,
                                        variant=variant, bond_return=bond_return, n_paths=settings["paths"],
                                        seed=settings["seed"])
            reference = tables["lowest_point"][f"{theirs}|{name}"]
            assert result["lowest_ratio_low"] == pytest.approx(
                reference["Tiefster Stand/Einzahlungen, schlechte 10 %"], rel=1e-9), (name, variant)
            median = pytest.approx(reference["Median mit 65 (T€)"], rel=1e-4 if variant == plan.LIFECYCLE else 1e-9)
            assert result["wealth_median"] / 1e3 == median, (name, variant)


def test_lowest_point_of_plan_b_reads_as_in_the_notebook(blocks, bond_return, tables):
    """On the page's 5,000 paths the lowest point of Plan B rounds to the notebook's two decimals
    (0.82 for the strategy, 0.63 for 100% equities, 0.76 for the static mix)."""
    paid = plan.contributions(480, 25, PLAN_B)
    for theirs, variant in (("F GEWÄHLT", plan.LIFECYCLE), ("Referenz: 100 % Aktien", plan.EQUITY),
                            ("Referenz: statisch 75/25", plan.STATIC)):
        result = plan.simulate_plan(blocks.returns, blocks.shares, blocks.fees, paid=paid, variant=variant,
                                    bond_return=bond_return)
        reference = tables["lowest_point"][f"{theirs}|Plan B"]["Tiefster Stand/Einzahlungen, schlechte 10 %"]
        assert round(result["lowest_ratio_low"], 2) == round(reference, 2), variant


def test_plan_defaults_are_the_notebooks(tables):
    defaults = tables["plan_defaults"]
    assert (strategy.PLAN_PATHS, strategy.PLAN_SEED, strategy.PLAN_BLOCK) == \
        (defaults["paths"], defaults["seed"], defaults["block"])
    assert (strategy.INFLATION, strategy.EQUITY_RISK_PREMIUM) == (defaults["inflation"], defaults["risk_premium"])


def test_the_historical_assumption_uses_the_returns_as_they_are(blocks, bond_return):
    """The series are already net of ongoing costs, so the historical case deducts nothing more."""
    historical = plan.calibrate(blocks.returns, blocks.shares, blocks.fees, "historical", bond_return)
    assert np.array_equal(historical, blocks.returns.to_numpy())


def test_the_cautious_assumption_deducts_the_ongoing_costs_once(blocks, bond_return):
    """Shifted so that each series grows at its cautious expectation less its ongoing cost, a year."""
    cautious = plan.calibrate(blocks.returns, blocks.shares, blocks.fees, "cautious", bond_return)
    expected = plan.expected_returns(blocks.shares, bond_return, strategy.EQUITY_RISK_PREMIUM)
    assert blocks.fees["equity"] == pytest.approx(0.0020) and blocks.fees["static"] == pytest.approx(bt.ongoing_cost(0.75))
    for k, name in enumerate(blocks.returns.columns):
        growth = np.prod(1 + cautious[:, k]) ** (12 / len(cautious)) - 1
        assert growth == pytest.approx(expected[name] - blocks.fees[name], abs=1e-10), name


def test_the_historical_plan_by_hand_deducts_no_cost():
    """Two months at 1% and -2%, 100 € paid in at the start of each: the return is used as it is."""
    history = pd.DataFrame({"equity": [0.01, -0.02]}, index=pd.date_range("2025-11-30", periods=2, freq="ME"))
    result = plan.historical_plan(history, paid=np.array([100.0, 100.0]), variant=plan.EQUITY, glide_path=[(50, 1.0)])
    assert result["end_value"] == pytest.approx((100 * 1.01 + 100) * 0.98)


def test_historical_plan_matches_the_notebook(blocks, tables):
    for schedule, name in ((PLAN_A, "A: 200 € konstant"), (PLAN_B, "B: Staffel 200-500 €")):
        paid = plan.contributions(240, 25, schedule)
        for theirs, variant in VARIANTS.items():
            result = plan.historical_plan(blocks.returns, paid=paid, variant=variant)
            reference = tables["historical_plan"][f"{name}|{theirs}"]
            assert result["end_value"] / 1e3 == pytest.approx(reference["Endwert nominal (T€)"], rel=1e-9)
            assert result["end_value_real"] / 1e3 == pytest.approx(reference["Endwert real, heutige € (T€)"], rel=1e-9)
            assert result["multiple"] == pytest.approx(reference["Vielfaches der Einzahlungen"], rel=1e-9)
            assert result["money_weighted_return"] == pytest.approx(reference["IRR p. a."], rel=1e-8)
            assert result["lowest_ratio"] == pytest.approx(reference["Tiefster Stand Wert/Einzahlungen"], rel=1e-9)


def test_crash_at_three_ages_matches_the_notebook(blocks, bond_return, tables):
    """The notebook builds its strategy series for this test a second time, with a trend filter that
    only starts in January 2006. Its wealth differs from the app's by a few euros, so the match is to
    four digits and the page shows these amounts rounded to 1,000 €. 100% equities and the static
    mix agree exactly.
    """
    paid = plan.contributions(480, 25, PLAN_B)
    names = {plan.LIFECYCLE: "F GEWÄHLT", plan.EQUITY: "Referenz: 100 % Aktien", plan.STATIC: "Referenz: statisch 75/25"}
    for age in (28, 45, 60):
        for variant, theirs in names.items():
            result = plan.crash_scenario(blocks.returns, blocks.held_shares, blocks.held_fees, paid=paid,
                                         crash_age=age, variant=variant, bond_return=bond_return)
            reference = tables["crash"][f"Crash mit {age} Jahren|{theirs}"]
            assert result["wealth_calm"] / 1e3 == pytest.approx(reference["Vermögen 65 ohne Crash (T€)"], rel=1e-4)
            assert result["wealth_crash"] / 1e3 == pytest.approx(reference["Vermögen 65 mit Crash (T€)"], rel=1e-4)
            assert result["change"] == pytest.approx(reference["Verlust durch den Crash"], abs=5e-5)
            assert ex.percent(result["change"], 1) == ex.percent(reference["Verlust durch den Crash"], 1)
            for ours, key in (("wealth_calm", "Vermögen 65 ohne Crash (T€)"), ("wealth_crash", "Vermögen 65 mit Crash (T€)")):
                assert round(result[ours], -3) == round(reference[key] * 1e3, -3)       # as shown on the page
                if variant != plan.LIFECYCLE:
                    assert result[ours] / 1e3 == pytest.approx(reference[key], rel=1e-9)


# ------------------------------------------------------------------ behaviour

def test_simulation_is_repeatable_and_reacts_to_its_inputs(blocks, bond_return):
    run = lambda **kw: plan.simulate_plan(blocks.returns, blocks.shares, blocks.fees, bond_return=bond_return,
                                          n_paths=300, **{"paid": plan.contributions(480, 25, PLAN_A), **kw})
    base = run()
    assert run()["wealth_median"] == base["wealth_median"]
    assert run(seed=8)["wealth_median"] != base["wealth_median"]
    assert run(paid=plan.contributions(480, 25, PLAN_B))["wealth_median"] > base["wealth_median"]
    assert run(start_capital=10_000.0)["wealth_median"] > base["wealth_median"]
    assert run(risk_premium=0.05)["wealth_median"] > base["wealth_median"]
    assert run(inflation=0.03)["wealth_median"] < base["wealth_median"]
    assert run(safety=95)["safe_rate"] < base["safe_rate"]
    assert base["wealth_low"] < base["wealth_median"] < base["wealth_high"]
    assert base["bands"].shape == (480, 3) and (np.diff(base["bands"][-1]) > 0).all()
    assert base["bands"][-1, 1] == pytest.approx(base["wealth_median"])


def test_lowest_point_by_hand():
    """With the same return in every month all paths are alike, so the lowest point can be worked out by hand."""
    def lowest(monthly_return: float, paid: np.ndarray, capital: float = 0.0) -> float:
        history = pd.DataFrame({"equity": np.full(24, monthly_return)})
        return plan.simulate_plan(history, {"equity": 1.0}, {"equity": 0.0}, paid=paid, variant=plan.EQUITY,
                                  kind="historical", bond_return=0.03, start_age=64, retirement_age=65, end_age=66,
                                  n_paths=20, start_capital=capital)["lowest_ratio_low"]

    monthly = np.full(12, 100.0)
    # prices fall 1% a month: after the twelfth payment the portfolio is furthest below the 1,200 € paid in
    assert lowest(-0.01, monthly) == pytest.approx(sum(100 * 0.99 ** k for k in range(1, 13)) / 1200)
    assert lowest(0.01, monthly) == pytest.approx(1.01)            # prices rise: the first month-end is the lowest
    assert lowest(-0.01, np.zeros(12), capital=1000.0) == pytest.approx(0.99 ** 12)   # starting capital is paid in
    assert np.isnan(lowest(-0.01, np.zeros(12)))                   # nothing paid in: there is no lowest point


def test_a_crash_late_in_life_costs_more_than_an_early_one(blocks, bond_return):
    paid = plan.contributions(480, 25, PLAN_B)
    crash = lambda age, variant: plan.crash_scenario(blocks.returns, blocks.held_shares, blocks.held_fees, paid=paid,
                                                     crash_age=age, variant=variant, bond_return=bond_return)
    assert crash(60, plan.LIFECYCLE)["change"] < crash(28, plan.LIFECYCLE)["change"] < 0
    assert crash(60, plan.EQUITY)["change"] < crash(60, plan.LIFECYCLE)["change"]      # the strategy loses less
    assert crash(64, plan.LIFECYCLE)["crash_months"] == 12                         # cut off at retirement
    assert crash(45, plan.LIFECYCLE)["crash"][:12 * 19].tolist() == crash(45, plan.LIFECYCLE)["calm"][:12 * 19].tolist()


def test_months_without_any_payment_are_left_out_of_the_lowest_point(blocks, bond_return):
    """A plan that starts with 0 euros: no division by zero, and the lowest point counts from the first payment."""
    paid = plan.stepped_contributions(240, first=0.0, step=100.0, step_years=2)
    with np.errstate(all="raise"):
        history = plan.historical_plan(blocks.returns, paid=paid)
        simulated = plan.simulate_plan(blocks.returns, blocks.shares, blocks.fees, paid=paid, bond_return=bond_return,
                                       retirement_age=45, n_paths=200)
    assert 0 < history["lowest_ratio"] < 2 and simulated["wealth_median"] > 0
    assert 0 < simulated["lowest_ratio_low"] < 2
    nothing_yet = plan.historical_plan(blocks.returns, paid=np.zeros(12), start_capital=1000.0)
    assert np.isnan(plan.historical_plan(blocks.returns, paid=np.full(6, 100.0))["lowest_ratio"])
    assert nothing_yet["end_value"] > 0


def test_contributions_must_cover_every_month_of_saving(blocks, bond_return):
    with pytest.raises(ValueError):
        plan.simulate_plan(blocks.returns, blocks.shares, blocks.fees, paid=np.full(100, 200.0),
                           bond_return=bond_return)
