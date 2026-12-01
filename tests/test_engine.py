"""The engine against numbers worked out by hand."""

import numpy as np
import pandas as pd
import pytest

import backtest as bt
import strategy


def months(n: int, start: str = "2020-01-31") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="ME")


# ------------------------------------------------------------------ the rule

def test_defensive_part_is_50_40_10():
    weights = bt.defensive_weights()
    assert weights == pytest.approx({"bund_10y": 0.5, "euro_2y": 0.4, "gold": 0.1})
    returns = pd.DataFrame({"bund_10y": [0.02], "euro_2y": [0.01], "gold": [-0.03]})
    assert bt.defensive_return(returns).iloc[0] == pytest.approx(0.5 * 0.02 + 0.4 * 0.01 + 0.1 * -0.03)


def test_trend_signal_uses_the_previous_month_end():
    level = pd.Series([10.0, 12.0, 9.0, 8.0, 11.0, 12.0], index=months(6))
    # 2-month average: -, 11, 10.5, 8.5, 9.5, 11.5 -> below it at the end of months 3 and 4
    assert bt.trend_is_down(level, months=2, lag=0).tolist() == [False, False, True, True, False, False]
    assert bt.trend_is_down(level, months=2, lag=1).tolist() == [False, False, False, True, True, False]


def test_target_share_is_cut_while_the_trend_is_down():
    level = pd.Series([10.0, 12.0, 9.0, 8.0, 11.0, 12.0], index=months(6))
    target = bt.target_equity_share(level, level.index, base=0.9, months=2, risk_off=0.5)
    assert target.tolist() == pytest.approx([0.9, 0.9, 0.9, 0.45, 0.45, 0.9])


def test_the_rule_never_uses_later_data(returns):
    """Cutting the data off at any month leaves every earlier month unchanged."""
    full = bt.run_rule(returns)
    for cut in ("2008-06-30", "2012-01-31", "2020-03-31", "2025-12-31"):
        part = bt.run_rule(returns.loc[:cut])
        pd.testing.assert_frame_equal(part, full.loc[:cut])


# ------------------------------------------------------------------ the simulation

def test_simulation_trades_only_outside_the_band():
    index = months(4)
    equity = pd.Series([0.20, 0.20, -0.10, 0.0], index=index)
    defensive = pd.Series(0.0, index=index)
    target = pd.Series(0.5, index=index)
    run = bt.simulate(equity, defensive, target, band=0.05, cost=0.01, ongoing_equity=0.0, ongoing_defensive=0.0)
    assert (run["ongoing"] == 0).all()

    # month 1: bought at 50%, free of charge
    assert run["traded"].iloc[0] == 0 and run["net"].iloc[0] == pytest.approx(0.10)
    weight_2 = 0.5 * 1.2 / 1.10                               # 54.5%: inside the band, so no trade
    assert run["equity_share"].iloc[1] == pytest.approx(weight_2)
    assert run["traded"].iloc[1] == 0
    gross_2 = weight_2 * 0.20
    weight_3 = weight_2 * 1.2 / (1 + gross_2)                 # 59.0%: more than 5 points above 50%
    assert weight_3 - 0.5 > 0.05
    assert run["equity_share"].iloc[2] == 0.5                 # reset to the target
    assert run["traded"].iloc[2] == pytest.approx(2 * (weight_3 - 0.5))
    assert run["gross"].iloc[2] == pytest.approx(0.5 * -0.10)
    assert run["net"].iloc[2] == pytest.approx(0.5 * -0.10 - 0.01 * 2 * (weight_3 - 0.5))
    assert run["traded"].iloc[3] == 0


def test_ongoing_costs_by_hand():
    """0.20% a year on the equity part, 0.012% on the defensive part, a twelfth a month at the weights held."""
    assert bt.defensive_ongoing_cost() == pytest.approx(0.1 * 0.0012)             # 10% gold ETC, bonds held directly
    assert bt.ongoing_cost(0.75) == pytest.approx(0.75 * 0.0020 + 0.25 * 0.00012)
    index = months(2)
    equity, defensive = pd.Series([0.10, 0.0], index=index), pd.Series([0.0, 0.01], index=index)
    run = bt.simulate(equity, defensive, pd.Series(0.5, index=index), band=0.05)
    first = (0.5 * 0.0020 + 0.5 * 0.00012) / 12
    assert run["gross"].iloc[0] == pytest.approx(0.05)
    assert run["ongoing"].iloc[0] == pytest.approx(first)
    assert run["net"].iloc[0] == pytest.approx(0.05 - first)
    weight = 0.5 * 1.10 / 1.05                       # drifts with the return before costs: 52.4%, inside the band
    assert run["equity_share"].iloc[1] == pytest.approx(weight) and run["traded"].iloc[1] == 0
    second = (weight * 0.0020 + (1 - weight) * 0.00012) / 12
    assert run["ongoing"].iloc[1] == pytest.approx(second)
    assert run["net"].iloc[1] == pytest.approx((1 - weight) * 0.01 - second)


def test_a_fully_invested_portfolio_does_not_drift():
    index = months(12)
    rng = np.random.default_rng(1)
    equity = pd.Series(rng.normal(0.01, 0.05, 12), index=index)
    run = bt.simulate(equity, pd.Series(0.001, index=index), pd.Series(1.0, index=index))
    assert (run["equity_share"] == 1.0).all() and (run["traded"] == 0).all()
    assert run["gross"].to_numpy() == pytest.approx(equity.to_numpy())
    assert run["net"].to_numpy() == pytest.approx(equity.to_numpy() - 0.0020 / 12)   # the ETF's ongoing cost


def test_the_market_is_net_of_the_etf_cost(returns):
    market = bt.market_return(returns).dropna()
    gap = returns["equity"].reindex(market.index) - market
    assert len(market) > 241 and gap.to_numpy() == pytest.approx(np.full(len(market), 0.0020 / 12), rel=1e-9)
    result = bt.evaluate_scenario(returns)
    assert result["series"]["market"].equals(market.reindex(result["run"].index))


def test_trading_cost_only_lowers_the_months_with_a_trade(returns):
    free, charged = bt.run_rule(returns, cost_bps=0), bt.run_rule(returns, cost_bps=25)
    assert (free["traded"] == charged["traded"]).all()
    assert (free["net"] - charged["net"]).to_numpy() == pytest.approx((0.0025 * charged["traded"]).to_numpy())


def test_a_factor_of_one_switches_the_filter_off(returns):
    run = bt.run_rule(returns, risk_off=1.0)
    assert (run["traded"] == 0).all()
    assert run["net"].to_numpy() == pytest.approx(bt.market_return(returns).reindex(run.index).to_numpy(), rel=1e-12)


# ------------------------------------------------------------------ performance measures

def test_performance_measures_by_hand():
    r = pd.Series([-0.10, 0.05, 0.02, 0.10], index=months(4))
    rf = pd.Series(0.001, index=r.index)
    stats = bt.performance(r, rf)
    assert stats["Average return"] == pytest.approx(12 * 0.0175)
    assert stats["Volatility"] == pytest.approx(np.std([-0.10, 0.05, 0.02, 0.10], ddof=1) * np.sqrt(12))
    assert stats["Sharpe ratio"] == pytest.approx(12 * (0.0175 - 0.001) / stats["Volatility"])
    assert stats["Compound growth"] == pytest.approx((0.9 * 1.05 * 1.02 * 1.10) ** 3 - 1)
    assert stats["Maximum drawdown"] == pytest.approx(-0.10)      # measured from the starting value of 1
    assert stats["Worst month"] == -0.10


def test_growth_of_one_starts_at_one_a_month_before_the_first_return():
    r = pd.Series([0.10, -0.50], index=months(2))
    wealth = bt.growth_of_one(r)
    assert wealth.index[0] == pd.Timestamp("2019-12-31") and wealth.iloc[0] == 1.0
    assert wealth.tolist() == pytest.approx([1.0, 1.1, 0.55])
    assert bt.drawdown(r).tolist() == pytest.approx([0.0, 0.0, -0.5])


def test_drawdown_counts_from_the_starting_value():
    """A loss in the very first month is a loss from the money invested, so it is part of the drawdown."""
    r = pd.Series([-0.10, 0.05, 0.02, 0.10, -0.03], index=months(5))
    assert bt.drawdown(r).iloc[1:].tolist() == pytest.approx([-0.10, 0.9 * 1.05 - 1, 0.9 * 1.05 * 1.02 - 1, 0.0,
                                                              -0.03])
    rf = pd.Series(0.0, index=r.index)
    assert bt.performance(r, rf)["Maximum drawdown"] == pytest.approx(-0.10)
    assert bt.longest_time_below_high(r) == 3
    episode = bt.drawdown_episode(r)
    assert episode["peak"] == r.index[0] - pd.offsets.MonthEnd(1)             # the starting value
    assert episode["trough"] == r.index[0] and episode["recovery"] == r.index[3]
    assert bt.drawdown_episode(pd.Series([0.1, -0.2, 0.05], index=months(3)))["recovery"] is None


def test_building_block_statistics_by_hand():
    index = months(3)
    frame = pd.DataFrame({"equity": [0.10, -0.10, 0.10], "bund_10y": [-0.02, 0.02, -0.02],
                          "euro_2y": [0.01, 0.03, 0.01], "gold": [0.10, -0.10, 0.10]}, index=index)
    stats = bt.block_statistics(frame)
    assert stats.loc["bund_10y", "Correlation with equities"] == pytest.approx(-1.0)
    assert stats.loc["gold", "Correlation with equities"] == pytest.approx(1.0)
    assert stats.loc["bund_10y", "Compound growth"] == pytest.approx((0.98 * 1.02 * 0.98) ** 4 - 1)
    assert stats.loc["euro_2y", "Volatility"] == pytest.approx(np.std([0.01, 0.03, 0.01], ddof=1) * np.sqrt(12))


def test_trailing_returns_by_hand():
    frame = pd.DataFrame({"a": 0.01, "b": [0.0] * 12 + [0.02] * 12}, index=months(24))
    trailing = bt.trailing_returns(frame, [1, 2, 3])
    assert trailing.loc["1Y"].tolist() == pytest.approx([1.01 ** 12 - 1, 1.02 ** 12 - 1])
    assert trailing.loc["2Y", "b"] == pytest.approx(1.02 ** 6 - 1)            # a year: the square root of two years
    assert trailing.loc["3Y"].isna().all()                                    # the sample is shorter


def test_alpha_and_beta_are_recovered_from_a_constructed_series():
    index = months(120, "2010-01-31")
    rng = np.random.default_rng(7)
    rf = pd.Series(0.002, index=index)
    benchmark = pd.Series(rng.normal(0.006, 0.04, 120), index=index)
    strategy_returns = rf + 0.001 + 0.6 * (benchmark - rf)        # alpha 1.2% a year, beta 0.6, no noise
    measures = bt.relative(strategy_returns, benchmark, rf)
    assert measures["Alpha"] == pytest.approx(0.012)
    assert measures["Beta"] == pytest.approx(0.6)
    active = strategy_returns - benchmark
    assert measures["Tracking error"] == pytest.approx(active.std() * np.sqrt(12))
    assert measures["Information ratio"] == pytest.approx(active.mean() * 12 / (active.std() * np.sqrt(12)))


def test_both_forms_of_the_information_ratio():
    index = months(240, "2005-01-31")
    rng = np.random.default_rng(3)
    rf = pd.Series(0.001, index=index)
    benchmark = pd.Series(rng.normal(0.007, 0.04, 240), index=index)
    noise = pd.Series(rng.normal(0.0, 0.01, 240), index=index)
    strategy_returns = rf + 0.002 + 0.7 * (benchmark - rf) + noise
    measures = bt.relative(strategy_returns, benchmark, rf)
    x, y = (benchmark - rf).to_numpy(), (strategy_returns - rf).to_numpy()
    beta, alpha = np.polyfit(x, y, 1)
    residual = y - alpha - beta * x
    standard_error = np.sqrt((residual ** 2).sum() / (240 - 2))   # of the regression: two coefficients estimated
    assert measures["Appraisal ratio"] == pytest.approx(alpha * 12 / (standard_error * np.sqrt(12)))
    assert measures["Appraisal ratio"] != pytest.approx(measures["Information ratio"])


def test_a_benchmark_against_itself():
    r = pd.Series(np.random.default_rng(0).normal(0.01, 0.03, 60), index=months(60))
    measures = bt.relative(r, r, pd.Series(0.0, index=r.index))
    assert measures["Alpha"] == 0 and measures["Beta"] == 1 and np.isnan(measures["Information ratio"])


def test_newey_west_coefficients_are_ordinary_least_squares():
    rng = np.random.default_rng(5)
    x = rng.normal(size=200)
    y = 0.3 + 1.7 * x + rng.normal(scale=0.5, size=200)
    coefficients, errors = bt.newey_west(y, x)
    slope, constant = np.polyfit(x, y, 1)
    assert coefficients == pytest.approx([constant, slope])
    assert (errors > 0).all()


def test_risk_classes_follow_the_volatility_bands():
    assert [bt.risk_class(v) for v in (0.004, 0.01, 0.04, 0.08, 0.12, 0.20, 0.30)] == [1, 2, 3, 4, 5, 6, 7]
    assert bt.risk_class(0.10) == 5 and bt.risk_class(0.0999) == 4


def test_period_helpers():
    r = pd.Series(0.01, index=months(24, "2020-01-31"))
    assert len(bt.window(r, "2020-03", "2020-05")) == 3
    assert bt.period_return(r, "2020-01", "2020-12") == pytest.approx(1.01 ** 12 - 1)
    assert bt.period_return(r, "2019-12", "2020-03") is None      # starts before the sample
    assert bt.calendar_year_returns(r).tolist() == pytest.approx([1.01 ** 12 - 1] * 2)
    assert bt.longest_time_below_high(pd.Series([0.1, -0.2, 0.05, 0.3, -0.01], index=months(5))) == 2


# ------------------------------------------------------------------ one scenario

def test_scenario_is_consistent(returns):
    result = bt.evaluate_scenario(returns)
    assert list(result["series"].columns) == ["strategy", "static", "market", "matched"]
    assert len(result["run"]) == 241 and result["run"].index[0] == pd.Timestamp("2006-10-31")
    trading = result["trading"]
    assert trading["trades"] == int((result["run"]["traded"] > 0).sum())
    assert trading["cost_per_year"] == 0                                    # no trading cost in the base case
    assert 0.0017 < trading["ongoing_cost_per_year"] < 0.0019                # about 0.18% a year
    assert (1 + result["run"]["gross"]).prod() > (1 + result["run"]["net"]).prod()      # costs lower the result
    assert result["relative"]["market"]["market"]["Beta"] == 1.0
    charged = bt.evaluate_scenario(returns, cost_bps=10)
    assert 0 < charged["trading"]["cost_per_year"] < 0.005
    assert charged["trading"]["ongoing_cost_per_year"] == trading["ongoing_cost_per_year"]   # the same weights


def test_breakeven_cost_makes_the_final_values_equal(returns):
    result = bt.evaluate_scenario(returns)
    run, market = result["run"], result["series"]["market"]
    bps = bt.breakeven_cost_bps(run, market)
    at_breakeven = (1 + run["gross"] - run["ongoing"] - bps / 1e4 * run["traded"]).prod()
    assert 0 < bps < 500 and at_breakeven == pytest.approx((1 + market).prod(), rel=1e-9)
    assert bt.breakeven_cost_bps(run, run["gross"] + 0.001) is None          # behind even without costs
    assert bt.breakeven_cost_bps(run, run["gross"] - 0.01) == np.inf         # ahead at any cost tested
    static = bt.evaluate_scenario(returns, risk_off=1.0)                      # no trades: no cost can matter
    assert bt.breakeven_cost_bps(static["run"], static["run"]["net"] - 0.001) == np.inf


def test_breakeven_against_the_static_mix_charges_both(returns):
    """The static mix trades too, so a higher cost per euro traded is charged to both portfolios."""
    result = bt.evaluate_scenario(returns)
    run, mix = result["run"], result["static_run"]
    bps = bt.breakeven_cost_bps(run, mix)
    final = lambda frame: (1 + frame["gross"] - frame["ongoing"] - bps / 1e4 * frame["traded"]).prod()
    assert final(run) == pytest.approx(final(mix), rel=1e-9)
    assert bps > bt.breakeven_cost_bps(run, result["series"]["static"])      # than with the mix kept at no cost
    assert bt.breakeven_cost_bps(mix, mix) is None                            # no lead over itself


def test_two_halves_split_the_sample_without_overlap(returns):
    result = bt.evaluate_scenario(returns, first_month="2010-01", last_month="2019-12")
    halves = bt.two_halves(result["series"], result["rf"])
    first, second = halves.loc[("First half", "strategy")], halves.loc[("Second half", "strategy")]
    assert first["first"] == pd.Timestamp("2010-01-31") and second["last"] == pd.Timestamp("2019-12-31")
    assert second["first"] == first["last"] + pd.offsets.MonthEnd(1)


def test_a_period_shorter_than_a_year_is_refused(returns):
    with pytest.raises(ValueError):
        bt.evaluate_scenario(returns, first_month="2020-01", last_month="2020-06")


def test_stress_table_skips_periods_outside_the_sample(returns):
    result = bt.evaluate_scenario(returns, first_month="2015-01", last_month="2026-10")
    table = bt.stress_table(result["series"], result["run"]["equity_share"],
                            {**strategy.STRESS_PERIODS, **strategy.RECOVERY_PERIODS})
    assert "Financial crisis 2008" not in table.index and "COVID crash 2020" in table.index


def test_the_matched_mix_holds_the_strategys_average_equity_share(returns):
    """A static mix at the strategy's rounded average equity share, with the same 5-point band."""
    result = bt.evaluate_scenario(returns, base=0.9)
    share = result["matched_share"]
    assert share == round(float(result["run"]["equity_share"].mean()), 2) and 0.7 < share < 0.9
    mix = result["matched_run"]
    held = mix["equity_share"].to_numpy()
    assert abs(held - share).max() <= strategy.TOLERANCE_BAND + 1e-12             # never further than the band
    assert (mix["target"] == share).all() and (mix["traded"] > 0).any()
    assert mix["net"].equals(result["series"]["matched"])
    off = bt.evaluate_scenario(returns, risk_off=1.0)                              # filter off, base 100%
    assert off["matched_share"] == 1.0
    assert off["series"]["matched"].to_numpy() == pytest.approx(off["series"]["market"].to_numpy(), rel=1e-12)
