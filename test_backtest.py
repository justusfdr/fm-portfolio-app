"""Checks of the backtest engine on small made-up data.  Run:  python test_backtest.py

These are the checks we used to verify the AI-assisted code: each one compares
the engine with a number we can work out by hand.
"""

import numpy as np
import pandas as pd

import backtest as bt
import strategy

MONTHS = pd.date_range("2020-01-31", periods=5, freq="ME")          # price dates
PRICES = pd.DataFrame({"A": [100, 110, 121, 121, 133.1],            # +10%, +10%, 0%, +10%
                       "B": [100, 100, 90, 99, 99]}, index=MONTHS)   #   0%, -10%, +10%, 0%
RETURNS = PRICES.pct_change().dropna()
NO_RF = pd.Series(0.0, index=RETURNS.index)
SWITCH = pd.DataFrame({"A": [1, 1, 0, 0, 0], "B": [0, 0, 1, 1, 1]},   # all in A, then all in B
                      index=MONTHS, dtype=float)


def raises(function, *args, **kwargs) -> bool:
    try:
        function(*args, **kwargs)
    except ValueError:
        return True
    return False


# ---------------------------------------------------------------- the backtest

def test_monthly_rebalanced_equal_weight_is_the_average_return():
    result, _ = bt.run_backtest(RETURNS, strategy.target_weights(PRICES), NO_RF, rebalance_every=1)
    assert np.allclose(result["gross"], RETURNS.mean(axis=1))


def test_buy_and_hold_equals_holding_the_shares():
    result, weights = bt.run_backtest(RETURNS, strategy.target_weights(PRICES), NO_RF, rebalance_every=0)
    value = 0.5 * PRICES["A"] / 100 + 0.5 * PRICES["B"] / 100      # half the money in each share
    assert np.allclose(bt.growth_of_one(result["gross"], MONTHS[0]), value)
    assert np.isclose(weights["A"].iloc[0], 0.55 / 1.05)            # A grew, so its weight drifted up
    assert np.allclose(weights.sum(axis=1), 1.0)


def test_weights_are_applied_with_a_one_month_lag():
    # The switch to B is decided at the 3rd month-end, so B is first held in the month after.
    result, _ = bt.run_backtest(RETURNS, SWITCH, NO_RF, rebalance_every=1)
    assert np.allclose(result["gross"], [0.10, 0.10, 0.10, 0.0])


def test_the_strategy_rule_does_not_look_ahead():
    # Weights decided at a month-end must be the same whether or not later prices exist.
    full = strategy.target_weights(PRICES)
    for k in range(1, len(PRICES) + 1):
        assert np.allclose(strategy.target_weights(PRICES.iloc[:k]).iloc[-1], full.iloc[k - 1])


def test_weights_are_matched_to_assets_by_name():
    targets = pd.DataFrame({"A": 0.9, "B": 0.1}, index=MONTHS)
    expected = 0.9 * RETURNS["A"] + 0.1 * RETURNS["B"]
    for columns in (["A", "B"], ["B", "A"]):                        # column order must not matter
        result, _ = bt.run_backtest(RETURNS, targets[columns], NO_RF)
        assert np.allclose(result["gross"], expected)


def test_missing_values_are_refused():
    targets = strategy.target_weights(PRICES)
    bad_returns = RETURNS.copy()
    bad_returns.iloc[1, 1] = np.nan
    assert raises(bt.run_backtest, bad_returns, targets, NO_RF)
    assert raises(bt.run_backtest, RETURNS, targets.iloc[1:], NO_RF)   # no weights for the first month
    assert raises(bt.run_backtest, RETURNS, targets, NO_RF.iloc[1:])   # risk-free rate incomplete


def test_transaction_costs():
    result, _ = bt.run_backtest(RETURNS, SWITCH, NO_RF, rebalance_every=1, cost_bps=100)
    assert np.allclose(result["traded"], [0, 0, 2, 0])              # first purchase free; then sell A, buy B
    assert np.allclose(result["cost"], [0, 0, 0.02, 0])
    assert np.isclose(result["net"].iloc[2], 0.98 * 1.10 - 1)       # the cost is paid before the return
    summary = bt.trading_summary(result)
    assert np.isclose(summary["turnover_per_year"], 1.0 / (4 / 12)) and summary["trades"] == 1


def test_net_returns_match_a_backtest_run_at_that_cost():
    free, _ = bt.run_backtest(RETURNS, SWITCH, NO_RF, cost_bps=0)
    costly, _ = bt.run_backtest(RETURNS, SWITCH, NO_RF, cost_bps=40)
    assert np.allclose(free["gross"], costly["gross"])              # trades do not depend on the cost
    assert np.allclose(bt.net_returns(free, 40), costly["net"])


def test_uninvested_cash_earns_the_risk_free_rate():
    rf = pd.Series(0.01, index=RETURNS.index)
    result, _ = bt.run_backtest(RETURNS, strategy.target_weights(PRICES) * 0.0, rf)   # hold nothing
    assert np.allclose(result["gross"], 0.01)


def test_rebalancing_follows_the_calendar():
    index = pd.date_range("2021-02-28", periods=12, freq="ME")      # returns of Feb 2021 .. Jan 2022
    # Bought for February; then reset at the end of March, June, September and December.
    assert list(index[bt.rebalancing_dates(index, 3)].month) == [2, 4, 7, 10, 1]
    assert list(index[bt.rebalancing_dates(index, 12)].month) == [2, 1]
    assert list(index[bt.rebalancing_dates(index, 0)].month) == [2]
    assert bt.rebalancing_dates(index, 1).all()


# ---------------------------------------------------------------- the sample

def test_month_end_prices_drop_an_unfinished_month():
    days = pd.bdate_range("2024-01-01", "2024-03-15")
    daily = pd.DataFrame({"A": np.arange(len(days), dtype=float)}, index=days)
    monthly = bt.month_end_prices(daily, end="2024-03-15")
    assert list(monthly.index) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]
    assert monthly["A"].iloc[0] == daily.loc["2024-01-31", "A"]


def test_sample_prices_include_the_starting_month_end():
    index = pd.date_range("2020-01-31", periods=8, freq="ME")       # Jan .. Aug 2020
    monthly = pd.DataFrame({"A": np.arange(8.0)}, index=index)
    sample = bt.sample_prices(monthly, "2020-03", "2020-05")        # returns of Mar, Apr, May
    assert list(sample.index.month) == [2, 3, 4, 5]                 # February is the starting value
    assert len(sample.pct_change().dropna()) == 3


def test_risk_free_from_tbill_is_matched_by_month():
    tbill = pd.Series([1.2, 2.4, 3.6], index=pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]))
    index = pd.to_datetime(["2024-02-29", "2024-03-31", "2024-04-30"])
    rf = bt.monthly_risk_free(index, tbill=tbill)
    assert np.allclose(rf, [0.002, 0.003, 0.003])                   # April not published yet -> March


def test_evaluate_scenario_matches_the_single_steps():
    monthly = PRICES.assign(M=[50.0, 52, 51, 54, 56])               # M plays the benchmark
    run = bt.evaluate_scenario(monthly, strategy.target_weights, assets=["A", "B"], benchmark="M",
                               first_month="2020-03", last_month="2020-05",
                               rebalancing="Monthly", cost_bps=20, rf_annual=0.012)
    assert list(run["returns"].index.month) == [3, 4, 5]
    assert np.allclose(run["rf"], 0.001)
    returns = monthly.pct_change().dropna().iloc[1:]
    assert np.allclose(run["result"]["gross"], returns[["A", "B"]].mean(axis=1))
    expected = bt.performance_metrics(run["result"]["net"], returns["M"], run["rf"])
    assert np.allclose(run["metrics"].astype(float), expected.astype(float), equal_nan=True)


def test_rules_that_look_back_get_the_price_history():
    def momentum_like(prices):                                     # needs two earlier month-ends
        signal = prices.pct_change(2)
        return signal.div(signal.abs().sum(axis=1), axis=0).abs()
    monthly = PRICES.assign(M=[50.0, 52, 51, 54, 56])
    run = bt.evaluate_scenario(monthly, momentum_like, assets=["A", "B"], benchmark="M",
                               first_month="2020-04", last_month="2020-05",
                               rebalancing="Monthly", cost_bps=0)
    assert len(run["returns"]) == 2 and not run["targets"].isna().any().any()


def test_no_cost_means_no_difference():
    result, _ = bt.run_backtest(RETURNS, SWITCH, NO_RF, rebalance_every=3, cost_bps=0)
    assert (result["net"] == result["gross"]).all()                 # exactly, not just nearly


def test_a_missing_month_inside_the_sample_is_refused():
    monthly = PRICES.assign(M=[50.0, 52, np.nan, 54, 56])           # the benchmark misses one month
    assert raises(bt.evaluate_scenario, monthly, strategy.target_weights, assets=["A", "B"],
                  benchmark="M", first_month="2020-02", last_month="2020-05",
                  rebalancing="Monthly", cost_bps=0)


# ---------------------------------------------------------------- performance measures

def made_up_strategy(months: int = 120):
    """Benchmark, risk-free rate and a strategy with alpha 0.1% a month and beta 1.5."""
    rng = np.random.default_rng(0)
    index = pd.date_range("2015-01-31", periods=months, freq="ME")
    rf = pd.Series(0.002, index=index)
    bench = pd.Series(rng.normal(0.008, 0.04, months), index=index)
    noise = pd.Series(rng.normal(0, 0.01, months), index=index)
    noise = noise - noise.mean() - (noise.cov(bench) / bench.var()) * (bench - bench.mean())
    return rf + 0.001 + 1.5 * (bench - rf) + noise, bench, rf


def test_performance_metrics_against_hand_calculation():
    ptf, bench, rf = made_up_strategy()
    m = bt.performance_metrics(ptf, bench, rf)
    assert np.isclose(m["Beta"], 1.5)
    assert np.isclose(m["Alpha (annualized)"], 0.012)
    assert np.isclose(m["Annualized average return"], 12 * ptf.mean())
    assert np.isclose(m["Annualized volatility"], np.sqrt(12) * ptf.std())
    assert np.isclose(m["Sharpe ratio"], 12 * (ptf - rf).mean() / (np.sqrt(12) * (ptf - rf).std()))
    assert np.isclose(m["Information ratio"],
                      12 * (ptf - bench).mean() / (np.sqrt(12) * (ptf - bench).std()))
    assert np.isclose(m["Compound growth per year"], (1 + ptf).prod() ** (12 / 120) - 1)

    same = bt.performance_metrics(bench, bench, rf)                 # the benchmark against itself
    assert np.isclose(same["Beta"], 1.0) and np.isclose(same["Alpha (annualized)"], 0.0)
    assert np.isnan(same["Information ratio"])


def test_alpha_standard_error_equals_the_regression_result():
    ptf, bench, rf = made_up_strategy()
    x = np.column_stack([np.ones(len(bench)), bench - rf])          # ordinary least squares by hand
    y = (ptf - rf).to_numpy()
    coefficients = np.linalg.solve(x.T @ x, x.T @ y)
    residual = y - x @ coefficients
    covariance = (residual @ residual) / (len(y) - 2) * np.linalg.inv(x.T @ x)
    errors = bt.standard_errors(ptf, bench, rf)
    assert np.isclose(errors["Alpha (annualized)"], 12 * np.sqrt(covariance[0, 0]))
    assert np.isclose(errors["Annualized average return"], np.sqrt(12) * ptf.std() / np.sqrt(10))


def test_maximum_drawdown_counts_a_loss_in_the_first_month():
    index = pd.date_range("2020-01-31", periods=3, freq="ME")
    r = pd.Series([-0.20, 0.10, 0.50], index=index)
    assert np.isclose(bt.performance_metrics(r, r, r * 0)["Maximum drawdown"], -0.20)
    assert raises(bt.growth_of_one, r, index[0])                    # the start must lie before the returns


def test_rolling_alpha_and_beta():
    index = pd.date_range("2015-01-31", periods=60, freq="ME")
    rf = pd.Series(0.002, index=index)
    bench = pd.Series(np.random.default_rng(1).normal(0.008, 0.04, 60), index=index)
    ptf = rf + 0.001 + 1.5 * (bench - rf)                           # alpha 0.1%/month, beta 1.5, no noise
    rolling = bt.rolling_alpha_beta(ptf, bench, rf, window=24)
    assert len(rolling) == 60 - 24 + 1
    assert np.allclose(rolling["beta"], 1.5) and np.allclose(rolling["alpha"], 0.012)


def test_calendar_year_returns_compound_within_the_year():
    index = pd.date_range("2020-11-30", periods=4, freq="ME")       # Nov, Dec 2020, Jan, Feb 2021
    yearly = bt.calendar_year_returns(pd.Series([0.10, 0.10, -0.50, 0.20], index=index))
    assert np.isclose(yearly[2020], 0.21) and np.isclose(yearly[2021], -0.40)


def test_longest_time_below_a_previous_high():
    index = pd.date_range("2020-01-31", periods=6, freq="ME")
    r = pd.Series([-0.20, 0.10, 0.50, -0.10, 0.20, 0.0], index=index)
    # Value: 0.80, 0.88, 1.32, 1.188, 1.4256, 1.4256 -> below a high in months 1-2 and in month 4.
    assert bt.longest_time_below_high(r) == 2


# ---------------------------------------------------------------- costs and robustness

def test_breakeven_cost():
    index = pd.date_range("2020-01-31", periods=2, freq="ME")
    result = pd.DataFrame({"gross": [0.10, 0.10], "traded": [0.0, 1.0]}, index=index)
    bench = pd.Series([0.05, 0.05], index=index)
    # (1 - c) x 1.21 = 1.1025  ->  c = 1 - 1.1025 / 1.21 = 888.4 bps
    assert np.isclose(bt.breakeven_cost_bps(result, bench), (1 - 1.1025 / 1.21) * 10_000)
    assert bt.breakeven_cost_bps(result, bench + 0.10) is None      # behind even without costs
    assert bt.breakeven_cost_bps(result.assign(traded=0.0), bench) == np.inf   # no trades, no cost


def test_sensitivity_grid_matches_single_backtests():
    targets = strategy.target_weights(PRICES)
    bench = RETURNS["B"]
    grid = bt.sensitivity_grid(RETURNS, targets, NO_RF, bench, costs_bps=[0, 50])
    assert len(grid) == len(bt.REBALANCE_MONTHS) * 2
    single, _ = bt.run_backtest(RETURNS, targets, NO_RF, rebalance_every=0, cost_bps=50)
    expected = bt.performance_metrics(single["net"], bench, NO_RF)
    assert np.allclose(grid.loc[("Never (buy and hold)", 50)].astype(float), expected, equal_nan=True)


def test_leave_one_out_removes_one_asset_at_a_time():
    monthly = PRICES.assign(C=[10.0, 11, 11, 12, 12], M=[50.0, 52, 51, 54, 56])
    scenario = dict(assets=["A", "B", "C"], benchmark="M", first_month="2020-02",
                    last_month="2020-05", rebalancing="Monthly", cost_bps=0)
    table = bt.leave_one_out(monthly, strategy.target_weights, **scenario)
    without_c = bt.evaluate_scenario(monthly, strategy.target_weights,
                                     **{**scenario, "assets": ["A", "B"]})["metrics"]
    assert list(table.index) == ["A", "B", "C"]
    assert np.allclose(table.loc["C"].astype(float), without_c.astype(float), equal_nan=True)


# ---------------------------------------------------------------- fees and the investor view

def test_fund_fee_is_taken_monthly():
    result, _ = bt.run_backtest(RETURNS, SWITCH, NO_RF, rebalance_every=1, cost_bps=100, fee_annual=0.012)
    assert np.allclose(result["net"], (1 + result["after_costs"]) * (1 - 0.001) - 1)
    summary = bt.trading_summary(result)
    assert np.isclose(summary["cost_per_year"], 12 * (result["gross"] - result["after_costs"]).mean())
    assert np.isclose(summary["fee_per_year"], 12 * (result["after_costs"] - result["net"]).mean())
    free, _ = bt.run_backtest(RETURNS, SWITCH, NO_RF, rebalance_every=1, cost_bps=100)
    assert (free["net"] == free["after_costs"]).all() and bt.trading_summary(free)["fee_per_year"] == 0


def test_savings_plan():
    index = pd.date_range("2020-01-31", periods=3, freq="ME")
    plan = bt.savings_plan(pd.Series([0.10, 0.0, -0.50], index=index), 1000, 100, index[0] - pd.offsets.MonthEnd(1))
    # 1000 x 1.1 = 1100; + 100 -> 1200 x 1.0 = 1200; + 100 -> 1300 x 0.5 = 650
    assert np.allclose(plan["value"], [1000, 1100, 1200, 650])
    assert np.allclose(plan["paid_in"], [1000, 1000, 1100, 1200])
    no_plan = bt.savings_plan(RETURNS["A"], 1, 0, MONTHS[0])
    assert np.allclose(no_plan["value"], bt.growth_of_one(RETURNS["A"], MONTHS[0]))


def test_period_and_trailing_returns():
    assert np.isclose(bt.period_return(RETURNS["A"], "2020-02", "2020-03"), 1.1 * 1.1 - 1)
    assert bt.period_return(RETURNS["A"], "2019-12", "2020-03") is None      # starts before the sample
    index = pd.date_range("2015-01-31", periods=36, freq="ME")
    r = pd.DataFrame({"x": 0.01, "y": 0.0}, index=index)
    trailing = bt.trailing_returns(r, [1, 3, 5])
    assert np.isclose(trailing.loc["1Y", "x"], 1.01 ** 12 - 1)
    assert np.isclose(trailing.loc["3Y", "x"], 1.01 ** 12 - 1)
    assert trailing.loc["5Y"].isna().all()


def test_drawdown_episode():
    index = pd.date_range("2020-01-31", periods=5, freq="ME")
    r = pd.Series([0.10, -0.20, 0.05, 0.25, 0.0], index=index)
    # value 1.1 (peak, Jan), 0.88 (trough, Feb), 0.924, 1.155 (recovered in Apr)
    episode = bt.drawdown_episode(r)
    assert episode["peak"] == index[0] and episode["trough"] == index[1] and episode["recovery"] == index[3]
    assert np.isclose(episode["depth"], -0.20)


if __name__ == "__main__":
    tests = [f for name, f in globals().items() if name.startswith("test_")]
    for test in tests:
        test()
        print("ok  ", test.__name__)
    print(f"\n{len(tests)} checks passed")
