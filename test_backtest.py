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


def test_monthly_rebalanced_equal_weight_is_the_average_return():
    targets = strategy.target_weights(PRICES)
    result, _ = bt.run_backtest(RETURNS, targets, NO_RF, rebalance_every=1)
    assert np.allclose(result["gross"], RETURNS.mean(axis=1))


def test_buy_and_hold_equals_holding_the_shares():
    targets = strategy.target_weights(PRICES)
    result, weights = bt.run_backtest(RETURNS, targets, NO_RF, rebalance_every=0)
    value = 0.5 * PRICES["A"] / 100 + 0.5 * PRICES["B"] / 100      # half the money in each share
    assert np.allclose(bt.growth_of_one(result["gross"], MONTHS[0]), value)
    assert np.isclose(weights["A"].iloc[1], 0.55 / 1.05)            # A grew, so its weight drifted up


def test_weights_are_applied_with_a_one_month_lag():
    # All-in on A, switching to B at the end of the 2nd month-end: B is first held in month 3.
    targets = pd.DataFrame({"A": [1, 1, 0, 0, 0], "B": [0, 0, 1, 1, 1]}, index=MONTHS, dtype=float)
    result, _ = bt.run_backtest(RETURNS, targets, NO_RF, rebalance_every=1)
    assert np.allclose(result["gross"], [0.10, 0.10, 0.10, 0.0])


def test_transaction_costs():
    targets = pd.DataFrame({"A": [1, 1, 0, 0, 0], "B": [0, 0, 1, 1, 1]}, index=MONTHS, dtype=float)
    result, _ = bt.run_backtest(RETURNS, targets, NO_RF, rebalance_every=1, cost_bps=100)
    assert np.allclose(result["traded"], [1, 0, 2, 0])              # buy A; later sell A and buy B
    assert np.allclose(result["cost"], [0.01, 0, 0.02, 0])
    assert np.isclose(result["net"].iloc[0], 0.99 * 1.10 - 1)


def test_uninvested_cash_earns_the_risk_free_rate():
    targets = strategy.target_weights(PRICES) * 0.0                 # hold nothing
    rf = pd.Series(0.01, index=RETURNS.index)
    result, _ = bt.run_backtest(RETURNS, targets, rf)
    assert np.allclose(result["gross"], 0.01)


def test_performance_metrics_against_hand_calculation():
    rng = np.random.default_rng(0)
    index = pd.date_range("2015-01-31", periods=120, freq="ME")
    rf = pd.Series(0.002, index=index)
    bench = pd.Series(rng.normal(0.008, 0.04, 120), index=index)
    noise = pd.Series(rng.normal(0, 0.01, 120), index=index)
    noise = noise - noise.mean() - (noise.cov(bench) / bench.var()) * (bench - bench.mean())
    ptf = rf + 0.001 + 1.5 * (bench - rf) + noise                   # alpha 0.1%/month, beta 1.5

    m = bt.performance_metrics(ptf, bench, rf)
    assert np.isclose(m["Beta"], 1.5)
    assert np.isclose(m["Alpha (annualized)"], 0.012)
    assert np.isclose(m["Annualized average return"], 12 * ptf.mean())
    assert np.isclose(m["Annualized volatility"], np.sqrt(12) * ptf.std())
    assert np.isclose(m["Sharpe ratio"], 12 * (ptf - rf).mean() / (np.sqrt(12) * (ptf - rf).std()))
    assert np.isclose(m["Information ratio"],
                      12 * (ptf - bench).mean() / (np.sqrt(12) * (ptf - bench).std()))

    same = bt.performance_metrics(bench, bench, rf)                 # the benchmark against itself
    assert np.isclose(same["Beta"], 1.0) and np.isclose(same["Alpha (annualized)"], 0.0)
    assert np.isnan(same["Information ratio"])


def test_maximum_drawdown_counts_a_loss_in_the_first_month():
    index = pd.date_range("2020-01-31", periods=3, freq="ME")
    r = pd.Series([-0.20, 0.10, 0.50], index=index)
    assert np.isclose(bt.performance_metrics(r, r, r * 0)["Maximum drawdown"], -0.20)


def test_month_end_prices_drop_an_unfinished_month():
    days = pd.bdate_range("2024-01-01", "2024-03-15")
    daily = pd.DataFrame({"A": np.arange(len(days), dtype=float)}, index=days)
    monthly = bt.month_end_prices(daily, end="2024-03-15")
    assert list(monthly.index) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]
    assert monthly["A"].iloc[0] == daily.loc["2024-01-31", "A"]


def test_risk_free_from_tbill_is_matched_by_month():
    tbill = pd.Series([1.2, 2.4, 3.6], index=pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]))
    index = pd.to_datetime(["2024-02-29", "2024-03-31", "2024-04-30"])
    rf = bt.monthly_risk_free(index, tbill=tbill)
    assert np.allclose(rf, [0.002, 0.003, 0.003])                   # April not published yet -> March


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok  ", test.__name__)
    print(f"\n{len(tests)} checks passed")
