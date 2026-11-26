"""The data layer: the adjustments by hand, and the saved copy of the market data."""

import numpy as np
import pandas as pd
import pytest

import data
import strategy


def test_saved_copy_covers_every_month_of_the_sample():
    inputs, curve = data.load_snapshot()
    expected = pd.date_range("2003-01-31", strategy.DATA_END, freq="ME")
    assert inputs.index.equals(expected)
    assert list(inputs.columns) == data.INPUT_COLUMNS
    data.check_inputs(inputs)                                     # raises if a needed month is missing
    assert curve["date"] == strategy.CURVE_DATE


def test_a_missing_month_is_noticed():
    inputs, _ = data.load_snapshot()
    broken = inputs.copy()
    broken.loc["2015-06-30", "gold_usd"] = np.nan
    with pytest.raises(ValueError, match="gold_usd"):
        data.check_inputs(broken)
    with pytest.raises(ValueError):
        data.check_inputs(inputs.loc[:"2026-06-30"])


def test_risk_free_rate_keeps_the_last_published_value(returns):
    inputs, _ = data.load_snapshot()
    last_published = inputs["euribor_3m"].last_valid_index()
    assert returns["risk_free"].notna().all()
    assert (returns["risk_free"].loc[last_published:] == inputs.loc[last_published, "euribor_3m"] / 100 / 12).all()


def test_bond_return_from_yields_by_hand():
    yields = pd.Series([0.030, 0.035, 0.035])
    result = data.bond_return(yields, duration=8.0, convexity=75.0)
    assert np.isnan(result.iloc[0])
    assert result.iloc[1] == pytest.approx(0.030 / 12 - 8.0 * 0.005 + 0.5 * 75.0 * 0.005 ** 2)   # -3.66%
    assert result.iloc[2] == pytest.approx(0.035 / 12)                                           # carry only


def test_dollar_returns_in_euros():
    usd = pd.Series([0.10, 0.00, -0.05])
    eurusd = pd.Series([0.10, -0.20, 0.00])                      # change in dollars per euro
    assert data.to_euro(usd, eurusd).tolist() == pytest.approx([0.0, 0.25, -0.05])


def test_exchange_rate_glitches_are_repaired():
    rate = pd.Series([1.10, 1.12, 111.0, 1.11, 1.13, 0.0114, 1.15, 1.16])
    assert data.fix_scale(rate).tolist() == pytest.approx([1.10, 1.12, 1.11, 1.11, 1.13, 1.14, 1.15, 1.16])
    clean = pd.Series([1.10, 1.25, 1.05, 1.40, 1.20])
    assert data.fix_scale(clean).tolist() == clean.tolist()


def test_equity_return_is_the_price_index_plus_the_dividend_yield(returns):
    gap = (returns["equity"] - returns["equity_price_index"]).dropna()
    assert gap.to_numpy() == pytest.approx(strategy.DIVIDEND_YIELD / 12)


def test_month_end_takes_the_last_value_or_the_average():
    days = pd.Series([1.0, 2.0, 3.0, 10.0], index=pd.to_datetime(["2024-01-02", "2024-01-30", "2024-02-01", "2024-02-28"]))
    assert data.month_end(days).tolist() == [2.0, 10.0]
    assert data.month_end(days, how="mean").tolist() == [1.5, 6.5]
    assert data.month_end(days).index.tolist() == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]


def test_two_identical_data_sets_differ_by_zero():
    inputs, _ = data.load_snapshot()
    assert data.largest_difference(inputs, inputs) == 0
    changed = inputs.copy()
    changed.loc["2020-03-31", "msci_world_usd"] *= 1.01
    assert data.largest_difference(changed, inputs) > 0.005
