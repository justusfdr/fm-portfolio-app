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


# ------------------------------------------------------------------ the downloads
# The sources are not called in the tests. These are answers as they arrived on 26 November 2026,
# shortened to a few rows; the tests check that the download functions read them correctly.

FRED_FILE = ("observation_date,IR3TIB01EZM156N\n1994-01-01,6.9100000000000001\n1994-02-01,6.8600000000000003\n"
             "1994-03-01,.\n2025-12-01,2.0457826087000002\n2026-01-01,2.0277272727000000\n")
ECB_2Y_DAYS = {"2026-10-28": "3.0598017227", "2026-10-29": "3.0080012626", "2026-10-30": "3.0051075689"}
ECB_30Y_DAY = {"2026-11-24": "3.602527123"}


def answer(text: str, seen: list | None = None):
    """Stands in for the web request and notes what was asked."""
    def get(url: str, **params) -> str:
        if seen is not None:
            seen.append((url, params))
        return text
    return get


def test_fred_file_is_read_and_missing_months_are_dropped(monkeypatch):
    seen = []
    monkeypatch.setattr(data, "_get", answer(FRED_FILE, seen))
    series = data.download_fred("IR3TIB01EZM156N")
    assert series.tolist() == pytest.approx([6.91, 6.86, 2.0457826087, 2.0277272727])        # "." is no value
    assert series.index[0] == pd.Timestamp("1994-01-01") and series.index[-1] == pd.Timestamp("2026-01-01")
    assert seen[0][0].endswith("id=IR3TIB01EZM156N")


def test_ecb_file_is_read(monkeypatch, ecb_file):
    seen = []
    monkeypatch.setattr(data, "_get", answer(ecb_file("2Y", ECB_2Y_DAYS), seen))
    spot = data.download_ecb_spot("2Y", "2026-10", "2026-10-31")
    assert spot.tolist() == [3.0598017227, 3.0080012626, 3.0051075689]
    assert spot.index.tolist() == list(pd.to_datetime(["2026-10-28", "2026-10-29", "2026-10-30"]))
    assert data.month_end(spot, how="mean").tolist() == pytest.approx([(3.0598017227 + 3.0080012626 + 3.0051075689) / 3])
    url, params = seen[0]
    assert url.endswith("SV_C_YM.SR_2Y")
    assert params == {"format": "csvdata", "startPeriod": "2026-10", "endPeriod": "2026-10-31", "detail": "dataonly"}


def test_curve_download_returns_the_date_and_the_rate_of_one_day(monkeypatch, ecb_file):
    seen = []
    monkeypatch.setattr(data, "_get", answer(ecb_file("30Y", ECB_30Y_DAY), seen))
    curve = data.download_curve()
    assert curve == {"date": strategy.CURVE_DATE, "spot_30y_percent": 3.602527123}
    assert seen[0][1]["startPeriod"] == seen[0][1]["endPeriod"] == strategy.CURVE_DATE      # one fixed day
    saved = data.load_snapshot()[1]
    assert {key: saved[key] for key in curve} == curve               # the saved copy also notes its download day
    assert data.expected_bond_return(curve) == pytest.approx(0.03668204439027645)


def test_curve_download_refuses_a_day_without_a_value(monkeypatch, ecb_file):
    monkeypatch.setattr(data, "_get", answer(""))                    # the ECB's answer for a day without a curve
    with pytest.raises(ValueError, match="no 30-year spot rate"):
        data.download_curve("2026-11-22")
    monkeypatch.setattr(data, "_get", answer(ecb_file("30Y", ECB_30Y_DAY)))      # a value, but of another day
    with pytest.raises(ValueError, match="no 30-year spot rate"):
        data.download_curve("2026-11-25")


class FakeTicker:
    """Yahoo Finance answers with daily rows in the exchange's time zone."""
    rows = 300

    def __init__(self, ticker: str):
        self.ticker = ticker

    def history(self, start: str, end: str, auto_adjust: bool) -> pd.DataFrame:
        days = pd.bdate_range(start, periods=self.rows, tz="America/New_York")
        close = np.linspace(100.0, 130.0, self.rows)
        return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 0,
                             "Dividends": 0.0, "Stock Splits": 0.0}, index=days)


def test_yahoo_closes_lose_their_time_zone(monkeypatch):
    import yfinance

    monkeypatch.setattr(yfinance, "Ticker", FakeTicker)
    close = data.download_close("GC=F", "2020-01-01", "2021-06-30")
    assert close.index.tz is None and close.index[0] == pd.Timestamp("2020-01-01")
    assert len(close) == 300 and close.iloc[-1] == 130.0
    assert data.month_end(close).index[0] == pd.Timestamp("2020-01-31")


def test_too_little_yahoo_data_is_refused(monkeypatch):
    import yfinance

    monkeypatch.setattr(yfinance, "Ticker", FakeTicker)
    monkeypatch.setattr(FakeTicker, "rows", 150)
    with pytest.raises(ValueError, match="too little data"):
        data.download_close("GC=F", "2020-01-01", "2021-06-30")


def test_downloaded_series_are_assembled_into_the_table_of_the_saved_copy(monkeypatch):
    """Each source delivers what the saved copy holds: the assembled download then equals the copy."""
    saved, _ = data.load_snapshot()
    by_ticker = {ticker: name for name, ticker in data.YAHOO_TICKERS.items()}
    by_series = {series: name for name, series in data.FRED_SERIES.items()}
    month_start = lambda series: series.dropna().set_axis(series.dropna().index.to_period("M").to_timestamp())

    monkeypatch.setattr(data, "download_close", lambda ticker, start, end: saved[by_ticker[ticker]].dropna())
    monkeypatch.setattr(data, "download_fred", lambda series: month_start(saved[by_series[series]]))   # dated the 1st
    monkeypatch.setattr(data, "download_ecb_spot", lambda maturity, start, end: saved["euro_2y_yield"].dropna())
    inputs = data.download_inputs()
    pd.testing.assert_frame_equal(inputs, saved, check_freq=False, check_names=False)
    assert inputs.index.name == "month" and list(inputs.columns) == data.INPUT_COLUMNS
    assert data.largest_difference(inputs, saved) == 0
    assert inputs["euribor_3m"].last_valid_index() == pd.Timestamp("2026-01-31")     # published to January 2026


def test_an_incomplete_download_is_refused(monkeypatch):
    saved, _ = data.load_snapshot()
    by_ticker = {ticker: name for name, ticker in data.YAHOO_TICKERS.items()}
    short = lambda ticker, start, end: saved[by_ticker[ticker]].dropna().loc[:"2026-06-30"]      # Yahoo ends early
    monkeypatch.setattr(data, "download_close", short)
    monkeypatch.setattr(data, "download_fred", lambda series: saved["bund_10y_yield"].dropna())
    monkeypatch.setattr(data, "download_ecb_spot", lambda maturity, start, end: saved["euro_2y_yield"].dropna())
    with pytest.raises(ValueError, match="Incomplete data"):
        data.download_inputs()

