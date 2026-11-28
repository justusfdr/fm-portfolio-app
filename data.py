"""Market data: download through the public APIs and turn it into monthly euro returns.

The steps and formulas are the ones of the group's notebook, so the app and
the notebook start from the same numbers. This module has no Streamlit code.

Sources (all free, no API key)
- Yahoo Finance (yfinance): MSCI World price index in US dollars and the EUR/USD
  exchange rate as monthly bars (close of the last trading day of the month; Yahoo's
  daily EUR/USD rows are sometimes dated one day early), and the gold future as
  daily closes, last value of each month (its monthly bars have gaps).
- FRED: 10-year German government bond yield; monthly averages.
- ECB Data Portal: 3-month Euribor (monthly average), the 2-year spot rate of the
  euro-area AAA government yield curve (daily, averaged per month) and the 30-year
  spot rate on one fixed day.

Adjustments
- Everything is converted to euros with the month-end exchange rate.
- The MSCI World series is a price index, so a flat dividend yield is added.
- Bond returns are approximated from yields:
  carry (last month's yield / 12) - duration x yield change
  + 0.5 x convexity x yield change squared.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

import strategy

DATA_DIR = Path(__file__).parent / "data"
INPUTS_FILE = DATA_DIR / "market_data.csv"
CURVE_FILE = DATA_DIR / "ecb_curve.json"

YAHOO_TICKERS = {"msci_world_usd": "^990100-USD-STRD", "gold_usd": "GC=F", "eurusd": "EURUSD=X"}
YAHOO_INTERVALS = {"msci_world_usd": "1mo", "gold_usd": "1d", "eurusd": "1mo"}      # monthly bars or daily closes
FRED_SERIES = {"bund_10y_yield": "IRLTLT01DEM156N"}
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
ECB_DATA_URL = "https://data-api.ecb.europa.eu/service/data/{key}"
ECB_CURVE = "YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_{maturity}"        # euro-area AAA government curve, spot rate
ECB_EURIBOR_3M = "FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA"           # 3-month Euribor, monthly average
INPUT_COLUMNS = ["msci_world_usd", "eurusd", "gold_usd", "bund_10y_yield", "euro_2y_yield", "euribor_3m"]
RETURN_COLUMNS = ["equity", "bund_10y", "euro_2y", "gold", "risk_free"]
COMPLETE_FROM = "2005-12-31"          # from here on every series must have a value in every month
TIMEOUT = 12                          # seconds per request


# --------------------------------------------------------------------------
# Downloads
# --------------------------------------------------------------------------

def _get(url: str, **params) -> str:
    import requests

    response = requests.get(url, params=params or None, timeout=TIMEOUT)
    response.raise_for_status()
    return response.text


def download_close(ticker: str, start: str, end: str, interval: str = "1d") -> pd.Series:
    """Closing values of one Yahoo Finance ticker from `start` up to (not including) `end`.

    interval "1d" gives daily closes, "1mo" monthly bars dated the first of the month
    (their close is the close of the month's last trading day).
    """
    import yfinance as yf

    close = yf.Ticker(ticker).history(start=start, end=end, interval=interval, auto_adjust=True)["Close"]
    if len(close) <= (100 if interval == "1mo" else 200):
        raise ValueError(f"Yahoo Finance returned too little data for {ticker}.")
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close


def download_fred(series: str) -> pd.Series:
    """One FRED series as published (values in percent)."""
    text = _get(FRED_URL.format(series=series))
    data = pd.read_csv(io.StringIO(text), index_col=0, parse_dates=True, na_values=".").iloc[:, 0]
    return pd.to_numeric(data, errors="coerce").dropna()


def download_ecb(key: str, start: str, end: str) -> pd.Series:
    """One series of the ECB Data Portal as published (values in percent).

    start and end like "2003-01" or "2026-11-24". Monthly values are dated the first of the month.
    """
    text = _get(ECB_DATA_URL.format(key=key), format="csvdata", startPeriod=start, endPeriod=end, detail="dataonly")
    if not text.strip():                               # the ECB answers with an empty file if it has no value
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    data = pd.read_csv(io.StringIO(text), parse_dates=["TIME_PERIOD"])
    return data.set_index("TIME_PERIOD")["OBS_VALUE"]


def download_ecb_spot(maturity: str, start: str, end: str) -> pd.Series:
    """Daily spot rate of the euro-area AAA government curve, in percent (continuously compounded).

    maturity is written like "2Y" or "30Y".
    """
    return download_ecb(ECB_CURVE.format(maturity=maturity), start, end)


def month_end(series: pd.Series, how: str = "last") -> pd.Series:
    """One value per calendar month, labelled with the month-end date: the last value or the average."""
    grouped = series.resample("ME")
    return grouped.last() if how == "last" else grouped.mean()


def download_inputs(start: str = strategy.DATA_START, end: str = strategy.DATA_END) -> pd.DataFrame:
    """The six monthly input series from the APIs, one row per month-end from `start` to `end`."""
    after_end = f"{pd.Timestamp(end) + pd.Timedelta(days=1):%Y-%m-%d}"     # Yahoo leaves out the end day itself
    columns = {name: month_end(download_close(ticker, start, after_end, YAHOO_INTERVALS[name]))
               for name, ticker in YAHOO_TICKERS.items()}
    for name, series in FRED_SERIES.items():
        columns[name] = month_end(download_fred(series), how="mean")
    columns["euro_2y_yield"] = month_end(download_ecb_spot("2Y", start[:7], end), how="mean")
    columns["euribor_3m"] = month_end(download_ecb(ECB_EURIBOR_3M, start[:7], end), how="mean")
    inputs = pd.DataFrame(columns).loc[start:end, INPUT_COLUMNS]
    check_inputs(inputs)
    return inputs.rename_axis("month")


def download_curve(day: str = strategy.CURVE_DATE) -> dict:
    """30-year spot rate of the ECB curve on one fixed day (the anchor of the cautious return assumption)."""
    spot = download_ecb_spot("30Y", day, day)
    if len(spot) != 1 or f"{spot.index[0]:%Y-%m-%d}" != day:
        raise ValueError(f"The ECB published no 30-year spot rate for {day}.")
    return {"date": day, "spot_30y_percent": float(spot.iloc[0])}


def check_inputs(inputs: pd.DataFrame) -> None:
    """Stop if a series does not cover every month the backtest needs.

    The equity series and the exchange rate are needed from December 2003 (for the trend filter),
    the other series from the month before the simulation starts.
    """
    needs = {"2003-12-31": ["msci_world_usd", "eurusd"], COMPLETE_FROM: INPUT_COLUMNS}
    filled = inputs.assign(euribor_3m=inputs["euribor_3m"].ffill())   # months not yet published keep the last rate
    missing = set()
    for first, columns in needs.items():
        months = pd.date_range(first, strategy.DATA_END, freq="ME")
        needed = filled.reindex(months)[columns]
        missing.update(needed.columns[needed.isna().any()])
    if missing:
        raise ValueError(f"Incomplete data for: {', '.join(sorted(missing))}.")


# --------------------------------------------------------------------------
# The saved copy (used when a source cannot be reached)
# --------------------------------------------------------------------------

def save_snapshot(inputs: pd.DataFrame, curve: dict) -> None:
    """Save the inputs and the curve, with the day of the download."""
    DATA_DIR.mkdir(exist_ok=True)
    inputs.to_csv(INPUTS_FILE)                         # full precision, so the copy reproduces the same numbers
    saved = {**curve, "downloaded": pd.Timestamp.today().strftime("%Y-%m-%d")}
    CURVE_FILE.write_text(json.dumps(saved, indent=2) + "\n")


def load_snapshot() -> tuple[pd.DataFrame, dict]:
    inputs = pd.read_csv(INPUTS_FILE, index_col=0, parse_dates=True)[INPUT_COLUMNS]
    return inputs, json.loads(CURVE_FILE.read_text())


# --------------------------------------------------------------------------
# From input series to monthly euro returns
# --------------------------------------------------------------------------

def fix_scale(rate: pd.Series) -> pd.Series:
    """Repair exchange-rate values that Yahoo occasionally reports off by a factor of 100."""
    median = rate.rolling(5, center=True, min_periods=3).median()
    ratio = rate / median
    rate = rate.where(~(ratio < 0.2), rate * 100)
    return rate.where(~(ratio > 5), rate / 100)


def bond_return(yields: pd.Series, duration: float, convexity: float) -> pd.Series:
    """Approximate monthly return of a bond with constant maturity from its yield (as a decimal)."""
    change = yields.diff()
    return yields.shift(1) / 12 - duration * change + 0.5 * convexity * change ** 2


def to_euro(usd_return: pd.Series, eurusd_change: pd.Series) -> pd.Series:
    """US-dollar return seen by a euro investor; eurusd_change is the change in dollars per euro."""
    return (1 + usd_return) / (1 + eurusd_change.reindex(usd_return.index)) - 1


def building_block_returns(inputs: pd.DataFrame) -> pd.DataFrame:
    """Monthly returns in euros of the four building blocks, and the monthly risk-free rate.

    equity     MSCI World price index in euros plus the flat dividend yield
    bund_10y   10-year German government bond (from its yield)
    euro_2y    2-year euro-area government bond (from its yield)
    gold       gold in euros
    risk_free  3-month Euribor / 12
    """
    eurusd_change = fix_scale(inputs["eurusd"]).pct_change()
    returns = pd.DataFrame(index=inputs.index)
    returns["equity_price_index"] = to_euro(inputs["msci_world_usd"].pct_change(), eurusd_change)
    returns["equity"] = returns["equity_price_index"] + strategy.DIVIDEND_YIELD / 12
    returns["bund_10y"] = bond_return(inputs["bund_10y_yield"] / 100.0, strategy.DURATION_10Y, strategy.CONVEXITY_10Y)
    returns["euro_2y"] = bond_return(inputs["euro_2y_yield"] / 100, strategy.DURATION_2Y, strategy.CONVEXITY_2Y)
    returns["gold"] = to_euro(inputs["gold_usd"].pct_change(), eurusd_change)
    returns["risk_free"] = (inputs["euribor_3m"] / 100 / 12).ffill()
    return returns[RETURN_COLUMNS + ["equity_price_index"]]


def expected_bond_return(curve: dict) -> float:
    """Expected yearly bond return: the 30-year spot rate, converted from continuous to yearly compounding."""
    return float(np.exp(curve["spot_30y_percent"] / 100) - 1)


def largest_difference(inputs: pd.DataFrame, saved: pd.DataFrame) -> float:
    """Largest absolute difference in a monthly return between two sets of inputs (0 = identical)."""
    a = building_block_returns(inputs)[RETURN_COLUMNS].loc["2004-01-31":]      # first euro equity return
    b = building_block_returns(saved)[RETURN_COLUMNS].reindex(a.index)
    return float((a - b).abs().max().max())
