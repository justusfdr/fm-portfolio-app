"""Shared test data: the saved market data and the reference values exported from the notebook."""

import json
from pathlib import Path

import pandas as pd
import pytest

import backtest as bt
import data

REFERENCE = Path(__file__).parent / "notebook_reference"


@pytest.fixture(scope="session")
def notebook() -> pd.DataFrame:
    """Monthly returns and results of the notebook (see notebook_reference/export_cell.py)."""
    return pd.read_csv(REFERENCE / "notebook_monthly.csv", index_col=0, parse_dates=True)


@pytest.fixture(scope="session")
def tables() -> dict:
    """The notebook's result tables, with the notebook's own (German) row and column names."""
    return json.loads((REFERENCE / "notebook_tables.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def returns() -> pd.DataFrame:
    """Monthly euro returns built by the app's data layer from the saved copy of the market data."""
    inputs, _ = data.load_snapshot()
    return data.building_block_returns(inputs)


@pytest.fixture(scope="session")
def curve() -> dict:
    return data.load_snapshot()[1]


@pytest.fixture(scope="session")
def blocks(returns) -> bt.Blocks:
    return bt.life_stage_blocks(returns)


@pytest.fixture(scope="session")
def ecb_file():
    """Builds an answer of the ECB Data Portal in the form it arrives (format csvdata, data only)."""
    head = "KEY,FREQ,REF_AREA,CURRENCY,PROVIDER_FM,INSTRUMENT_FM,PROVIDER_FM_ID,DATA_TYPE_FM,TIME_PERIOD,OBS_VALUE\r\n"

    def build(maturity: str, values: dict) -> str:
        row = f"YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_{maturity},B,U2,EUR,4F,G_N_A,SV_C_YM,SR_{maturity}"
        return head + "".join(f"{row},{day},{value}\r\n" for day, value in values.items())

    return build


@pytest.fixture
def offline(monkeypatch):
    """Switches the live sources off, so the page runs on the saved copy and needs no network."""
    import streamlit as st

    def refuse(*args, **kwargs):
        raise ConnectionError("no network in tests")

    st.cache_data.clear()
    monkeypatch.setattr(data, "download_inputs", refuse)
    yield
    st.cache_data.clear()

