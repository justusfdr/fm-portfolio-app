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
