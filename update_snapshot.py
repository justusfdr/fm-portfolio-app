"""Save the data the app falls back on when Yahoo Finance or FRED cannot be reached.

Run:  python update_snapshot.py
The app always tries the live sources first; these files are only a backup.
"""

from datetime import date
from pathlib import Path

import backtest as bt
import strategy

DATA = Path(__file__).parent / "data"

if __name__ == "__main__":
    today = date.today().isoformat()
    tickers = strategy.TICKERS + [b[0] for b in strategy.BENCHMARKS.values()]
    monthly = bt.month_end_prices(bt.download_prices(tickers, strategy.DATA_FROM, today), today)
    monthly.rename_axis("month").to_csv(DATA / "prices_monthly.csv", float_format="%.6f")
    bt.download_tbill().rename("TB3MS").rename_axis("month").to_csv(DATA / "tb3ms.csv")
    print(f"Saved {monthly.shape[1]} tickers, {monthly.index[0]:%b %Y} to {monthly.index[-1]:%b %Y}.")
