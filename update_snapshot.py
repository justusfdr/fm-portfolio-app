"""Download the market data once more and save it as the copy the app falls back on.

Run:  python update_snapshot.py
The app always tries the live sources first; data/market_data.csv and
data/ecb_curve.json are used only when a source cannot be reached.
"""

import data

if __name__ == "__main__":
    inputs = data.download_inputs()
    curve = data.download_curve()
    try:
        saved, _ = data.load_snapshot()
        print(f"Largest change in a monthly return against the saved copy: {data.largest_difference(inputs, saved):.2e}")
    except FileNotFoundError:
        pass
    data.save_snapshot(inputs, curve)
    print(f"Saved {len(inputs)} months, {inputs.index[0]:%b %Y} to {inputs.index[-1]:%b %Y}; "
          f"ECB 30-year spot rate of {curve['date']}: {curve['spot_30y_percent']:.4f}%.")
