# Reference export for the Streamlit app's tests.
#
# Paste this cell at the end of the group's notebook and run it after all other cells.
# It writes notebook_monthly.csv and notebook_tables.json; copy both files into
# tests/notebook_reference/ of the app repository and run `pytest`. The tests then check
# that the app reproduces the notebook's monthly returns and tables.
import inspect
import json

import numpy as np
import pandas as pd

_monthly = pd.DataFrame({
    "equity": R2["MSCI World TR*"], "bund_10y": R2["Bund 10Y"], "euro_2y": R2["DE 2Y"], "gold": R2["Gold"],
    "risk_free": rf,
    "rule_100": T_RET["T100"], "rule_90": T_RET["T90"], "rule_80": T_RET["T80"],
    "static": cmp_["Statisch 75/25"], "equity_share_100": wlS,
}).loc["2004-01-31":]
_monthly.rename_axis("month").to_csv("notebook_monthly.csv")


def _clean(value):
    """Plain Python types for JSON; missing values become null."""
    if isinstance(value, dict):
        return {str(k) if not isinstance(k, tuple) else "|".join(map(str, k)): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    return value


def _rows(table):
    """A table as {row name: {column name: value}}."""
    return table.T.to_dict()


_plans = {}
for _plan, _paid in {"A": dict(c0=200.0, step=0.0), "B": dict(schedule=SCHED_B)}.items():
    for _variant in VARIANTS:
        for _kind in ("fwd", "hist"):
            _plans[f"{_plan}|{_variant}|{_kind}"] = plan_sim(variant=_variant, kind=_kind, n_paths=N_PATHS, seed=SEED,
                                                             **_paid)
_lowest = inspect.signature(lc_sim).parameters

_tables = {
    "sample": {"first_month": str(rS.index[0].date()), "last_month": str(rS.index[-1].date()),
               "months": len(rS), "simulation_start": str(idxs[0].date())},
    "rule": STRAT, "glide_path": GLIDE,
    "measures": _rows(FIN),              # the required performance measures, alpha/beta/IR against 100% MSCI World
    "alpha": _rows(ALPHA),               # Newey-West regression against both benchmarks
    "grid": _rows(RB4), "costs": _rows(CS), "lag": _rows(LG), "stress": _rows(ST), "risk": _rows(V9A),
    "halves": _rows(OOS),                # in-sample / out-of-sample and first / second half
    "trading": infoS,
    "shares": SHARE_C, "fees": TER, "bond_return": E_bond, "curve_date": curve["date"],
    # The savings-plan tables of Part III (III.3 and III.4) use N_PATHS paths and the seed SEED.
    "plan_defaults": {"paths": N_PATHS, "seed": SEED, "block": BLOCK, "inflation": INFL, "risk_premium": ERP},
    "plans": _plans,                     # plan_sim, called with the paths and the seed of those tables
    "plan_tables": {"saving": _rows(acc), "withdrawal": _rows(dec)},     # III.3 and III.4 as the notebook prints them
    "lowest_point": _rows(V9B),          # V.9: lowest value against the money paid in, from lc_sim
    "lowest_point_defaults": {"paths": _lowest["n_paths"].default, "seed": _lowest["seed"].default},
    "historical_plan": _rows(hist_plan),
    "crash": _rows(V8C),
    "blocks": _rows(t6),                 # statistics of the defensive building blocks over the months of W6
    "blocks_sample": {"first_month": str(W6.index[0].date()), "last_month": str(W6.index[-1].date()),
                      "months": len(W6)},
}
with open("notebook_tables.json", "w", encoding="utf-8") as _file:
    json.dump(_clean(_tables), _file, indent=1, ensure_ascii=False)
print("Saved notebook_monthly.csv and notebook_tables.json")
