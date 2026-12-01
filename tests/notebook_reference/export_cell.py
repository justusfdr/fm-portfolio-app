# Reference export for the Streamlit app's tests.
#
# Paste this cell at the end of the group's submission notebook (FM_Submission_Notebook.ipynb) and run it
# after all other cells. It writes notebook_monthly.csv and notebook_tables.json; copy both files into
# tests/notebook_reference/ of the app repository and run `pytest`. The tests then check that the app
# reproduces the notebook's monthly returns and tables.
#
# The table and column names are the German ones of the group's first analysis notebook, so the tests
# did not have to be rewritten when the submission notebook replaced it. Every value comes from the
# submission notebook's own objects and functions. Four tables are not printed in the notebook and are
# worked out here from its objects, as marked below: the end values of the crash test, the historical
# savings plan, the statistics of the building blocks and the strategy against the 89/11 mix.
#
# All return series of the notebook are net of the ongoing costs of their building blocks at the weights
# actually held; nothing below deducts a cost a second time.
import json

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ monthly returns
_m = trend_multiplier(LEVEL, STRATEGY["window"], STRATEGY["risk_off"], lag=STRATEGY["lag"])
_w_full = simulate(EQ, SLEEVE, pd.Series(1.0, index=SIM_INDEX) * _m.reindex(SIM_INDEX), STRATEGY["band"], STRATEGY["cost"])[1]
_monthly = pd.DataFrame({
    "equity": RET["MSCI World"], "bund_10y": RET["Bund 10Y"], "euro_2y": RET["Euro 2Y"], "gold": RET["Gold"],
    "risk_free": RF,
    "rule_100": T_RET["T100"], "rule_90": T_RET["T90"], "rule_80": T_RET["T80"],
    "static": r75, "matched": r89, "market": bm, "equity_share_100": _w_full,
}).loc["2004-01-31":END]
_monthly.rename_axis("month").to_csv("notebook_monthly.csv")


def _clean(value):
    """Plain Python types for JSON; missing values become null."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    return value


# ------------------------------------------------------------------ backtest tables
_STRAT, _STATIC, _MARKET, _MATCHED = ("Gewählte Strategie (Filter, Basis 100 %)", "Statisch 75/25",
                                      "Benchmark: 100 % MSCI World TR*", "Statisch 89/11")
_measures = {}
for _name, _r in ((_STRAT, rS), (_STATIC, r75), (_MARKET, bm), (_MATCHED, r89)):
    _p, _v = perf(_r), vs(_r, bm)
    _measures[_name] = {"Ø Rendite p.a.": _p["Average return p.a."], "CAGR": _p["CAGR"], "Vola p.a.": _p["Volatility p.a."],
                        "Sharpe": _p["Sharpe ratio"], "MaxDD": _p["Max drawdown"], "Worst 12M": _p["Worst 12 months"],
                        "2008": _p["2008"], "2022": _p["2022"], "SRRI": srri(_p["Volatility p.a."]),
                        "Alpha p.a.": _v["Alpha p.a."], "Beta (nicht annualisiert)": _v["Beta"],
                        "Tracking Error": _v["Tracking error"], "Information Ratio": _v["Information ratio"]}

_alpha = {}
for _name, _row in zip(("gegen 100 % MSCI World", "gegen statisch 75/25"), ALPHA.index):
    _b = bm if _row == "vs 100% MSCI World" else r75
    _alpha[_name] = {"Alpha p.a.": ALPHA.loc[_row, "Alpha p.a."], "t (Newey-West)": ALPHA.loc[_row, "t (Newey-West)"],
                     "p-Wert (zweiseitig)": ALPHA.loc[_row, "p-value"], "Beta": ALPHA.loc[_row, "Beta"],
                     "Aktive Rendite p.a.": vs(rS, _b)["Active return p.a."]}

# Worked out here: the strategy against the 89/11 mix, the figures Section 5 prints rounded.
_matched = {"Aktienquote": W_MATCH, "CAGR": p89["CAGR"], "Vola p.a.": p89["Volatility p.a."], "MaxDD": p89["Max drawdown"],
            "Aktive Rendite p.a.": v89["Active return p.a."], "Tracking Error": v89["Tracking error"],
            "Information Ratio": v89["Information ratio"], "Alpha p.a.": v89["Alpha p.a."], "Beta": v89["Beta"],
            "MaxDD kleiner (pp)": P["strat.vs89.mdd_gain_pp"]}


def _variant_row(r_, w_, i_, o_):
    p_ = perf(r_)
    return {"Ø Aktienquote": w_.mean(), "Risk-off-Anteil": o_, "CAGR": p_["CAGR"], "Vola": p_["Volatility p.a."],
            "Sharpe": p_["Sharpe ratio"], "MaxDD": p_["Max drawdown"], "Umschichtungen": i_["trades"],
            "Umsatz p.a.": i_["turnover"]}


_grid = {}
for _n in [6, 8, 10, 12]:
    for _ro in [0.5, 0.0]:
        for _base in [0.9, 1.0]:
            _grid[f"SMA {_n} M, Faktor {_ro:g}, Basis {_base:.0%}"] = _variant_row(*run_rule(_n, _ro, _base))
_costs = {f"{_bp} bp": {**_variant_row(*run_rule(cost=_bp / 1e4)),
                        "Kosten p.a. (CAGR-Verlust gegen 0 bp)": COSTS.loc[f"{_bp} bp", "Cost p.a. vs 0 bp"]}
          for _bp in [0, 3, 10, 25]}
for _bp, _row in _costs.items():
    assert np.isclose(_row["CAGR"], COSTS.loc[_bp, "CAGR"], rtol=0, atol=1e-15)
_lag_names = {0: "Lag 0 (Look-ahead, nicht umsetzbar)", 1: "Lag 1 (gewählt: Signal vom Vormonatsende)",
              2: "Lag 2 (Signal zwei Monate alt)"}
_lag = {_lag_names[_lg]: _variant_row(*run_rule(lag=_lg)) for _lg in [0, 1, 2]}

_stress_names = dict(zip(EPIS, ["Finanzkrise 2008 (Jan-Dez)", "Euro-Krise 2011 (Jul-Sep)",
                                "Kursrutsch 2015/16 (Aug 2015-Feb 2016)", "Corona 2020 (Feb-Mar)",
                                "Zins- und Inflationsschock 2022 (Jan-Dez)", "Zollschock 2025 (Feb-Apr)",
                                "Erholung 2009 (Mar-Dez)", "Erholung 2020 (Apr-Dez)"]))
_stress = {_stress_names[k]: {"Strategie": row["Strategy"], "100 % Aktien": row["100% MSCI World"],
                              "Statisch 75/25": row["Static 75/25"], "Statisch 89/11": row["Static 89/11"],
                              "Strategie minus 100 % Aktien (pp)": row["Strategy minus market (pp)"],
                              "Ø Aktienquote Strategie": row["Avg. equity weight"], "Monate": row["Months"]}
           for k, row in CRISES.iterrows()}

_risk_names = {"Base 100 % (to age 50)": "Filter, Basis 100 % (bis Alter 50)", "Base 90 % (age 60)": "Filter, Basis 90 % (Alter 60)",
               "Base 80 % (from 65)": "Filter, Basis 80 % (ab Alter 65)", "100% MSCI World": "100 % MSCI World",
               "Static 75/25": "Statisch 75/25", "Static 89/11": "Statisch 89/11"}
_risk = {_risk_names[k]: {"Vola p.a.": row["Volatility p.a."], "Risikoklasse (SRRI-Näherung)": row["SRRI class"],
                          "Max. Verlust vom Höchststand": row["Max drawdown"],
                          "Schlechtestes 12-Monats-Ergebnis": row["Worst 12 months"], "Ergebnis 2022": row["2022"]}
         for k, row in SRRI_T.iterrows()}

_halves = {}
for _label, (_a, _b) in (("1. Hälfte", (None, mid)), ("2. Hälfte", (mid + pd.Timedelta(days=1), None))):
    for _name, _r in (("Gewählte Strategie (10 M, 0,5, 100 %)", rS), ("Statisch 75/25", r75), ("100 % MSCI World TR*", bm),
                      ("Statisch 89/11", r89)):
        _p = perf(_r.loc[_a:_b])
        _halves[f"{_label}|{_name}"] = {"CAGR": _p["CAGR"], "Vola": _p["Volatility p.a."], "Sharpe": _p["Sharpe ratio"],
                                       "MaxDD": _p["Max drawdown"]}

# Ongoing costs: the rates of the building blocks and, per portfolio, the average of the monthly deduction
_ongoing = {"Satz Aktien-ETF": TER_EQ, "Satz Gold-ETC": TER_GOLD, "Satz Anleihen": TER_BOND, "Satz defensiver Teil": TER_DEF,
            "Strategie": COST["Strategy"], "100 % MSCI World": COST["100% MSCI World"],
            "Statisch 75/25": COST["Static 75/25"], "Statisch 89/11": COST["Static 89/11"]}

# ------------------------------------------------------------------ savings plan (Section 9)
_V = {"Strategy": "Strategie (Lebenszyklus)", "Strategy without glide path": "Strategie ohne Absenkung",
      "100% MSCI World": "100 % Aktien", "Static 75/25": "Statisch 75/25"}
_K = {"Cautious": ("fwd", "Vorsichtig (Zinskurve)"), "Historical": ("hist", "Historische Renditen")}
_P = {"Plan A": ("A", "A: 200 € konstant"), "Plan B": ("B", "B: Staffel 200-500 €")}
_plans, _saving, _withdrawal = {}, {}, {}
for (_kname, _pn, _v), _row in SIM.iterrows():
    _real = WR[(_kname, _pn, _v)]
    _nominal_median = float(np.median(_real / DEFL))
    _plans[f"{_P[_pn][0]}|{_V[_v]}|{_K[_kname][0]}"] = {
        "Einzahlungen gesamt (€)": PLANS[_pn].sum(), "Vermögen bei Rentenbeginn nominal Median (€)": _nominal_median,
        "Vermögen real Median (€)": _row["Median"], "Vermögen real P10 (€)": _row["P10"], "Vermögen real P90 (€)": _row["P90"],
        "Wkt. real unter Einzahlungen": _row["P(below contributions)"], "Sichere Entnahmerate": _row["Withdrawal rate"],
        "Rente pro Monat real, Median-Kapital (€)": _row["Income/month, median capital"],
        "Rente pro Monat real, P10-Kapital (€)": _row["Income/month, P10 capital"]}
    _key = f"{_K[_kname][1]}|{_P[_pn][1]}|{_V[_v]}"
    _saving[_key] = {"Einzahlungen (T€)": PLANS[_pn].sum() / 1e3, "Real P10 (T€)": _row["P10"] / 1e3,
                     "Real Median (T€)": _row["Median"] / 1e3, "Real P90 (T€)": _row["P90"] / 1e3,
                     "Median nominal (T€)": _nominal_median / 1e3, "Wkt. real unter Einzahlungen": _row["P(below contributions)"]}
    _withdrawal[_key] = {"Kapital 65 Median (T€)": _row["Median"] / 1e3, "Sichere Rate (90 %)": _row["Withdrawal rate"],
                         "Rente/Monat bei Median-Kapital (€)": _row["Income/month, median capital"],
                         "Rente/Monat bei P10-Kapital (€)": _row["Income/month, P10 capital"]}

_LC = {"Lifecycle Trend Portfolio": "F GEWÄHLT", "Same rule without glide path": "Strategie ohne Absenkung",
       "100% equities": "Referenz: 100 % Aktien", "Static 75/25": "Referenz: statisch 75/25"}
_lowest = {}
for _rule, _name in _LC.items():
    for _plan in ("A", "B"):
        _res = lc_sim(CAL_F, LC_RULES[_rule], plan=_plan)
        _lowest[f"{_name}|Plan {_plan}"] = {
            "Median mit 65 (T€)": _res["Median at 65 (EUR k)"],
            "Tiefster Stand/Einzahlungen, schlechte 10 %": _res["Lowest value / contributions, worst 10 %"],
            "Max. Verlust letzte 10 J. (Median)": _res["Worst loss in the last 10 years before 65 (median)"]}


# Worked out here: crash_effect of Section 9 returns only the change; these are its two end values in
# today's purchasing power (same code, deflated with DEFL).
def _crash_values(anchors, age_crash, plan="B"):
    names = list(CAL_F.columns); n = N_ACC; Mx = mix_matrix(names, anchors, AGE0, n); base = Mx @ CAL_F.mean().values
    c0 = int(round((age_crash - AGE0) * 12)); hit = base.copy()
    hit[c0:c0 + len(crash_ix)] = (Mx[c0:c0 + len(crash_ix)] * CAL_H.loc[crash_ix].values).sum(axis=1)
    c = contributions(n, AGE0, plan); out = []
    for rr in (base, hit):
        W = 0.0
        for t in range(n): W = (W + c[t]) * (1 + rr[t])
        out.append(W * DEFL)
    return out


_crash_names = {"Lifecycle Trend Portfolio": "F GEWÄHLT", "Static 75/25": "Referenz: statisch 75/25",
                "100% equities": "Referenz: 100 % Aktien"}
_crash = {}
for _age in (28, 45, 60):
    for _rule, _name in _crash_names.items():
        _calm, _hit = _crash_values(LC_RULES[_rule], _age)
        assert np.isclose(_hit / _calm - 1, T7.loc[_rule, f"Crash at {_age}"], rtol=0, atol=1e-12)
        _crash[f"Crash mit {_age} Jahren|{_name}"] = {"Vermögen 65 ohne Crash (T€)": _calm / 1e3,
                                                     "Vermögen 65 mit Crash (T€)": _hit / 1e3,
                                                     "Verlust durch den Crash": _hit / _calm - 1}

# Worked out here: the real 20 years as a savings plan (the last 240 months, from age 25), with the
# blocks and the weights by age of Section 9. The series are already net of ongoing costs.
from scipy.optimize import brentq as _brentq
_hist = {}
for _pn, (_short, _plabel) in _P.items():
    _paid = contributions(240, AGE0, _short)
    for _v, _vname in _V.items():
        _W = weight_matrix(_v, 240, AGE0)
        _r = (SER.values[-240:] * _W).sum(axis=1)
        _value, _values = 0.0, np.zeros(240)
        for _t in range(240):
            _value = (_value + _paid[_t]) * (1 + _r[_t]); _values[_t] = _value
        _cum = np.cumsum(_paid)
        _gap = lambda x: sum(_paid[t] * (1 + x) ** (240 - t) for t in range(240)) - _value
        _hist[f"{_plabel}|{_vname}"] = {
            "Einzahlungen (T€)": _cum[-1] / 1e3, "Endwert nominal (T€)": _value / 1e3,
            "Endwert real, heutige € (T€)": _value / (1 + INFL) ** 20 / 1e3, "Vielfaches der Einzahlungen": _value / _cum[-1],
            "IRR p. a.": (1 + _brentq(_gap, -0.05, 0.1)) ** 12 - 1,
            "Tiefster Stand Wert/Einzahlungen": float((_values[12:] / _cum[12:]).min())}

# Section 7b: the building blocks over the sample, with volatility and compound growth worked out here.
_BW = RET.loc[START:END]
_blocks = {}
for _col, _name in (("Bund 10Y", "Bund 10Y"), ("Euro 2Y", "DE 2Y"), ("Gold", "Gold")):
    _s = _BW[_col]
    _blocks[_name] = {"Korrelation gesamt": CORR.loc[_col, "Correlation, all months"], "Vola p. a.": _s.std() * np.sqrt(12),
                      "CAGR": (1 + _s).prod() ** (12 / len(_s)) - 1,
                      "2022 kumuliert": CORR.loc[_col, "2022"],
                      "Korrelation in den schlechtesten 20 % der Aktienmonate":
                          CORR.loc[_col, "Correlation, worst 20 % of equity months"],
                      "Ø Rendite in diesen Monaten": CORR.loc[_col, "Average return in those months"]}

_tables = {
    "sample": {"first_month": str(rS.index[0].date()), "last_month": str(rS.index[-1].date()),
               "months": len(rS), "simulation_start": str(SIM_INDEX[0].date())},
    "rule": {"base": 1.0, "risk_off": STRATEGY["risk_off"], "sleeve": STRATEGY["sleeve"], "band": STRATEGY["band"],
             "cost": STRATEGY["cost"], "trend_months": STRATEGY["window"]},
    "glide_path": [[a, f"T{int(round(b * 100))}"] for a, b in STRATEGY["glide"]],
    "ongoing_costs": _ongoing,
    "measures": _measures, "alpha": _alpha, "matched": _matched, "grid": _grid, "costs": _costs, "lag": _lag,
    "stress": _stress, "risk": _risk, "halves": _halves,
    "trading": {"Umschichtungen": infoS["trades"], "Umsatz p.a.": infoS["turnover"]},
    "shares": {"T100": T_SHARE["T100"], "T90": T_SHARE["T90"], "T80": T_SHARE["T80"], "100 % Aktien": 1.0,
               "Statisch 75/25": 0.75, "Statisch 89/11": W_MATCH},
    "fees": {"T100": TER["T100"], "T90": TER["T90"], "T80": TER["T80"], "100 % Aktien": TER["100% MSCI World"],
             "Statisch 75/25": TER["Static 75/25"]},
    "bond_return": E_bond, "curve_date": CURVE_DATE,
    "plan_defaults": {"paths": N_PATHS, "seed": SEED, "block": BLOCK, "inflation": INFL, "risk_premium": ERP},
    "plans": _plans,
    "plan_tables": {"saving": _saving, "withdrawal": _withdrawal},
    "lowest_point": _lowest,
    "lowest_point_defaults": {"paths": LC_PATHS, "seed": SEED},
    "historical_plan": _hist,
    "crash": _crash,
    "blocks": _blocks,
    "blocks_sample": {"first_month": str(_BW.index[0].date()), "last_month": str(_BW.index[-1].date()),
                      "months": len(_BW)},
}
with open("notebook_tables.json", "w", encoding="utf-8") as _file:
    json.dump(_clean(_tables), _file, indent=1, ensure_ascii=False)
print("Saved notebook_monthly.csv and notebook_tables.json")
