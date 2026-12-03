"""The strategy: what the portfolio holds, the allocation rule and the prospectus settings.

Texts, names and default values live here. The calculations are in data.py,
backtest.py and plan.py and use these values, so a setting that changes in the
prospectus is changed in one place.
"""

from __future__ import annotations

# ---------------------------------------------------------------- how the app presents the strategy
NAME = "Lifecycle Trend Portfolio"
TAGLINE = ("A monthly savings plan invested in a global equity ETF (MSCI World). It moves half of its equity into "
           "euro government bonds and gold when the market falls below its 10-month trend, and gradually reduces "
           "its equity share from age 50 as retirement approaches.")       # the prospectus's own description
GROUP_NAME = "Group BH"           # the Moodle group name, shown in the header and footer
COURSE = "2270 Financial Modeling"
CURRENCY = "EUR"
REPO_URL = "https://github.com/justusfdr/fm-portfolio-app"
PROSPECTUS_FILE = "documents/prospectus.pdf"           # offered on the Documents tab once it is in the repository
NOTEBOOK_FILE = "notebook/FM_Submission_Notebook.ipynb"  # linked on GitHub and in Colab once it is in the repository

# ---------------------------------------------------------------- sample (set explicitly, as in the notebook)
DATA_START = "2003-01-01"         # first day of the download
DATA_END = "2026-10-31"           # last day of the download; the last monthly return is October 2026
SIMULATION_START = "2006-01-31"   # first month the rule is run: two years of euro returns exist for every asset
FIRST_MONTH = "2006-10"           # first monthly return of the evaluation ...
LAST_MONTH = "2026-10"            # ... and the last one (241 months)

# ---------------------------------------------------------------- the four building blocks
DIVIDEND_YIELD = 0.02             # flat yearly dividend added to the MSCI World price index
DURATION_10Y, CONVEXITY_10Y = 8.0, 75.0    # 10-year German government bond (approximation from yields)
DURATION_2Y, CONVEXITY_2Y = 1.9, 4.5       # 2-year euro government bond
DEFENSIVE_BUND = 0.5              # defensive part: 50% Bund 10Y, the other half is split ...
DEFENSIVE_SHORT_SPLIT = (0.8, 0.2)         # ... 80% euro 2Y and 20% gold, so 50 / 40 / 10 overall
BLOCKS = {                        # key: (name, source, role in the portfolio)
    "equity": ("Global equities", "MSCI World price index (Yahoo Finance ^990100-USD-STRD), in euros, "
               "plus a flat 2% dividend yield", "Return"),
    "bund_10y": ("Bund 10Y", "10-year German government bond, held directly; return approximated from the yield "
                 "(FRED IRLTLT01DEM156N)", "Buffer when growth and rates fall"),
    "euro_2y": ("Euro government bonds 2Y", "2-year euro-area AAA government bond, held directly; return "
                "approximated from the yield (ECB yield curve)", "Low-risk anchor when rates rise"),
    "gold": ("Gold", "Gold future (Yahoo Finance GC=F), in euros; held as a physically backed gold ETC",
             "Buffer against inflation shocks"),
}

# ---------------------------------------------------------------- ongoing costs of the building blocks (a year)
# Deducted every month at the weights actually held, in the backtest and in the savings plan.
# A management fee of the fund itself is not included.
ONGOING_COST_EQUITY = 0.0020      # MSCI World ETF
EQUITY_ETF, EQUITY_ETF_ISIN = "iShares Core MSCI World UCITS ETF", "IE00B4L5Y983"
ONGOING_COST_GOLD = 0.0012        # physically backed gold ETC
GOLD_ETC, GOLD_ETC_ISIN = "iShares Physical Gold ETC", "IE00B4ND3602"
ONGOING_COST_BONDS = 0.0          # the Bunds and the 2-year bonds are held directly

# ---------------------------------------------------------------- the allocation rule (prospectus settings)
TREND_MONTHS = 10                 # the index is compared with its average over this many month-ends
RISK_OFF_FACTOR = 0.5             # share of the base equity weight that is kept while the trend is down
TOLERANCE_BAND = 0.05             # trade only if the equity weight is more than this far from its target
COST_BPS = 0                      # trading cost, basis points of every euro bought or sold: none in the base case
COST_SENSITIVITY_BPS = [0, 3, 10, 25]   # the trading costs the notebook tests as a sensitivity
GLIDE_PATH = [(50, 1.00), (60, 0.90), (65, 0.80)]   # (age, base equity share); linear in between, flat outside
STATIC_EQUITY_SHARE = 0.75        # benchmark with similar volatility: 75% equities, 25% defensive part

BENCHMARKS = {                    # key: (name, short name, description)
    "market": ("100% MSCI World", "MSCI World", "The global equity market, always fully invested, held as the "
               "same ETF as the strategy's equities (net of its 0.20% ongoing cost)"),
    "static": ("Static 75/25 mix", "75/25 mix", "Same building blocks without the trend filter; similar volatility"),
    "matched": ("Static mix at the average equity share", "average-share mix",
                "A fixed mix of the same building blocks that always holds the strategy's average equity share "
                "(89/11 with the prospectus settings), with the same tolerance band. It shows what the timing "
                "of the trend filter adds beyond simply holding fewer equities"),
}

# ---------------------------------------------------------------- savings plan (the target client)
PLAN_START_AGE, RETIREMENT_AGE, END_AGE = 25, 65, 85
PLANS = {                         # name: [(from age, euros per month), ...]
    "Plan A: 200 € a month": [(25, 200.0)],
    "Plan B: 200 € rising to 500 €": [(25, 200.0), (30, 300.0), (40, 400.0), (50, 500.0)],
}
PLAN = "Plan B: 200 € rising to 500 €"
INFLATION = 0.02                  # ECB target; turns future euros into today's purchasing power
EQUITY_RISK_PREMIUM = 0.04        # expected equity return above the long bond yield (cautious assumption)
GOLD_RETURN = 0.02                # gold is assumed to keep pace with 2% inflation
CURVE_DATE = "2026-11-24"         # day of the ECB yield curve behind the cautious return assumption
PLAN_PATHS, PLAN_SEED, PLAN_BLOCK = 5000, 42, 12  # simulated paths, random seed, block length in months:
#                                                   the settings of the notebook's savings-plan table (Section 9)
SAFETY_LEVEL = 90                 # the withdrawal has to last to the end age in this share of paths (%)

# ---------------------------------------------------------------- stress and recovery periods (first month, last month)
STRESS_PERIODS = {
    "Financial crisis 2008": ("2008-01", "2008-12"),
    "Euro crisis 2011": ("2011-07", "2011-09"),
    "Sell-off 2015/16": ("2015-08", "2016-02"),
    "COVID crash 2020": ("2020-02", "2020-03"),
    "Rate and inflation shock 2022": ("2022-01", "2022-12"),
    "Tariff shock 2025": ("2025-02", "2025-04"),
}
RECOVERY_PERIODS = {
    "Recovery 2009": ("2009-03", "2009-12"),
    "Recovery 2020": ("2020-04", "2020-12"),
}
