"""Build week03_data.xlsx. Run from the week03 folder: python _build/make_data.py"""
import io
import os
import sys
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import truncnorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

SEED = 20260103


def tn(rng, mean, sd, low, high, n):
    """Truncated normal draws."""
    return truncnorm.rvs((low - mean) / sd, (high - mean) / sd, loc=mean, scale=sd, size=n, random_state=rng)


def simulate_banks(n=40):
    """Simulated balance sheets in EUR million."""
    rng = np.random.default_rng(SEED)
    assets = tn(rng, 5000, 2000, 1000, 10000, n)
    C = assets * tn(rng, 0.12, 0.05, 0.02, 0.30, n)
    equity = assets * tn(rng, 0.07, 0.02, 0.03, 0.12, n)
    D = (assets - equity) * tn(rng, 0.45, 0.20, 0.05, 0.95, n)
    d = pd.DataFrame({"bank": np.arange(1, n + 1), "C": C.round(), "I": (assets - C).round(), "D": D.round()})
    d["S"] = (assets - equity).round() - d["D"]
    d["kappa"] = tn(rng, 0.15, 0.05, 0.03, 0.30, n).round(3)
    d["g"] = tn(rng, 0.30, 0.10, 0.05, 0.60, n).round(2)
    d["theta"] = tn(rng, 0.97, 0.03, 0.88, 1.03, n).round(3)
    return d.astype({"C": int, "I": int, "D": int, "S": int})


def treasury_yield(series, day):
    """Daily Treasury yield from FRED, in percent."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={day}&coed={day}"
    text = urllib.request.urlopen(url, timeout=60).read().decode()
    return float(pd.read_csv(io.StringIO(text)).iloc[0, 1])


# SVB Financial Group, 31 December 2022, USD million
K, R = "Form 10-K 2022", "Fourth quarter 2022 earnings release"
nan = np.nan
CASE = [  # item, side, unit, amount, fair_value, cost, duration, source
    ("cash", "asset", "USD million", 13803, 13803, nan, nan, K),
    ("afs_securities", "asset", "USD million", 26069, 26069, 28602, 3.6, f"{K}; duration: {R}"),
    ("htm_securities", "asset", "USD million", 91321, 76169, 91321, 6.2, f"{K}; duration: {R}"),
    ("other_securities", "asset", "USD million", 2664, nan, nan, nan, K),
    ("net_loans", "asset", "USD million", 73614, 74602, nan, nan, K),
    ("other_assets", "asset", "USD million", 4322, nan, nan, nan, K),
    ("demand_deposits", "liability", "USD million", 80753, nan, nan, nan, K),
    ("interest_bearing_deposits", "liability", "USD million", 92356, nan, nan, nan, K),
    ("short_term_borrowings", "liability", "USD million", 13565, nan, nan, nan, K),
    ("long_term_debt", "liability", "USD million", 5370, nan, nan, nan, K),
    ("lease_and_other_liabilities", "liability", "USD million", 3454, nan, nan, nan, K),
    ("total_equity", "equity", "USD million", 16295, nan, nan, nan, K),
    ("uninsured_share", "parameter", "share of deposits", 0.94, nan, nan, nan, "Federal Reserve review, April 2023"),
    ("uninsured_share_large_banks", "parameter", "share of deposits", 0.41, nan, nan, nan, "Federal Reserve review, April 2023"),
    ("outflow_share", "parameter", "share of deposits", 0.85, nan, nan, nan, "Federal Reserve review: outflow of 9 March plus expected outflow of 10 March 2023")]
for series, name in (("DGS5", "yield_5y"), ("DGS7", "yield_7y")):
    for day in ("2021-12-31", "2022-12-30"):
        CASE.append((f"{name}_{day[:4]}", "parameter", "percent", treasury_yield(series, day), nan, nan, nan, f"FRED {series}, {day}"))
case = pd.DataFrame(CASE, columns=["item", "side", "unit", "amount", "fair_value", "cost", "duration", "source"])
total = case.groupby("side")["amount"].sum()
assert total["asset"] == 211793 == total["liability"] + total["equity"], total

variables = [("P4_banks", "bank", "Bank identifier (fictitious)", "index"), ("P4_banks", "C", "Cash", "EUR million"),
             ("P4_banks", "I", "Risky assets at par", "EUR million"), ("P4_banks", "D", "Uninsured short-term debt", "EUR million"),
             ("P4_banks", "S", "Stable debt", "EUR million"), ("P4_banks", "kappa", "Sale discount", "ratio"),
             ("P4_banks", "g", "Critical failure probability of creditors", "probability"),
             ("P4_banks", "theta", "Fundamental: value of risky assets per unit of par", "gross return"),
             ("Case", "item", "Balance sheet item or parameter", "text"), ("Case", "side", "asset, liability, equity or parameter", "text"),
             ("Case", "unit", "Unit of the column amount", "text"), ("Case", "amount", "Carrying amount, or value of the parameter", "see column unit"),
             ("Case", "fair_value", "Fair value, where disclosed or equal to the carrying amount", "USD million"),
             ("Case", "cost", "Amortised cost of securities", "USD million"), ("Case", "duration", "Weighted-average duration", "years"),
             ("Case", "source", "Source of the figures", "text")]
write_workbook("week03_data.xlsx", sheets={"P4_banks": simulate_banks(), "Case": case},
    readme={"title": "Week 3 data: solvency, information and the lender of last resort",
            "source": "P4_banks: Simulated from truncated normal distributions. Case: real data, SVB Financial Group at 31 December 2022 "
                      "(Form 10-K; earnings release; Federal Reserve review of April 2023) and US Treasury yields from FRED. Retrieved on 26 December 2026.",
            "seed": f"{SEED} (sheet P4_banks only)",
            "notes": "P4_banks, mean (standard deviation): total assets 5000 (2000); cash 12% (5%) and equity 7% (2%) of assets; "
                     "uninsured debt 45% (20%) of debt; kappa 0.15 (0.05); g 0.30 (0.10); theta 0.97 (0.03). Values are illustrative.",
            "variables": variables}, decimals=3)
b = simulate_banks()
print(b.head(), case.iloc[-4:, [0, 3]])
