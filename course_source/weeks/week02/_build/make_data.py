"""Build week02_data.xlsx. Run from the week02 folder: python _build/make_data.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

SEED = 20260102


def grid():
    """Parameter grid for problem 3."""
    rows = [(g, l, 1.5, 0.25) for g in (0.5, 0.75, 1.0, 2.0, 4.0, 8.0)
            for l in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)]
    d = pd.DataFrame(rows, columns=["gamma", "lambda", "R", "pi"])
    d.insert(0, "case_id", np.arange(1, len(d) + 1))
    return d


def simulate_banks(n=30):
    """Simulated balance sheets, per unit of total assets."""
    rng = np.random.default_rng(SEED)
    d = pd.DataFrame({"bank": np.arange(1, n + 1),
                      "y": (0.05 + 0.30 * rng.beta(2, 3, n)).round(3)})
    d["long_assets"] = (1 - d["y"]).round(3)
    d["lambda"] = (0.40 + 0.50 * rng.beta(2, 2, n)).round(2)
    d["deposits"] = (0.70 + 0.25 * rng.beta(2, 2, n)).round(3)
    d["eta"] = rng.beta(2, 2, n).round(2)
    return d


# Northern Rock, GBP million. June: interim report 2007. December: comparative
# figures of the annual report 2008.
BALANCE = [  # side, category, item, 30 June 2007, 31 December 2007
    ("asset", "liquid", "Cash and balances with central banks", 767.7, 190.2),
    ("asset", "liquid", "Loans and advances to banks", 6812.3, 1292.5),
    ("asset", "securities", "Available for sale / investment securities", 8000.4, 6108.7),
    ("asset", "loans", "Loans and advances to customers", 96658.7, 98834.6),
    ("liability", "retail", "Branch accounts", 5597.2, 3035.0),
    ("liability", "retail", "Postal accounts", 9943.2, 4351.0),
    ("liability", "retail", "Internet accounts", 4129.4, 1531.0),
    ("liability", "retail", "Offshore accounts", 3775.8, 1088.0),
    ("liability", "retail", "Telephone accounts", 440.8, 181.0),
    ("liability", "retail", "Legal & General branded accounts", 463.8, 283.0),
    ("liability", "wholesale", "Deposits by banks", 3683.8, 744.2),
    ("liability", "wholesale", "Other customer accounts", 5772.6, 1094.0),
    ("liability", "wholesale", "Other debt securities in issue", 17253.1, 9633.7),
    ("liability", "securitised", "Securitised notes", 45697.8, 43069.5),
    ("liability", "covered", "Covered bonds", 8104.9, 8938.1),
    ("liability", "official", "Loan from the Bank of England", 0.0, 28473.0),
    ("equity", "equity", "Total equity", 3382.1, 2699.3)]
TOTALS = {"2007-06-30": 113506.3, "2007-12-31": 109321.0}


def northern_rock():
    """Long table; residual items close each side of the balance sheet."""
    d = pd.DataFrame(BALANCE, columns=["side", "category", "item", *TOTALS])
    for side, item in (("asset", "Other assets"), ("liability", "Other liabilities")):
        on_side = d["side"].eq("asset") if side == "asset" else d["side"].ne("asset")
        rest = [round(TOTALS[t] - d.loc[on_side, t].sum(), 1) for t in TOTALS]
        d.loc[len(d)] = [side, "other", item, *rest]
    long = d.melt(id_vars=["side", "category", "item"], var_name="date", value_name="amount")
    long["date"] = pd.to_datetime(long["date"])
    return long[["date", "side", "category", "item", "amount"]]


case = northern_rock()
check = case[case.category == "wholesale"].groupby("date")["amount"].sum()
assert np.allclose(check, [26710, 11472], atol=1), check  # totals in Shin (2009), figure 3

variables = [
    ("P3_grid", "case_id", "Number of the parameter combination", "index"),
    ("P3_grid", "gamma", "Relative risk aversion (1 means logarithmic utility)", "unit-free"),
    ("P3_grid", "lambda", "Liquidation value of the long asset at date 1", "ratio"),
    ("P3_grid", "R", "Return of the long asset at date 2", "gross return"),
    ("P3_grid", "pi", "Share of impatient consumers", "share"),
    ("P4_banks", "bank", "Bank identifier (fictitious)", "index"),
    ("P4_banks", "y", "Liquid assets", "share of assets"),
    ("P4_banks", "long_assets", "Long-term assets at book value", "share of assets"),
    ("P4_banks", "lambda", "Liquidation value of long-term assets", "ratio"),
    ("P4_banks", "deposits", "Deposits payable on demand", "share of assets"),
    ("P4_banks", "eta", "Uninsured share of deposits", "share"),
    ("Case", "date", "Balance sheet date", "date"),
    ("Case", "side", "asset, liability or equity", "text"),
    ("Case", "category", "Group used in the study case", "text"),
    ("Case", "item", "Balance sheet item", "text"),
    ("Case", "amount", "Amount", "GBP million")]
write_workbook("week02_data.xlsx", sheets={"P3_grid": grid(), "P4_banks": simulate_banks(), "Case": case},
    readme={"title": "Week 2 data: liquidity transformation and bank runs",
            "source": "P3_grid: chosen parameters. P4_banks: Simulated, with y = 0.05 + 0.30 Beta(2,3), "
                      "lambda = 0.40 + 0.50 Beta(2,2), deposits = 0.70 + 0.25 Beta(2,2), eta = Beta(2,2), drawn independently; "
                      "the ranges are illustrative. Case: real data. 30 June 2007 from Northern Rock plc, Interim results 2007; "
                      "31 December 2007 from the comparative figures of Northern Rock plc, Annual report and accounts 2008. "
                      "Retrieved on 26 December 2026.",
            "seed": f"{SEED} (sheet P4_banks only)",
            "notes": "Retail accounts at 31 December 2007 are published in whole GBP million. Other assets and other liabilities are residuals. "
                     "The wholesale items sum to the totals in Shin (2009), figure 3.",
            "variables": variables}, decimals=3)
print(case.pivot(index="item", columns="date", values="amount"))
