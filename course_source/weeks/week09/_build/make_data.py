"""Build week09_data.xlsx. Run from the week09 folder: python _build/make_data.py"""
import io
import os
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

SEED = 20260109
RETRIEVED = "27 December 2026"
BIS = "https://data.bis.org/static/bulk/WS_CREDIT_GAP_csv_col.zip"
ESRB = "https://www.esrb.europa.eu/national_policy/ccb/shared/data/esrb.ccybd_CCyB_data.xlsx"
COUNTRIES = {"FR": "France", "DE": "Germany", "NL": "Netherlands", "ES": "Spain"}
CRISIS = {"FR": "2008-Q2", "DE": "2007-Q3", "NL": "2008-Q1", "ES": "2009-Q1"}     # start dates 2008-04, 2007-08, 2008-01, 2009-03


def download(url, agent="Mozilla/5.0"):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": agent}), timeout=90).read()


def simulate_loans(n=200):
    """Corporate loan portfolio; the correlation falls with PD as in the Basel formula for corporate exposures."""
    rng = np.random.default_rng(SEED)
    pd_ = np.exp(rng.normal(np.log(0.01), 0.9, n)).clip(0.0005, 0.20).round(4)
    weight = (1 - np.exp(-50 * pd_)) / (1 - np.exp(-50))
    return pd.DataFrame({"loan": np.arange(1, n + 1), "EAD": np.exp(rng.normal(np.log(5), 0.8, n)).round(2), "PD": pd_,
                         "LGD": rng.choice([0.25, 0.35, 0.45, 0.60], n, p=[0.15, 0.25, 0.45, 0.15]), "rho": (0.12 * weight + 0.24 * (1 - weight)).round(4)})


with zipfile.ZipFile(io.BytesIO(download(BIS))) as z:
    raw = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
quarters = [c for c in raw.columns if c[:2] in ("19", "20")]


def credit(code):
    """Credit-to-GDP ratio, trend and gap of one country as published by the BIS."""
    t = raw[raw["BORROWERS_CTY"] == code].set_index("CG_DTYPE")[quarters].T.astype(float)
    t = t.rename(columns={"A": "credit_gdp", "B": "trend", "C": "gap"})[["credit_gdp", "trend", "gap"]].dropna(subset=["credit_gdp"])
    t.index.name = "quarter"
    return t.reset_index()


case = pd.concat([credit(c).assign(country=c) for c in COUNTRIES], ignore_index=True).rename(columns={"gap": "bis_gap"})
case["crisis"] = [int(CRISIS[c] == q) for c, q in zip(case["country"], case["quarter"])]
assert case["crisis"].sum() == 4
case = case[["quarter", "country", "credit_gdp", "bis_gap", "crisis"]]
p4 = credit("US").assign(country="US")
p4 = p4[p4["quarter"] >= "1980-Q1"][["quarter", "country", "credit_gdp", "trend", "gap"]].reset_index(drop=True)

table = pd.read_excel(io.BytesIO(download(ESRB)), header=None)
rows = table[table[0].isin(COUNTRIES.values())].copy()
rows["applies"] = pd.to_datetime(rows[5], errors="coerce")
rows = rows[rows["applies"] <= "2026-12-27"].sort_values("applies").groupby(0).tail(1)
buffers = pd.DataFrame({"country": [k for k in COUNTRIES], "rate": [float(rows.loc[rows[0] == v, 3].iloc[0]) for v in COUNTRIES.values()], "applies_since": [rows.loc[rows[0] == v, "applies"].iloc[0] for v in COUNTRIES.values()]})
print(buffers)

variables = [("P3_loans", "loan", "Number of the loan", "index"), ("P3_loans", "EAD", "Exposure at default", "EUR million"), ("P3_loans", "PD", "Probability of default over one year", "share"),
             ("P3_loans", "LGD", "Loss given default", "share"), ("P3_loans", "rho", "Asset correlation", "ratio"),
             ("P4_credit", "quarter", "Quarter", "label"), ("P4_credit", "country", "Country code (US)", "label"), ("P4_credit", "credit_gdp", "Total credit to the private non-financial sector relative to GDP", "percent"),
             ("P4_credit", "trend", "One-sided trend published by the BIS", "percent"), ("P4_credit", "gap", "Credit-to-GDP gap published by the BIS", "percentage points"),
             ("Case", "quarter", "Quarter", "label"), ("Case", "country", "FR, DE, NL or ES", "label"), ("Case", "credit_gdp", "Total credit to the private non-financial sector relative to GDP", "percent"),
             ("Case", "bis_gap", "Credit-to-GDP gap published by the BIS; empty in the first ten years", "percentage points"), ("Case", "crisis", "1 in the quarter in which a systemic crisis starts", "0/1"),
             ("Case_buffers", "country", "FR, DE, NL or ES", "label"), ("Case_buffers", "rate", "Countercyclical buffer rate in force on 27 December 2026", "percent of risk-weighted assets"), ("Case_buffers", "applies_since", "Date from which the rate applies", "date")]
write_workbook("week09_data.xlsx", sheets={"P3_loans": simulate_loans(), "P4_credit": p4, "Case": case, "Case_buffers": buffers},
    readme={"title": "Week 9 data: macroprudential regulation",
            "source": "P3_loans: Simulated loan portfolio. P4_credit and Case: real data, Bank for International Settlements, credit-to-GDP gaps (data.bis.org). "
                      "Crisis dates: start of the systemic crises of 2007 to 2009 in Lo Duca et al. (2017), ESRB Occasional Paper 13. "
                      f"Case_buffers: real data, European Systemic Risk Board, notified countercyclical buffer rates. Retrieved on {RETRIEVED}.",
            "seed": f"{SEED} (sheet P3_loans only)", "notes": "The correlation of the simulated loans falls with PD from 0.24 to 0.12, as in the Basel formula for corporate exposures. Earlier crises of the database are not marked in the sheet Case.",
            "variables": variables}, decimals=4)
print(len(case), case.groupby("country")["quarter"].agg(["min", "max", "count"]), len(p4))
