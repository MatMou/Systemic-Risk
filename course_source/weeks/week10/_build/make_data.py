"""Build week10_data.xlsx. Run from the week10 folder: python _build/make_data.py
The EBA files (about 240 MB) are downloaded once to two temporary folders."""
import json
import os
import sys
import tempfile
import urllib.request

import numpy as np
import openpyxl
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

SEED = 20260110
RETRIEVED = "27 December 2026"
ST = "https://www.eba.europa.eu/assets/st25/full_database/763451/"
TE = "https://www.eba.europa.eu/assets/TE2025/Full_database/883401/"
ST_CACHE = os.environ.get("ST_CACHE", os.path.join(tempfile.gettempdir(), "eba_st25"))
TE_CACHE = os.environ.get("EBA_CACHE", os.path.join(tempfile.gettempdir(), "eba2025"))
ISSUERS = {"FR": 9, "IT": 15, "ES": 28, "DE": 10, "BE": 2, "NL": 21, "AT": 1, "FI": 8, "PT": 24, "GR": 11}  # EBA country codes
NEW_LEI = {"5299009N55YRQC69CN08": "213800DBQIB6VBNU5C64"}      # Alpha Bank after its merger with the holding company


def eba_file(base, cache, name):
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, name)
    if not os.path.exists(path):
        request = urllib.request.Request(base + name, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=600) as r, open(path, "wb") as f:
            f.write(r.read())
    return path


def simulate_system(n=8, k=4):
    """Simulated banks (EUR billion): capital, risk-weighted assets, portfolios and interbank liabilities."""
    rng = np.random.default_rng(SEED)
    A = np.exp(rng.normal(np.log(300), 0.6, n)).round()
    d = pd.DataFrame({"bank": np.arange(1, n + 1), "CET1": (A / rng.uniform(14, 24, n)).round(1), "RWA": (A * rng.uniform(0.30, 0.50, n)).round(), "A": A})
    w = rng.dirichlet(1.2 * np.ones(k), n).round(3)
    w[:, -1] = (1 - w[:, :-1].sum(axis=1)).round(3)
    for j in range(k):
        d[f"w_{j + 1}"] = w[:, j]
    L = (rng.random((n, n)) < 0.45) * rng.lognormal(np.log(5), 0.6, (n, n))
    np.fill_diagonal(L, 0)
    for j in range(n):
        d[f"L_{j + 1}"] = L[:, j].round(1)
    extra = pd.DataFrame([{"bank": "psi_k", "w_1": 0.000012, "w_2": 0.000024, "w_3": 0.00004, "w_4": 0.000064}, {"bank": "s_k", "w_1": 0.004, "w_2": 0.016, "w_3": 0.04, "w_4": 0.024}])
    return pd.concat([d, extra], ignore_index=True)


def eurostat(dataset, query):
    url = f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{dataset}?format=JSON&{query}"
    j = json.load(urllib.request.urlopen(url, timeout=60))
    label = {v: k for k, v in j["dimension"]["time"]["category"]["index"].items()}
    assert np.prod(j["size"]) == len(label)
    return pd.Series({label[int(i)]: v for i, v in j["value"].items()}, dtype=float)


def macro_factors():
    """Four risk factors for France, quarterly."""
    une = eurostat("une_rt_q", "geo=FR&unit=PC_ACT&s_adj=SA&sex=T&age=Y15-74")
    rate = {c: eurostat("irt_lt_mcby_q", f"geo={c}&int_rt=MCBY") for c in ("FR", "DE")}
    d = pd.DataFrame({"gdp": eurostat("namq_10_gdp", "geo=FR&unit=CLV_PCH_SM&s_adj=SCA&na_item=B1GQ"), "unemployment": une - une.shift(4),
                      "house_prices": eurostat("prc_hpi_q", "geo=FR&unit=RCH_A&purchase=TOTAL"), "spread": (rate["FR"] - rate["DE"]).round(2)})
    d = d.sort_index().loc["2006-Q1":].dropna()
    return d.round(2).rename_axis("quarter").reset_index()


def stress_test():
    """Bank-level results, sovereign exposures and interbank totals."""
    d = pd.read_csv(eba_file(ST, ST_CACHE, "TRA_OTH.csv"), encoding="utf-8-sig")
    pick = lambda item, period, scenario: d[(d.Item == item) & (d.Period == period) & (d.Scenario == scenario)].set_index("LEI_Code")["Amount"]
    names = d.drop_duplicates("LEI_Code").set_index("LEI_Code")
    out = pd.DataFrame({"bank": names["Bank_name"].str.strip(), "country": names["Country_code"], "cet1_2024": pick(2531006, 202412, 11), "rwa_2024": pick(2531007, 202412, 11)})
    for y in (2025, 2026, 2027):
        out[f"cet1_adv_{y}"], out[f"rwa_adv_{y}"] = pick(2531006, y * 100 + 12, 3), pick(2531007, y * 100 + 12, 3)
    out["req_tscr"], out["req_ocr"] = 100 * pick(2537087, 202712, 3), 100 * pick(2537089, 202712, 3)
    out["leverage_exposure"] = pick(2531011, 202412, 1)
    key = out.index.to_series().replace(NEW_LEI)
    other = pd.read_csv(eba_file(TE, TE_CACHE, "tr_oth.csv"), encoding="latin-1", low_memory=False)
    other = other[other.Period == 202506]
    credit = pd.concat(c[(c.Period == 202506) & (c.Item == 2520605) & (c.Exposure == 201) & (c.Status == 0) & (c.Perf_Status == 0) & (c.Country == 0)]
                       for c in pd.read_csv(eba_file(TE, TE_CACHE, "tr_cre.csv"), encoding="latin-1", low_memory=False, chunksize=500_000))
    owed = other[(other.Item == 2521215) & (other.Exposure == 201) & (other.Financial_instruments == 30)]
    out["interbank_assets"] = key.map(credit.set_index("LEI_Code")["Amount"])
    out["interbank_liabilities"] = key.map(owed.set_index("LEI_Code")["Amount"])
    sov = pd.read_csv(eba_file(TE, TE_CACHE, "tr_sov.csv"), encoding="latin-1", low_memory=False)
    sov = sov[(sov.Period == 202506) & (sov.Item == 2520811) & sov.Maturity.isin([3, 4, 5, 6, 7])]
    hold = sov.pivot_table(index="LEI_Code", columns="Country", values="Amount", aggfunc="sum").reindex(columns=list(ISSUERS.values()))
    present = key.isin(set(other.LEI_Code))
    for iso, code in ISSUERS.items():
        out[iso] = key.map(hold[code]).where(~present, key.map(hold[code]).fillna(0))
    for c in ("interbank_assets", "interbank_liabilities"):
        out[c] = out[c].where(~present, out[c].fillna(0))
    rest = other[(other.Item == 2521215) & (other.Exposure == 201) & (other.Financial_instruments == 30) & ~other.LEI_Code.isin(set(key))]
    rest = pd.DataFrame({"entries": [len(rest)], "interbank_liabilities": [rest["Amount"].sum()]})
    print("Banks without transparency data:", out.loc[~present, "bank"].tolist())
    return out.rename_axis("lei").reset_index().sort_values("rwa_2024", ascending=False, ignore_index=True), rest


system, factors = simulate_system(), macro_factors()
case, rest = stress_test()
var = [("P3_system", "bank", "Bank identifier (fictitious); the last two rows contain price impacts and shocks", "index"), ("P3_system", "CET1", "Common Equity Tier 1 capital", "EUR billion"),
       ("P3_system", "RWA", "Risk-weighted assets", "EUR billion"), ("P3_system", "A", "Total marketable assets", "EUR billion")]
var += [("P3_system", f"w_{j}", f"Portfolio weight of asset {j}; row psi_k: price impact per EUR billion sold; row s_k: proportional loss", "share; 1/EUR billion; share") for j in range(1, 5)]
var += [("P3_system", f"L_{j}", f"Liability of the bank in the row to bank {j}", "EUR billion") for j in range(1, 9)]
var += [("P4_factors", "quarter", "Quarter", "label"), ("P4_factors", "gdp", "Real GDP of France, change over four quarters (Eurostat namq_10_gdp)", "percent"),
        ("P4_factors", "unemployment", "Unemployment rate of France, change over four quarters (Eurostat une_rt_q)", "percentage points"),
        ("P4_factors", "house_prices", "House prices in France, change over four quarters (Eurostat prc_hpi_q)", "percent"),
        ("P4_factors", "spread", "Ten-year government bond yield, France minus Germany (Eurostat irt_lt_mcby_q)", "percentage points")]
var += [("Case", "lei", "Legal entity identifier in the stress test", "text"), ("Case", "bank", "Bank name", "text"), ("Case", "country", "Country of the bank", "ISO code"),
        ("Case", "cet1_2024", "CET1 capital, end of 2024, restated, transitional (EBA item 2531006)", "EUR million"), ("Case", "rwa_2024", "Risk exposure amount, end of 2024, restated, transitional (item 2531007)", "EUR million")]
for y in (2025, 2026, 2027):
    var += [("Case", f"cet1_adv_{y}", f"CET1 capital, end of {y}, adverse scenario", "EUR million"), ("Case", f"rwa_adv_{y}", f"Risk exposure amount, end of {y}, adverse scenario", "EUR million")]
var += [("Case", "req_tscr", "Total SREP capital requirement, CET1 part (item 2537087)", "percent of RWA"), ("Case", "req_ocr", "Overall capital requirement including buffers, CET1 part, 2027 (item 2537089)", "percent of RWA"),
        ("Case", "leverage_exposure", "Total leverage ratio exposure, end of 2024 (item 2531011)", "EUR million"),
        ("Case", "interbank_assets", "Loans and advances to credit institutions, 30 June 2025 (transparency item 2520605)", "EUR million"), ("Case", "interbank_liabilities", "Deposits from credit institutions, 30 June 2025 (item 2521215)", "EUR million")]
var += [("Case", c, f"Exposure to general government of {c}, residual maturity of one year or more, 30 June 2025 (item 2520811)", "EUR million") for c in ISSUERS]
var += [("Case_other", "entries", "Number of other reporting entries in the transparency data", "count"), ("Case_other", "interbank_liabilities", "Sum of their deposits from credit institutions, 30 June 2025 (item 2521215)", "EUR million")]
write_workbook("week10_data.xlsx", sheets={"P3_system": system, "P4_factors": factors, "Case": case, "Case_other": rest},
    readme={"title": "Week 10 data: stress testing and synthesis",
            "source": "P3_system: Simulated. P4_factors: real data, Eurostat. Case: real data, European Banking Authority: bank-level results of the 2025 EU-wide stress test "
                      f"(capital, risk exposure, requirements) and transparency exercise 2025 (sovereign and interbank positions, 30 June 2025). Retrieved on {RETRIEVED}.",
            "seed": f"{SEED} (sheet P3_system only)",
            "notes": "The stress test is a hypothetical scenario and not a forecast. Erste Group Bank is not part of the transparency data, so its sovereign and interbank positions are empty. "
                     "The two exercises have different reference dates (31 December 2024 and 30 June 2025).", "variables": var}, decimals=3)
book = openpyxl.load_workbook("week10_data.xlsx")               # price impacts need more decimals than the other values
for cell in book["P3_system"][10][4:8]:
    cell.number_format = "0.000000"
assert book["P3_system"][10][0].value == "psi_k"
book.save("week10_data.xlsx")
print(rest); print(factors.describe().round(2), len(factors), factors.iloc[[0, -1]]); print(case.head(3).T); print(case.isna().sum()[lambda s: s > 0])
