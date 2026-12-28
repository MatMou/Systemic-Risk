"""Build week04_data.xlsx. Run from the week04 folder: python _build/make_data.py
The EBA files (about 110 MB) are downloaded once to a temporary folder."""
import json
import os
import sys
import tempfile
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

SEED = 20260104
EBA = "https://www.eba.europa.eu/assets/TE2025/Full_database/883401/"
CACHE = os.environ.get("EBA_CACHE", os.path.join(tempfile.gettempdir(), "eba2025"))
ISSUERS = {"FR": 9, "IT": 15, "ES": 28, "DE": 10, "BE": 2, "NL": 21, "AT": 1, "FI": 8, "PT": 24, "GR": 11}  # EBA country codes
PERIOD, N_BANKS = 202506, 40


def eba_file(name):
    """Path of an EBA file, downloaded if needed."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        urllib.request.urlretrieve(EBA + name, path)
    return path


def simulate_system(n=10, k=5):
    """Simulated banks (EUR billion), weights, price impacts and shocks."""
    rng = np.random.default_rng(SEED)
    assets = np.exp(rng.normal(np.log(300), 0.7, n)).round()
    d = pd.DataFrame({"bank": np.arange(1, n + 1), "A": assets, "E": (assets / rng.uniform(12, 28, n)).round(1)})
    w = rng.dirichlet(np.ones(k), n).round(3)
    w[:, -1] = (1 - w[:, :-1].sum(axis=1)).round(3)
    for j in range(k):
        d[f"w_{j + 1}"] = w[:, j]
    row = {"bank": "psi_k", **{f"w_{j + 1}": v for j, v in enumerate([0.00002, 0.00004, 0.00006, 0.00010, 0.00015])}}
    shock = {"bank": "s_k", **{f"w_{j + 1}": v for j, v in enumerate([0.0, 0.0, 0.0, 0.02, 0.0])}}
    return pd.concat([d, pd.DataFrame([row, shock])], ignore_index=True)


def eba_case(maturities):
    """Direct sovereign exposures in the given maturity buckets, with Tier 1 capital and leverage exposure."""
    other = pd.read_csv(eba_file("tr_oth.csv"), encoding="latin-1", low_memory=False)
    names = pd.read_excel(eba_file("TR_Metadata.xlsx"), sheet_name="List of Institutions", header=1)[["Country", "LEI_Code", "Name"]]
    lev = other[(other.Period == PERIOD) & other.Item.isin([2520901, 2520903])].pivot(index="LEI_Code", columns="Item", values="Amount")
    lev = lev.rename(columns={2520901: "tier1", 2520903: "leverage_exposure"}).reset_index().merge(names, on="LEI_Code")  # drops the aggregate of small banks
    lev = lev.nlargest(N_BANKS, "leverage_exposure")
    sov = pd.read_csv(eba_file("tr_sov.csv"), encoding="latin-1", low_memory=False)
    sov = sov[(sov.Period == PERIOD) & (sov.Item == 2520811) & sov.Maturity.isin(maturities)]  # carrying amount net of short positions
    hold = sov.pivot_table(index="LEI_Code", columns="Country", values="Amount", aggfunc="sum")[list(ISSUERS.values())].fillna(0)
    hold.columns = list(ISSUERS)
    d = lev.merge(hold, left_on="LEI_Code", right_index=True)
    d["Name"] = d["Name"].str.strip().str.replace(r"(?<=\.)\d$", "", regex=True)  # drop footnote marks
    d = d.rename(columns={"LEI_Code": "lei", "Name": "bank", "Country": "country"})
    return d[["lei", "bank", "country", "tier1", "leverage_exposure", *ISSUERS]].reset_index(drop=True)


def government_debt():
    """General government gross debt, 2025Q2, EUR million (Eurostat)."""
    geo = {k: ("EL" if k == "GR" else k) for k in ISSUERS}
    url = ("https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/gov_10q_ggdebt?format=JSON&na_item=GD"
           "&sector=S13&unit=MIO_EUR&time=2025-Q2&" + "&".join(f"geo={g}" for g in geo.values()))
    j = json.load(urllib.request.urlopen(url, timeout=60))
    index = j["dimension"]["geo"]["category"]["index"]
    return pd.DataFrame({"issuer": list(geo), "debt": [j["value"][str(index[g])] for g in geo.values()]})


case, case_all, debt = eba_case([3, 4, 5, 6, 7]), eba_case([8]), government_debt()  # buckets 3 to 7: one year and more; 8: total
country = dict(FR="France", IT="Italy", ES="Spain", DE="Germany", BE="Belgium", NL="Netherlands", AT="Austria", FI="Finland", PT="Portugal", GR="Greece")
variables = [("P4_system", "bank", "Bank identifier (fictitious); the last two rows contain price impacts and shocks", "index"),
             ("P4_system", "A", "Total assets", "EUR billion"), ("P4_system", "E", "Equity", "EUR billion")]
variables += [("P4_system", f"w_{j}", f"Portfolio weight of asset {j}; row psi_k: price impact per EUR billion sold; row s_k: proportional loss", "share; 1/EUR billion; share") for j in range(1, 6)]
variables += [("Case", "lei", "Legal entity identifier", "text"), ("Case", "bank", "Bank name", "text"), ("Case", "country", "Country of the bank", "ISO code"),
              ("Case", "tier1", "Tier 1 capital (transitional), EBA item 2520901", "EUR million"),
              ("Case", "leverage_exposure", "Total leverage ratio exposure, EBA item 2520903", "EUR million")]
variables += [("Case", k, f"Direct exposure (securities and loans) to general government of {country[k]}, carrying amount net of short positions, residual maturity of one year or more, EBA item 2520811", "EUR million") for k in ISSUERS]
variables += [("Case_all", v, t.replace("residual maturity of one year or more", "all maturities"), u) for sheet, v, t, u in variables if sheet == "Case"]
variables += [("Case_debt", "issuer", "Issuer", "ISO code"), ("Case_debt", "debt", "General government consolidated gross debt, 2025Q2", "EUR million")]
write_workbook("week04_data.xlsx", sheets={"P4_system": simulate_system(), "Case": case, "Case_all": case_all, "Case_debt": debt},
    readme={"title": "Week 4 data: fire sales and liquidity spirals",
            "source": "P4_system: Simulated (log-normal assets, uniform leverage between 12 and 28, Dirichlet weights; chosen price impacts and shock). "
                      "Case: real data, European Banking Authority, EU-wide transparency exercise 2025, reference date 30 June 2025. "
                      "Case_debt: real data, Eurostat, gov_10q_ggdebt. Retrieved on 26 December 2026.",
            "seed": f"{SEED} (sheet P4_system only)",
            "notes": "Case contains the 40 banks with the largest leverage exposure; the EBA aggregate of small banks is excluded. "
                     "Exposures below one year are excluded from Case because their price hardly reacts to yields.",
            "variables": variables}, decimals=3)
print(simulate_system().to_string())
print(case.drop(columns="lei").head(12).to_string()); print(case.shape, case[list(ISSUERS)].sum() / 1000, (case[list(ISSUERS)] < 0).sum().sum())
