"""Build week05_data.xlsx. Run from the week05 folder: python _build/make_data.py
The EBA files (about 140 MB) are downloaded once to a temporary folder."""
import os
import sys
import tempfile
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

SEED = 20260105
EBA = "https://www.eba.europa.eu/assets/TE2025/Full_database/883401/"
CACHE = os.environ.get("EBA_CACHE", os.path.join(tempfile.gettempdir(), "eba2025"))
PERIOD, N_BANKS = 202506, 20


def eba_file(name):
    """Path of an EBA file, downloaded if needed."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, name)
    if not os.path.exists(path):
        urllib.request.urlretrieve(EBA + name, path)
    return path


def simulate_network(n=12, core=3):
    """Core and periphery network: liabilities, outside debt and external assets (EUR billion)."""
    rng = np.random.default_rng(SEED)
    is_core = np.arange(n) < core
    prob = np.where(is_core[:, None] & is_core[None, :], 1.0, np.where(is_core[:, None] | is_core[None, :], 0.55, 0.05))
    size = np.where(is_core[:, None] & is_core[None, :], 14.0, 6.0)
    L = (rng.random((n, n)) < prob) * np.exp(rng.normal(np.log(size), 0.5))
    np.fill_diagonal(L, 0)
    L = L.round(1)
    outside = np.where(is_core, rng.uniform(120, 200, n), rng.uniform(25, 60, n)).round(1)
    debt = L.sum(axis=1) + outside
    equity = (debt * rng.uniform(0.04, 0.08, n)).round(1)
    e = (debt + equity - L.sum(axis=0)).round(1)
    d = pd.DataFrame({"bank": np.arange(1, n + 1), "e": e})
    for j in range(n):
        d[f"L_{j + 1}"] = L[:, j]
    d["outside_debt"] = outside
    assert (e > 0).all()
    return d


def eba_case():
    """Capital, assets and interbank totals of the 20 largest banks, and the sum over all other banks."""
    other = pd.read_csv(eba_file("tr_oth.csv"), encoding="latin-1", low_memory=False)
    other = other[other.Period == PERIOD]
    names = pd.read_excel(eba_file("TR_Metadata.xlsx"), sheet_name="List of Institutions", header=1).set_index("LEI_Code")
    credit = pd.concat(c[(c.Period == PERIOD) & (c.Item == 2520605) & (c.Exposure == 201) & (c.Status == 0) & (c.Perf_Status == 0) & (c.Country == 0)]
                       for c in pd.read_csv(eba_file("tr_cre.csv"), encoding="latin-1", low_memory=False, chunksize=500_000))
    pick = lambda q: other[q].set_index("LEI_Code")["Amount"]
    d = pd.DataFrame({"country": names["Country"], "bank": names["Name"].str.strip().str.replace(r"(?<=\.)\d$", "", regex=True),
                      "tier1": pick(other.Item == 2520901), "total_assets": pick(other.Item == 2521010),
                      "interbank_assets": credit.set_index("LEI_Code")["Amount"],
                      "interbank_liabilities": pick((other.Item == 2521215) & (other.Exposure == 201) & (other.Financial_instruments == 30))})
    d = d.dropna(subset=["total_assets"]).sort_values("total_assets", ascending=False)
    top = d[d["bank"].notna()].head(N_BANKS)
    rest = d.drop(top.index)
    top = top.rename_axis("lei").reset_index()[["lei", "bank", "country", "tier1", "total_assets", "interbank_assets", "interbank_liabilities"]]
    row = {"lei": "OTHER", "bank": f"Other EBA reporting entries ({len(rest)})", "country": "--",
           **{c: rest[c].sum() for c in ["tier1", "total_assets", "interbank_assets", "interbank_liabilities"]}}
    return pd.concat([top, pd.DataFrame([row])], ignore_index=True)


network, case = simulate_network(), eba_case()
variables = [("P3_network", "bank", "Bank identifier (fictitious); banks 1 to 3 form the core", "index"), ("P3_network", "e", "External assets", "EUR billion")]
variables += [("P3_network", f"L_{j}", f"Liability of the bank in the row to bank {j}", "EUR billion") for j in range(1, 13)]
variables += [("P3_network", "outside_debt", "Liability to creditors outside the network", "EUR billion"),
              ("Case", "lei", "Legal entity identifier", "text"), ("Case", "bank", "Bank name", "text"), ("Case", "country", "Country of the bank", "ISO code"),
              ("Case", "tier1", "Tier 1 capital (transitional), EBA item 2520901", "EUR million"), ("Case", "total_assets", "Total assets, EBA item 2521010", "EUR million"),
              ("Case", "interbank_assets", "Loans and advances to credit institutions, gross carrying amount, EBA item 2520605", "EUR million"),
              ("Case", "interbank_liabilities", "Deposits from credit institutions, EBA item 2521215", "EUR million")]
write_workbook("week05_data.xlsx", sheets={"P3_network": network, "Case": case},
    readme={"title": "Week 5 data: interbank networks and clearing payments",
            "source": "P3_network: Simulated core and periphery network with log-normal exposures. Case: real data, European Banking Authority, "
                      "EU-wide transparency exercise 2025, reference date 30 June 2025, retrieved on 26 December 2026.",
            "seed": f"{SEED} (sheet P3_network only)",
            "notes": "The Case sheet contains totals only. Bilateral exposures are not public; the study case reconstructs them. "
                     "The last row of Case sums all other entries of the EBA file, including its aggregate of small banks.",
            "variables": variables}, decimals=1)
print(network.to_string()); print(case.tail(3).to_string())
