"""Build week06_data.xlsx. Run from the week06 folder: python _build/make_data.py
The network of sheet P4_network is that of week 5 (same generator and seed)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

SEED_NETWORK, SEED_CASE = 20260105, 20260106


def simulate_network(n=12, core=3):
    """Core and periphery network of week 5: equity and bilateral liabilities (EUR billion)."""
    rng = np.random.default_rng(SEED_NETWORK)
    is_core = np.arange(n) < core
    prob = np.where(is_core[:, None] & is_core[None, :], 1.0, np.where(is_core[:, None] | is_core[None, :], 0.55, 0.05))
    size = np.where(is_core[:, None] & is_core[None, :], 14.0, 6.0)
    L = (rng.random((n, n)) < prob) * np.exp(rng.normal(np.log(size), 0.5))
    np.fill_diagonal(L, 0)
    L = L.round(1)
    outside = np.where(is_core, rng.uniform(120, 200, n), rng.uniform(25, 60, n)).round(1)
    equity = ((L.sum(axis=1) + outside) * rng.uniform(0.04, 0.08, n)).round(1)
    d = pd.DataFrame({"bank": np.arange(1, n + 1), "E": equity})
    for j in range(n):
        d[f"L_{j + 1}"] = L[:, j]
    return d


def design():
    """Full factorial design: 20 values of connectivity and 3 capital ratios."""
    rows = [(z, k) for k in (0.03, 0.04, 0.05) for z in np.arange(0.5, 10.01, 0.5)]
    d = pd.DataFrame(rows, columns=["z", "k"])
    d.insert(0, "scenario", np.arange(1, len(d) + 1))
    return d.assign(N=1000, a_ib=0.20, recovery=0.0, failures=1, replications=1000, seed=SEED_CASE)[
        ["scenario", "N", "z", "k", "a_ib", "recovery", "failures", "replications", "seed"]]


network = simulate_network()
old = os.path.join("..", "week05", "week05_data.xlsx")
if os.path.exists(old):  # consistency with week 5
    w5 = pd.read_excel(old, sheet_name="P3_network")
    cols = [f"L_{j}" for j in range(1, 13)]
    assert np.allclose(w5[cols], network[cols])
    assert np.allclose(w5["e"] + w5[cols].sum().to_numpy() - w5[cols].sum(axis=1) - w5["outside_debt"], network["E"])
variables = [("P4_network", "bank", "Bank identifier (fictitious)", "index"), ("P4_network", "E", "Equity if everyone pays", "EUR billion")]
variables += [("P4_network", f"L_{j}", f"Liability of the bank in the row to bank {j}", "EUR billion") for j in range(1, 13)]
variables += [("Case", "scenario", "Number of the scenario", "index"), ("Case", "N", "Number of banks", "count"), ("Case", "z", "Average number of debtors (and of creditors) per bank", "count"),
              ("Case", "k", "Capital ratio of each bank", "ratio"), ("Case", "a_ib", "Interbank assets as a share of total assets", "ratio"), ("Case", "recovery", "Recovery rate on claims on defaulted banks", "ratio"),
              ("Case", "failures", "Number of banks that fail at the start", "count"), ("Case", "replications", "Number of simulated networks", "count"), ("Case", "seed", "Seed of the random number generator", "integer")]
write_workbook("week06_data.xlsx", sheets={"P4_network": network, "Case": design()},
    readme={"title": "Week 6 data: network structure and the limits of diversification",
            "source": "P4_network: Simulated, the core and periphery network of week 5. Case: Simulated experiment; the sheet contains the design, not results.",
            "seed": f"{SEED_NETWORK} (P4_network), {SEED_CASE} (Case)", "notes": "All data of the week are simulated.", "variables": variables}, decimals=2)
