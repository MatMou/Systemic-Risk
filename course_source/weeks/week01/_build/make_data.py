"""Build week01_data.xlsx. Run from the week01 folder: python _build/make_data.py"""
import io
import os
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

SEED = 20260126
BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
RETRIEVED = "26 December 2026"


def read_french(zip_name, header_text):
    """Download one French file and return its first daily table."""
    raw = urllib.request.urlopen(BASE + zip_name, timeout=60).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith(header_text))
    stop = next(i for i in range(start + 1, len(lines)) if not lines[i].strip())
    table = pd.read_csv(io.StringIO("\n".join(lines[start:stop])), index_col=0)
    table.columns = table.columns.str.strip()
    table.index = pd.to_datetime(table.index.astype(str), format="%Y%m%d")
    return table


def simulate_factors(rows=1000, banks=20):
    """Independent standard normal draws of the factor and of the bank noise."""
    rng = np.random.default_rng(SEED)
    data = pd.DataFrame(rng.standard_normal((rows, banks + 1)).round(6),
                        columns=["F"] + [f"eps_{i}" for i in range(1, banks + 1)])
    data.insert(0, "date_id", np.arange(1, rows + 1))
    return data


industries = read_french("49_Industry_Portfolios_daily_CSV.zip", ",Agric")
factors = read_french("F-F_Research_Data_Factors_daily_CSV.zip", ",Mkt-RF")
names = ["Banks", "Insur", "RlEst", "Fin"]
case = industries.loc["2000":"2025", names].copy()
case["Mkt"] = (factors["Mkt-RF"] + factors["RF"]).reindex(case.index).round(2)
assert not case.isna().any().any() and (case > -99).all().all()
case.index.name = "date"
case = case.reset_index()
tails = case.loc[case["date"].dt.year.isin([2007, 2008]), ["date", "Banks", "Insur"]]

labels = {"Banks": "Banking", "Insur": "Insurance", "RlEst": "Real estate",
          "Fin": "Trading (securities firms, funds and other financial firms)"}
variables = [("P4_factor", "date_id", "Number of the simulated scenario", "index"),
             ("P4_factor", "F", "Simulated common factor", "std. dev.")]
variables += [("P4_factor", f"eps_{i}", f"Simulated idiosyncratic component of bank {i}", "std. dev.")
              for i in range(1, 21)]
variables += [("P5_tails", "date", "Trading day", "date")]
variables += [("P5_tails", n, f"Daily value-weighted return, {labels[n]}", "percent") for n in names[:2]]
variables += [("Case", "date", "Trading day", "date")]
variables += [("Case", n, f"Daily value-weighted return, {labels[n]}", "percent") for n in names]
variables += [("Case", "Mkt", "Daily value-weighted return of the US market (Mkt-RF plus RF)", "percent")]

write_workbook("week01_data.xlsx",
    sheets={"P4_factor": simulate_factors(), "P5_tails": tails, "Case": case},
    readme={"title": "Week 1 data: leverage, common shocks and externalities",
            "source": "P4_factor: Simulated, independent standard normal draws. "
                      "P5_tails and Case: real data from the Kenneth R. French Data Library "
                      "(49 Industry Portfolios, daily, value-weighted; Fama/French 3 Factors, daily), "
                      f"built on the 202610 CRSP database, retrieved on {RETRIEVED}. "
                      "Copyright Eugene F. Fama and Kenneth R. French.",
            "seed": f"{SEED} (sheet P4_factor only)",
            "notes": "The planned seed 20260101 was replaced once, because it gave an unusually high default frequency (about 1 draw in 400). P5_tails covers 2007 and 2008. Case covers 2000 to 2025. Returns are in percent: 1.50 means 1.50%.",
            "variables": variables}, decimals=2)
print(len(case), len(tails), case["date"].min(), case["date"].max())
