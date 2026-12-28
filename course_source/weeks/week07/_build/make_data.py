"""Build week07_data.xlsx. Run from the week07 folder: python _build/make_data.py
Daily returns come from sheet Case of week01_data.xlsx (Kenneth R. French Data Library)."""
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

SEED = 20260107
RETRIEVED = "27 December 2026"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}&cosd=1999-12-01&coed=2025-12-31"
# The VIX (Cboe) and the Baa spread (Moody's) are copyrighted: the notebook downloads them from FRED.
SERIES = {"term_spread": "T10Y3M"}
NAMES = ["Banks", "Insur", "RlEst", "Fin", "Mkt"]
CACHE = os.environ.get("FRED_CACHE", "_cache")


def simulate_returns(rows=1000, nu=4, rho=0.6, sd=(2.0, 1.2), mean=(0.05, 0.03)):
    """Bivariate Student returns in percent with given means, standard deviations and correlation."""
    rng = np.random.default_rng(SEED)
    e = rng.standard_normal((rows, 2))
    e[:, 1] = rho * e[:, 0] + np.sqrt(1 - rho**2) * e[:, 1]
    common = np.sqrt((nu - 2) / rng.chisquare(nu, rows))     # unit variance after scaling
    r = np.array(mean) + np.array(sd) * e * common[:, None]
    return pd.DataFrame({"t": np.arange(1, rows + 1), "r_i": r[:, 0].round(2), "r_m": r[:, 1].round(2)})


def read_fred(code):
    """Daily series from FRED, stored locally after the first download."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, code + ".csv")
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(urllib.request.urlopen(FRED.format(code), timeout=60).read())
    s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").dropna()


daily = pd.read_excel(os.path.join("..", "week01", "week01_data.xlsx"), sheet_name="Case", parse_dates=["date"]).set_index("date")[NAMES]
grouped = (1 + daily / 100).resample("W-FRI")
weekly = (100 * (grouped.prod() - 1)).round(4)
days = daily["Mkt"].resample("W-FRI").count()
weekly = weekly[(days >= 2) & (weekly.index <= daily.index.max())]   # drop one-day weeks and the incomplete last week
for name, code in SERIES.items():
    s = read_fred(code)
    previous = weekly.index - pd.Timedelta(days=7)
    weekly[name] = s.reindex(s.index.union(previous)).ffill().reindex(previous).to_numpy()
assert not weekly.isna().any().any()
weekly.index.name = "week"
case = weekly.reset_index()
returns = simulate_returns()

labels = {"Banks": "Banking", "Insur": "Insurance", "RlEst": "Real estate", "Fin": "Trading (securities firms, funds and other financial firms)", "Mkt": "US market"}
variables = [("P3_returns", "t", "Number of the day", "index"), ("P3_returns", "r_i", "Simulated return of a fictitious institution", "percent"), ("P3_returns", "r_m", "Simulated return of the system", "percent"),
             ("Case", "week", "Friday that ends the week", "date")]
variables += [("Case", n, f"Weekly value-weighted return, {labels[n]}, compounded from daily returns", "percent") for n in NAMES]
variables += [("Case", "term_spread", "Ten-year minus three-month Treasury yield, last value of the previous week", "percentage points")]
write_workbook("week07_data.xlsx", sheets={"P3_returns": returns, "Case": case},
    readme={"title": "Week 7 data: tail risk and CoVaR",
            "source": "P3_returns: Simulated, bivariate Student distribution with 4 degrees of freedom and correlation 0.6. "
                      "Case, returns: real data from the Kenneth R. French Data Library (49 Industry Portfolios and Fama/French 3 Factors, daily), as in week 1; copyright Eugene F. Fama and Kenneth R. French. "
                      f"Case, state variables: real data from FRED, Federal Reserve Bank of St. Louis, series T10Y3M, retrieved on {RETRIEVED}.",
            "seed": f"{SEED} (sheet P3_returns only)",
            "notes": "Weeks with a single trading day are dropped (one case, September 2001). State variables are lagged by one week. Returns are in percent: 1.50 means 1.50%. The VIX (VIXCLS) and the Baa credit spread (BAA10Y) are copyrighted and are not part of this public file. The notebook downloads them from FRED.",
            "variables": variables}, decimals=2)
print('dropped', list(days[(days < 2)].index.strftime('%Y-%m-%d')))
print(len(case), case["week"].min(), case["week"].max(), returns.iloc[:, 1:].corr().iloc[0, 1].round(3), returns.std().round(2).to_dict())
