"""Build week08_data.xlsx. Run from the week08 folder: python _build/make_data.py
The market return is real (sheet Case of week01_data.xlsx, Kenneth R. French Data Library). The eight banks are fictitious."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from excel_tools import write_workbook

SEED_P4, SEED_CASE = 20260108, 20260118
# bank: initial book liabilities, initial market value (USD billion), beta, idiosyncratic volatility (percent per day), yearly growth of liabilities
BANKS = {"A": (2000, 240, 1.25, 1.0, 0.06), "B": (1650, 200, 1.00, 0.9, 0.05), "C": (1000, 65, 1.45, 1.3, 0.12), "D": (600, 38, 1.60, 1.5, 0.14),
         "E": (450, 100, 0.90, 0.9, 0.05), "F": (180, 45, 1.10, 1.2, 0.06), "G": (120, 25, 1.35, 2.2, 0.08), "H": (60, 16, 0.70, 1.0, 0.04)}


def simulate_pair(rows=1500):
    """Institution and system returns from GJR-GARCH variances and a DCC correlation."""
    rng = np.random.default_rng(SEED_P4)
    c = np.array([[0.05, 0.03, 0.10, 0.90], [0.02, 0.01, 0.12, 0.91]])     # c0, c1, c2, c3 for i and m
    d1, d2, bar = 0.04, 0.94, 0.6
    var = c[:, 0] / (1 - c[:, 1] - c[:, 2] / 2 - c[:, 3])
    Qbar = np.array([[1, bar], [bar, 1]])
    Q, out = Qbar.copy(), np.empty((rows, 2))
    for t in range(rows):
        rho = Q[0, 1] / np.sqrt(Q[0, 0] * Q[1, 1])
        e = rng.standard_normal(2)
        eps = np.array([rho * e[1] + np.sqrt(1 - rho**2) * e[0], e[1]])
        out[t] = np.sqrt(var) * eps
        var = c[:, 0] + (c[:, 1] + c[:, 2] * (out[t] < 0)) * out[t]**2 + c[:, 3] * var
        Q = (1 - d1 - d2) * Qbar + d1 * np.outer(eps, eps) + d2 * Q
    return pd.DataFrame({"t": np.arange(1, rows + 1), "r_i": out[:, 0].round(3), "r_m": out[:, 1].round(3)})


def simulate_banks(market):
    """Price returns, market values and quarterly book liabilities of eight fictitious banks, given the real market return."""
    rng = np.random.default_rng(SEED_CASE)
    vol = market.rolling(60, min_periods=20).std().bfill()
    stress = (vol / vol[:"2006"].mean()).clip(1, 2.5)
    multiplier = 1 + 0.3 * (stress - 1)                                  # betas rise by up to 45% in volatile markets
    quarter = market.index.to_period("Q")
    k = (quarter - quarter[0]).map(lambda x: x.n).to_numpy()
    frames = []
    for name, (D0, V0, beta, sd, growth) in BANKS.items():
        u, h = np.empty(len(market)), 1.0
        for t, e in enumerate(rng.standard_normal(len(market))):
            u[t] = np.sqrt(h) * e
            h = 0.03 + (0.03 + 0.06 * (u[t] < 0)) * u[t]**2 + 0.91 * h
        r = (beta * multiplier * market + sd * u * np.sqrt(stress)).clip(lower=-60)
        V = V0 * (1 + r / 100).cumprod()
        path = D0 * (1 + growth) ** (np.minimum(k, 14) / 4)              # growth stops after the second quarter of 2008
        frames.append(pd.DataFrame({"date": market.index, "bank": name, "price_return": r.round(3).to_numpy(), "market_cap": V.round(3).to_numpy(), "book_liabilities": path.round(1), "r_m": market.to_numpy()}))
    return pd.concat(frames, ignore_index=True)


daily = pd.read_excel(os.path.join("..", "week01", "week01_data.xlsx"), sheet_name="Case", parse_dates=["date"]).set_index("date")
market = daily.loc["2005":"2010", "Mkt"]
case, pair = simulate_banks(market), simulate_pair()
variables = [("P4_returns", "t", "Number of the day", "index"), ("P4_returns", "r_i", "Simulated return of a fictitious institution", "percent"), ("P4_returns", "r_m", "Simulated return of the system", "percent"),
             ("Case", "date", "Trading day", "date"), ("Case", "bank", "Fictitious bank, A to H", "label"), ("Case", "price_return", "Simulated daily return of the share price", "percent"),
             ("Case", "market_cap", "Simulated market value of equity", "USD billion"), ("Case", "book_liabilities", "Simulated book value of liabilities, updated every quarter", "USD billion"),
             ("Case", "r_m", "Real daily return of the US market (Mkt-RF plus RF)", "percent")]
write_workbook("week08_data.xlsx", sheets={"P4_returns": pair, "Case": case},
    readme={"title": "Week 8 data: expected capital shortfall, MES and SRISK",
            "source": "P4_returns: Simulated from GJR-GARCH variances and a dynamic conditional correlation. Case: Simulated. The eight banks are fictitious and do not represent any real institution. "
                      "Only the market return r_m is real: Kenneth R. French Data Library, Fama/French 3 Factors, daily, as in week 1; copyright Eugene F. Fama and Kenneth R. French.",
            "seed": f"{SEED_P4} (P4_returns), {SEED_CASE} (Case)",
            "notes": "In sheet Case, the return of a bank is its beta times the real market return plus a simulated shock with GJR-GARCH variance. Betas rise by up to 45% when market volatility over 60 days is high. "
                     "The parameters are in _build/make_data.py. Real prices need a licensed source; to use them, replace the sheet and keep the column names. Returns are in percent.",
            "variables": variables}, decimals=3)
print(len(market), len(case), pair.std().round(2).to_dict(), pair.corr().iloc[1, 2].round(2))
