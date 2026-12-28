"""Compute every numerical answer of problem set 9 from week09_data.xlsx.
Run from the week09 folder: python _build/solve.py"""
import os
import re
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

BOOK, out = "week09_data.xlsx", {}
NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
f = lambda v, d=2: f"{v:.{d}f}"

# Problem 1: k_R = 8%, mu = 1.5%, sigma = 3.5%, H_S = 5 H_R
kr, mu = 0.08, 0.015
p = lambda s: norm.cdf(-(kr + mu) / s)
sur = lambda h, s: -mu - s * norm.ppf(p(s) / h) - kr
out.update(SolOnePd=f(100 * p(0.035), 3), SolOnePdS=f(100 * p(0.035) / 5, 4), SolOneZ=f(-norm.ppf(p(0.035)), 3), SolOneZs=f(-norm.ppf(p(0.035) / 5), 3), SolOneK=f(100 * (kr + sur(5, 0.035))), SolOneS=f(100 * sur(5, 0.035)), SolOneSv=f(100 * sur(5, 0.045)), SolOneExp=f(100 * np.log(5) / 60))

# Problem 2: exposure 1500, RWA 450, score categories
score = (min(420, 9999) + 310 + 380 + min(720, 500) + 290) / 5
sg = 0.02 if 330 <= score <= 429 else None
kr2, kl = 0.06 + 0.025 + sg + 0.01, 0.03 + sg / 2
out.update(SolTwoScore=f(score, 0), SolTwoCet=f(100 * (0.07 + sg + 0.01), 1), SolTwoCetE=f(450 * (0.07 + sg + 0.01), 1), SolTwoKr=f(100 * kr2, 1), SolTwoTr=f(450 * kr2, 2), SolTwoKl=f(100 * kl, 1), SolTwoTl=f(1500 * kl, 1), SolTwoDens=f(100 * 450 / 1500, 0), SolTwoCrit=f(100 * kl / kr2, 1),
           SolTwoNeed=f(1500 * kl - 55, 1), SolTwoSell=f((1500 * kl - 55) / kl, 0), SolTwoRwaMax=f(1500 * kl / kr2, 0))
assert 1500 * kl > 450 * kr2

# Problem 3
d = pd.read_excel(BOOK, sheet_name="P3_loans")
K = lambda pd_, lgd, rho: lgd * (norm.cdf((norm.ppf(pd_) + np.sqrt(rho) * norm.ppf(0.999)) / np.sqrt(1 - rho)) - pd_)
k = K(d.PD, d.LGD, d.rho)
cap, ead = (k * d.EAD).sum(), d.EAD.sum()
k2 = K(1.5 * d.PD, d.LGD, d.rho)
rw = 12.5 * k
out.update(SolThreeEad=f(ead, 0), SolThreeCap=f(cap, 1), SolThreeRel=f(100 * cap / ead), SolThreeEl=f((d.EAD * d.PD * d.LGD).sum(), 1), SolThreeRwa=f(12.5 * cap, 0), SolThreeDens=f(100 * 12.5 * cap / ead, 0), SolThreeFlat=f(0.08 * ead, 1), SolThreeAbove=str(int((k > 0.08).sum())),
           SolThreeAboveEad=f(100 * d.EAD[k > 0.08].sum() / ead, 0), SolThreeFirst=f(100 * k.iloc[0], 2), SolThreeCapTwo=f((k2 * d.EAD).sum(), 1), SolThreeRise=f(100 * ((k2 * d.EAD).sum() / cap - 1), 0), SolThreeMin=f(100 * k.min(), 1), SolThreeMax=f(100 * k.max(), 1),
           SolThreePone=f(100 * d.PD.iloc[0], 2), SolThreeLone=f(100 * d.LGD.iloc[0], 0), SolThreeRone=f(d.rho.iloc[0], 4), SolThreeTop=f(100 * d.EAD.nlargest(10).sum() / ead, 0))
fig, ax = plt.subplots(figsize=(5.2, 2.4))
ax.scatter(100 * d.PD, 100 * k, s=6, color=NAVY)
ax.axhline(8, color=RED, ls="--", lw=1)
ax.set_xlabel("PD (%)"); ax.set_ylabel("$K$ (% of exposure)"); ax.set_xscale("log")
ax.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
fig.tight_layout(); fig.savefig("figures/sol_p3.pdf")

# Problem 4
c = pd.read_excel(BOOK, sheet_name="P4_credit").set_index("quarter")
guide = ((c["gap"] - 2) * 2.5 / 8).clip(0, 2.5)
change = c["credit_gdp"].diff(12)
rule = ((change - 5) * 0.25).clip(0, 2.5)
q = lambda s: s.replace("-", " ")
g, r = guide["1995-Q1":"2012-Q4"], rule["1995-Q1":"2012-Q4"]


def spell(s):
    """First and last quarter of the spell of positive values that contains 2007-Q2, and first quarter at the maximum after 2000."""
    idx = list(s.index)
    i = idx.index("2007-Q2")
    a = b = i
    while a > 0 and s.iloc[a - 1] > 0:
        a -= 1
    while b < len(s) - 1 and s.iloc[b + 1] > 0:
        b += 1
    top = s["2000-Q1":][s["2000-Q1":] >= 2.5 - 1e-9]
    return q(idx[a]), q(idx[b]), q(top.index[0]) if len(top) else "never", f(s["2000-Q1":].max())


for n, s in (("G", g), ("R", r)):
    a, b, t, m = spell(s)
    out.update({f"SolFour{n}Start": a, f"SolFour{n}End": b, f"SolFour{n}Top": t, f"SolFour{n}Max": m, f"SolFour{n}At": f(s["2007-Q2"])})
out.update(SolFourCorr=f(guide[change.notna()].corr(rule[change.notna()])), SolFourChange=f(change["2007-Q2"], 1), SolFourGap=f(c.loc["2007-Q2", "gap"], 1), SolFourLast=q(c.index[-1]), SolFourLastGap=f(c["gap"].iloc[-1], 1), SolFourLastChange=f(change.iloc[-1], 1))
fig, ax = plt.subplots(figsize=(5.6, 2.4))
t = pd.PeriodIndex(c.index.str.replace("-", ""), freq="Q").to_timestamp()
ax.plot(t, guide, color=NAVY, label="Gap rule"); ax.plot(t, rule, color=AMBER, ls="--", label="Growth rule")
ax.axvline(pd.Timestamp("2007-07-01"), color=RED, lw=0.8, ls=":")
ax.set_ylabel("Buffer (%)"); ax.legend(frameon=False, fontsize=8, loc="upper right"); ax.set_ylim(0, 3.2)
fig.tight_layout(); fig.savefig("figures/sol_p4.pdf")

with tempfile.TemporaryDirectory() as tmp:
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=batchmode", f"-output-directory={tmp}", "week09_lecture_notes.tex"], capture_output=True)
    aux = open(os.path.join(tmp, "week09_lecture_notes.aux"), encoding="utf-8").read()
for name, number in re.findall(r"\\newlabel\{eq:(\w+)\}\{\{([\d.]+)\}", aux):
    word = name.replace("1", "One")
    out["Eq" + word[0].upper() + word[1:]] = f"notes eq.~({number})"
with open("solution_numbers.tex", "w") as h:
    h.writelines(f"\\newcommand{{\\{k_}}}{{{v}}}\n" for k_, v in out.items())
print({a: b for a, b in out.items() if not a.startswith("Eq")})
