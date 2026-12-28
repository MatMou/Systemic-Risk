"""Compute every numerical answer of problem set 1 from week01_data.xlsx.
Run from the week01 folder: python _build/solve.py"""
import os
import re
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm

BOOK = "week01_data.xlsx"
out = {}
NAVY, AMBER = "#1F3A5F", "#C8860D"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def joint_pd(pd_, rho):
    x = norm.ppf(pd_)
    return multivariate_normal.cdf([x, x], cov=[[1, rho], [rho, 1]])


# Problem 1
rows = []
for name, a, e in [("A", 200, 20), ("B", 500, 20), ("C", 80, 8), ("D", 1000, 25)]:
    s, k = 0.03, e / a
    after = e - s * a
    lev = f"{(1 - s) / (k - s):.1f}" if s < k else "--"
    rows.append(f"{name} & {a} & {e} & {a/e:.0f} & {100*k:.1f} & ${-100*s*a/e:.0f}$ & ${after:.1f}$ & {lev} & {'yes' if s > k else 'no'} \\\\")
with open("tables/sol_p1.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lrrrrrrrl@{}}\n\\toprule\nBank & $A$ & $E$ & $\\ell$ & $k$ (\\%) & $\\Delta E/E$ (\\%) & $E'$ & $\\ell'$ & Default \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# Problem 2 (d)
pd_, rho = 0.02, 0.3
c2 = joint_pd(pd_, rho) - pd_**2
v = pd_ * (1 - pd_)
out["SolPtwoCov"] = f"{c2:.6f}"
bound = (1 - 0.1) * v / (0.1 * c2) + 1
out["SolPtwoBound"], out["SolPtwoN"] = f"{bound:.1f}", f"{int(np.ceil(bound))}"

# Problem 3 (d)
a, c, hp, hx = 60, 1.5, 0.4, 0.8
kp, ks = np.log(a * hp / c) / a, np.log(a * (hp + hx) / c) / a
out.update(SolPthreeKp=f"{100*kp:.2f}", SolPthreeKs=f"{100*ks:.2f}", SolPthreeGap=f"{100*(ks-kp):.2f}",
           SolPthreePDp=f"{100*np.exp(-a*kp):.2f}", SolPthreePDs=f"{100*np.exp(-a*ks):.2f}",
           SolPthreeLoss=f"{(np.exp(-a*kp)-np.exp(-a*ks))*(hp+hx)-c*(ks-kp):.4f}")

# Problem 4
d = pd.read_excel(BOOK, sheet_name="P4_factor")
F, eps = d["F"].to_numpy(), d.filter(like="eps_").to_numpy()
pd4, n = 0.05, eps.shape[1]
thr = norm.ppf(pd4)
out["SolPfourThr"] = f"{thr:.4f}"
shares = {}
for rho, tag in [(0.0, "Zero"), (0.3, "Three")]:
    x = np.sqrt(rho) * F[:, None] + np.sqrt(1 - rho) * eps
    S = (x < thr).mean(axis=1)
    shares[rho] = S
    cov = joint_pd(pd4, rho) - pd4**2
    theory = pd4 * (1 - pd4) / n + (n - 1) / n * cov
    out[f"SolPfourMean{tag}"] = f"{100*S.mean():.2f}"
    out[f"SolPfourVar{tag}"] = f"{S.var(ddof=1):.5f}"
    out[f"SolPfourTheory{tag}"] = f"{theory:.5f}"
    out[f"SolPfourTail{tag}"] = f"{(S >= 0.2499).sum()}"
    out[f"SolPfourNone{tag}"] = f"{(S == 0).sum()}"
cond = norm.cdf((thr - np.sqrt(0.3) * F) / np.sqrt(0.7))
out["SolPfourPDtwoSim"], out["SolPfourPDtwo"] = f"{(cond**2).mean():.5f}", f"{joint_pd(pd4, .3):.5f}"
fig, ax = plt.subplots(figsize=(5.6, 2.6))
bins = np.arange(0, 16)
for i, (rho, col) in enumerate([(0.0, NAVY), (0.3, AMBER)]):
    counts = np.array([(np.rint(shares[rho] * n) == b).sum() for b in bins])
    ax.bar(bins + (i - 0.5) * 0.4, counts, 0.4, color=col, label=rf"$\rho={rho:g}$")
ax.set_xlabel("Number of defaults among 20 banks")
ax.set_ylabel("Scenarios")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("figures/sol_p4.pdf")
out["SolPfourMaxThree"] = f"{np.rint(shares[0.3].max()*n):.0f}"
out["SolPfourMaxZero"] = f"{np.rint(shares[0.0].max()*n):.0f}"

# Problem 5
t = pd.read_excel(BOOK, sheet_name="P5_tails", parse_dates=["date"])
q = 0.05
qb, qi = t["Banks"].quantile(q), t["Insur"].quantile(q)  # same rule as PERCENTILE.INC
b, i = t["Banks"] <= qb, t["Insur"] <= qi
T, joint = len(t), int((b & i).sum())
y = t["date"].dt.year
out.update(SolPfiveT=str(T), SolPfiveQb=f"{qb:.2f}", SolPfiveQi=f"{qi:.2f}", SolPfiveNb=str(int(b.sum())), SolPfiveNi=str(int(i.sum())),
           SolPfiveJoint=str(joint), SolPfiveIndep=f"{b.sum()*i.sum()/T:.1f}", SolPfiveRatio=f"{joint*T/(b.sum()*i.sum()):.1f}",
           SolPfiveCond=f"{100*joint/i.sum():.0f}",
           SolPfiveBseven=str(int(b[y == 2007].sum())), SolPfiveBeight=str(int(b[y == 2008].sum())),
           SolPfiveJseven=str(int((b & i)[y == 2007].sum())), SolPfiveJeight=str(int((b & i)[y == 2008].sum())),
           SolPfiveSeight=f"{t.loc[y == 2008, 'Banks'].std():.2f}", SolPfiveSseven=f"{t.loc[y == 2007, 'Banks'].std():.2f}",
           SolPfiveLast=str(T + 1), SolPfiveCorr=f"{t['Banks'].corr(t['Insur']):.2f}")

# Equation numbers of the lecture notes, read from a fresh compilation
with tempfile.TemporaryDirectory() as tmp:
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=batchmode", f"-output-directory={tmp}", "week01_lecture_notes.tex"], capture_output=True)
    aux = open(os.path.join(tmp, "week01_lecture_notes.aux"), encoding="utf-8").read()
for label, number in re.findall(r"\\newlabel\{eq:(\w+)\}\{\{([\d.]+)\}", aux):
    word = label.replace("2", "Two")
    out["Eq" + word[0].upper() + word[1:]] = f"notes eq.~({number})"

with open("solution_numbers.tex", "w") as f:
    f.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
for k, v in out.items():
    print(k, v)
