"""Compute every numerical answer of problem set 2 from week02_data.xlsx.
Run from the week02 folder: python _build/solve.py"""
import os
import re
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BOOK, out = "week02_data.xlsx", {}
NAVY, AMBER = "#1F3A5F", "#C8860D"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def contract(R, gamma, pi):
    """Optimal deposit contract: c1, c2 and liquid investment y."""
    c1 = 1 / (pi + (1 - pi) * R ** (1 / gamma - 1))
    return c1, R ** (1 / gamma) * c1, pi * c1


def threshold(c1, y, R, lam):
    """Withdrawal share at which waiting and withdrawing pay the same."""
    return (R * (1 - y) + R * y / lam - c1) / (c1 * (R / lam - 1))


# Problem 2
R, g, pi, lam = 1.6, 3.0, 0.3, 0.5
c1, c2, y = contract(R, g, pi)
res = y + lam * (1 - y)
nh, nb = threshold(c1, y, R, lam), res / c1
wait = R * max(0, 1 - y - (0.4 * c1 - y) / lam) / 0.6
cmax = lam / (1 - pi * (1 - lam))
out.update(SolPtwoPow=f"{R**(1/g-1):.4f}", SolPtwoCone=f"{c1:.3f}", SolPtwoCtwo=f"{c2:.3f}", SolPtwoY=f"{y:.3f}", SolPtwoRes=f"{res:.3f}",
           SolPtwoNhat=f"{nh:.3f}", SolPtwoNbar=f"{nb:.3f}", SolPtwoWait=f"{wait:.3f}", SolPtwoSafe=f"{cmax:.3f}",
           SolPtwoSafeTwo=f"{R*(1-pi*cmax)/(1-pi):.3f}")
assert nh < 0.4 < nb

# Problem 3
d = pd.read_excel(BOOK, sheet_name="P3_grid")
d["c1"], _, d["y"] = contract(d["R"], d["gamma"], d["pi"])
d["res"] = d["y"] + d["lambda"] * (1 - d["y"])
d["nhat"] = threshold(d["c1"], d["y"], d["R"], d["lambda"])
d["run"] = d["c1"] > d["res"] + 1e-9
assert ((d["nhat"] < 1 - 1e-9) == d["run"]).all() and d.loc[d.gamma > 1, "run"].all()
out["SolPthreeSafe"], out["SolPthreeRows"] = str(int((~d["run"]).sum())), str(len(d))
for gamma, word in [(0.5, "Half"), (0.75, "ThreeQ"), (1.0, "One"), (2.0, "Two"), (8.0, "Eight")]:
    s = d[d.gamma == gamma]
    out[f"SolPthreeC{word}"] = f"{s.c1.iloc[0]:.3f}"
    safe = s.loc[~s.run, "lambda"]
    out[f"SolPthreeL{word}"] = f"{safe.min():.1f}" if len(safe) else "none"
    out[f"SolPthreeN{word}"] = f"{s.loc[np.isclose(s['lambda'], 0.6), 'nhat'].iloc[0]:.3f}"
with open("tables/sol_p3.tex", "w") as f:
    p = d.pivot(index="gamma", columns="lambda", values="nhat")
    f.write("\\begin{tabular}{@{}r" + "r" * p.shape[1] + "@{}}\n\\toprule\n$\\gamma$ & " + " & ".join(f"${v:.1f}$" for v in p.columns) + " \\\\\n\\midrule\n")
    for gamma, row in p.iterrows():
        f.write(f"{gamma:g} & " + " & ".join("--" if v >= 1 - 1e-9 else f"{v:.2f}" for v in row) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
fig, ax = plt.subplots(figsize=(5.6, 2.7))
for (gamma, s), c in zip(d.groupby("gamma"), plt.cm.cividis(np.linspace(0.05, 0.9, 6))):
    ax.plot(s["lambda"], s["nhat"].clip(upper=1), "o-", ms=3, color=c, label=rf"$\gamma={gamma:g}$")
ax.set_xlabel(r"Liquidation value $\lambda$")
ax.set_ylabel(r"Threshold $\hat n$ (capped at 1)")
ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="lower right")
ax.set_ylim(0, 1.05)
fig.tight_layout()
fig.savefig("figures/sol_p3.pdf")

# Problem 4
b = pd.read_excel(BOOK, sheet_name="P4_banks")
pi4 = 0.10


def critical_eta(y, long_assets, lam, deposits):
    """Uninsured share above which a run by the uninsured exhausts the bank."""
    nbar = (y + lam * long_assets) / deposits
    return nbar, ((nbar - pi4) / (1 - pi4)).clip(0, 1)


b["nbar"], b["crit"] = critical_eta(b.y, b.long_assets, b["lambda"], b.deposits)
b["margin"] = b.crit - b.eta
b = b.sort_values("margin")
exposed = int((b.margin < 0).sum())
stress = b["lambda"] - 0.15
nb1, crit1 = critical_eta(b.y, b.long_assets, stress, b.deposits)
nb2, crit2 = critical_eta(b.y + 0.10, b.long_assets - 0.10, stress, b.deposits)
out.update(SolPfourExposed=str(exposed), SolPfourStress=str(int((crit1 - b.eta < 0).sum())), SolPfourAfter=str(int((crit2 - b.eta < 0).sum())), SolPfourMean=f"{100*b.nbar.mean():.0f}",
           SolPfourMeanStress=f"{100*nb1.mean():.0f}", SolPfourMeanAfter=f"{100*nb2.mean():.0f}", SolPfourFull=str(int((b.nbar >= 1).sum())),
           SolPfourWorst=str(int(b.bank.iloc[0])),
           SolPfourCorrLam=f"{b.nbar.corr(b['lambda']):.2f}", SolPfourCorrY=f"{b.nbar.corr(b.y):.2f}", SolPfourCorrD=f"{b.nbar.corr(b.deposits):.2f}",
           SolPfourCorrEta=f"{b.margin.corr(b.eta):.2f}", SolPfourCorrCrit=f"{b.margin.corr(b.crit):.2f}")
with open("tables/sol_p4.tex", "w") as f:
    f.write("\\begin{tabular}{@{}rrrrrrrr@{}}\n\\toprule\nBank & $y$ & $\\lambda$ & Deposits & $\\bar n$ & $\\bar\\eta$ & $\\eta$ & $\\bar\\eta-\\eta$ \\\\\n\\midrule\n")
    for _, r in b.head(5).iterrows():
        f.write(f"{int(r.bank)} & {r.y:.3f} & {r['lambda']:.2f} & {r.deposits:.3f} & {r.nbar:.3f} & {r.crit:.3f} & {r.eta:.2f} & ${r.margin:.3f}$ \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# Equation numbers of the lecture notes, read from a fresh compilation
with tempfile.TemporaryDirectory() as tmp:
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=batchmode", f"-output-directory={tmp}", "week02_lecture_notes.tex"], capture_output=True)
    aux = open(os.path.join(tmp, "week02_lecture_notes.aux"), encoding="utf-8").read()
for label, number in re.findall(r"\\newlabel\{eq:(\w+)\}\{\{([\d.]+)\}", aux):
    word = label.replace("1", "One").replace("2", "Two")
    out["Eq" + word[0].upper() + word[1:]] = f"notes eq.~({number})"

with open("solution_numbers.tex", "w") as f:
    f.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
for k, v in out.items():
    if not k.startswith("Eq"):
        print(k, v)
