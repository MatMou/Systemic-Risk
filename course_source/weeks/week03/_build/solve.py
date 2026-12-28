"""Compute every numerical answer of problem set 3 from week03_data.xlsx.
Run from the week03 folder: python _build/solve.py"""
import os
import re
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BOOK, out = "week03_data.xlsx", {}
NAVY, AMBER, RED, GREY = "#1F3A5F", "#C8860D", "#A23B3B", "#8A94A3"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def thresholds(C, I, D, S, kappa, g):
    """Solvency and failure thresholds."""
    sol = (D + S - C) / I
    return sol, sol + kappa * np.maximum((1 - g) * D - C, 0) / I


def label(theta, sol, star):
    return np.where(theta < sol, "insolvent", np.where(theta < star, "solvent, illiquid", "sound"))


# Problem 3
rows = []
for name, C, I, D, S, theta in [("A", 15, 90, 60, 35, 0.97), ("B", 5, 100, 85, 12, 0.96), ("C", 30, 70, 40, 55, 0.92)]:
    sol, star = thresholds(C, I, D, S, 0.2, 0.3)
    rows.append(f"{name} & {C+I-D-S} & {max(0.7*D-C, 0):.1f} & {sol:.3f} & {star:.3f} & {theta:.2f} & {label(theta, sol, star)} \\\\")
    out[f"SolThree{name}Sol"], out[f"SolThree{name}Star"] = f"{sol:.3f}", f"{star:.3f}"
with open("tables/sol_p3.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lrrrrrl@{}}\n\\toprule\nBank & Equity at par & $[(1-g)D-C]^+$ & $\\theta_s$ & $\\theta^*$ & $\\theta$ & Class \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
out["SolThreeRise"] = f"{100*(1-thresholds(5,100,85,12,.2,.3)[0])/4:.2f}"
sol, star = thresholds(15, 90, 60, 35, 0.2, 0.3)
out["SolThreeRiseS"], out["SolThreeRiseStar"] = f"{100*(1-sol)/4:.2f}", f"{100*(1-star)/4:.2f}"
out["SolThreeDB"] = f"{5/0.7:.1f}"

# Problem 4
b = pd.read_excel(BOOK, sheet_name="P4_banks")
b["assets"], b["E0"] = b.C + b.I, b.C + b.I - b.D - b.S
b["sol"], b["star"] = thresholds(b.C, b.I, b.D, b.S, b.kappa, b.g)
b["cls"] = label(b.theta, b.sol, b.star)
b["short"] = np.maximum((1 - b.g) * b.D - b.C, 0)
b["cost"] = 100 * 0.015 * b.short / b.E0
b["ushare"] = 100 * b.D / (b.D + b.S)
ill = b[b.cls == "solvent, illiquid"]
C2, I2 = b.C + b.short, b.I - b.short
sol2, star2 = thresholds(C2, I2, b.D, b.S, b.kappa, b.g)
cls2 = label(b.theta, sol2, star2)
assert np.allclose(sol2, star2)
count = lambda s, w: str(int((np.asarray(s) == w).sum()))
out.update(SolFourIns=count(b.cls, "insolvent"), SolFourIll=count(b.cls, "solvent, illiquid"), SolFourSound=count(b.cls, "sound"),
           SolFourShortN=str(int((b.short > 0).sum())), SolFourShort=f"{b.short.sum():,.0f}".replace(",", "{,}"),
           SolFourShortPct=f"{100*b.short.sum()/b.assets.sum():.1f}",
           SolFourLoan=f"{ill.short.sum():,.0f}".replace(",", "{,}"), SolFourLoanPct=f"{100*ill.short.sum()/b.short.sum():.0f}",
           SolFourMeanCost=f"{b.cost.mean():.1f}", SolFourMaxCost=f"{b.cost.max():.1f}", SolFourCorr=f"{b.cost.corr(b.ushare):.2f}",
           SolFourAfterIns=count(cls2, "insolvent"), SolFourAfterSound=count(cls2, "sound"),
           SolFourIllShare=f"{ill.ushare.mean():.0f}", SolFourSoundShare=f"{b[b.cls=='sound'].ushare.mean():.0f}")
fig, ax = plt.subplots(figsize=(5.6, 2.7))
for w, c, m in (("sound", NAVY, "o"), ("solvent, illiquid", AMBER, "s"), ("insolvent", RED, "^")):
    s = b[b.cls == w]
    ax.scatter(s.ushare, s.cost, color=c, marker=m, s=18, label=w.capitalize())
ax.set_xlabel("Uninsured share of debt (%)")
ax.set_ylabel("Annual cost (% of equity)")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/sol_p4.pdf")

# Equation numbers of the lecture notes, read from a fresh compilation
with tempfile.TemporaryDirectory() as tmp:
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=batchmode", f"-output-directory={tmp}", "week03_lecture_notes.tex"], capture_output=True)
    aux = open(os.path.join(tmp, "week03_lecture_notes.aux"), encoding="utf-8").read()
for name, number in re.findall(r"\\newlabel\{eq:(\w+)\}\{\{([\d.]+)\}", aux):
    word = name.replace("1", "One").replace("2", "Two")
    out["Eq" + word[0].upper() + word[1:]] = f"notes eq.~({number})"
with open("solution_numbers.tex", "w") as f:
    f.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
for k, v in out.items():
    if not k.startswith("Eq"):
        print(k, v)
