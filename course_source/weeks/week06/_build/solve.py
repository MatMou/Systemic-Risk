"""Compute every numerical answer of problem set 6 from week06_data.xlsx.
Run from the week06 folder: python _build/solve.py"""
import os
import re
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import poisson

BOOK, out = "week06_data.xlsx", {}
NAVY, AMBER = "#1F3A5F", "#C8860D"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
f = lambda v, d=2: f"{v:.{d}f}"

# Problem 1: sketch for N = 6
s = np.linspace(1, 9, 1601)
fig, ax = plt.subplots(figsize=(5.2, 2.3))
ax.step(s, np.minimum(5, np.maximum(np.ceil(np.round(s - 1, 9)) - 1, 0)), color=NAVY, label="Ring")
ax.step(s, np.where(s > 6, 5, 0), color=AMBER, ls="--", label="Complete network")
ax.set_xlabel("$S/E$"); ax.set_ylabel("Contagious defaults"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("figures/sol_p1.pdf")

# Problem 2: k = 5%, interbank assets 25%
a, k = 0.25, 0.05
J = max(j for j in range(1, 50) if k < a / j - 1e-12)
R0 = lambda z, J: z * poisson.cdf(J - 1, z)
prob = lambda R: 0.0 if R <= 1 else 1 - brentq(lambda q: q - np.exp(-R * (1 - q)), 0, 1 - 1e-9)
out["SolTwoJ"] = str(J)
for z, w in ((2, "Two"), (4, "Four"), (7, "Seven")):
    out[f"SolTwoV{w}"], out[f"SolTwoR{w}"], out[f"SolTwoP{w}"] = f(poisson.cdf(J - 1, z), 3), f(R0(z, J)), f(100 * prob(R0(z, J)), 0)
    out[f"SolTwoZ{w}"], out[f"SolTwoE{w}"] = f(1 - prob(R0(z, J))), f(100 * (1 - np.exp(-z)), 1)
out["SolTwoClose"], out["SolTwoCloseRec"] = f(100 * a / 3, 1), f(100 * 0.5 * a / 3, 1)
Jr = max(j for j in range(1, 50) if k < 0.5 * a / j - 1e-12)
out["SolTwoJrec"] = str(Jr)

# Problem 3
L = np.array([[0., 4, 2], [2, 0, 3], [3, 1, 0]])
E = np.array([10., 8, 10])
Lam = L.T / E[:, None]
h1 = np.array([0, 0.5, 0])
h = [np.zeros(3), h1]
for _ in range(3):
    h.append(h[-1] + Lam @ (h[-1] - h[-2]))
inf = np.linalg.solve(np.eye(3) - Lam, h1)
out.update({f"SolThree{r}{b}": f(100 * h[t][i], 2) for t, r in ((2, "Two"), (3, "Three")) for i, b in enumerate("ABC")})
out.update({f"SolThreeInf{b}": f(100 * inf[i], 1) for i, b in enumerate("ABC")})
out.update(SolThreeEig=f(max(abs(np.linalg.eigvals(Lam)))), SolThreeDR=f(100 * ((inf - h1) @ E) / E.sum(), 1), SolThreeMax=f(1 / max(abs(np.linalg.eigvals(Lam))), 1),
           SolThreeRows=", ".join(f(x, 3) for x in Lam.sum(axis=1)))

# Problem 4
d = pd.read_excel(BOOK, sheet_name="P4_network")
L, E = d[[f"L_{j}" for j in range(1, 13)]].to_numpy(float), d["E"].to_numpy(float)
Lam = L.T / E[:, None]
lam1 = max(abs(np.linalg.eigvals(Lam)))
h1 = np.zeros(12)
h1[0] = 0.10


def debtrank(Lam, h1, rounds=100000):
    """Cumulative losses, eq. (3.1), and the number of rounds until all changes are negligible."""
    prev, h = np.zeros_like(h1), h1.copy()
    path = [h1.copy()]
    for t in range(rounds):
        new = np.minimum(1, h + Lam @ (h - prev))
        prev, h = h, new
        path.append(h.copy())
        if np.abs(h - prev).max() < 1e-12:
            break
    return h, path


full, path = debtrank(Lam, h1)
first_all = next(t + 1 for t, x in enumerate(path) if (x >= 1 - 1e-12).all())
part, _ = debtrank(0.1 * Lam, h1)
DR = lambda h: 100 * ((h - h1) @ E) / E.sum()
crit = 1 / lam1
g = np.linspace(0, 0.4, 81)
curve = [DR(debtrank(c * Lam, h1)[0]) for c in g]
out.update(SolFourEig=f(lam1), SolFourMin=f(Lam.sum(axis=1).min(), 1), SolFourMax=f(Lam.sum(axis=1).max(), 1), SolFourLoss=f(0.1 * E[0]), SolFourDef=str(int((full >= 1 - 1e-12).sum())),
           SolFourRound=str(first_all), SolFourDR=f(DR(full), 1), SolFourPart=f(DR(part), 1), SolFourPartAmount=f(((part - h1) @ E), 1), SolFourPartMax=f(100 * part[1:].max(), 1), SolFourPartBank=str(int(part[1:].argmax()) + 2),
           SolFourCrit=f(crit), SolFourDirectPct=f(100 * (h1 @ E) / E.sum(), 1), SolFourEigPart=f(0.1 * lam1))
fig, ax = plt.subplots(figsize=(5.2, 2.4))
ax.plot(g, curve, color=NAVY)
ax.axvline(crit, color="#A23B3B", ls="--", lw=1)
ax.set_xlabel(r"Revaluation parameter $\rho_c$"); ax.set_ylabel("DebtRank (%)"); ax.set_xlim(0, 0.4); ax.set_ylim(0, 100)
fig.tight_layout(); fig.savefig("figures/sol_p4.pdf")

with tempfile.TemporaryDirectory() as tmp:
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=batchmode", f"-output-directory={tmp}", "week06_lecture_notes.tex"], capture_output=True)
    aux = open(os.path.join(tmp, "week06_lecture_notes.aux"), encoding="utf-8").read()
for name, number in re.findall(r"\\newlabel\{eq:(\w+)\}\{\{([\d.]+)\}", aux):
    word = {"R0": "Rzero", "DR": "DRank"}.get(name, name)
    out["Eq" + word[0].upper() + word[1:]] = f"notes eq.~({number})"
with open("solution_numbers.tex", "w") as h:
    h.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
print({k: v for k, v in out.items() if not k.startswith("Eq")})
