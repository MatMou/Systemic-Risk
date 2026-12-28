"""Compute every numerical answer of problem set 10 from week10_data.xlsx.
Run from the week10 folder: python _build/solve.py"""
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

BOOK, out = "week10_data.xlsx", {}
NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
f = lambda v, d=2: f"{v:.{d}f}"

# Problem 1: w = (50, 0), sd 5% and 3%, correlation 0.6, E = 6; then w = (50, 30)
S = np.array([[0.05**2, 0.6 * 0.05 * 0.03], [0.6 * 0.05 * 0.03, 0.03**2]])
for tag, w in (("A", np.array([50., 0])), ("B", np.array([50., 30]))):
    v = w @ S @ w
    s = 6 * S @ w / v
    out.update({f"SolOne{tag}One": f(100 * s[0], 1), f"SolOne{tag}Two": f(100 * s[1], 1), f"SolOne{tag}Dist": f(6 / np.sqrt(v), 2), f"SolOne{tag}Prob": f(100 * norm.sf(6 / np.sqrt(v)), 2), f"SolOne{tag}Var": f(v, 3)})
    assert abs(w @ s - 6) < 1e-12

# Problem 2
ead, lgd, pds, y, c0, r0, rT, req = 200.0, 0.40, [0.015, 0.04, 0.03], 2.5, 14.0, 110.0, 118.0, 0.10
perf, loss = ead, []
for p in pds:
    loss.append(perf * p * lgd)
    perf *= 1 - p
cT = c0 + 3 * y - sum(loss)
out.update({f"SolTwoL{k}": f(l) for k, l in zip(("One", "Two", "Three"), loss)})
out.update(SolTwoExpTwo=f(200 * 0.985, 1), SolTwoExpThree=f(200 * 0.985 * 0.96, 2), SolTwoSum=f(sum(loss)), SolTwoCet=f(cT), SolTwoStart=f(100 * c0 / r0), SolTwoEnd=f(100 * cT / rT), SolTwoDrop=f(100 * (c0 / r0 - cT / rT)), SolTwoCap=f(100 * (c0 - cT) / rT), SolTwoRwa=f(100 * c0 / r0 * (rT - r0) / rT),
           SolTwoMin=f(req * rT - c0 + sum(loss)), SolTwoMinYear=f((req * rT - c0 + sum(loss)) / 3), SolTwoSpare=f(100 * (1 - (req * rT - c0 + sum(loss)) / (3 * y)), 0))

# Problem 3
d = pd.read_excel(BOOK, sheet_name="P3_system")
b, W = d.iloc[:8], d[[f"w_{j}" for j in range(1, 5)]].to_numpy(float)
psi, s, W = W[8], W[9], W[:8]
A, E0, RWA = (b[c].to_numpy(float) for c in ("A", "CET1", "RWA"))
L = b[[f"L_{j}" for j in range(1, 9)]].to_numpy(float)
B = A / E0 - 1


def rounds(psi, cost=0.0):
    """Losses of the three rounds; a defaulting bank loses the share `cost` of its assets."""
    first = A * (W @ s)
    fall = psi * (W.T @ (B * first))
    second = A * (W @ fall)
    claims, owed = L.sum(axis=0), L.sum(axis=1)
    pbar = A + claims - E0
    external = A - first - second
    p = pbar.copy()
    for _ in range(10000):
        assets = external + (p / pbar) @ L
        new = np.where(assets < pbar - 1e-12, np.maximum((1 - cost) * assets, 0), pbar)
        done = np.abs(new - p).max() < 1e-12
        p = new
        if done:
            break
    third = (1 - p / pbar) @ L
    return first, fall, second, third, p < pbar - 1e-9, p / pbar


first, fall, second, third, default, paid = rounds(psi)
_, _, _, thirdc, defaultc, paidc = rounds(psi, 0.3)
E1, E2 = E0 - first, E0 - first - second
E3, E3c = E2 - third, E2 - thirdc
names = lambda m: " and ".join(str(i + 1) for i in np.flatnonzero(m)) or "none"
print("E1", E1.round(2), "\nE2", E2.round(2), "\nE3", E3.round(2), "\nE3c", E3c.round(2), default, defaultc)
total = lambda t: (first + second + t).sum() / first.sum()
out.update(SolThreeFirst=f(first.sum(), 1), SolThreeSecond=f(second.sum(), 1), SolThreeThird=f(third.sum(), 1), SolThreeThirdC=f(thirdc.sum(), 1), SolThreeAmp=f(total(third)), SolThreeAmpTwo=f(total(0)), SolThreeAmpC=f(total(thirdc)), SolThreeDefOne=names(E1 < 0), SolThreeDefTwo=names(E2 < 0), SolThreeDef=names(default), SolThreeDefC=names(defaultc),
           SolThreeFall=f(100 * fall.max(), 1), SolThreeFallAsset=str(int(fall.argmax()) + 1), SolThreeStart=f(100 * E0.sum() / RWA.sum(), 1), SolThreeEndOne=f(100 * E1.sum() / RWA.sum(), 1), SolThreeEnd=f(100 * E3.sum() / RWA.sum(), 1), SolThreeEndC=f(100 * E3c.sum() / RWA.sum(), 1))
with open("tables/sol_p3.tex", "w") as h:
    h.write("\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n & & & & & \\multicolumn{2}{c}{Round 3 (default cost)} & \\multicolumn{2}{c}{Final, 30\\% cost} \\\\\n\\cmidrule(lr){6-7}\\cmidrule(l){8-9}\nBank & $E^{(0)}$ & Round 1 & Round 2 & $E^{(2)}$ & 0\\% & 30\\% & $E^{(3)}$ & Ratio (\\%) \\\\\n\\midrule\n")
    m = lambda v, k=1: f"{v:.{k}f}".replace("-", "$-$")
    for i in range(8):
        h.write(f"{i+1} & {E0[i]:.1f} & {first[i]:.1f} & {second[i]:.1f} & {m(E2[i])} & {third[i]:.2f} & {thirdc[i]:.2f} & {m(E3c[i])} & {m(100*E3c[i]/RWA[i])} \\\\\n")
    h.write(f"\\midrule\nSum & {E0.sum():.1f} & {first.sum():.1f} & {second.sum():.1f} & {m(E2.sum())} & {third.sum():.2f} & {thirdc.sum():.2f} & {m(E3c.sum())} & {m(100*E3c.sum()/RWA.sum())} \\\\\n\\bottomrule\n\\end{{tabular}}\n")
out.update(SolThreeOwed=f(L[7].sum(), 1), SolThreePaid=f(100 * paid[7], 1), SolThreePaidC=f(100 * paidc[7], 0), SolThreeMaxClaim=f(L[7].max(), 1), SolThreeMaxBank=str(int(L[7].argmax()) + 1), SolThreeFirstEight=f(first[7], 1), SolThreeSecondEight=f(second[7], 1))
mult = (E1 / second).min()
out.update(SolThreeCrit=f(mult), SolThreeCritBank=str(int((E1 / second).argmin()) + 1))

# Problem 4
x = pd.read_excel(BOOK, sheet_name="P4_factors").set_index("quarter")
sign = np.array([-1, 1, -1, 1])
scen = {"A": np.array([-3.94, 2.51, -6.42, 1.35]), "B": np.array([2.0, 1.8, 6.0, 1.2]), "C": np.array([-1.5, 0.8, -4.0, 0.9])}
w = np.array([1.5, 2.0, 0.5, 4.0])
calm = x[~x.index.str[:4].isin(["2020", "2021"])]
for tag, z in (("All", x), ("Calm", calm)):
    mu, V = z.mean().to_numpy(), z.cov().to_numpy()
    V2 = V * np.outer(sign, sign)
    for k, v in scen.items():
        dev = sign * (v - mu)
        out[f"SolFour{tag}{k}"] = f(np.sqrt(dev @ np.linalg.solve(V2, dev)))
        if tag == "All":
            out[f"SolFourLoss{k}"] = f(w @ dev, 1)
    var = w @ V2 @ w
    star = 12 * V2 @ w / var
    val = mu + sign * star
    out.update({f"SolFour{tag}Dist": f(12 / np.sqrt(var)), f"SolFour{tag}Gdp": f(val[0], 1), f"SolFour{tag}Une": f(val[1], 1), f"SolFour{tag}Hpi": f(val[2], 1), f"SolFour{tag}Spr": f(val[3], 2), f"SolFour{tag}Sd": f(np.sqrt(V[0, 0]), 1), f"SolFour{tag}Corr": f(z["gdp"].corr(z["unemployment"]))})
out.update(SolFourN=str(len(x)), SolFourNCalm=str(len(calm)))

with tempfile.TemporaryDirectory() as tmp:
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=batchmode", f"-output-directory={tmp}", "week10_lecture_notes.tex"], capture_output=True)
    aux = open(os.path.join(tmp, "week10_lecture_notes.aux"), encoding="utf-8").read()
for name, number in re.findall(r"\\newlabel\{eq:(\w+)\}\{\{([\d.]+)\}", aux):
    out["Eq" + name[0].upper() + name[1:]] = f"notes eq.~({number})"
with open("solution_numbers.tex", "w") as h:
    h.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
print({k: v for k, v in out.items() if not k.startswith("Eq")})
