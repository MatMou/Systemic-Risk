"""Compute every numerical answer of problem set 4 from week04_data.xlsx.
Run from the week04 folder: python _build/solve.py"""
import os
import re
import subprocess
import tempfile

import numpy as np
import pandas as pd

BOOK, out = "week04_data.xlsx", {}
f = lambda v, d=2: f"{v:.{d}f}"


def system(A, E, W, psi, s, scale=None):
    """Measures of chapter 4; scale is the equity used in the ratios."""
    scale = E.sum() if scale is None else scale
    direct = A * (W @ s)
    sold = (A / E - 1) * direct
    sales = W.T @ sold
    fall = psi * sales
    second = A * (W @ fall)
    H = W.T @ A
    SY = sold * (W @ (psi * H)) / scale
    assert np.isclose(SY.sum(), second.sum() / scale)
    return dict(direct=direct, sold=sold, sales=sales, fall=fall, second=second, SY=SY, AV=second.sum() / scale, IV=second / E, H=H, nu=W @ (psi * H))


# Problem 1 (d): A = 200, l = 20, s = 2%, alpha = 0.25
A, l, s, al = 200, 20, 0.02, 0.25
out.update(SolOneFull=f((l - 1) * s * A, 0), SolOnePart=f((1 - al) * (l - 1) * s * A, 0), SolOneEq=f(al * (l - 1) * s * A / l, 2))
E1 = A / l - s * A + al * (l - 1) * s * A / l
assert np.isclose((A * (1 - s) - (1 - al) * (l - 1) * s * A) / E1, l)

# Problem 2 (d)
psi, A2 = 0.0002, 400
out.update(SolTwoOmega=f(psi * 9 * A2), SolTwoMult=f(1 / (1 - psi * 9 * A2)), SolTwoCrit=f(1 + 1 / (psi * A2), 1), SolTwoFall=f(2 / (1 - psi * 9 * A2), 1),
           SolTwoCap=f(1 + 0.5 / (psi * A2), 2))

# Problem 3
r = system(np.array([200., 100]), np.array([10., 10]), np.array([[.5, .5], [0, 1]]), np.array([1e-4, 2e-4]), np.array([.04, 0]))
out.update(SolThreeAV=f(100 * r["AV"], 1), SolThreeSold=f(r["sold"][0], 0), SolThreeS=f(r["sales"][0], 0), SolThreeFone=f(100 * r["fall"][0]), SolThreeFtwo=f(100 * r["fall"][1]),
           SolThreeLone=f(r["second"][0]), SolThreeLtwo=f(r["second"][1]), SolThreeIVone=f(100 * r["IV"][0], 1), SolThreeIVtwo=f(100 * r["IV"][1], 1),
           SolThreeOwn=f(100 * r["second"][0] / r["second"].sum(), 0), SolThreeSpill=f(100 * r["second"][1] / r["second"].sum(), 0), SolThreeNu=f(1e4 * r["nu"][0], 0))

# Problem 4
raw = pd.read_excel(BOOK, sheet_name="P4_system").set_index("bank")
wc = [f"w_{j}" for j in range(1, 6)]
psi, s = raw.loc["psi_k", wc].to_numpy(float), raw.loc["s_k", wc].to_numpy(float)
b = raw.drop(index=["psi_k", "s_k"])
A, E, W = b["A"].to_numpy(float), b["E"].to_numpy(float), b[wc].to_numpy(float)
r = system(A, E, W, psi, s)
order = np.argsort(-r["SY"])
out.update(SolFourAV=f(100 * r["AV"], 2), SolFourDirect=f(100 * r["direct"].sum() / E.sum(), 1), SolFourSales=f(r["sold"].sum(), 1), SolFourTop=str(b.index[order[0]]),
           SolFourTopShare=f(100 * r["SY"][order[0]] / r["AV"], 0), SolFourThree=f(100 * r["SY"][order[:3]].sum() / r["AV"], 0), SolFourIVbank=str(b.index[r["IV"].argmax()]),
           SolFourIV=f(100 * r["IV"].max(), 1), SolFourBig=str(b.index[A.argmax()]), SolFourMaxFall=f(100 * r["fall"].max()), SolFourMaxAsset=str(r["fall"].argmax() + 1),
           SolFourCorr=f(pd.Series(r["SY"]).rank().corr(pd.Series(A).rank())))
with open("tables/sol_p4.tex", "w") as h:
    h.write("\\begin{tabular}{@{}rrrrrrrrr@{}}\n\\toprule\nRank & Bank & $A_i$ & $\\ell_i$ & $\\bm w_i'\\bm s$ (\\%) & $\\nu_i$ (\\%) & $SY_i$ (\\%) & Share (\\%) & $IV_i$ (\\%) \\\\\n\\midrule\n")
    for k, i in enumerate(order, 1):
        h.write(f"{k} & {b.index[i]} & {A[i]:.0f} & {A[i]/E[i]:.1f} & {100*(W@s)[i]:.2f} & {100*r['nu'][i]:.2f} & {100*r['SY'][i]:.2f} & {100*r['SY'][i]/r['AV']:.0f} & {100*r['IV'][i]:.1f} \\\\\n")
    h.write("\\bottomrule\n\\end{tabular}\n")

# Problem 5: uniform cap of 20 against the same amount of equity in the three most systemic banks
base = E.sum()
E_cap = np.maximum(E, A / 20)
cost = (E_cap - E).sum()
top = order[:3]
E_top = E.copy()
lo, hi = 1.0, 60.0
for _ in range(200):  # common leverage cap for the three banks that costs the same
    mid = (lo + hi) / 2
    need = np.maximum(A[top] / mid - E[top], 0).sum()
    lo, hi = (mid, hi) if need > cost else (lo, mid)
E_top[top] = np.maximum(E[top], A[top] / mid)
r1, r2 = system(A, E_cap, W, psi, s, base), system(A, E_top, W, psi, s, base)
out.update(SolFiveCost=f(cost, 1), SolFiveBound=str(int((E_cap > E).sum())), SolFiveCostTop=f((E_top - E).sum(), 1), SolFiveCap=f(mid, 1), SolFiveAVcap=f(100 * r1["AV"]), SolFiveAVtop=f(100 * r2["AV"]),
           SolFiveDcap=f(100 * (1 - r1["AV"] / r["AV"]), 0), SolFiveDtop=f(100 * (1 - r2["AV"] / r["AV"]), 0),
           SolFiveNames=", ".join(str(x) for x in b.index[top][:2]) + " and " + str(b.index[top][2]),
           SolFiveBoundNames=", ".join(str(x) for x in b.index[E_cap > E]))

s2 = np.array([0.02, 0, 0, 0, 0])  # same exercise for a shock to asset 1, with the equity chosen above
o0, o1, o2 = (system(A, e, W, psi, s2, base)["AV"] for e in (E, E_cap, E_top))
out.update(SolFiveOcap=f(100 * (1 - o1 / o0), 0), SolFiveOtop=f(100 * (1 - o2 / o0), 0))
with tempfile.TemporaryDirectory() as tmp:
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=batchmode", f"-output-directory={tmp}", "week04_lecture_notes.tex"], capture_output=True)
    aux = open(os.path.join(tmp, "week04_lecture_notes.aux"), encoding="utf-8").read()
for name, number in re.findall(r"\\newlabel\{eq:(\w+)\}\{\{([\d.]+)\}", aux):
    word = name.replace("1", "One").replace("2", "Two")
    out["Eq" + word[0].upper() + word[1:]] = f"notes eq.~({number})"
with open("solution_numbers.tex", "w") as h:
    h.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
for k, v in out.items():
    if not k.startswith("Eq"):
        print(k, v, end=" | ")
