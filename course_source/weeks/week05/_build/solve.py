"""Compute every numerical answer of problem set 5 from week05_data.xlsx.
Run from the week05 folder: python _build/solve.py"""
import os
import re
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BOOK, out = "week05_data.xlsx", {}
NAVY, AMBER = "#1F3A5F", "#C8860D"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
f = lambda v, d=2: f"{v:.{d}f}"


def clear(L, outside, e, alpha=1.0, beta=1.0):
    """Greatest clearing vector, assets at clearing, and the default set after each step."""
    pbar = L.sum(axis=1) + outside
    Pi, p, D, steps = L / pbar[:, None], pbar.copy(), np.zeros(len(e), bool), []
    while True:
        V = e + Pi.T @ p
        new = V < pbar - 1e-10
        steps.append((V.copy(), np.flatnonzero(new | D) + 1))
        if (new | D == D).all():
            return p, V, pbar, steps[:-1], D
        D = new | D
        A = np.eye(D.sum()) - beta * Pi[np.ix_(D, D)].T
        p = pbar.copy()
        p[D] = np.linalg.solve(A, alpha * e[D] + beta * Pi[np.ix_(~D, D)].T @ pbar[~D])


def destroyed(L, outside, e, a, b):
    """External assets minus the value received by shareholders and outside creditors."""
    p, V, pbar, _, D = clear(L, outside, e, a, b)
    return e.sum() - (V - pbar)[~D].sum() - (p * outside / pbar).sum()


# Problem 2
L = np.array([[0., 12, 0], [0, 0, 6], [4, 0, 0]])
p, V, pbar, steps, D = clear(L, np.array([6., 12, 8]), np.array([6., 8, 7]))
assert [list(s[1]) for s in steps] == [[1], [1, 2], [1, 2, 3]]
out.update(SolTwoPone=f(p[0]), SolTwoPtwo=f(p[1]), SolTwoPthree=f(p[2]), SolTwoVb=f(steps[1][0][1]), SolTwoVc=f(steps[2][0][2]),
           SolTwoOone=f(p[0] * 6 / 18), SolTwoOtwo=f(p[1] * 12 / 18), SolTwoOthree=f(p[2] * 8 / 12), SolTwoSum=f((p * np.array([6., 12, 8]) / pbar).sum(), 0))

# Problems 3 and 4
d = pd.read_excel(BOOK, sheet_name="P3_network")
L, outside, e = d[[f"L_{j}" for j in range(1, 13)]].to_numpy(float), d["outside_debt"].to_numpy(float), d["e"].to_numpy(float)
E = e + L.sum(axis=0) - L.sum(axis=1) - outside
a = L.sum(axis=0)
out.update(SolThreeEone=f(E[0], 1), SolThreeRatio=f(100 * E.sum() / (e.sum() + L.sum()), 1), SolThreeBound=", ".join(str(i + 1) for i in np.flatnonzero(a > E)), SolThreeBoundN=str(int((a > E).sum())),
           SolThreeSafe=", ".join(str(i + 1) for i in np.flatnonzero(a <= E)))
rows = []
for shock in (0.10, 0.50, 0.80):
    e1 = e.copy()
    e1[0] *= 1 - shock
    p, V, pbar, steps, D = clear(L, outside, e1)
    seq = "; ".join(", ".join(str(x) for x in sorted(set(s[1]) - (set(steps[k - 1][1]) if k else set()))) for k, s in enumerate(steps)) or "none"
    rows.append(f"{100*shock:.0f} & {shock*e[0]:.1f} & {D.sum()} & {seq} & {p[0]:.1f} & {100*p[0]/pbar[0]:.0f} & {np.maximum(V-pbar,0).sum():.1f} \\\\")
    print(shock, seq, [f"{v:.1f}" for v in (V - pbar)])
with open("tables/sol_p3.tex", "w") as h:
    h.write("\\begin{tabular}{@{}rrrlrrr@{}}\n\\toprule\nShock (\\%) & Loss & Defaults & Default sequence & $p_1$ & $p_1/\\bar p_1$ (\\%) & Equity left \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# Problem 4: shock of 10%, bankruptcy costs
e1 = e.copy()
e1[0] *= 0.9
p, V, pbar, steps, D = clear(L, outside, e1, 0.7, 0.7)
seq = [sorted(set(s[1]) - (set(steps[k - 1][1]) if k else set())) for k, s in enumerate(steps)]
print("P4", seq)
w = lambda v: ", ".join(str(int(x)) for x in v)
out.update(SolFourN=str(int(D.sum())), SolFourSeq="; ".join(w(x) for x in seq), SolFourPay=f(p[0], 1), SolFourPct=f(100 * p[0] / pbar[0], 0),
           SolFourLost=f(destroyed(L, outside, e1, .7, .7), 1), SolFourShock=f(0.1 * e[0], 1), SolFourExt=f(0.3 * e1[0], 1), SolFourExtPct=f(100 * 0.3 * e1[0] / destroyed(L, outside, e1, .7, .7), 0), SolFourRatio=f(destroyed(L, outside, e1, .7, .7) / (0.1 * e[0]), 1),
           SolFourLostPct=f(100 * destroyed(L, outside, e1, .7, .7) / e1.sum(), 0), SolFourSurvive=w(np.flatnonzero(~D) + 1))
p6, V6, _, steps6, D6 = clear(L, outside, e1, 0.6, 0.6)
seq6 = [sorted(set(s[1]) - (set(steps6[k - 1][1]) if k else set())) for k, s in enumerate(steps6)]
out.update(SolFourNsix=str(int(D6.sum())), SolFourSeqSix="; ".join(w(x) for x in seq6), SolFourLostSix=f(destroyed(L, outside, e1, .6, .6), 0), SolFourLostSixPct=f(100 * destroyed(L, outside, e1, .6, .6) / e1.sum(), 0))
g = np.arange(0.5, 1.0001, 0.005)
n = np.array([clear(L, outside, e1, r, r)[4].sum() for r in g])
lost = np.array([destroyed(L, outside, e1, r, r) for r in g])
one = g[np.flatnonzero(n > 1).max() + 1]
out.update(SolFourOne=f(100 * one, 0), SolFourAll=f(100 * g[np.flatnonzero(n == 12).max()], 0))
print("defaults by recovery", {round(r, 2): int(k) for r, k in zip(g[::10], n[::10])}, one)
fig, ax = plt.subplots(figsize=(5.6, 2.6))
ax.plot(100 * g, lost, color=NAVY)
ax.set_xlabel(r"Recovery rate $\alpha=\beta$ (%)")
ax.set_ylabel("Value destroyed (EUR billion)", color=NAVY)
ax.set_ylim(0)
bx = ax.twinx()
bx.step(100 * g, n, color=AMBER, where="mid")
bx.set_ylabel("Defaults", color=AMBER)
bx.set_ylim(0, 12.5)
bx.spines["right"].set_visible(True)
fig.tight_layout()
fig.savefig("figures/sol_p4.pdf")

with tempfile.TemporaryDirectory() as tmp:
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=batchmode", f"-output-directory={tmp}", "week05_lecture_notes.tex"], capture_output=True)
    aux = open(os.path.join(tmp, "week05_lecture_notes.aux"), encoding="utf-8").read()
for name, number in re.findall(r"\\newlabel\{eq:(\w+)\}\{\{([\d.]+)\}", aux):
    word = name.replace("1", "One").replace("2", "Two")
    out["Eq" + word[0].upper() + word[1:]] = f"notes eq.~({number})"
with open("solution_numbers.tex", "w") as h:
    h.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
print({k: v for k, v in out.items() if not k.startswith("Eq")})
