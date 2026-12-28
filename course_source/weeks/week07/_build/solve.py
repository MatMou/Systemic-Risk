"""Compute every numerical answer of problem set 7 from week07_data.xlsx.
Run from the week07 folder: python _build/solve.py"""
import os
import re
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import chi2, norm

BOOK, out = "week07_data.xlsx", {}
NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
f = lambda v, d=2: f"{v:.{d}f}"
q, z = 0.05, norm.ppf(0.95)

# Problem 1: holding cost 1, shortfall cost 19 or 38, normal loss with mean -0.2 and standard deviation 3
for w, cost in (("A", 19), ("B", 38)):
    share = 1 / (1 + cost)
    out.update({f"SolOneQ{w}": f(100 * share, 1), f"SolOneK{w}": f(-0.2 + 3 * norm.ppf(1 - share)), f"SolOneZ{w}": f(norm.ppf(1 - share), 3)})
sample = np.array([-4, -2, -1, 0, 1, 1, 2, 3, 5, 9.])
total = lambda k: np.maximum(k - sample, 0).sum() + 3 * np.maximum(sample - k, 0).sum()
assert min(np.arange(-5, 10, 0.01), key=total).round(2) == 3
out.update(SolOneCostTwo=f(total(2), 0), SolOneCostThree=f(total(3), 0), SolOneCostFive=f(total(5), 0))

# Problem 2: sigma_m = 2, institutions A (0.8, 2.5) and B (0.5, 6)
for n, rho, si in (("A", 0.8, 2.5), ("B", 0.5, 6.0)):
    out.update({f"SolTwoVaR{n}": f(z * si), f"SolTwoD{n}": f(z * rho * 2), f"SolTwoRev{n}": f(z * rho * si), f"SolTwoB{n}": f(rho * 2 / si, 3), f"SolTwoRatio{n}": f(si / 2)})

# Problem 3
d = pd.read_excel(BOOK, sheet_name="P3_returns")
ri, rm = d["r_i"], d["r_m"]
first, second = d["t"] <= 500, d["t"] > 500


def tail(r):
    v = np.quantile(r, q)                      # same interpolation as PERCENTILE.INC
    return -v, -r[r <= v].mean()


def coverage(r, var):
    T, X = len(r), int((r < -var).sum())
    qh = X / T
    lr = -2 * ((T - X) * np.log((1 - q) / (1 - qh)) + X * np.log(q / qh))
    lr = abs(lr)                               # rounding can give a tiny negative value
    return T, X, lr, chi2.sf(lr, 1)


for n, r in (("I", ri), ("M", rm)):
    v, e = tail(r[first])
    normal = z * r[first].std() - r[first].mean()
    T, X, lr, p = coverage(r[second], v)
    Xn, lrn, pn = coverage(r[second], normal)[1:]
    out.update({f"SolThree{n}VaR": f(v), f"SolThree{n}ES": f(e), f"SolThree{n}Ratio": f(e / v), f"SolThree{n}X": str(X), f"SolThree{n}LR": f(lr), f"SolThree{n}P": f(p), f"SolThree{n}Sd": f(r[first].std()), f"SolThree{n}Mean": f(r[first].mean()),
                f"SolThree{n}Norm": f(normal), f"SolThree{n}NormES": f(norm.pdf(z) / q * r[first].std() - r[first].mean()), f"SolThree{n}Xn": str(Xn), f"SolThree{n}LRn": f(lrn), f"SolThree{n}Pn": f(pn), f"SolThree{n}Tail": str(int((r[first] <= np.quantile(r[first], q)).sum()))})
ok = [x for x in range(1, 80) if -2 * ((500 - x) * np.log(0.95 / (1 - x / 500)) + x * np.log(q / (x / 500))) < chi2.ppf(0.95, 1)]
out.update(SolThreeLow=str(ok[0]), SolThreeHigh=str(ok[-1]))

# Problem 4


def quantile_regression(y, x, q):
    X = np.column_stack([np.ones(len(y)), x])
    return linprog(np.asarray(y), A_eq=X.T, b_eq=q * X.sum(axis=0), bounds=(0, 1), method="highs").eqlin.marginals


a, b = quantile_regression(rm, ri, q)
ols = np.polyfit(ri, rm, 1)
u = rm - a - b * ri
loss = float(np.sum(u * (q - (u < 0))))
v, med = tail(ri)[0], ri.median()
out.update(SolFourA=f(a), SolFourB=f(b, 3), SolFourOls=f(ols[0], 3), SolFourOlsA=f(ols[1]), SolFourLoss=f(loss, 1), SolFourBelow=str(int((u < -1e-9).sum())), SolFourVaR=f(v), SolFourMed=f(med), SolFourD=f(b * (v + med)),
           SolFourCoD=f(-(a - b * v)), SolFourCoM=f(-(a + b * med)), SolFourRho=f(ri.corr(rm), 3), SolFourSm=f(rm.std()), SolFourGauss=f(z * ri.corr(rm) * rm.std()), SolFourVaRm=f(tail(rm)[0]), SolFourSdi=f(ri.std()), SolFourZs=f(z * ri.std()), SolFourDist=f(v + med))
fig, ax = plt.subplots(figsize=(5.0, 2.6))
ax.scatter(ri, rm, s=5, color=GREY, alpha=0.6, lw=0)
g = np.array([ri.min(), ri.max()])
ax.plot(g, ols[1] + ols[0] * g, color=NAVY, label="Least squares")
ax.plot(g, a + b * g, color=RED, ls="--", label="$q=5\\%$")
ax.axvline(-v, color=AMBER, lw=0.9, ls=":")
ax.set_xlabel("$r_i$ (%)"); ax.set_ylabel("$r_m$ (%)"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("figures/sol_p4.pdf")

with tempfile.TemporaryDirectory() as tmp:
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=batchmode", f"-output-directory={tmp}", "week07_lecture_notes.tex"], capture_output=True)
    aux = open(os.path.join(tmp, "week07_lecture_notes.aux"), encoding="utf-8").read()
for name, number in re.findall(r"\\newlabel\{eq:(\w+)\}\{\{([\d.]+)\}", aux):
    word = re.sub("1$", "One", re.sub("2$", "Two", re.sub("3$", "Three", name)))
    out["Eq" + word[0].upper() + word[1:]] = f"notes eq.~({number})"
with open("solution_numbers.tex", "w") as h:
    h.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
print({k: v for k, v in out.items() if not k.startswith("Eq")})
