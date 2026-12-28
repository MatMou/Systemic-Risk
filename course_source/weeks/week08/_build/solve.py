"""Compute every numerical answer of problem set 8 from week08_data.xlsx.
Run from the week08 folder: python _build/solve.py"""
import os
import re
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import norm

BOOK, out = "week08_data.xlsx", {}
NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
f = lambda v, d=2: f"{v:.{d}f}"
q, z = 0.05, norm.ppf(0.95)
e = norm.pdf(z) / q

# Problem 1: ten equally likely scenarios, q = 20%, weights 0.6 and 0.4
r1 = np.array([3, 1, -2, 2, -6, 0, 4, 1, -5, 2.])
r2 = np.array([1, 4, -3, 0, 1, 3, 1, -8, -9, 5.])
rm = 0.6 * r1 + 0.4 * r2
tail = rm.argsort()[:2]
es = lambda r: -np.sort(r)[:2].mean()
out.update(SolOneRm=", ".join(f(x, 1) for x in rm).replace("-", "$-$"), SolOneTail=" and ".join(str(i + 1) for i in sorted(tail)), SolOneESm=f(es(rm)), SolOneMa=f(-r1[tail].mean()), SolOneMb=f(-r2[tail].mean()), SolOneEa=f(es(r1)), SolOneEb=f(es(r2)),
           SolOneSum=f(0.6 * es(r1) + 0.4 * es(r2)), SolOneSa=f(100 * 0.6 * -r1[tail].mean() / es(rm), 0), SolOneSb=f(100 * 0.4 * -r2[tail].mean() / es(rm), 0))

# Problem 2: sigma_m = 1.5
for n, rho, s in (("A", 0.7, 2.0), ("B", 0.5, 3.5)):
    out.update({f"SolTwoD{n}": f(z * rho * 1.5), f"SolTwoM{n}": f(e * rho * s), f"SolTwoB{n}": f(rho * s / 1.5, 3)})
out.update(SolTwoLimit=f(0.7 * 2 / 0.5), SolTwoRatio=f(0.7 / 0.5), SolTwoVol=f(3.5 / 2))

# Problem 3
D, V, b = np.array([1200., 500, 300]), np.array([100., 100, 10]), np.array([1.0, 1.4, 1.8])
lr = 1 - 0.6**b
s = 0.08 * D - 0.92 * V * (1 - lr)
x = s / (0.08 + 0.92 * (1 - lr))
for i, n in enumerate("ABC"):
    out.update({f"SolThreeL{n}": f(100 * lr[i], 1), f"SolThreeS{n}": f(s[i], 1), f"SolThreeV{n}": f(V[i] * (1 - lr[i]), 1), f"SolThreeP{n}": f(100 * max(s[i], 0) / np.maximum(s, 0).sum(), 0), f"SolThreeX{n}": f(x[i], 1), f"SolThreeN{n}": f(0.08 * D[i] - 0.92 * V[i], 1), f"SolThreeK{n}": f(D[i] / V[i], 1), f"SolThreeT{n}": f(11.5 * (1 - lr[i]), 1)})
merged = s[1] + s[2]
Vm, lm = V[1] + V[2], (V[1] * lr[1] + V[2] * lr[2]) / (V[1] + V[2])
assert abs(0.08 * (D[1] + D[2]) - 0.92 * Vm * (1 - lm) - merged) < 1e-9
out.update(SolThreeMerged=f(merged, 1), SolThreeAfter=f(s[0] + max(merged, 0), 1), SolThreeSurplus=f(-s[1], 1), SolThreeLm=f(100 * lm, 1), SolThreeTotal=f(np.maximum(s, 0).sum(), 1))

# Problem 4
d = pd.read_excel(BOOK, sheet_name="P4_returns")
r, m = d["r_i"].to_numpy(), d["r_m"].to_numpy()


def variance_path(c, r):
    return lfilter([1], [1, -c[3]], np.r_[np.var(r, ddof=1), c[0] + (c[1] + c[2] * (r[:-1] < 0)) * r[:-1]**2])


def loss(c, r):
    if min(c) < 0 or c[0] == 0 or c[1] + c[2] / 2 + c[3] >= 0.9999:
        return 1e10
    v = variance_path(c, r)
    return 0.5 * np.sum(np.log(v) + r**2 / v)


fit = min((minimize(loss, st, args=(r,), method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-7, "fatol": 1e-7}) for st in ([0.05, 0.05, 0.10, 0.85], [0.03, 0.03, 0.08, 0.9])), key=lambda o: o.fun)
c = fit.x
v = variance_path(c, r)
kap = c[1] + c[2] / 2 + c[3]
rho = np.corrcoef(r, m)[0, 1]
mes = e * rho * np.sqrt(v)
cut = np.quantile(m, q)
hist = -r[m <= cut].mean()
sd_tail = r[m <= cut].std(ddof=1)
start = -loss([0.05, 0.05, 0.10, 0.85], r)
out.update(SolFourCZero=f(c[0], 3), SolFourCOne=f(c[1], 3), SolFourCTwo=f(c[2], 3), SolFourCThree=f(c[3], 3), SolFourLik=f(-fit.fun, 1), SolFourStart=f(start, 1), SolFourKap=f(kap, 3), SolFourLong=f(np.sqrt(c[0] / (1 - kap))), SolFourSd=f(r.std(ddof=1)), SolFourRho=f(rho, 3),
           SolFourMax=f(mes.max()), SolFourMaxDay=str(int(mes.argmax()) + 1), SolFourMin=f(mes.min()), SolFourMinDay=str(int(mes.argmin()) + 1), SolFourMean=f(mes.mean()), SolFourHist=f(hist), SolFourSe=f(sd_tail / np.sqrt((m <= cut).sum())), SolFourConst=f(e * rho * r.std(ddof=1)),
           SolFourN=str(int((m <= cut).sum())), SolFourSmax=f(np.sqrt(v.max())), SolFourSmin=f(np.sqrt(v.min())), SolFourResp=f((c[1] + c[2]) / c[1], 0))
fig, ax = plt.subplots(figsize=(5.4, 2.4))
ax.plot(d["t"], mes, color=NAVY, lw=0.9, label="Dynamic")
ax.axhline(hist, color=AMBER, ls="--", lw=1, label="Historical")
ax.set_xlabel("Day"); ax.set_ylabel("MES (%)"); ax.set_ylim(0, None); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("figures/sol_p4.pdf")

with tempfile.TemporaryDirectory() as tmp:
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=batchmode", f"-output-directory={tmp}", "week08_lecture_notes.tex"], capture_output=True)
    aux = open(os.path.join(tmp, "week08_lecture_notes.aux"), encoding="utf-8").read()
for name, number in re.findall(r"\\newlabel\{eq:(\w+)\}\{\{([\d.]+)\}", aux):
    out["Eq" + name[0].upper() + name[1:]] = f"notes eq.~({number})"
with open("solution_numbers.tex", "w") as h:
    h.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
print({k: v for k, v in out.items() if not k.startswith("Eq")})
