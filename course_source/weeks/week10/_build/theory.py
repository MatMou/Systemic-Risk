"""Toy numbers and figures of the theory chapters. Run from the week10 folder."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, norm

NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
f = lambda v, d=2: f"{v:.{d}f}"
out = {}
# chapter 1: one bank, one portfolio of 100, three years
b0, bg, bu, lgd, ead, y0 = -4.0, -0.25, 0.20, 0.45, 100.0, 1.0
gdp, une = np.array([-2.0, -4.0, 0.0]), np.array([1.5, 2.5, 1.0])
pd_ = 1 / (1 + np.exp(-(b0 + bg * gdp + bu * une)))
perf, cet, rows = ead, 8.0, []
for t in range(3):
    default = perf * pd_[t]
    loss = lgd * default
    perf -= default
    cet += y0 - loss
    rows.append((t + 1, gdp[t], une[t], 100 * pd_[t], loss, y0 - loss, cet))
with open("tables/theory_projection.tex", "w") as h:
    h.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nYear & GDP growth (\\%) & Unemployment (change) & $PD_t$ (\\%) & Loss & $Y_t-\\text{Loss}_t$ & CET1 \\\\\n\\midrule\n")
    for r in rows:
        h.write(f"{r[0]} & {r[1]:.1f} & {r[2]:.1f} & {r[3]:.2f} & {r[4]:.2f} & {r[5]:.2f} & {r[6]:.2f} \\\\\n".replace("-", "$-$"))
    h.write("\\bottomrule\n\\end{tabular}\n")
r0, rT, wT = 8 / 60, cet / 66, 66
out.update(ToyPdBase=f(100 / (1 + np.exp(-b0))), ToyLossSum=f(sum(r[4] for r in rows)), ToyCetT=f(cet), ToyRatioZero=f(100 * r0, 1), ToyRatioT=f(100 * rT, 1), ToyDrop=f(100 * (r0 - rT), 1), ToyDropCap=f(100 * (8 - cet) / wT, 1), ToyDropRwa=f(100 * r0 * 6 / wT, 1))
assert abs((r0 - rT) - ((8 - cet) / wT + r0 * 6 / wT)) < 1e-12
peak = pd_[1]
out.update(ToyPeak=f(100 * peak), ToySlope=f(100 * 0.25 * peak * (1 - peak)), ToySlopeCalm=f(100 * 0.25 * 0.01799 * (1 - 0.01799)), ToySeLoss=f(rows[1][4] * (1 - peak) * 0.3), ToySeRel=f(100 * (1 - peak) * 0.3, 0), ToyLossPeak=f(rows[1][4]))
# chapter 2: two banks, two assets
A, E0 = np.array([100., 100]), np.array([4., 5])
W, s, psi = np.array([[0.6, 0.4], [0.2, 0.8]]), np.array([0.05, 0]), np.array([0.0004, 0.0002])
L1 = A * (W @ s)
sales = (A / E0 - 1) * L1
sold = W.T @ sales
fall = psi * sold
L2 = A * (W @ fall)
E1, E2 = E0 - L1, E0 - L1 - L2
claim, rec = 10.0, 0.6
L3 = np.array([0, claim * (1 - rec)])
E3 = E2 - L3
out.update(ToyLoneA=f(L1[0], 1), ToyLoneB=f(L1[1], 1), ToySaleA=f(sales[0], 0), ToySaleB=f(sales[1], 0), ToySoldA=f(sold[0], 1), ToySoldB=f(sold[1], 1), ToyFallA=f(100 * fall[0], 2), ToyFallB=f(100 * fall[1], 2), ToyLtwoA=f(L2[0], 2), ToyLtwoB=f(L2[1], 2),
           ToyEtwoA=f(E2[0], 2), ToyEtwoB=f(E2[1], 2), ToyEthreeB=f(E3[1], 2), ToyAmpTwo=f((L1.sum() + L2.sum()) / L1.sum(), 2), ToyAmp=f((L1.sum() + L2.sum() + L3.sum()) / L1.sum(), 2))
out.update(ToyCritical=f(E1[0] / L2[0], 2))
assert E2[0] < 0 < E2[1] and E3[1] < 0
# chapter 3
w, S = np.array([60., 40]), np.array([[0.0016, 0.0004], [0.0004, 0.0004]])
v = w @ S @ w
star = 8 * S @ w / v
dist = 8 / np.sqrt(v)
out.update(ToySone=f(100 * star[0], 1), ToyStwo=f(100 * star[1], 1), ToyDist=f(dist, 2), ToyVol=f(np.sqrt(v), 2), ToyProb=f(100 * norm.sf(dist), 2), ToyRegion=f(100 * chi2.sf(dist**2, 2), 1), ToyLossOne=f(60 * star[0], 1), ToyLossTwo=f(40 * star[1], 1), ToyAlone=f(100 * 8 / 60, 1))
alone = np.array([8 / 60, 0])
out.update(ToyAloneDist=f(np.sqrt(alone @ np.linalg.solve(S, alone)), 2))
assert abs(np.sqrt(star @ np.linalg.solve(S, star)) - dist) < 1e-12
fig, ax = plt.subplots(figsize=(5.0, 3.3))
t = np.linspace(0, 2 * np.pi, 400)
C = np.linalg.cholesky(S)
for k, c, l in ((1, GREY, "Distance 1"), (2, GREY, "Distance 2"), (dist, NAVY, f"Distance {dist:.2f}")):
    e = 100 * k * C @ np.vstack([np.cos(t), np.sin(t)])
    ax.plot(e[0], e[1], color=c, lw=1.4 if c == NAVY else 0.8, ls="-" if c == NAVY else ":", label=l if c == NAVY else None)
g = np.linspace(4, 15, 10)
ax.plot(g, (8 - 0.6 * g) / 0.4, color=RED, ls="--", label="Loss equals equity")
ax.plot(100 * star[0], 100 * star[1], "o", color=NAVY, ms=6)
ax.annotate(r"$\mathbf{s}^*$", (100 * star[0], 100 * star[1]), xytext=(6, 6), textcoords="offset points")
ax.plot(100 * alone[0], 0, "s", color=AMBER, ms=5)
ax.annotate("factor 1 alone", (100 * alone[0], 0), xytext=(-6, -12), textcoords="offset points", fontsize=8, ha="right")
ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
ax.set_xlim(-13, 16); ax.set_ylim(-7, 8)
ax.set_xlabel("Factor 1 (%)"); ax.set_ylabel("Factor 2 (%)"); ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig("figures/theory_reverse.pdf")
with open("theory_numbers.tex", "w") as h:
    h.writelines(f"\\newcommand{{\\{k}}}{{{v_}}}\n" for k, v_ in out.items())
print(out); print(open("tables/theory_projection.tex").read())
