"""Toy numbers and figures of the theory chapters. Run from the week08 folder."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
f = lambda v, d=2: f"{v:.{d}f}"
out = {}
q, z = 0.05, norm.ppf(0.95)
e = norm.pdf(z) / q
out.update(ToyFactor=f(e, 3), ToyZ=f(z, 3), ToyMES=f(e * 0.6 * 2))
# chapter 1: two institutions, equal weights, sigma 2 and 4, correlation 0.25
w, s = np.array([0.5, 0.5]), np.array([2.0, 4.0])
C = np.outer(s, s) * np.array([[1, 0.25], [0.25, 1]])
sm = np.sqrt(w @ C @ w)
beta = C @ w / sm**2
mes = beta * e * sm
out.update(ToySm=f(sm), ToyESm=f(e * sm), ToyBetaA=f(beta[0]), ToyBetaB=f(beta[1]), ToyMESA=f(mes[0]), ToyMESB=f(mes[1]), ToyESA=f(e * 2), ToyESB=f(e * 4), ToyESsum=f(e * 3), ToyCovA=f((C @ w)[0], 0), ToyCovB=f((C @ w)[1], 0), ToyVarm=f(sm**2, 0))
assert abs(w @ mes - e * sm) < 1e-12
# chapter 2: GJR-GARCH
c0, c1, c2, c3 = 0.02, 0.02, 0.12, 0.90
upd = lambda v, r: c0 + (c1 + c2 * (r < 0)) * r**2 + c3 * v
kappa = c1 + c2 / 2 + c3
bar = c0 / (1 - kappa)
up, down = upd(1, 2), upd(1, -2)
out.update(ToyKappa=f(kappa), ToyBar=f(bar), ToyUp=f(up), ToyDown=f(down), ToyDownVol=f(np.sqrt(down)), ToyForecast=f(bar + kappa**20 * (down - bar)), ToyHalf=f(np.log(0.5) / np.log(kappa), 0), ToyMESlow=f(e * 0.6), ToyMEShigh=f(e * 0.6 * np.sqrt(down)))
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
r = np.linspace(-4, 4, 401)
ax[0].plot(r, [upd(1, x) for x in r], color=NAVY)
ax[0].plot(r, c0 + (c1 + c2 / 2) * r**2 + c3, color=GREY, ls="--", lw=1)
ax[0].set_xlabel("Return $r_{t-1}$ (%)"); ax[0].set_ylabel(r"Next variance $\sigma_t^2$")
h = np.arange(0, 151)
for start, color in ((down, RED), (0.5, NAVY)):
    ax[1].plot(h + 1, bar + kappa**h * (start - bar), color=color)
ax[1].axhline(bar, color=GREY, lw=0.9, ls=":")
ax[1].set_xlabel("Horizon $h$ (days)"); ax[1].set_ylabel("Expected variance"); ax[1].set_ylim(0.4, 1.6)
fig.tight_layout(); fig.savefig("figures/theory_garch.pdf")
# chapter 3: SRISK
lr = lambda b, d=0.4: 1 - np.exp(np.log(1 - d) * b)
srisk = lambda D, V, b, d=0.4, k=0.08: k * D - (1 - k) * V * (1 - lr(b, d))
out.update(ToyLR=f(100 * lr(1.5), 1), ToySRISK=f(srisk(900, 60, 1.5), 1), ToyNow=f(0.08 * 900 - 0.92 * 60, 1), ToyCrisis=f(0.92 * 60 * lr(1.5), 1), ToyVafter=f(60 * (1 - lr(1.5)), 1), ToyLev=f(900 / 60, 0),
           ToyBreakNow=f(0.92 / 0.08, 1), ToyBreak=f(0.92 / 0.08 * (1 - lr(1.5)), 1), ToyBreakOne=f(0.92 / 0.08 * 0.6, 1), ToyIssue=f(srisk(900, 60, 1.5) / (0.08 + 0.92 * (1 - lr(1.5))), 1))
x = srisk(900, 60, 1.5) / (0.08 + 0.92 * (1 - lr(1.5)))
assert abs(srisk(900 - x, 60 + x, 1.5)) < 1e-9
fig, ax = plt.subplots(figsize=(5.2, 2.7))
L = np.linspace(0, 30, 301)
for b, color, style in ((0.5, NAVY, "-"), (1.0, AMBER, "--"), (1.5, RED, "-.")):
    ax.plot(L, 0.08 * L - 0.92 * (1 - lr(b)), color=color, ls=style, label=rf"$\beta_i={b}$")
ax.axhline(0, color=GREY, lw=0.8)
ax.set_xlabel("Leverage $D_i/V_i$"); ax.set_ylabel("$SRISK_i/V_i$"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("figures/theory_srisk.pdf")
# chapter 4: three institutions, sigma_m = 1.2
rho, sig = np.array([0.8, 0.5, 0.6]), np.array([1.5, 4.0, 2.5])
D, V = np.array([1000, 50, 800.]), np.array([120, 10, 40.])
b = rho * sig / 1.2
cols = {"dcovar": z * rho * 1.2, "mes": e * rho * sig, "srisk": srisk(D, V, b)}
rank = {k: (-v).argsort().argsort() + 1 for k, v in cols.items()}
spear = lambda a, c: 1 - 6 * np.sum((rank[a] - rank[c])**2) / (3 * 8)
out.update(ToySpearCM=f(spear("dcovar", "mes"), 1), ToySpearCS=f(spear("dcovar", "srisk"), 1), ToySpearMS=f(spear("mes", "srisk"), 1))
with open("tables/theory_ranks.tex", "w") as h_:
    h_.write("\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n & $\\rho_{im}$ & $\\sigma_i$ & $\\beta_i$ & $D_i$ & $V_i$ & $\\Delta CoVaR_i$ & $MES_i$ & $SRISK_i$ \\\\\n\\midrule\n")
    for i, n in enumerate("ABC"):
        h_.write(f"{n} & {rho[i]:.1f} & {sig[i]:.1f} & {b[i]:.2f} & {D[i]:.0f} & {V[i]:.0f} & " + " & ".join(f"{cols[k][i]:.2f} ({rank[k][i]})" for k in cols) + " \\\\\n")
    h_.write("\\bottomrule\n\\end{tabular}\n")
with open("theory_numbers.tex", "w") as h_:
    h_.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
print(out, rank)
