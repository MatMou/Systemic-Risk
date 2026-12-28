"""Toy numbers and theory figures of chapters 1 to 4. Run from week03."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
C, I, D, S, KAPPA, G = 20.0, 80.0, 90.0, 0.0, 0.25, 0.4


def theta_s(D, S, C, I):
    return (D + S - C) / I


def theta_n(n, D=D, S=S):
    """Failure threshold for a withdrawing share n."""
    return theta_s(D, S, C, I) + KAPPA * np.maximum(n * D - C, 0) / I


star, sig = theta_n(1 - G), 0.02
xstar = star + sig * norm.ppf(1 - G)
out = {"ToyNlow": f"{100*norm.cdf(1):.1f}", "ToyNhigh": f"{100*norm.cdf(-1):.1f}",
       "ToySol": f"{theta_s(D, S, C, I):.3f}", "ToyStar": f"{star:.3f}", "ToyAll": f"{theta_n(1):.3f}", "ToyX": f"{xstar:.3f}",
       "ToyStarS": f"{theta_n(1 - G, 70, 20):.3f}", "ToyStarCash": f"{(90 - 25 + KAPPA * (0.6 * 90 - 25)) / 75:.3f}", "ToyFree": f"{100*C/D:.1f}",
       "ToyRateSol": f"{100*(1 - theta_s(D, S, C, I))/6:.2f}", "ToyRateStar": f"{100*(1 - star)/6:.2f}"}
with open("theory_numbers.tex", "w") as f:
    f.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
print(out)


def failure_given_signal(x):
    """Fundamental below which the bank fails if creditors withdraw below signal x."""
    return brentq(lambda t: t - theta_n(norm.cdf((x - t) / sig)), 0.5, 2)


rows, high, low = [], theta_n(1), theta_s(D, S, C, I)
for step in range(41):
    if step in (0, 1, 2, 5, 10, 20, 40):
        rows.append(f"{step} & {high:.4f} & {low:.4f} \\\\")
    high, low = (failure_given_signal(t + sig * norm.ppf(1 - G)) for t in (high, low))
with open("tables/theory_iteration.tex", "w") as f:
    f.write("\\begin{tabular}{@{}rrr@{}}\n\\toprule\nRound & From ``all withdraw'' & From ``all stay'' \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("\n".join(rows))

fig, ax = plt.subplots(figsize=(5.4, 2.5))
t = np.linspace(0.9, 1.1, 400)
for s, c, ls in [(0.02, NAVY, "-"), (0.005, AMBER, "--")]:
    ax.plot(t, 100 * norm.cdf((1 - t) / s), color=c, ls=ls, label=rf"$\sigma_\varepsilon={s:g}$")
ax.axvline(1, color=GREY, lw=0.8, ls=":")
ax.set_xlabel(r"Fundamental $\theta$"); ax.set_ylabel(r"Withdrawals $n(\theta)$ (%)")
ax.set_xlim(0.9, 1.1); ax.set_ylim(0, 102); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("figures/theory_withdrawals.pdf")

fig, ax = plt.subplots(figsize=(5.8, 3.1))
n = np.linspace(0, 1, 400)
lo, hi = 0.82, 1.08
ax.fill_between(n, lo, theta_s(D, S, C, I), color=RED, alpha=0.18, lw=0)
ax.fill_between(n, theta_s(D, S, C, I), theta_n(n), color=AMBER, alpha=0.30, lw=0)
ax.plot(n, theta_n(n), color=NAVY)
ax.axhline(theta_s(D, S, C, I), color=RED, lw=1)
ax.plot([1 - G] * 2, [lo, star], color=GREY, ls=":", lw=1); ax.plot([0, 1 - G], [star] * 2, color=GREY, ls=":", lw=1)
ax.plot(1 - G, star, "o", color="black", ms=4)
ax.annotate(r"$\theta^*$", (0.01, star), xytext=(2, 3), textcoords="offset points")
ax.annotate(r"$\theta_s$", (0.01, theta_s(D, S, C, I)), xytext=(2, 3), textcoords="offset points")
ax.annotate(r"$1-g$", (1 - G, lo), xytext=(3, 3), textcoords="offset points")
ax.text(0.30, 1.03, "Survives", ha="center"); ax.text(0.30, 0.845, "Insolvent", ha="center")
ax.text(0.86, 0.915, "Solvent but\nfails", ha="center", va="center")
ax.set_xlim(0, 1); ax.set_ylim(lo, hi)
ax.set_xlabel("Share of uninsured creditors who withdraw, $n$"); ax.set_ylabel(r"Fundamental $\theta$")
fig.tight_layout(); fig.savefig("figures/theory_threshold.pdf")
