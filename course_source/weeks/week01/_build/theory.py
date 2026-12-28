"""Toy numbers and theory figures of chapters 1, 3 and 4. Run from week01."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.stats import binom, multivariate_normal, norm

PD, RHO = 0.02, 0.3
NAVY, AMBER, GREY = "#1F3A5F", "#C8860D", "#8A94A3"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def cond_pd(f, rho=RHO, pd_=PD):
    return norm.cdf((norm.ppf(pd_) - np.sqrt(rho) * f) / np.sqrt(1 - rho))


def prob_at_least(m, n=10):
    """Probability of at least m defaults among n banks in the factor model."""
    return quad(lambda f: binom.sf(m - 1, n, cond_pd(f)) * norm.pdf(f), -9, 9, epsabs=1e-12, limit=200)[0]


x = norm.ppf(PD)
pd2 = multivariate_normal.cdf([x, x], cov=[[1, RHO], [RHO, 1]])
cov = pd2 - PD**2
sd = lambda n, c: 100 * np.sqrt(PD * (1 - PD) / n + (n - 1) / n * c)
out = {"ToyPDtwo": f"{pd2:.6f}", "ToyCov": f"{cov:.6f}", "ToySdTen": f"{sd(10, cov):.2f}", "ToySdThousand": f"{sd(1000, cov):.2f}",
       "ToySdTenInd": f"{sd(10, 0):.2f}", "ToySdThousandInd": f"{sd(1000, 0):.2f}", "ToySdLimit": f"{100*np.sqrt(cov):.2f}",
       "ToyCondBad": f"{100*cond_pd(norm.ppf(.01)):.1f}", "ToyCondMid": f"{100*cond_pd(0):.2f}",
       "ToyDefCorr": f"{cov/(PD*(1-PD)):.3f}",
       "ToyOneInd": f"{100*binom.sf(0,10,PD):.1f}", "ToyThreeInd": f"{100*binom.sf(2,10,PD):.2f}",
       "ToyOneFac": f"{100*prob_at_least(1):.1f}", "ToyThreeFac": f"{100*prob_at_least(3):.2f}"}
with open("theory_numbers.tex", "w") as f:
    f.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
print(out)

fig, ax = plt.subplots(figsize=(5.6, 2.6))
g = np.linspace(-4, 3, 300)
for rho, c, s in [(0.0, GREY, "--"), (0.1, AMBER, "-"), (0.3, NAVY, "-")]:
    ax.plot(g, 100 * cond_pd(g, rho), color=c, ls=s, label=rf"$\rho={rho:g}$")
ax.set_xlabel("Common factor $F$ (standard deviations)")
ax.set_ylabel("$PD(F)$ (%)")
ax.set_ylim(0); ax.set_xlim(-4, 3)
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("figures/theory_condpd.pdf")

a, c, hp, hx = 50, 1.0, 0.5, 1.0
k = np.linspace(0.04, 0.11, 300)
kp, ks = np.log(a * hp / c) / a, np.log(a * (hp + hx) / c) / a
fig, ax = plt.subplots(figsize=(5.6, 2.7))
ax.plot(100 * k, a * np.exp(-a * k) * hp, color=NAVY, label=r"Private marginal benefit $-PD'(k)H^p$")
ax.plot(100 * k, a * np.exp(-a * k) * (hp + hx), color=AMBER, label=r"Social marginal benefit $-PD'(k)(H^p+H^x)$")
ax.axhline(c, color=GREY, ls="--", label="Marginal cost $c$")
for v, t in [(kp, "$k^p$"), (ks, "$k^s$")]:
    ax.plot([100 * v] * 2, [0, c], color=GREY, lw=0.8, ls=":")
    ax.plot(100 * v, c, "o", color="black", ms=4)
    ax.annotate(t, (100 * v, c), xytext=(5, 6), textcoords="offset points")
ax.set_ylim(0, 5); ax.set_xlim(4, 11)
ax.set_xlabel("Capital ratio $k$ (%)"); ax.set_ylabel("Per unit of assets")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("figures/theory_capital.pdf")
