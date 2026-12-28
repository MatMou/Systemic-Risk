"""Toy numbers and figures of the theory chapters. Run from the week07 folder."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2, norm

NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
f = lambda v, d=2: f"{v:.{d}f}"
out = {}
q, z = 0.05, norm.ppf(0.95)
out.update(ToyZ=f(z, 3), ToyPhi=f(norm.pdf(z), 4), ToyESfactor=f(norm.pdf(z) / q, 3), ToyVaR=f(2 * z), ToyES=f(2 * norm.pdf(z) / q), ToyESratio=f(norm.pdf(z) / q / z))
# two loans
p = 0.04
one, two = 2 * p * (1 - p), p**2
out.update(ToyLoanOne=f(100 * one), ToyLoanTwo=f(100 * two), ToyLoanAny=f(100 * (one + two)), ToyLoanES=f((two * 200 + (q - two) * 100) / q, 1), ToyLoanSingle=f(p * 100 / q, 0))


def kupiec(X, T, q):
    qh = X / T
    return -2 * (T * 0 + (T - X) * np.log(1 - q) + X * np.log(q) - (T - X) * np.log(1 - qh) - X * np.log(qh))


lr = kupiec(20, 250, q)
out.update(ToyLR=f(lr), ToyLRp=f(100 * chi2.sf(lr, 1), 1), ToyCrit=f(chi2.ppf(0.95, 1)))
accept = [x for x in range(1, 60) if kupiec(x, 250, q) < chi2.ppf(0.95, 1)]
out.update(ToyLow=str(accept[0]), ToyHigh=str(accept[-1]))
# standard error of a historical VaR, normal returns, sigma = 2, T = 250
out.update(ToySeVaR=f(np.sqrt(q * (1 - q) / 250) / (norm.pdf(z) / 2)))
# check loss, five observations
y = np.array([-6., -3, -1, 2, 5])
loss = lambda c, q: np.sum((y - c) * (q - (y - c < 0)))
for c, w in ((-6, "A"), (-4, "B"), (-3, "C"), (-1, "D")):
    out["ToyLoss" + w] = f(loss(c, 0.2), 1)
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
u = np.linspace(-3, 3, 301)
ax[0].plot(u, u * (0.5 - (u < 0)), color=GREY, label="$q=0.5$")
ax[0].plot(u, u * (0.05 - (u < 0)), color=NAVY, label="$q=0.05$")
ax[0].set_xlabel("Residual $u$"); ax[0].set_ylabel(r"$\chi_q(u)$"); ax[0].legend(frameon=False, fontsize=8)
c = np.linspace(-8, 6, 561)
ax[1].plot(c, [loss(v, 0.2) for v in c], color=NAVY)
ax[1].axvspan(-6, -3, color=AMBER, alpha=0.25, lw=0)
ax[1].set_xlabel("Constant $c$"); ax[1].set_ylabel("Sum of check losses")
fig.tight_layout(); fig.savefig("figures/theory_check.pdf")
# Gaussian CoVaR
rho, sm, si = 0.6, 1.5, 3.0
out.update(ToyDelta=f(z * rho * sm), ToyCoVaR=f(z * sm * (rho + np.sqrt(1 - rho**2))), ToyMed=f(z * sm * np.sqrt(1 - rho**2)), ToyVaRm=f(z * sm), ToyVaRi=f(z * si), ToyB=f(rho * sm / si), ToyReverse=f(z * rho * si),
           ToyCoVaRnine=f(z * sm * (0.95 + np.sqrt(1 - 0.95**2))), ToyCoVaRseven=f(z * sm * np.sqrt(2)))
r = np.linspace(0, 1, 401)
fig, ax = plt.subplots(figsize=(5.0, 2.7))
ax.plot(r, z * (r + np.sqrt(1 - r**2)), color=NAVY, label=r"$CoVaR$ in distress")
ax.plot(r, z * r, color=AMBER, ls="--", label=r"$\Delta CoVaR$")
ax.axhline(z, color=GREY, lw=0.9, ls=":", label=r"$VaR_m$")
ax.axvline(1 / np.sqrt(2), color=RED, lw=0.8, ls=":")
ax.set_xlabel(r"Correlation $\rho_{im}$"); ax.set_ylabel(r"Multiple of $\sigma_m$"); ax.set_ylim(0, 2.6)
ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.02, 0.47))
fig.tight_layout(); fig.savefig("figures/theory_covar.pdf")
# precision of a quantile regression slope relative to least squares, normal errors
rel = lambda q: np.sqrt(q * (1 - q)) / norm.pdf(norm.ppf(q))
out.update(ToyRelFive=f(rel(0.05)), ToyRelOne=f(rel(0.01)), ToyRelHalf=f(rel(0.5)), ToyRelFiveSq=f(rel(0.05)**2, 1), ToyRelOneSq=f(rel(0.01)**2, 1))
# mechanical link: weight 10%, sigma_i 4, sigma_R 2.5
w, si, sr = 0.1, 4, 2.5
D = lambda rr: z * (w * si + (1 - w) * rr * sr)
out.update(ToyMechZero=f(D(0)), ToyMechHalf=f(D(0.5)), ToyMechShare=f(100 * D(0) / D(0.5), 0))
with open("theory_numbers.tex", "w") as h:
    h.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
print(out)
