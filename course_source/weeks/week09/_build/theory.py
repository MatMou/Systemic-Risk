"""Toy numbers and figures of the theory chapters. Run from the week09 folder."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
f = lambda v, d=2: f"{v:.{d}f}"
out = {}
# chapter 1: PD(k) = exp(-a k), a = 50, c = 0.02, Hp = 0.1, Hx = 0.3
a, c, Hp, Hx = 50, 0.02, 0.1, 0.3
kp, ks = np.log(a * Hp / c) / a, np.log(a * (Hp + Hx) / c) / a
assert abs(c - a * np.exp(-a * ks) * (Hp + Hx)) < 1e-12
out.update(ToyKp=f(100 * kp, 1), ToyKs=f(100 * ks, 1), ToyPDp=f(100 * np.exp(-a * kp), 2), ToyPDs=f(100 * np.exp(-a * ks), 2), ToyTax=f(Hx * np.exp(-a * ks), 4))
# chapter 2
cond = lambda pd, rho, p=0.999: norm.cdf((norm.ppf(pd) + np.sqrt(rho) * norm.ppf(p)) / np.sqrt(1 - rho))
K = lambda pd, rho, lgd: lgd * (cond(pd, rho) - pd)
out.update(ToyCond=f(100 * cond(0.01, 0.2), 1), ToyK=f(100 * K(0.01, 0.2, 0.45), 1), ToyEL=f(100 * 0.45 * 0.01), ToyRW=f(1250 * K(0.01, 0.2, 0.45), 0), ToyKtwo=f(100 * K(0.02, 0.2, 0.45), 1), ToyKrel=f(100 * (K(0.02, 0.2, 0.45) / K(0.01, 0.2, 0.45) - 1), 0), ToyKrho=f(100 * K(0.01, 0.1, 0.45), 1))
pa = cond(0.01, 0.2)
out.update(ToyGranSmall=f(45 * np.sqrt(pa * (1 - pa) / 100), 1), ToyGranLarge=f(45 * np.sqrt(pa * (1 - pa) / 10000), 2))
fig, ax = plt.subplots(figsize=(5.0, 2.7))
g = np.linspace(0.0005, 0.12, 300)
for rho, color, style in ((0.1, NAVY, "-"), (0.2, AMBER, "--"), (0.3, RED, "-.")):
    ax.plot(100 * g, 100 * K(g, rho, 0.45), color=color, ls=style, label=rf"$\rho={rho}$")
ax.set_xlabel("Probability of default (%)"); ax.set_ylabel("Capital $K$ (% of exposure)"); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("figures/theory_capital.pdf")
# chapter 3
mu, sd, kr = 0.01, 0.03, 0.07
p = lambda k, sd=sd: norm.cdf(-(k + mu) / sd)
sur = lambda h, sd=sd: -mu - sd * norm.ppf(p(kr, sd) / h) - kr
out.update(ToyPDr=f(100 * p(kr), 2), ToyPDsys=f(100 * p(kr) / 2, 2), ToySur=f(100 * sur(2)), ToySurFour=f(100 * sur(4)), ToySurVol=f(100 * sur(2, 0.04)), ToySurLow=f(100 * sur(2, 0.02), 1), ToySurHigh=f(100 * sur(8, 0.04), 1))
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
h = np.linspace(1, 8, 200)
for s, color, style in ((0.02, NAVY, "-"), (0.03, AMBER, "--"), (0.04, RED, "-.")):
    ax[0].plot(h, 100 * sur(h, s), color=color, ls=style, label=rf"$\sigma={100*s:.0f}\%$")
ax[0].set_xlabel("Relative impact $H_S/H_R$"); ax[0].set_ylabel("Surcharge (% points)"); ax[0].legend(frameon=False, fontsize=8)
sc = np.arange(0, 630)
ax[1].step(sc, np.select([sc >= 530, sc >= 430, sc >= 330, sc >= 230, sc >= 130], [3.5, 2.5, 2.0, 1.5, 1.0], 0), color=NAVY, where="post")
ax[1].set_xlabel("Score (basis points)"); ax[1].set_ylabel("Surcharge (% of RWA)")
fig.tight_layout(); fig.savefig("figures/theory_surcharge.pdf")


# chapter 4: artificial credit cycle
def hp(x, lam=4e5):
    D = np.diff(np.eye(len(x)), 2, axis=0)
    return np.linalg.solve(np.eye(len(x)) + lam * D.T @ D, x)


t = np.arange(160)
x = 100 + 0.2 * t + np.interp(t, [0, 60, 100, 130, 160], [0, 0, 50, 0, 0])
one = np.array([hp(x[:s + 1])[-1] if s >= 39 else np.nan for s in t])
two = hp(x)
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
ax[0].plot(t, x, color=NAVY, label="Ratio"); ax[0].plot(t, one, color=RED, ls="--", label="One-sided trend"); ax[0].plot(t, two, color=GREY, ls="-.", label="Two-sided trend")
ax[0].set_xlabel("Quarter"); ax[0].set_ylabel("% of GDP"); ax[0].legend(frameon=False, fontsize=7)
ax[1].plot(t, x - one, color=RED, ls="--", label="One-sided"); ax[1].plot(t, x - two, color=GREY, ls="-.", label="Two-sided"); ax[1].axhline(0, color="k", lw=0.6)
ax[1].set_xlabel("Quarter"); ax[1].set_ylabel("Gap (% points)"); ax[1].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig("figures/theory_gap.pdf")
gap = x - one
out.update(ToyGapPeak=f(np.nanmax(gap), 0), ToyGapPeakQ=str(int(np.nanargmax(gap))), ToyGapLow=f(np.nanmin(gap), 0), ToyGapNeg=str(int((gap[100:] < -0.5).sum())), ToyGapTwoPeak=f((x - two)[100], 0), ToyGapOneHundred=f(gap[100], 0))
with open("theory_numbers.tex", "w") as h_:
    h_.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
print(out)
