"""Toy numbers and theory figures of chapters 1 to 4. Run from week06."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.stats import poisson

NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
f = lambda v, d=2: f"{v:.{d}f}"
R0 = lambda z, J: z * poisson.cdf(J - 1, z)
freq = lambda R: 0.0 if R <= 1 else 1 - brentq(lambda q: q - np.exp(-R * (1 - q)), 0, 1 - 1e-9)

# chapter 1: check of the ring formula by direct computation
def ring_defaults(N, E, S):
    x, n = S - E, 0
    while n < N - 1 and x > E + 1e-12:
        x, n = x - E, n + 1
    return n
for S_ in np.linspace(1.05, 14, 200):
    assert ring_defaults(10, 1.0, S_) == max(min(9, int(np.ceil(round(S_ - 1, 9))) - 1), 0)

# chapter 2
J = 4
zg = np.arange(0.01, 10, 0.0005)
win = zg[R0(zg, J) > 1]
r3 = R0(3, J)
out = {"ToyRthree": f(r3), "ToyFthree": f(100 * freq(r3), 0), "ToyQthree": f(1 - freq(r3)), "ToyWlow": f(win.min()), "ToyWhigh": f(win.max()), "ToyRmax": f(R0(zg, J).max()),
       "ToyZmax": f(zg[R0(zg, J).argmax()], 1), "ToyPthree": f(poisson.cdf(3, 3), 3), "ToyRsix": f(R0(6, J)), "ToyExtent": f(100 * (1 - np.exp(-3)), 0),
       "ToyNine": f(100 * (1 - (1 - freq(r3)) ** 9), 1)}
# chapter 3
Lam = np.array([[0, .5, .3], [.4, 0, .4], [.6, .2, 0]])
E = np.array([10., 5, 5])
h1 = np.array([0.10, 0, 0])
inc, h, rounds = h1.copy(), h1.copy(), [h1.copy()]
for _ in range(500):
    inc = Lam @ inc
    h = h + inc
    rounds.append(h.copy())
exact = np.linalg.solve(np.eye(3) - Lam, h1)
assert np.allclose(h, exact) and h.max() < 1
eig = max(abs(np.linalg.eigvals(Lam)))
with open("tables/theory_debtrank.tex", "w") as g:
    g.write("\\begin{tabular}{@{}lrrr@{}}\n\\toprule\nRound $t$ & Bank 1 & Bank 2 & Bank 3 \\\\\n\\midrule\n" +
            "\n".join(f"{t + 1} & " + " & ".join(f"{100*v:.1f}" for v in rounds[t]) + " \\\\" for t in range(4)) + "\nLimit & " + " & ".join(f"{100*v:.1f}" for v in exact) + " \\\\\n\\bottomrule\n\\end{tabular}\n")
out.update(ToyEig=f(eig), ToyDR=f(100 * ((exact - h1) @ E) / E.sum(), 1), ToyHone=f(100 * exact[0], 1), ToyHtwo=f(100 * exact[1], 1), ToyHthree=f(100 * exact[2], 1),
           ToyDirect=f(100 * (h1 @ E) / E.sum(), 1), ToyAmp=f((exact @ E) / (h1 @ E), 1))
# chapter 4
out.update(ToySeHundred=f(100 * np.sqrt(.2 * .8 / 100), 1), ToySeThousand=f(100 * np.sqrt(.2 * .8 / 1000), 1), ToyInd=f(100 * np.sqrt((.92 * .08 + .78 * .22) / 1000)),
           ToyPair=f(100 * np.sqrt(.14 * .86 / 1000)), ToyGain=f((.92 * .08 + .78 * .22) / (.14 * .86), 1))
with open("theory_numbers.tex", "w") as g:
    g.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
print(out)

fig, ax = plt.subplots(figsize=(5.6, 2.6))
s = np.linspace(1, 14, 1301)
ax.step(s, [ring_defaults(10, 1.0, v) for v in s], color=NAVY, label="Ring", where="post")
ax.step(s, [9 if v > 10 else 0 for v in s], color=AMBER, ls="--", label="Complete network", where="post")
ax.set_xlabel("Shock $S$, in multiples of the equity of one bank"); ax.set_ylabel("Contagious defaults")
ax.set_xlim(1, 14); ax.set_ylim(-0.3, 9.6); ax.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig("figures/theory_ring.pdf")

fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
z = np.linspace(0.01, 10, 500)
for J_, c, ls in [(6, AMBER, "--"), (4, NAVY, "-"), (3, RED, "-."), (2, GREY, ":")]:
    axes[0].plot(z, R0(z, J_), color=c, ls=ls, label=f"$J={J_}$")
    axes[1].plot(z, [100 * freq(v) for v in R0(z, J_)], color=c, ls=ls)
axes[0].axhline(1, color="black", lw=0.8)
axes[0].set_xlabel("Average number of links $z$"); axes[0].set_ylabel("Contagion number $R_0$"); axes[0].set_ylim(0); axes[0].legend(frameon=False, fontsize=8)
axes[1].set_xlabel("Average number of links $z$"); axes[1].set_ylabel("Probability of a cascade (%)"); axes[1].set_ylim(-2, 100)
fig.tight_layout(); fig.savefig("figures/theory_window.pdf")
