"""Toy numbers and theory figures of chapters 1 to 4. Run from week04."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
A, L, s, psi = 100.0, 10.0, 0.01, 0.0005
E = A / L
m0, m1, xi = 0.10, 0.12, 0.5
load = psi * (L - 1) * A
load_m = psi * ((L - 1) + xi * L) * A
# partial sums of the one-asset spiral, starting from a 1% price fall
total, rnd, sums = 0.0, s, []
for _ in range(12):
    total += rnd
    sums.append(100 * total)
    rnd *= load

# two banks, two assets
Av, Ev = np.array([100.0, 80.0]), np.array([10.0, 5.0])
W2 = np.array([[0.6, 0.4], [0.2, 0.8]])
sh, ps = np.array([0.05, 0.0]), np.array([0.0002, 0.0005])
r = W2 @ sh
q = (Av / Ev - 1) * Av * r
sales = W2.T @ q
fall = ps * sales
loss = Av * (W2 @ fall)
H = W2.T @ Av
sysc = q * (W2 @ (H * ps)) / Ev.sum()
assert np.isclose(sysc.sum(), loss.sum() / Ev.sum())
M2 = np.diag(ps) @ W2.T @ np.diag((Av / Ev - 1) * Av) @ W2
radius = max(abs(np.linalg.eigvals(M2)))
full = np.linalg.solve(np.eye(2) - M2, sh)
it, acc = sh.copy(), sh.copy()
for _ in range(2000):
    it = M2 @ it
    acc += it
assert np.allclose(acc, full) and np.allclose(M2 @ sh, fall)
dA, dl, dp, ds = 100.0, np.array([20.0, 10.0]), np.array([0.0001, 0.0005]), 0.02
spec, div = dp[0] * (dl[0] - 1) * ds * dA**2, dp.mean() * (dl.mean() - 1) * ds * dA**2
f = lambda v, d=2: f"{v:.{d}f}"
out = {"ToyMult": f(1 / (1 - load)), "ToyTotal": f(100 * s / (1 - load)), "ToyCritL": f(1 + 1 / (psi * A), 0), "ToyMultM": f(1 / (1 - load_m)),
       "ToyMarg": f((E - s * A) * (1 / m0 - 1 / m1), 1), "ToyQm": f(A * (1 - s) - (E - s * A) / m1, 1),
       "ToyQone": f(q[0], 0), "ToyQtwo": f(q[1], 0), "ToySaleOne": f(sales[0], 1), "ToySaleTwo": f(sales[1], 1),
       "ToyFallOne": f(100 * fall[0], 3), "ToyFallTwo": f(100 * fall[1], 3), "ToyLossOne": f(loss[0], 3), "ToyLossTwo": f(loss[1], 3),
       "ToyRadius": f(radius), "ToyFullOne": f(100 * full[0], 2), "ToyFullTwo": f(100 * full[1], 2), "ToySpec": f(spec), "ToyDiv": f(div), "ToyAV": f(100 * loss.sum() / Ev.sum(), 1), "ToySysOne": f(100 * sysc[0], 1), "ToySysTwo": f(100 * sysc[1], 1),
       "ToyIVone": f(100 * loss[0] / Ev[0], 1), "ToyIVtwo": f(100 * loss[1] / Ev[1], 1)}
assert abs(1e2 * (A * (1 - s) - (E - s * A) / m1) - 1e2 * ((L - 1) * s * A + (E - s * A) * (1 / m0 - 1 / m1))) < 1e-9
with open("theory_numbers.tex", "w") as h:
    h.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
print(out)

fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6))
axes[0].bar(range(1, 13), sums, color=NAVY)
axes[0].axhline(100 * s / (1 - load), color=RED, lw=1, ls="--")
axes[0].set_xticks([1, 4, 8, 12]); axes[0].set_xlabel("Rounds"); axes[0].set_ylabel("Total price fall (%)")
g = np.linspace(1, 20.5, 300)
axes[1].plot(g, 1 / (1 - psi * (g - 1) * A), color=NAVY)
axes[1].axvline(1 + 1 / (psi * A), color=RED, lw=1, ls="--")
axes[1].plot(L, 1 / (1 - load), "o", color="black", ms=4)
axes[1].set_ylim(0, 12); axes[1].set_xlim(1, 22)
axes[1].set_xlabel(r"Leverage $\ell$"); axes[1].set_ylabel("Multiplier")
fig.tight_layout(); fig.savefig("figures/theory_spiral.pdf")

fig, ax = plt.subplots(figsize=(5.2, 2.5))
x = np.linspace(0, 6, 200)
ax.plot(x, 9 * x, color=NAVY, label="Loss only (margin 10%)")
ax.plot(x, A * (1 - x / 100) - (E - x) / (m0 + xi * x / 100), color=AMBER, ls="--", label=r"Loss and margin ($\xi=0.5$)")
ax.set_xlabel("Asset loss $s$ (%)"); ax.set_ylabel("Assets sold"); ax.set_xlim(0, 6); ax.set_ylim(0)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("figures/theory_margin.pdf")
