"""Toy numbers and theory figures of chapters 1 to 4. Run from week05."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
L = np.array([[0., 10, 0], [0, 0, 8], [6, 0, 0]])
out_debt, e = np.array([5., 4, 6]), np.array([4., 5, 9])


def clear(L, out_debt, e, alpha=1.0, beta=1.0, start="top"):
    """Clearing vector with recovery rates; greatest solution from the top, least from the bottom."""
    pbar = L.sum(axis=1) + out_debt
    Pi = L / pbar[:, None]
    p = pbar.copy() if start == "top" else np.zeros_like(pbar)
    for _ in range(20000):
        inc = Pi.T @ p
        new = np.where(e + inc >= pbar - 1e-12, pbar, alpha * e + beta * inc)
        if np.abs(new - p).max() < 1e-13:
            break
        p = new
    return p, e + Pi.T @ p - pbar


p, eq = clear(L, out_debt, e)
pbar = L.sum(axis=1) + out_debt
paid_out = p * out_debt / pbar
assert np.isclose(np.maximum(eq, 0).sum() + paid_out.sum(), e.sum())
q, eqq = clear(L, out_debt, e, 0.8, 0.8)
value = np.maximum(eqq, 0).sum() + (q * out_debt / pbar).sum()
# two solutions in a symmetric two-bank system
L2, o2, e2 = np.array([[0., 10], [10, 0]]), np.array([5., 5]), np.array([6., 6])
hi, lo = clear(L2, o2, e2, .8, .8)[0], clear(L2, o2, e2, .8, .8, "bottom")[0]
# maximum entropy, three banks
l, a = np.array([10., 20, 30]), np.array([25., 20, 15])
X = np.outer(l, a) * (1 - np.eye(3))
X *= l.sum() / X.sum()
steps = []
for k in range(5000):
    X *= (l / X.sum(axis=1))[:, None]
    if k in (0, 1, 2, 4, 9):
        gap = np.abs(X.sum(axis=0) - a).max()
        steps.append(f"{k + 1} & " + " & ".join(f"{X[i, j]:.2f}" for i, j in [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]) + f" & {gap:.2f} \\\\")
    X *= a / X.sum(axis=0)
with open("tables/theory_fitting.tex", "w") as h:
    h.write("\\begin{tabular}{@{}rrrrrrrr@{}}\n\\toprule\nRound & $L_{12}$ & $L_{13}$ & $L_{21}$ & $L_{23}$ & $L_{31}$ & $L_{32}$ & Largest gap \\\\\n\\midrule\n" + "\n".join(steps) + "\n\\bottomrule\n\\end{tabular}\n")
print("\n".join(steps))
# compression: remove the cycle of 6
Lc = np.where(L > 0, L - 6, 0)
pc, ec = clear(Lc, out_debt, e)
pbc = Lc.sum(axis=1) + out_debt
oc = pc * out_debt / pbc
assert np.isclose(np.maximum(ec, 0).sum() + oc.sum(), e.sum())
f = lambda v, d=2: f"{v:.{d}f}"
names = ["One", "Two", "Three"]
out = {**{f"ToyP{n}": f(v) for n, v in zip(names, p)}, "ToyEqThree": f(eq[2]), "ToyOut": f(paid_out.sum()), "ToyTotal": f(e.sum(), 0),
       **{f"ToyO{n}": f(v) for n, v in zip(names, paid_out)},
       **{f"ToyQ{n}": f(v) for n, v in zip(names, q)}, "ToyQEqThree": f(eqq[2]), "ToyCOne": f(pc[0]), "ToyCOutOne": f(oc[0]), "ToyCEqTwo": f(ec[1]), "ToyCEqThree": f(ec[2]), "ToyLost": f(e.sum() - value), "ToyLostPct": f(100 * (1 - value / e.sum()), 0),
       "ToyHigh": f(hi[0], 0), "ToyLow": f(lo[0]),
       **{f"ToyX{r}{c}": f(X[i, j], 1) for i, r in enumerate(names) for j, c in enumerate(names)}}
with open("theory_numbers.tex", "w") as h:
    h.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
print(out)

fig, ax = plt.subplots(figsize=(5.2, 2.9))
pos = {1: (0.0, 1.0), 2: (2.0, 1.0), 3: (1.0, 0.0)}
for i, (x, y) in pos.items():
    ax.add_patch(plt.Circle((x, y), 0.2, color=NAVY, zorder=3))
    ax.text(x, y, str(i), color="white", ha="center", va="center", zorder=4, fontsize=11)
arrow = dict(arrowstyle="-|>", color=AMBER, lw=1.6, shrinkA=16, shrinkB=16)
for i, j, v, dx, dy in [(1, 2, 10, 0, 0.09), (2, 3, 8, 0.14, -0.06), (3, 1, 6, -0.14, -0.06)]:
    ax.annotate("", pos[j], pos[i], arrowprops=arrow)
    ax.text((pos[i][0] + pos[j][0]) / 2 + dx, (pos[i][1] + pos[j][1]) / 2 + dy, str(v), ha="center", color=AMBER)
for i, (dx, dy, ha) in {1: (-0.3, 0, "right"), 2: (0.3, 0, "left"), 3: (0.3, -0.02, "left")}.items():
    ax.text(pos[i][0] + dx, pos[i][1] + dy, f"external assets {e[i-1]:.0f}\noutside debt {out_debt[i-1]:.0f}", ha=ha, va="center", fontsize=8, color="#333333")
ax.set_xlim(-1.4, 3.4); ax.set_ylim(-0.3, 1.35); ax.set_aspect("equal"); ax.axis("off")
fig.tight_layout(); fig.savefig("figures/theory_network.pdf")

fig, ax = plt.subplots(figsize=(5.4, 2.6))
g = np.linspace(0.3, 1, 281)
lost, n_def = [], []
for r in g:
    qq, ee = clear(L, out_debt, e, r, r)
    lost.append(e.sum() - np.maximum(ee, 0).sum() - (qq * out_debt / pbar).sum())
    n_def.append(int((ee < -1e-9).sum()))
ax.plot(g, lost, color=NAVY)
jump = next(i for i in range(len(g)) if n_def[i] < 3)
ax.axvline(g[jump], color=RED, ls="--", lw=1)
ax.text(g[jump] - 0.01, 9.0, "three defaults", ha="right", fontsize=8); ax.text(g[jump] + 0.01, 9.0, "two defaults", ha="left", fontsize=8)
ax.set_xlabel(r"Recovery rate $\alpha=\beta$"); ax.set_ylabel("Value destroyed"); ax.set_xlim(0.3, 1); ax.set_ylim(0)
fig.tight_layout(); fig.savefig("figures/theory_recovery.pdf"); print("jump", g[jump])
