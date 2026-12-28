"""Toy numbers and theory figures of chapters 1 to 4. Run from week02."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R, G, PI, LAM = 1.5, 2.0, 0.25, 0.6
NAVY, AMBER, GREY = "#1F3A5F", "#C8860D", "#8A94A3"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
u = lambda c: c ** (1 - G) / (1 - G)
ce = lambda a, b: ((1 - G) * (PI * u(a) + (1 - PI) * u(b))) ** (1 / (1 - G))

c1 = 1 / (PI + (1 - PI) * R ** (1 / G - 1))
c2 = R ** (1 / G) * c1
y = PI * c1
wait = lambda n: R * np.maximum(0, 1 - y - (n * c1 - y) / LAM) / (1 - n)
nhat = (R * (1 - y) + R * y / LAM - c1) / (c1 * (R / LAM - 1))
nbar = (y + LAM * (1 - y)) / c1
a1, a2 = 0.4 + LAM * 0.6, 0.4 + R * 0.6
f = lambda v, d=3: f"{v:.{d}f}"
out = {"ToyCone": f(c1), "ToyCtwo": f(c2), "ToyY": f(y), "ToyRes": f(y + LAM * (1 - y)), "ToyNhat": f(nhat), "ToyNbar": f(nbar),
       "ToyAutOne": f(a1, 2), "ToyAutTwo": f(a2, 2), "ToyCEaut": f(ce(a1, a2)), "ToyCEmid": f(ce(1, R)), "ToyCEopt": f(ce(c1, c2)),
       "ToyWaitThree": f(wait(0.3)), "ToyWaitFive": f(wait(0.5)),
       "ToyEtaRun": f"{100*(nhat-PI)/(1-PI):.1f}", "ToyEtaFail": f"{100*(nbar-PI)/(1-PI):.1f}"}
with open("theory_numbers.tex", "w") as h:
    h.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in out.items())
print(out)

fig, ax = plt.subplots(figsize=(5.4, 3.0))
g = np.linspace(0.6, 1.6, 200)
ax.plot(g, R * (1 - PI * g) / (1 - PI), color=NAVY, label="Resource constraint")
U = PI * u(c1) + (1 - PI) * u(c2)
inner = (U - PI * u(g)) / (1 - PI)
ax.plot(g, ((1 - G) * inner) ** (1 / (1 - G)), color=AMBER, label="Indifference curve at the optimum")
ax.plot(g, g, color=GREY, ls="--", lw=1, label="$c_2=c_1$")
for px, py, t, off in [(a1, a2, "Autarky", (6, -12)), (1, R, "$(1,R)$", (-32, -12)), (c1, c2, "$(c_1^*,c_2^*)$", (6, 6))]:
    ax.plot(px, py, "o", color="black", ms=4)
    ax.annotate(t, (px, py), xytext=off, textcoords="offset points")
ax.set_xlim(0.6, 1.6); ax.set_ylim(0.9, 1.9)
ax.set_xlabel("Consumption at date 1, $c_1$"); ax.set_ylabel("Consumption at date 2, $c_2$")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig("figures/theory_contract.pdf")

fig, ax = plt.subplots(figsize=(5.6, 2.9))
n = np.linspace(PI, 0.995, 500)
ax.plot(n, wait(n), color=NAVY, label="Payoff from waiting, $c_2(n)$")
ax.axhline(c1, color=AMBER, label="Payoff from withdrawing, $c_1$")
for v, t in [(PI, r"$\pi$"), (nhat, r"$\hat n$"), (nbar, r"$\bar n$")]:
    ax.axvline(v, color=GREY, lw=0.8, ls=":")
    ax.annotate(t, (v, 0.06), xytext=(3, 0), textcoords="offset points")
ax.set_xlim(0.2, 1); ax.set_ylim(0, 1.6)
ax.set_xlabel("Share of depositors who withdraw at date 1, $n$"); ax.set_ylabel("Payoff per depositor")
ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.98))
fig.tight_layout(); fig.savefig("figures/theory_run.pdf")
