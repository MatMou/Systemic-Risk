# %% [markdown]
# # Week 3 study case: Silicon Valley Bank, March 2023
#
# **Course:** Systemic Risk. **Accompanies:** chapter 5 of the lecture notes.
#
# **Question.** Was Silicon Valley Bank insolvent, or solvent but illiquid, before the run of March 2023?
#
# The balance sheet data are **real** (SVB Financial Group, 31 December 2022). The sale discount $\kappa$ and the critical probability $g$ are not observed: we use illustrative values and vary them.

# %% [markdown]
# ## 1. Setup
# The notebook contains no random draw. The baseline values are $\kappa=5\%$ and $g=10\%$.

# %%
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

KAPPA, G = 0.05, 0.10
NAVY, AMBER, GREY, RED, GREEN = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B", "#5B8C6A"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "pdf.fonttype": 42})
print("numpy", np.__version__, "| pandas", pd.__version__, "| matplotlib", matplotlib.__version__)

# %% [markdown]
# ## 2. Data
# Sheet `Case` contains the balance sheet, fair values, durations and a few parameters from public reports.

# %%
data = pd.read_excel("week03_data.xlsx", sheet_name="Case", index_col="item")
print(data.shape)
print(data.groupby("side")["amount"].sum().drop("parameter"))
data[["side", "amount", "fair_value", "cost", "duration"]]

# %% [markdown]
# ## 3. From the balance sheet to the model
# Cash is $C$. All other assets form $I$ at book value, so that $\theta=1$ corresponds to the published accounts. Uninsured deposits are $D$. All other liabilities are stable debt $S$. This is generous to the bank, because short-term borrowings also have to be renewed.

# %%
amount = data["amount"]
total_assets = data.loc[data.side == "asset", "amount"].sum()
liabilities = data.loc[data.side == "liability", "amount"].sum()
C = amount["cash"]
I = total_assets - C
deposits = amount["demand_deposits"] + amount["interest_bearing_deposits"]
D = amount["uninsured_share"] * deposits
S = liabilities - D
print(f"C = {C:,.0f}, I = {I:,.0f}, D = {D:,.0f}, S = {S:,.0f}, equity = {C + I - D - S:,.0f}")

# %% [markdown]
# ## 4. Losses on securities and the duration formula
# The loss on held-to-maturity securities appears in the notes to the accounts but not in equity. We check that both securities portfolios imply a similar rise in interest rates, by solving notes eq. (4.5) for $\Delta i$: loss rate divided by duration. We compare it with the rise in Treasury yields during 2022.

# %%
sec = data.loc[["afs_securities", "htm_securities"], ["cost", "fair_value", "duration"]].copy()
sec["loss"] = sec["cost"] - sec["fair_value"]
sec["loss_rate"] = 100 * sec["loss"] / sec["cost"]
sec["implied_rise"] = sec["loss_rate"] / sec["duration"]
rise = {m: amount[f"yield_{m}y_2022"] - amount[f"yield_{m}y_2021"] for m in (5, 7)}
print("Rise in Treasury yields in 2022, percentage points:", {k: round(v, 2) for k, v in rise.items()})
sec.round(2)

# %% [markdown]
# ## 5. Thresholds under three valuations
# Each valuation gives a value of $\theta$. The thresholds $\theta_s$ (notes eq. (2.1)) and $\theta^*$ (notes eq. (3.5)) do not depend on it.

# %%
def solvency_threshold(D, S, C, I):
    """Notes eq. (2.1)."""
    return (D + S - C) / I


def failure_threshold(D, S, C, I, kappa, g):
    """Notes eq. (3.5)."""
    return solvency_threshold(D, S, C, I) + kappa * np.maximum((1 - g) * D - C, 0) / I


def classify(theta, D, S, C, I, kappa, g):
    """0 insolvent, 1 solvent but illiquid, 2 sound."""
    return np.where(theta < solvency_threshold(D, S, C, I), 0,
                    np.where(theta < failure_threshold(D, S, C, I, kappa, g), 1, 2))


htm_loss = sec.loc["htm_securities", "loss"]
loan_gain = data.loc["net_loans", "fair_value"] - amount["net_loans"]
LOSS = {"Book value": 0.0, "HTM at fair value": htm_loss, "HTM and loans at fair value": htm_loss - loan_gain}
WORDS = {0: "Insolvent", 1: "Solvent, illiquid", 2: "Sound"}
ths, star = solvency_threshold(D, S, C, I), failure_threshold(D, S, C, I, KAPPA, G)
exposed = (1 - G) * D - C
rows = {}
for name, loss in LOSS.items():
    theta = 1 - loss / I
    rows[name] = {"theta": theta, "equity": theta * I + C - D - S, "critical_kappa": 100 * (theta - ths) * I / exposed,
                  "class": WORDS[int(classify(theta, D, S, C, I, KAPPA, G))]}
result = pd.DataFrame(rows).T
print(f"theta_s = {ths:.4f}, theta* = {star:.4f}")
result

# %% [markdown]
# The column `critical_kappa` is the sale discount above which the bank fails although it is solvent, in percent.
#
# ## 6. Sensitivity to the discount and to the behaviour of creditors
# We classify the bank for a grid of $\kappa$ and $g$, with held-to-maturity securities at fair value.

# %%
theta_fair = 1 - htm_loss / I
kappas, gs = np.linspace(0, 0.15, 301), np.linspace(0.01, 0.95, 301)
KK, GG = np.meshgrid(kappas, gs)
maps = {"Book value": classify(1.0, D, S, C, I, KK, GG), "HTM at fair value": classify(theta_fair, D, S, C, I, KK, GG)}
print({k: f"{100 * np.mean(v == 1):.0f}% of the grid is solvent but illiquid" for k, v in maps.items()})

# %% [markdown]
# ## 7. Liquidity, insurance and the size of a loan
# We compute the cash that would align both thresholds, $(1-g)D$, and the last-resort loan that the run would have required. We then lower the uninsured share and repeat the classification.

# %%
needed_cash = (1 - G) * D
loan = needed_cash - C
runner_share = amount["outflow_share"] / amount["uninsured_share"]
shares = {"SVB": amount["uninsured_share"], "Large banks": amount["uninsured_share_large_banks"], "Low": 0.20}
alt = {}
for name, share in shares.items():
    d = share * deposits
    st = failure_threshold(d, liabilities - d, C, I, KAPPA, G)
    alt[name] = {"share": share, "star": st, "critical_kappa": 100 * (theta_fair - ths) * I / max((1 - G) * d - C, 1e-9),
                 "class": WORDS[int(classify(theta_fair, d, liabilities - d, C, I, KAPPA, G))]}
insurance = pd.DataFrame(alt).T
safe_share = C / ((1 - G) * deposits)
print(f"Cash needed {needed_cash:,.0f} ({100 * needed_cash / total_assets:.0f}% of assets), loan {loan:,.0f}")
print(f"Withdrawals as a share of uninsured deposits: {runner_share:.2f}; uninsured share with theta* = theta_s: {safe_share:.3f}")
insurance

# %% [markdown]
# ## 8. Figures

# %%
fig, ax = plt.subplots(figsize=(5.8, 2.3))
eq = [result.loc[k, "equity"] / 1000 for k in LOSS]
bars = ax.barh(range(3), eq, color=[NAVY, AMBER, AMBER], height=0.55)
for b, v in zip(bars, eq):
    ax.text(v + 0.2, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center")
ax.set_yticks(range(3), list(LOSS))
ax.invert_yaxis()
ax.set_xlim(0, 18.5)
ax.set_xlabel("Equity, USD billion (before tax)")
fig.tight_layout()
fig.savefig("figures/case_equity.pdf")
plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), sharey=True)
cmap = ListedColormap([RED, AMBER, GREEN])
for ax, (name, m) in zip(axes, maps.items()):
    ax.pcolormesh(100 * kappas, 100 * gs, m, cmap=cmap, vmin=0, vmax=2, alpha=0.65, rasterized=True)
    ax.plot(100 * KAPPA, 100 * G, "o", color="black", ms=4)
    ax.set_xlabel(r"Sale discount $\kappa$ (%)")
    ax.set_title(name, fontsize=9)
axes[0].set_ylabel(r"Critical probability $g$ (%)")
axes[0].text(4.0, 60, "Sound", ha="center"); axes[0].text(13.7, 5, "Illiquid", ha="center", fontsize=8)
axes[1].text(8, 50, "Solvent, illiquid", ha="center"); axes[1].text(8, 93, "Sound", ha="center", va="top", fontsize=8)
fig.tight_layout()
fig.savefig("figures/case_map.pdf", dpi=200)
plt.show()

# %% [markdown]
# ## 9. Tables and numbers for the lecture notes

# %%
def write_table(lines, header, spec, path):
    """Write a booktabs tabular fragment."""
    with open(path, "w") as f:
        f.write("\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n" + header + " \\\\\n\\midrule\n")
        f.write("\n".join(" & ".join(line) + " \\\\" for line in lines) + "\n\\bottomrule\n\\end{tabular}\n")


write_table([[k, f"{r.theta:.4f}", f"{ths:.4f}", f"{star:.4f}", f"{r.equity / 1000:.1f}", f"{r.critical_kappa:.1f}", r["class"]] for k, r in result.iterrows()],
            "Valuation & $\\theta$ & $\\theta_s$ & $\\theta^*$ & Equity & Critical $\\kappa$ (\\%) & Class", "lrrrrrl", "tables/case_thresholds.tex")
write_table([[k, f"{100 * r['share']:.0f}", f"{r.star:.4f}", f"{r.critical_kappa:.1f}", r["class"]] for k, r in insurance.iterrows()],
            "Uninsured share of & Percent & $\\theta^*$ & Critical $\\kappa$ (\\%) & Class", "lrrrl", "tables/case_insurance.tex")

bn = lambda v: f"{v / 1000:.1f}"
crit = result["critical_kappa"]
macros = {
    "CaseTotal": bn(total_assets), "CaseC": bn(C), "CaseI": bn(I), "CaseD": bn(D), "CaseS": bn(S), "CaseDeposits": bn(deposits),
    "CaseHtmLoss": bn(htm_loss), "CaseHtmBook": bn(sec.loc["htm_securities", "cost"]), "CaseLoanGain": bn(loan_gain),
    "CaseEqBook": bn(result.loc["Book value", "equity"]), "CaseEqFair": bn(result.loc["HTM at fair value", "equity"]),
    "CaseEqAll": bn(result.loc["HTM and loans at fair value", "equity"]),
    "CaseThBook": "1.0000", "CaseThFair": f"{theta_fair:.4f}", "CaseThAll": f"{result.loc['HTM and loans at fair value', 'theta']:.4f}",
    "CaseSol": f"{ths:.4f}", "CaseStar": f"{star:.4f}",
    "CaseLossAfs": f"{sec.loc['afs_securities', 'loss_rate']:.1f}", "CaseLossHtm": f"{sec.loc['htm_securities', 'loss_rate']:.1f}",
    "CaseRiseAfs": f"{sec.loc['afs_securities', 'implied_rise']:.1f}", "CaseRiseHtm": f"{sec.loc['htm_securities', 'implied_rise']:.1f}",
    "CaseRiseFive": f"{rise[5]:.1f}", "CaseRiseSeven": f"{rise[7]:.1f}",
    "CaseCritBook": f"{crit['Book value']:.1f}", "CaseCritFair": f"{crit['HTM at fair value']:.1f}", "CaseCritAll": f"{crit['HTM and loans at fair value']:.1f}",
    "CaseCash": bn(needed_cash), "CaseCashShare": f"{100 * needed_cash / total_assets:.0f}", "CaseLoan": bn(loan),
    "CaseRunners": f"{100 * runner_share:.0f}", "CaseSafeShare": f"{100 * safe_share:.0f}",
    "CaseMapFair": f"{100 * np.mean(maps['HTM at fair value'] == 1):.0f}", "CaseMapBook": f"{100 * np.mean(maps['Book value'] == 1):.0f}",
    "CaseLargeCrit": f"{insurance.loc['Large banks', 'critical_kappa']:.1f}", "CaseLowCrit": f"{insurance.loc['Low', 'critical_kappa']:.1f}",
    "CaseKappa": f"{100 * KAPPA:.0f}", "CaseG": f"{100 * G:.0f}",
}


def write_macros(values, path="numbers.tex"):
    """Write a dict {MacroName: formatted string} as LaTeX macros."""
    with open(path, "w") as f:
        for name, value in values.items():
            f.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")


write_macros(macros)
macros

# %% [markdown]
# ## 10. Discussion
# 1. Does held-to-maturity accounting change the thresholds, or only what creditors observe?
# 2. Would the classification differ if deposits had been mostly insured?
# 3. The model values deposits at par. Some authors argue that deposits that pay less than market rates are worth more to a bank when rates rise. How would this change $\theta$ before the run, and after it?
#
# **Extension.** Treat short-term borrowings as runnable debt and compute $\theta^*$ again.
