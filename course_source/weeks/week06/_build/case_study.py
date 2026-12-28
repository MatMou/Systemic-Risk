# %% [markdown]
# # Week 6 study case: robust yet fragile banking systems
#
# **Course:** Systemic Risk. **Accompanies:** chapter 5 of the lecture notes.
#
# **Question.** How do the frequency and the extent of contagion change with the average number of links per bank?
#
# All data are **simulated**. The experiment follows the main experiment of Gai and Kapadia (2010).

# %% [markdown]
# ## 1. Setup
# The design of the experiment is in sheet `Case`. A cascade is an episode in which more than 5% of all banks default.

# %%
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.stats import poisson

CUT = 0.05
NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "pdf.fonttype": 42})
print("numpy", np.__version__, "| pandas", pd.__version__, "| matplotlib", matplotlib.__version__)

# %% [markdown]
# ## 2. Design
# The design is a full factorial: 20 values of the average number of links $z$ and 3 capital ratios $k$, with 1,000 networks per scenario.

# %%
design = pd.read_excel("week06_data.xlsx", sheet_name="Case")
N, SHARE, M = int(design["N"][0]), design["a_ib"][0], int(design["replications"][0])
SEED = int(design["seed"][0])
KS, ZS = np.sort(design["k"].unique()), np.sort(design["z"].unique())
print(design.shape, "| capital ratios", KS, "| links", ZS[0], "to", ZS[-1])
design.head()

# %% [markdown]
# ## 3. One network and one cascade
# Each bank lends to a random set of other banks. Interbank assets are 20% of total assets and are spread evenly over the debtors. Claims on a defaulted bank are lost entirely. A bank defaults when its losses exceed its capital ratio, as in chapter 2 of the notes.

# %%
def random_network(z, rng):
    """Matrix of claims as a share of the lender's assets; lenders in rows, debtors in columns."""
    m = rng.binomial(N * (N - 1), z / (N - 1))
    lender = rng.integers(0, N, m)
    debtor = (lender + rng.integers(1, N, m)) % N          # never the bank itself
    links = csr_matrix((np.ones(m), (lender, debtor)), shape=(N, N))
    degree = np.asarray(links.sum(axis=1)).ravel()
    weights = csr_matrix((SHARE / np.maximum(degree, 1), (np.arange(N), np.arange(N))), shape=(N, N))
    return weights @ links


def cascade(claims, first, k):
    """Share of banks in default after the failure of the bank `first`."""
    default = np.zeros(N)
    default[first] = 1
    while True:
        updated = np.maximum(default, claims @ default > k + 1e-12)
        if updated.sum() == default.sum():
            return default.mean()
        default = updated


rng = np.random.default_rng(SEED)
example = random_network(3, rng)
print("Links per bank:", example.nnz / N, "| share in default after one failure:", cascade(example, 0, 0.04))

# %% [markdown]
# ## 4. The experiment
# For each $z$ and each replication, one network is drawn and one random bank fails. The **same** network and the same bank are used for the three capital ratios. These common random numbers reduce the noise in comparisons between capital ratios (notes, section 4). We also let the bank with the largest number of creditors fail, at $k=4\%$.

# %%
rng = np.random.default_rng(SEED)
size = np.zeros((len(ZS), M, len(KS)))
targeted = np.zeros((len(ZS), M))
for a, z in enumerate(ZS):
    for r in range(M):
        claims = random_network(z, rng)
        first = rng.integers(N)
        size[a, r] = [cascade(claims, first, k) for k in KS]
        creditors = claims.getnnz(axis=0)
        targeted[a, r] = cascade(claims, int(creditors.argmax()), 0.04)

big = size > CUT
frequency = pd.DataFrame(big.mean(axis=1), index=ZS, columns=KS)
error = np.sqrt(frequency * (1 - frequency) / M)
extent = pd.DataFrame(np.where(big.sum(axis=1) >= 10, (size * big).sum(axis=1) / np.maximum(big.sum(axis=1), 1), np.nan), index=ZS, columns=KS)
(100 * frequency).round(1)

# %% [markdown]
# The extent is the average share of defaults in episodes that are cascades. It is reported only if at least 10 cascades occurred.
#
# ## 5. Comparison with theory
# Notes eq. (2.4) gives the contagion number $R_0$, eq. (2.6) the probability of a cascade, and eq. (2.7) the limit of its extent.

# %%
def vulnerable_limit(k):
    """Largest number of debtors at which one default causes the default of a creditor."""
    return max(j for j in range(1, 200) if SHARE / j > k + 1e-12)


def cascade_probability(z, k):
    """Probability of a cascade in a large network."""
    R = z * poisson.cdf(vulnerable_limit(k) - 1, z)
    return 0.0 if R <= 1 else 1 - brentq(lambda q: q - np.exp(-R * (1 - q)), 0, 1 - 1e-9)


grid = np.linspace(0.01, 10, 1000)
window = {}
for k in KS:
    excess = lambda z, J=vulnerable_limit(k): z * poisson.cdf(J - 1, z) - 1
    inside = grid[[excess(z) > 0 for z in grid]]
    window[k] = (brentq(excess, 0.01, inside.min()), brentq(excess, inside.max(), 20))
theory = pd.DataFrame({k: [cascade_probability(z, k) for z in ZS] for k in KS}, index=ZS)
gap = frequency - theory
print("Contagion window:", {float(k): tuple(round(float(x), 2) for x in w) for k, w in window.items()})
print("Largest absolute gap for z between 2 and 4:", gap.loc[2:4].abs().max().round(3).to_dict())
print("Largest gap overall:", gap.max().round(3).to_dict(), "at z =", gap.idxmax().to_dict())
top = pd.Series((targeted > CUT).mean(axis=1), index=ZS)
print("Targeted failure at k = 4%:", (100 * top.loc[[2, 3, 4, 5, 6, 7]]).round(1).to_dict())

# %% [markdown]
# ## 6. Figures

# %%
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
k = 0.04
axes[0].axvspan(*window[k], color=GREY, alpha=0.18, lw=0)
axes[0].plot(grid, [100 * cascade_probability(z, k) for z in grid], color=GREY, label="Theory")
axes[0].errorbar(ZS, 100 * frequency[k], yerr=196 * error[k], fmt="o", ms=3.5, color=NAVY, lw=0.8, label="Frequency")
axes[0].plot(ZS, 100 * extent[k], "s", ms=3.5, mfc="white", color=AMBER, label="Extent")
axes[0].set_xlabel("Average number of links $z$")
axes[0].set_ylabel("Percent")
axes[0].set_ylim(-2, 104)
axes[0].legend(frameon=False, fontsize=7, loc="center right")
axes[0].set_title("Capital ratio 4%", fontsize=9)
for k_, c, m in zip(KS, (AMBER, NAVY, RED), ("^", "o", "s")):
    axes[1].plot(ZS, 100 * frequency[k_], marker=m, ms=3, color=c, label=f"$k={100*k_:.0f}\\%$")
axes[1].set_xlabel("Average number of links $z$")
axes[1].set_title("Frequency by capital ratio", fontsize=9)
axes[1].set_ylim(-2, 122)
axes[1].set_yticks(range(0, 101, 20))
axes[1].legend(frameon=False, fontsize=8, ncol=3, loc="upper center", columnspacing=1.2, handlelength=1.6)
fig.tight_layout()
fig.savefig("figures/case_frequency.pdf")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(5.6, 2.5))
ax.plot(ZS, 100 * frequency[0.04], "o-", ms=3.5, color=NAVY, label="Random bank fails")
ax.plot(ZS, 100 * top, "D--", ms=3.5, color=RED, label="Bank with most creditors fails")
ax.set_xlabel("Average number of links $z$")
ax.set_ylabel("Frequency of cascades (%)")
ax.set_ylim(-2, 104)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/case_targeted.pdf")
plt.show()

# %% [markdown]
# ## 7. Tables and numbers for the lecture notes

# %%
def write_table(lines, header, spec, path):
    """Write a booktabs tabular fragment."""
    with open(path, "w") as f:
        f.write("\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n" + header + " \\\\\n\\midrule\n")
        f.write("\n".join(" & ".join(line) + " \\\\" for line in lines) + "\n\\bottomrule\n\\end{tabular}\n")


pct = lambda v: "--" if np.isnan(v) else f"{100 * v:.1f}"
rows = [[f"{z:.0f}"] + [x for k in KS for x in (f"{pct(frequency.loc[z, k])} ({100 * error.loc[z, k]:.1f})", pct(theory.loc[z, k]), pct(extent.loc[z, k]))] for z in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)]
write_table(rows, " & \\multicolumn{3}{c}{$k=3\\%$} & \\multicolumn{3}{c}{$k=4\\%$} & \\multicolumn{3}{c}{$k=5\\%$} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}\n$z$ & Freq. & Theory & Extent & Freq. & Theory & Extent & Freq. & Theory & Extent",
            "rrrrrrrrrr", "tables/case_results.tex")
F, T = frequency[0.04], theory[0.04]
macros = {
    "CasePeak": f"{100 * F.max():.0f}", "CasePeakZ": f"{F.idxmax():.1f}", "CaseFsix": pct(F[6]), "CaseTsix": pct(T[6]), "CaseEsix": f"{100 * extent.loc[6, 0.04]:.0f}",
    "CaseFfive": pct(F[5]), "CaseTfive": pct(T[5]), "CaseFthree": pct(F[3]), "CaseTthree": pct(T[3]),
    "CaseWlow": f"{window[0.04][0]:.2f}", "CaseWhigh": f"{window[0.04][1]:.2f}", "CaseWhighThree": f"{window[0.03][1]:.1f}", "CaseWhighFive": f"{window[0.05][1]:.1f}",
    "CaseGapMid": f"{100 * gap.loc[2:4, 0.04].abs().max():.1f}", "CasePeakThree": f"{100 * frequency[0.03].max():.0f}", "CasePeakFive": f"{100 * frequency[0.05].max():.0f}",
    "CaseTopThree": f"{100 * top[3]:.0f}", "CaseTopSix": f"{100 * top[6]:.0f}", "CaseTopSeven": f"{100 * top[7]:.0f}", "CaseFseven": pct(F[7]), "CaseEthree": f"{100 * extent.loc[3, 0.04]:.0f}",
    "CaseEtwo": f"{100 * extent.loc[2, 0.04]:.0f}", "CaseFiveSix": pct(frequency.loc[6, 0.05]), "CaseThreeSix": pct(frequency.loc[6, 0.03]),
    "CaseMaxSe": f"{100 * error.to_numpy().max():.1f}",
}


def write_macros(values, path="numbers.tex"):
    """Write a dict {MacroName: formatted string} as LaTeX macros."""
    with open(path, "w") as f:
        for name, value in values.items():
            f.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")


write_macros(macros)
macros

# %% [markdown]
# ## 8. Discussion
# 1. Why does the theory for large networks understate the frequency near the upper end of the window?
# 2. What would a core and periphery structure change?
# 3. Which policy shifts the contagion window, and which one shrinks it?
#
# **Extension.** Set the recovery rate to 40% and find the new value of $J$ and the new window before you run the simulation.
