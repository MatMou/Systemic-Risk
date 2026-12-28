# %% [markdown]
# # Week 5 study case: contagion among large European banks
#
# **Course:** Systemic Risk. **Accompanies:** chapter 5 of the lecture notes.
#
# **Question.** How many banks would default if one large European bank failed, given what is publicly known about interbank positions?
#
# The totals of each bank are **real** (EBA transparency exercise 2025, 30 June 2025). The bilateral exposures are **reconstructed**, not observed. The failures and the recovery rates are assumptions.

# %% [markdown]
# ## 1. Setup
# The seed controls the random sparse networks.

# %%
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 20260105
N_DRAWS = 1000
RECOVERY = [0.8, 0.6, 0.4, 0.2, 0.0]
NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "pdf.fonttype": 42})
print("numpy", np.__version__, "| pandas", pd.__version__, "| matplotlib", matplotlib.__version__)

# %% [markdown]
# ## 2. Data
# Sheet `Case` contains the 20 largest banks and a last row with the sum over all other entries of the EBA file. Amounts are in EUR million.

# %%
data = pd.read_excel("week05_data.xlsx", sheet_name="Case")
SHORT = ["BNP Paribas", "Crédit Agricole", "Santander", "BPCE", "Deutsche Bank", "Société Générale", "ING", "Crédit Mutuel", "UniCredit",
         "Intesa Sanpaolo", "BBVA", "Rabobank", "Commerzbank", "CaixaBank", "DZ Bank", "Nordea", "Danske Bank", "ABN AMRO", "LBBW", "KBC"]
banks = data.iloc[:-1].copy()
N = len(banks)
banks["short"] = SHORT
print(list(zip(banks["short"], banks["bank"].str[:18])))
E = banks["tier1"].to_numpy()
assets = banks["total_assets"].to_numpy()
a_in, l_out = banks["interbank_assets"].to_numpy(), banks["interbank_liabilities"].to_numpy()
other = data.iloc[-1]
banks["ratio"] = 100 * a_in / E
banks[["short", "tier1", "total_assets", "interbank_assets", "interbank_liabilities", "ratio"]].round(0)

# %% [markdown]
# ## 3. A closed system
# The banks in the file owe more to credit institutions than they lend to them, because banks outside the file also lend. We add one node, *Rest*, for all other institutions. Its liabilities are those of the other EBA entries. Its interbank assets are set so that total assets equal total liabilities. The Rest node never defaults, and it may hold claims on itself.

# %%
l = np.append(l_out, other["interbank_liabilities"])
a = np.append(a_in, l.sum() - a_in.sum())
print(f"Total {l.sum()/1000:.0f} billion; Rest owes {l[-1]/1000:.0f} and lends {a[-1]/1000:.0f} billion")

# %% [markdown]
# ## 4. Two reconstructions
# **Dense:** iterative proportional fitting of notes eqs. (4.4) and (4.5) gives the maximum entropy network.
#
# **Sparse:** we visit the pairs of banks in random order and assign to each pair the largest exposure that the remaining totals allow. The result satisfies the same totals with few links. We draw 1,000 networks.

# %%
def dense_network(l, a, tol=1e-6):
    """Maximum entropy network with zero diagonal, except for the Rest node."""
    X = np.outer(l, a)
    X[np.arange(N), np.arange(N)] = 0
    while np.abs(X.sum(axis=1) - l).max() > tol:
        X *= (l / X.sum(axis=1))[:, None]
        X *= a / X.sum(axis=0)
    return X


def sparse_network(l, a, rng):
    """Random network with few links that satisfies the totals."""
    cells = np.array([(i, j) for i in range(N + 1) for j in range(N + 1) if i != j or i == N])
    while True:
        X, row, col = np.zeros((N + 1, N + 1)), l.copy(), a.copy()
        for i, j in rng.permutation(cells):
            x = min(row[i], col[j])
            X[i, j] = x
            row[i] -= x
            col[j] -= x
        if row.sum() < 1e-6 * l.sum():      # reject the draw if a total cannot be met
            return X


rng = np.random.default_rng(SEED)
dense = dense_network(l, a)
sparse = [sparse_network(l, a, rng) for _ in range(N_DRAWS)]
for X in (dense, sparse[0]):
    assert np.allclose(X.sum(axis=1), l, atol=1e-3) and np.allclose(X.sum(axis=0), a, atol=1e-3)
links = lambda X: int((X[:N, :N] > 1e-6).sum())
print("Links among the 20 banks: dense", links(dense), "| sparse, average", np.mean([links(X) for X in sparse]))
print("Share of interbank liabilities between the 20 banks: dense", round(dense[:N, :N].sum() / l_out.sum(), 2),
      "| sparse, average", round(np.mean([X[:N, :N].sum() for X in sparse]) / l_out.sum(), 2))

# %% [markdown]
# ## 5. Clearing with bankruptcy costs
# Total obligations are total assets minus Tier 1 capital, and external assets are total assets minus interbank assets. One bank fails for a reason outside the model. A defaulting bank pays out the share `recovery` of its assets, as in notes eq. (4.1) with $\alpha=\beta$. All creditors have the same seniority. We iterate until the set of defaults is stable.

# %%
def contagion(X, first, recovery, equity=E):
    """Set of defaults after the failure of one bank, and the losses of all banks."""
    claims = X[:N, :N]                       # claims[i, j]: bank i owes bank j
    pbar = assets - equity
    external = assets - a_in + X[N, :N]      # includes claims on the Rest node
    default = np.zeros(N, dtype=bool)
    default[first] = True
    ratio = np.ones(N)
    while True:
        for _ in range(1000):
            new = np.where(default, np.minimum(1, recovery * (external + ratio @ claims) / pbar), 1.0)
            done = np.abs(new - ratio).max() < 1e-12
            ratio = new
            if done:
                break
        loss = (1 - ratio) @ claims
        updated = default | (loss > equity)
        if (updated == default).all():
            return default, loss
        default = updated


def summary(networks, recovery, equity=E):
    """Contagious defaults over all networks and all initial failures."""
    k = np.array([[contagion(X, f, recovery, equity)[0].sum() - 1 for f in range(N)] for X in networks])
    return {"mean": k.mean(), "share": 100 * (k > 0).mean(), "max": int(k.max()), "networks": 100 * (k.max(axis=1) > 0).mean()}, k


rows, counts = [], {}
for label, eq in (("Tier 1 capital as reported", E), ("Tier 1 capital reduced by half", E / 2)):
    for r in RECOVERY:
        d, _ = summary([dense], r, eq)
        s, counts[(label, r)] = summary(sparse, r, eq)
        rows.append({"capital": label, "recovery": r, "dense_share": d["share"], "dense_max": d["max"],
                     "sparse_mean": s["mean"], "sparse_share": s["share"], "sparse_max": s["max"], "sparse_networks": s["networks"]})
results = pd.DataFrame(rows)
results.round(2)

# %% [markdown]
# **A bound that needs no network.** The loss of a bank on interbank claims cannot exceed the claims themselves. By notes eq. (3.4), a bank can default by contagion only if its interbank assets exceed its capital. We count these banks and compare the number with the simulated maximum. We also compute the largest single loss in the dense network.

# %%
can_fail = {1.0: int((a_in > E).sum()), 0.5: int((a_in > E / 2).sum())}
print("Banks whose interbank assets exceed capital:", can_fail[1.0], "| exceed half of capital:", can_fail[0.5])
assert results["sparse_max"][:5].max() <= can_fail[1.0] and results["sparse_max"][5:].max() <= can_fail[0.5]
worst = max(((contagion(dense, f, 0.0)[1] / E).max(), SHORT[int(np.argmax(contagion(dense, f, 0.0)[1] / E))], SHORT[f]) for f in range(N))
print("Largest loss in the dense network at zero recovery, share of Tier 1:", worst)
base = counts[("Tier 1 capital as reported", 0.4)]
by_bank = pd.DataFrame({"bank": SHORT, "liabilities": l_out / 1000, "share": 100 * (base > 0).mean(axis=0), "mean": base.mean(axis=0)})
hit = np.zeros(N)
for X in sparse:
    for f in range(N):
        d, _ = contagion(X, f, 0.4)
        d[f] = False
        hit += d
by_bank["hit"] = 100 * hit / (N_DRAWS * (N - 1))
by_bank["ratio"] = 100 * a_in / E
by_bank = by_bank.sort_values("share", ascending=False).reset_index(drop=True)
by_bank.round(1)

# %% [markdown]
# **How much concentration is needed?** Any weighted average of the two reconstructions satisfies the totals. We mix them with weight $w$ on the sparse network, at a recovery rate of 40%, and use the first 200 sparse networks.

# %%
weights = np.linspace(0, 1, 11)
mixed = pd.DataFrame({label: [summary([w * X + (1 - w) * dense for X in sparse[:200]], 0.4, eq)[0]["share"] for w in weights]
                      for label, eq in (("as reported", E), ("reduced by half", E / 2))}, index=weights)
start = {k: mixed.index[mixed[k] > 0][0] for k in mixed}
print("Smallest weight with contagion:", start)
mixed.round(1)

# %% [markdown]
# ## 6. Figures

# %%
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.5), sharey=True)
for ax, X, title in ((axes[0], dense, "Maximum entropy"), (axes[1], sparse[0], "One sparse network")):
    im = ax.imshow(X[:N, :N].T / E[:, None] * 100, cmap="cividis", vmin=0, vmax=100)
    ax.set_title(title, fontsize=9)
    ax.set_xticks(range(N), SHORT, rotation=90, fontsize=6)
    ax.set_yticks(range(N), SHORT, fontsize=6)
    ax.set_xlabel("Borrower", fontsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
axes[0].set_ylabel("Lender", fontsize=8)
fig.colorbar(im, ax=axes, shrink=0.75, label="Exposure, % of lender's Tier 1")
fig.savefig("figures/case_networks.pdf", bbox_inches="tight")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(5.8, 2.8))
for (label, g), c in zip(results.groupby("capital", sort=False), (NAVY, AMBER)):
    ax.plot(100 * g["recovery"], g["sparse_share"], "o-", color=c, ms=4, label=f"Sparse, {label.replace('Tier 1 capital ', '')}")
    ax.plot(100 * g["recovery"], g["dense_share"], "s--", color=c, ms=4, mfc="white", label=f"Dense, {label.replace('Tier 1 capital ', '')}")
ax.set_xlabel("Recovery rate (%)")
ax.set_ylabel("Failures with contagion (%)")
ax.set_ylim(-1)
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
fig.savefig("figures/case_contagion.pdf")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(5.8, 2.5))
for k, c in zip(mixed, (NAVY, AMBER)):
    ax.plot(100 * mixed.index, mixed[k], "o-", ms=4, color=c, label=f"Tier 1 capital {k}")
ax.set_xlabel("Weight of the sparse network (%)")
ax.set_ylabel("Failures with\ncontagion (%)")
ax.set_ylim(-0.7)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/case_mix.pdf")
plt.show()

# %% [markdown]
# ## 7. Tables and numbers for the lecture notes

# %%
def write_table(lines, header, spec, path):
    """Write a booktabs tabular fragment."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n" + header + " \\\\\n\\midrule\n")
        f.write("\n".join(line if isinstance(line, str) else " & ".join(line) + " \\\\" for line in lines) + "\n\\bottomrule\n\\end{tabular}\n")


lines = []
for label, g in results.groupby("capital", sort=False):
    lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\")
    lines += [[f"{100*r.recovery:.0f}", f"{r.dense_share:.0f}", f"{r.dense_max}", f"{r.sparse_share:.1f}", f"{r.sparse_mean:.2f}", f"{r.sparse_max}", f"{r.sparse_networks:.0f}"] for r in g.itertuples()]
write_table(lines, " & \\multicolumn{2}{c}{Dense} & \\multicolumn{4}{c}{Sparse (1,000 networks)} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-7}\nRecovery (\\%) & Share (\\%) & Max. & Share (\\%) & Mean & Max. & Networks (\\%)", "lrrrrrr", "tables/case_results.tex")
write_table([[r.bank, f"{r.liabilities:.0f}", f"{r.share:.0f}", f"{r.ratio:.0f}", f"{r.hit:.1f}"] for r in pd.concat([by_bank.head(5), by_bank[by_bank["hit"] > 0.05]]).drop_duplicates().itertuples()],
            "Bank & Deposits & Causes (\\%) & Loans/Tier 1 (\\%) & Suffers (\\%)", "lrrrr", "tables/case_banks.tex")

R = results.set_index(["capital", "recovery"])
full, half = "Tier 1 capital as reported", "Tier 1 capital reduced by half"
top_hit = by_bank.sort_values("hit", ascending=False)["bank"].tolist()
hr = by_bank.sort_values("ratio", ascending=False)
macros = {
    "CaseLiab": f"{l_out.sum() / 1000:,.0f}".replace(",", "{,}"), "CaseLoans": f"{a_in.sum() / 1000:.0f}", "CaseTier": f"{E.sum() / 1000:,.0f}".replace(",", "{,}"),
    "CaseRestOwes": f"{l[-1] / 1000:.0f}", "CaseRestLends": f"{a[-1] / 1000:,.0f}".replace(",", "{,}"),
    "CaseLinksDense": str(links(dense)), "CaseLinksSparse": f"{np.mean([links(X) for X in sparse]):.0f}",
    "CaseInDense": f"{100 * dense[:N, :N].sum() / l_out.sum():.0f}", "CaseInSparse": f"{100 * np.mean([X[:N, :N].sum() for X in sparse]) / l_out.sum():.0f}",
    "CaseWorst": f"{100 * worst[0]:.1f}", "CaseWorstLender": worst[1], "CaseWorstBorrower": worst[2],
    "CaseSparseForty": f"{R.loc[(full, 0.4), 'sparse_share']:.0f}", "CaseSparseZero": f"{R.loc[(full, 0.0), 'sparse_share']:.0f}", "CaseSparseEighty": f"{R.loc[(full, 0.8), 'sparse_share']:.0f}",
    "CaseMaxForty": str(R.loc[(full, 0.4), "sparse_max"]), "CaseMaxZero": str(R.loc[(full, 0.0), "sparse_max"]), "CaseNetForty": f"{R.loc[(full, 0.4), 'sparse_networks']:.0f}",
    "CaseHalfForty": f"{R.loc[(half, 0.4), 'sparse_share']:.0f}", "CaseHalfMaxForty": str(R.loc[(half, 0.4), "sparse_max"]),
    "CaseHalfDenseForty": f"{R.loc[(half, 0.4), 'dense_share']:.0f}", "CaseHalfDenseZero": f"{R.loc[(half, 0.0), 'dense_share']:.0f}",
    "CaseTopBank": by_bank["bank"][0], "CaseTopShare": f"{by_bank['share'][0]:.0f}", "CaseSecondBank": by_bank["bank"][1],
    "CaseHitOne": top_hit[0], "CaseHitTwo": top_hit[1], "CaseHitThree": top_hit[2],
    "CaseRatioOne": f"{hr['ratio'].iloc[0]:.0f}", "CaseRatioOneBank": hr["bank"].iloc[0], "CaseMedianRatio": f"{np.median(100 * a_in / E):.0f}",
    "CaseMixFull": f"{100 * start['as reported']:.0f}", "CaseMixHalf": f"{100 * start['reduced by half']:.0f}", "CaseMixMid": f"{mixed['as reported'].iloc[5]:.1f}", "CaseMixMidHalf": f"{mixed['reduced by half'].iloc[5]:.0f}",
    "CaseOverHalf": str(can_fail[0.5]), "CaseHalfMaxZero": str(R.loc[(half, 0.0), "sparse_max"]), "CaseHitOneShare": f"{by_bank['hit'].max():.1f}",
    "CaseHitTwoShare": f"{by_bank['hit'].nlargest(2).iloc[1]:.1f}", "CaseHalfZero": f"{R.loc[(half, 0.0), 'sparse_share']:.0f}",
    "CaseOverHundred": str(int((a_in > E).sum())), "CaseOverNames": ", ".join(np.array(SHORT)[a_in > E]),
}


def write_macros(values, path="numbers.tex"):
    """Write a dict {MacroName: formatted string} as LaTeX macros."""
    with open(path, "w", encoding="utf-8") as f:
        for name, value in values.items():
            f.write(f"\\newcommand{{\\{name}}}{{{value}}}\n")


write_macros(macros)
macros

# %% [markdown]
# ## 8. Discussion
# 1. What does a result of zero contagious defaults in the dense network permit us to conclude?
# 2. Which channels from weeks 2 to 4 are missing?
# 3. Some banks in the sample are central institutions of cooperative groups or savings banks. How does this affect the interpretation of their interbank positions?
#
# **Extension.** Let two banks fail at the same time instead of one, and compare the dense and the sparse networks again.
