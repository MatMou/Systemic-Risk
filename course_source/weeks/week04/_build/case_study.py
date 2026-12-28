# %% [markdown]
# # Week 4 study case: common sovereign exposures of European banks
#
# **Course:** Systemic Risk. **Accompanies:** chapter 5 of the lecture notes.
#
# **Question.** Which banks would transmit the largest losses to others if sovereign bond prices fell and banks restored their leverage?
#
# The data are **real**: EBA transparency exercise 2025 (30 June 2025) and Eurostat government debt. The shocks, the price impact and the rule for sales are **assumptions**.

# %% [markdown]
# ## 1. Setup
# There is no random draw. The baseline price impact is that of Greenwood, Landier and Thesmar (2015): 10 basis points per EUR 10 billion sold.

# %%
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ISSUERS = ["FR", "IT", "ES", "DE", "BE", "NL", "AT", "FI", "PT", "GR"]
PSI0 = 0.001 / 10_000            # price impact per EUR million sold
NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "pdf.fonttype": 42})
print("numpy", np.__version__, "| pandas", pd.__version__, "| matplotlib", matplotlib.__version__)

# %% [markdown]
# ## 2. Data
# Sheet `Case` contains Tier 1 capital, the leverage exposure and direct exposures to ten euro area governments for the 40 largest banks. We use exposures with a residual maturity of at least one year, because the price of shorter claims hardly reacts to yields. Sheet `Case_all` contains all maturities and serves as a sensitivity test. Sheet `Case_debt` contains the debt of these governments. All amounts are in EUR million.

# %%
banks = pd.read_excel("week04_data.xlsx", sheet_name="Case")
banks_all = pd.read_excel("week04_data.xlsx", sheet_name="Case_all").set_index("lei").loc[banks["lei"]].reset_index()
debt = pd.read_excel("week04_data.xlsx", sheet_name="Case_debt", index_col="issuer")["debt"][ISSUERS]
SHORT = {"R0MUWSFPU8MPRO8K5P83": "BNP Paribas", "FR969500TJ5KRTCJQWXH": "Crédit Agricole", "5493006QMFDDMYWIAM13": "Santander",
         "FR9695005MSX1OYEMGDF": "BPCE", "O2RNE8IBXP4R0TD8PU41": "Société Générale", "7LTWFZYICNSX8D621K86": "Deutsche Bank",
         "549300NYKK9MWM7GGW15": "ING", "9695000CG7B84NLR5984": "Crédit Mutuel", "549300TRUWO2CD2G5692": "UniCredit",
         "K8MS7FD7N5Z2WQ51AZ71": "BBVA", "2W8N8UU78PMDQKZENC08": "Intesa Sanpaolo", "DG3RU1DBUFHT4ZF9WN62": "Rabobank",
         "851WYGNLUQLFZBSYGB56": "Commerzbank", "7CUNS533WID6K7DGFI87": "CaixaBank", "529900HNOAA1KXQJUQ27": "DZ Bank",
         "213800X3Q9LSAKRUWY91": "KBC", "96950066U5XAAIRCPA78": "La Banque Postale", "SI5RG2M0WQQLZCXKRM20": "Banco de Sabadell",
         "815600E4E6DCD2D25E30": "Banco BPM", "NNVPP80YIZGEY2314M97": "Iccrea", "J4CP7MHCXR8DAQMKIL78": "Monte dei Paschi",
         "N747OI7JINV7RUUH6190": "BPER", "A5GWLFH3KM7YV2SFQL84": "Belfius"}
banks["short"] = banks["lei"].map(SHORT).fillna(banks["bank"])
E = banks["tier1"].to_numpy()
A = banks["leverage_exposure"].to_numpy()
H = banks[ISSUERS].to_numpy()             # holdings, one year or more
H_all = banks_all[ISSUERS].to_numpy()     # holdings, all maturities
lev = A / E
print(f"{len(banks)} banks, assets {A.sum()/1e6:.1f} trillion, Tier 1 {E.sum()/1e3:.0f} billion, leverage {A.sum()/E.sum():.1f}")
holdings = pd.DataFrame({"holdings": H.sum(axis=0) / 1000, "debt": debt / 1000, "share": 100 * H.sum(axis=0) / debt}, index=ISSUERS)
holdings["max_bank"] = 100 * H.max(axis=0) / H.sum(axis=0)
holdings.round(1)

# %% [markdown]
# ## 3. Model
# The function implements notes eqs. (4.1) to (4.6). Two rules for sales are compared.
#
# * **Proportional:** a bank sells all assets in proportion to its portfolio weights, as in the notes. Sales of other assets have no price effect here, so the result is a lower bound.
# * **Bonds first:** a bank sells only its sovereign exposures, up to the amount that it holds.
#
# Systemicness is the contribution of one selling bank to aggregate vulnerability. Indirect vulnerability is the second-round loss of one bank divided by its own capital.

# %%
def fire_sale(shock, psi, rule="proportional", H=H):
    """Direct losses, sales, price falls and the measures of chapter 4."""
    direct = H @ shock
    need = (lev - 1) * direct
    after = H * (1 - shock)                                   # holdings after the shock
    if rule == "proportional":
        sold = need[:, None] * H / A[:, None]
    else:
        total = after.sum(axis=1)
        sold = np.minimum(need, total)[:, None] * after / np.maximum(total, 1e-9)[:, None]   # a bank without bonds sells none
    fall = psi * sold.sum(axis=0)
    second = H @ fall
    systemic = sold @ (psi * H.sum(axis=0)) / E.sum()
    return {"direct": direct, "need": need, "sold": sold, "fall": fall, "second": second,
            "AV": second.sum() / E.sum(), "S": systemic, "IV": second / E}


uniform = np.full(len(ISSUERS), 0.05)
south = np.where(np.isin(ISSUERS, ["IT", "ES", "PT", "GR"]), 0.10, 0.0)
SHOCKS = {"Uniform": uniform, "Concentrated": south}
psi_flat = np.full(len(ISSUERS), PSI0)
psi_size = PSI0 * debt.mean() / debt.to_numpy()               # inversely proportional to the size of the market
base = fire_sale(uniform, psi_flat)
assert np.isclose(base["S"].sum(), base["AV"])
print(f"Direct loss {100*base['direct'].sum()/E.sum():.1f}% of Tier 1, AV {100*base['AV']:.2f}%, largest price fall {100*base['fall'].max():.2f}%")

# %% [markdown]
# ## 4. Aggregate vulnerability by shock, rule and price impact

# %%
rows = []
for name, shock in SHOCKS.items():
    for rule in ("proportional", "bonds first"):
        r = {"shock": name, "rule": rule, "direct": 100 * (H @ shock).sum() / E.sum()}
        for label, psi in (("half", psi_flat / 2), ("base", psi_flat), ("double", 2 * psi_flat), ("size", psi_size)):
            r[label] = 100 * fire_sale(shock, psi, rule)["AV"]
        rows.append(r)
grid = pd.DataFrame(rows)
grid.round(2)

# %% [markdown]
# ## 5. Ranking of banks
# We decompose systemicness as in notes eq. (4.6): size, leverage, direct exposure and linkage.

# %%
table = banks[["short", "country"]].copy()
table["S"] = 100 * base["S"]
table["share"] = 100 * base["S"] / base["AV"]
table["assets"], table["leverage"] = A / 1000, lev
table["exposure"] = 100 * base["direct"] / A                  # w_i's, percent of assets
table["linkage"] = 1e4 * (H @ (psi_flat * H.sum(axis=0))) / A   # basis points of loss in the system per euro sold
table["direct"] = 100 * base["direct"] / E
table["IV"] = 100 * base["IV"]
check = (A / E.sum()) * (lev - 1) * (table["exposure"] / 100) * (table["linkage"] / 1e4) * 100
assert np.allclose(check, table["S"])
table["rank_assets"] = table["assets"].rank(ascending=False).astype(int)
top = table.sort_values("S", ascending=False).reset_index(drop=True)
top.head(10).round(2)

# %%
def spearman(x, y):
    """Spearman rank correlation."""
    return pd.Series(x).rank().corr(pd.Series(y).rank())


variants = {"Concentrated shock": fire_sale(south, psi_flat)["S"], "Impact scaled by market size": fire_sale(uniform, psi_size)["S"],
            "Bonds first": fire_sale(uniform, psi_flat, "bonds first")["S"], "All maturities": fire_sale(uniform, psi_flat, H=H_all)["S"], "Total assets": A}
rank_corr = pd.Series({k: spearman(base["S"], v) for k, v in variants.items()})
other = {n: set(banks["short"][np.argsort(-v)[:10]]) for n, v in variants.items()}
top10 = set(top["short"][:10])
print({k: len(v & top10) for k, v in other.items()}, "of the baseline top 10 remain in the top 10")
size_bonds = spearman(variants["Bonds first"], A)
print(f"Rank correlation with size: proportional {rank_corr['Total assets']:.2f}, bonds first {size_bonds:.2f}")
leaders = banks["short"].iloc[np.argsort(-variants["Bonds first"])[:3]].tolist()
print("Largest contributors if sovereign assets are sold first:", leaders)
all_share = 100 * variants["All maturities"] / variants["All maturities"].sum()
print("All maturities, largest shares:", {banks["short"][i]: round(all_share[i], 1) for i in np.argsort(-all_share)[:3]})
rank_corr.round(2)

# %% [markdown]
# ## 6. Figures

# %%
fig, ax = plt.subplots(figsize=(6.0, 3.6))
t = top.head(10).iloc[::-1]
bonds = pd.Series(100 * variants["Bonds first"] / variants["Bonds first"].sum(), index=banks["short"])
pos = np.arange(len(t))
ax.barh(pos + 0.2, t["share"], 0.38, color=NAVY, label="Proportional sales")
ax.barh(pos - 0.2, bonds[t["short"]], 0.38, color=AMBER, label="Sovereign assets first")
ax.set_yticks(pos, t["short"])
ax.set_xlabel("Share of aggregate vulnerability (%)")
ax.set_xlim(0, 13.5)
ax.legend(frameon=False, fontsize=8, loc="center right")
fig.tight_layout()
fig.savefig("figures/case_ranking.pdf")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(6.0, 3.1))
ax.scatter(table["assets"], table["share"], color=NAVY, s=16)
for _, r in table.iterrows():
    if r["share"] > 4.5 or r["assets"] > 1400:
        ax.annotate(r["short"], (r["assets"], r["share"]), xytext={"UniCredit": (4, -10), "Iccrea": (4, 5), "La Banque Postale": (5, -7)}.get(r["short"], (4, 3)),
                    textcoords="offset points", fontsize=7.5)
ax.set_xlabel("Leverage exposure, EUR billion")
ax.set_ylabel("Share of aggregate\nvulnerability (%)")
ax.set_xlim(0, 3000)
ax.set_ylim(0)
fig.tight_layout()
fig.savefig("figures/case_size.pdf")
plt.show()

# %% [markdown]
# ## 7. Tables and numbers for the lecture notes

# %%
def write_table(lines, header, spec, path):
    """Write a booktabs tabular fragment."""
    with open(path, "w") as f:
        f.write("\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n" + header + " \\\\\n\\midrule\n")
        f.write("\n".join(" & ".join(line) + " \\\\" for line in lines) + "\n\\bottomrule\n\\end{tabular}\n")


write_table([[k, f"{r.holdings:.0f}", f"{r.debt:,.0f}".replace(",", "{,}"), f"{r.share:.0f}", f"{r.max_bank:.0f}"] for k, r in holdings.iterrows()],
            "Issuer & Holdings & Debt & Holdings (\\% of debt) & Largest holder (\\%)", "lrrrr", "tables/case_holdings.tex")
write_table([[r.shock, r.rule.capitalize(), f"{r.direct:.1f}", f"{r.half:.2f}", f"{r.base:.2f}", f"{r.double:.2f}", f"{r['size']:.2f}"] for _, r in grid.iterrows()],
            "Shock & Rule & Direct & Half & Baseline & Double & By market size", "llrrrrr", "tables/case_av.tex")
write_table([[str(i + 1), r.short, r.country, f"{r.share:.1f}", str(r.rank_assets), f"{r.leverage:.1f}", f"{r.exposure:.2f}", f"{r.linkage:.0f}", f"{r.direct:.1f}", f"{r.IV:.2f}"]
             for i, r in top.head(10).iterrows()],
            "& Bank & Country & Share & Size rank & $\\ell$ & $\\bm w_i'\\bm s$ & $\\nu_i$ & Direct & $IV_i$", "rllrrrrrrr", "tables/case_banks.tex")

two = table.set_index("short").loc[["BNP Paribas", "Iccrea"]]
ratio = (two.iloc[0][["assets", "leverage", "exposure", "linkage", "S"]] / two.iloc[1][["assets", "leverage", "exposure", "linkage", "S"]])
ratio["leverage"] = (two["leverage"].iloc[0] - 1) / (two["leverage"].iloc[1] - 1)
assert np.isclose(ratio.drop("S").prod(), ratio["S"])
g = grid.set_index(["shock", "rule"])
macros = {
    "CaseBanks": str(len(banks)), "CaseAssets": f"{A.sum() / 1e6:.1f}", "CaseTier": f"{E.sum() / 1000:,.0f}".replace(",", "{,}"), "CaseLev": f"{A.sum() / E.sum():.1f}",
    "CaseHold": f"{H.sum() / 1e6:.2f}", "CaseHoldShare": f"{100 * H.sum() / A.sum():.1f}", "CaseHoldEq": f"{H.sum() / E.sum():.1f}",
    "CaseDirect": f"{g.loc[('Uniform', 'proportional'), 'direct']:.1f}", "CaseDirectCon": f"{g.loc[('Concentrated', 'proportional'), 'direct']:.1f}",
    "CaseAV": f"{g.loc[('Uniform', 'proportional'), 'base']:.2f}", "CaseAVcon": f"{g.loc[('Concentrated', 'proportional'), 'base']:.2f}",
    "CaseAVbonds": f"{g.loc[('Uniform', 'bonds first'), 'base']:.1f}", "CaseAVbondsCon": f"{g.loc[('Concentrated', 'bonds first'), 'base']:.1f}",
    "CaseAVbondsHalf": f"{g.loc[('Uniform', 'bonds first'), 'half']:.1f}", "CaseAVbondsDouble": f"{g.loc[('Uniform', 'bonds first'), 'double']:.1f}",
    "CaseRatio": f"{g.loc[('Uniform', 'bonds first'), 'base'] / g.loc[('Uniform', 'proportional'), 'base']:.0f}",
    "CaseFall": f"{100 * base['fall'].max():.2f}", "CaseSoldAll": f"{base['need'].sum() / 1e6:.1f}", "CaseSoldBonds": f"{base['sold'].sum() / 1000:.0f}",
    "CaseTopOne": top["short"][0], "CaseTopOneShare": f"{top['share'][0]:.0f}", "CaseTopThree": f"{top['share'][:3].sum():.0f}", "CaseTopTen": f"{top['share'][:10].sum():.0f}",
    "CaseCorrSize": f"{rank_corr['Total assets']:.2f}", "CaseCorrCon": f"{rank_corr['Concentrated shock']:.2f}",
    "CaseCorrImpact": f"{rank_corr['Impact scaled by market size']:.2f}", "CaseCorrBonds": f"{rank_corr['Bonds first']:.2f}",
    "CaseSizeBonds": f"{size_bonds:.2f}", "CaseLeadOne": leaders[0], "CaseLeadTwo": leaders[1], "CaseLeadThree": leaders[2],
    "CaseRatA": f"{ratio.assets:.1f}", "CaseRatL": f"{ratio.leverage:.1f}", "CaseRatX": f"{ratio.exposure:.2f}", "CaseRatN": f"{ratio.linkage:.2f}", "CaseRatS": f"{ratio.S:.2f}",
    "CaseMaxDirect": f"{table['direct'].max():.0f}", "CaseMaxDirectCon": f"{100 * ((H @ south) / E).max():.0f}", "CaseMaxDirectConBank": banks["short"][int(np.argmax((H @ south) / E))],
    "CaseExcluded": f"{100 * (1 - H.sum() / H_all.sum()):.0f}", "CaseCorrAll": f"{rank_corr['All maturities']:.2f}",
    "CaseAllTwo": f"{np.sort(all_share)[-2:].sum():.0f}",
    "CaseShareLBP": f"{table.loc[table.short == 'La Banque Postale', 'share'].iloc[0]:.0f}", "CaseShareBPCE": f"{table.loc[table.short == 'BPCE', 'share'].iloc[0]:.0f}",
    "CaseKeepMin": str(min(len(v & top10) for k, v in other.items() if k != "Total assets")),
    "CaseMaxIV": f"{table['IV'].max():.2f}", "CaseMaxIVbank": table.loc[table["IV"].idxmax(), "short"],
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
# 1. How do central bank purchases of government bonds enter the model?
# 2. Why might banks sell liquid assets first, and what does the comparison of the two rules show?
# 3. The exposures include loans to governments and securities held at amortised cost. How does this change the interpretation of the direct loss?
#
# **Extension.** Set the shock to 10% for France only and compare the ranking with the baseline.
