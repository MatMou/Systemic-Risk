# %% [markdown]
# # Week 10 study case: adding second-round losses to the 2025 EU-wide stress test
#
# **Course:** Systemic Risk. **Accompanies:** chapter 5 of the lecture notes.
#
# **Question.** How much larger would capital depletion be if banks also suffered fire-sale and interbank losses?
#
# The first round is **real**: bank-level results of the 2025 EU-wide stress test of the European Banking Authority. The later rounds use real exposures, but the price impact, the behaviour of banks, the bilateral network and the revaluation of claims are **assumptions**. The stress test is a hypothetical scenario, and the results are not a forecast for any bank.

# %% [markdown]
# ## 1. Setup
# There is no random draw. The baseline price impact is that of week 4: 10 basis points per EUR 10 billion sold.

# %%
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ISSUERS = ["FR", "IT", "ES", "DE", "BE", "NL", "AT", "FI", "PT", "GR"]
PSI0 = 0.001 / 10_000                # price impact per EUR million sold
RHO0 = 0.10                          # share of a debtor's relative loss that creditors recognise
NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "pdf.fonttype": 42})
print("numpy", np.__version__, "| pandas", pd.__version__, "| matplotlib", matplotlib.__version__)

# %% [markdown]
# ## 2. First round: the published results
# We reproduce the aggregate and split the fall of the ratio into the loss of capital and the growth of risk-weighted assets (notes, eq. (1.5)).

# %%
data = pd.read_excel("week10_data.xlsx", sheet_name="Case")
other = pd.read_excel("week10_data.xlsx", sheet_name="Case_other").iloc[0]
c0, w0 = data["cet1_2024"].sum(), data["rwa_2024"].sum()
c1, w1 = data["cet1_adv_2027"].sum(), data["rwa_adv_2027"].sum()
start, end = 100 * c0 / w0, 100 * c1 / w1
part_capital, part_rwa = 100 * (c0 - c1) / w1, start * (w1 - w0) / w1
assert np.isclose(start - end, part_capital + part_rwa)
print(f"{len(data)} banks: CET1 ratio from {start:.2f}% to {end:.2f}%, depletion {100*(start-end):.0f} basis points")
print(f"Loss of capital {(c0-c1)/1000:.0f} billion ({part_capital:.2f} points), growth of risk-weighted assets {100*(w1/w0-1):.1f}% ({part_rwa:.2f} points)")

years = pd.DataFrame({"cet1": [c0 / 1000] + [data[f"cet1_adv_{y}"].sum() / 1000 for y in (2025, 2026, 2027)], "rwa": [w0 / 1000] + [data[f"rwa_adv_{y}"].sum() / 1000 for y in (2025, 2026, 2027)]}, index=[2024, 2025, 2026, 2027])
years["ratio"] = 100 * years["cet1"] / years["rwa"]
bank_part = 100 * (data["cet1_2024"] - data["cet1_adv_2027"]) / data["rwa_adv_2027"]
bank_drop = 100 * data["cet1_2024"] / data["rwa_2024"] - 100 * data["cet1_adv_2027"] / data["rwa_adv_2027"]
print("Depletion of single banks, points: 10th percentile, median, 90th percentile:", bank_drop.quantile([0.1, 0.5, 0.9]).round(1).tolist())
years.round(2)

# %% [markdown]
# ## 3. Banks for the later rounds
# One bank is not part of the transparency data and is left out of the later rounds. A negative loss is a gain of capital over the horizon.

# %%
b = data.dropna(subset=ISSUERS).reset_index(drop=True)
N = len(b)
E0, E1, R = b["cet1_2024"].to_numpy(), b["cet1_adv_2027"].to_numpy(), b["rwa_adv_2027"].to_numpy()
X = b["leverage_exposure"].to_numpy()
H = b[ISSUERS].to_numpy()
tscr, ocr = b["req_tscr"].to_numpy(), b["req_ocr"].to_numpy()
first = E0 - E1
ratio = lambda capital: 100 * capital / R
system = lambda capital: 100 * capital.sum() / R.sum()
print(f"{N} banks, first-round loss {first.sum()/1000:.0f} billion, ratio at the end {system(E1):.2f}%")
print("Banks with a gain of capital:", int((first < 0).sum()), "| below the requirement with buffers:", int((ratio(E1) < ocr).sum()), "| below the minimum requirement:", int((ratio(E1) < tscr).sum()))
margin = ratio(E1) - tscr
print("Smallest margin above the minimum:", round(float(margin.min()), 2), "points")
print("Sovereign holdings:", round(H.sum() / 1000), "billion")

# %% [markdown]
# ## 4. Second round: fire sales
# The model is that of week 4 (notes, eq. (2.2)). Only sovereign bonds have a price impact. We compare three rules.
#
# * **Leverage target:** banks sell all assets in proportion to restore their initial leverage.
# * **Requirement:** only banks below their requirement with buffers sell, and only as much as they need (notes, eq. (2.6)).
# * **Bonds first:** banks restore their leverage and sell sovereign bonds before other assets.

# %%
RULES = ["Leverage target", "Requirement", "Bonds first"]


def fire_sale(rule, impact=1.0):
    """Sales by issuer and second-round loss of each bank; impact is a multiple of the baseline price impact."""
    need = np.maximum(first, 0) * (X / E0 - 1)
    if rule == "Leverage target":
        share = need / X
    elif rule == "Requirement":
        share = np.maximum(0, 1 - ratio(E1) / ocr)
    else:
        share = np.minimum(1, need / np.maximum(H.sum(axis=1), 1e-9))
    sold = (share[:, None] * H).sum(axis=0)
    fall = np.minimum(1, impact * PSI0 * sold)
    return sold, fall, H @ fall


rows = []
for rule in RULES:
    for impact in (0.5, 1, 2, 5):
        sold, fall, loss = fire_sale(rule, impact)
        rows.append((rule, impact, sold.sum() / 1000, 100 * fall.max(), loss.sum() / 1000, 1 + loss.sum() / first.sum(), system(E1 - loss), int((ratio(E1 - loss) < tscr).sum())))
sales = pd.DataFrame(rows, columns=["rule", "impact", "sold", "largest_fall", "loss", "amplification", "ratio", "below_minimum"])
sales.round(2)

# %% [markdown]
# ## 5. Third round: the interbank market
# Bilateral claims are not public. We reconstruct them with the maximum entropy method of week 5. A node *Rest* represents all other institutions.
#
# **Clearing.** If no bank has negative capital, all banks pay in full and the loss is zero.
#
# **Revaluation.** Creditors reduce the value of claims by the share `rho` of the relative loss of the debtor (week 6, notes eq. (2.4)).

# %%
def reconstruct(owed, lent, tol=1e-6):
    """Maximum entropy matrix, debtor in the row and creditor in the column; no claims of a bank on itself."""
    M = np.outer(owed, lent)
    M[np.arange(N), np.arange(N)] = 0
    while np.abs(M.sum(axis=1) - owed).max() > tol:
        M *= (owed / np.maximum(M.sum(axis=1), 1e-12))[:, None]
        M *= lent / np.maximum(M.sum(axis=0), 1e-12)
    return M


owed = np.append(b["interbank_liabilities"], other["interbank_liabilities"])
lent = np.append(b["interbank_assets"], 0.0)
lent[-1] = owed.sum() - lent.sum()
network = reconstruct(owed, lent)[:N, :N]
leverage = network.T / E0[:, None]               # claims of the bank in the row relative to its initial capital
eigenvalue = np.abs(np.linalg.eigvals(leverage)).max()
print(f"Interbank claims {lent[:-1].sum()/1000:.0f} billion, of which {network.sum()/1000:.0f} on the {N} banks; largest eigenvalue {eigenvalue:.2f}")


def revaluation(loss, rho):
    """Additional loss of each bank when creditors revalue claims on weakened debtors."""
    h1 = np.maximum(loss, 0) / E0
    before, h = np.zeros(N), h1.copy()
    while np.abs(h - before).max() > 1e-12:
        before, h = h, np.minimum(1, h + rho * leverage @ (h - before))
    return (h - h1) * E0


rows = []
for rule in RULES:
    second = fire_sale(rule)[2]
    assert (E1 - second > 0).all()               # no default, so clearing causes no loss
    for rho in (0, 0.1, 0.25, 0.5):
        third = revaluation(first + second, rho)
        final = E1 - second - third
        rows.append((rule, rho, second.sum() / 1000, third.sum() / 1000, 1 + (second + third).sum() / first.sum(), system(final), int((ratio(final) < ocr).sum()), int((ratio(final) < tscr).sum())))
rounds = pd.DataFrame(rows, columns=["rule", "rho", "second", "third", "amplification", "ratio", "below_buffers", "below_minimum"])
rounds.round(2)

# %% [markdown]
# ## 6. Which price impact breaks the first bank?
# This is a reverse stress test in one parameter: the smallest multiple of the price impact at which one bank falls below its minimum requirement.

# %%
def breaking_impact(rule, rho):
    def broken(impact):
        second = fire_sale(rule, impact)[2]
        return (ratio(E1 - second - revaluation(first + second, rho)) < tscr).any()
    if broken(0.0):
        return 0.0
    low, high = 0.0, 500.0
    if not broken(high):
        return np.inf
    for _ in range(50):
        mid = (low + high) / 2
        low, high = (low, mid) if broken(mid) else (mid, high)
    return high


critical = pd.DataFrame({rho: {rule: breaking_impact(rule, rho) for rule in RULES} for rho in (0, RHO0)})
print(critical.round(1))
grid = np.linspace(0, 6, 25)
curves = {(rule, rho): [1 + (lambda s: (s + revaluation(first + s, rho)).sum())(fire_sale(rule, m)[2]) / first.sum() for m in grid] for rule in RULES for rho in (0, RHO0)}

# %% [markdown]
# ## 7. Banks with the largest second-round losses
# The table refers to the baseline: leverage target, baseline price impact and `rho` of 10%. The later losses depend on the reconstructed network. The method spreads claims over the banks of the sample, although some banks lend mainly to the members of their own group of cooperative or savings banks. The values are therefore not estimates of actual losses of these banks.

# %%
second = fire_sale("Leverage target")[2]
third = revaluation(first + second, RHO0)
table = pd.DataFrame({"bank": b["bank"], "country": b["country"], "start": 100 * E0 / b["rwa_2024"], "adverse": ratio(E1), "second": 100 * second / R, "third": 100 * third / R, "interbank": b["interbank_assets"] / E0})
table["later"] = table["second"] + table["third"]
top = table.sort_values("later", ascending=False).head(8)
share_five = 100 * np.sort(second + third)[-5:].sum() / (second + third).sum()
print("Share of the five largest later losses:", round(share_five), "%")
print("Rank correlation of first-round and later losses, relative to risk-weighted assets:", round(pd.Series(first / R).corr(table["later"], method="spearman"), 2))
top.round(2)

# %% [markdown]
# ## 8. Figures

# %%
base = rounds[(rounds["rule"] == "Leverage target") & (rounds["rho"] == RHO0)].iloc[0]
s0 = 100 * E0.sum() / b["rwa_2024"].sum()
steps = [("Start\n(end of 2024)", s0), ("Growth of\nRWA", -s0 * (R.sum() - b["rwa_2024"].sum()) / R.sum()), ("First-round\nlosses", -100 * first.sum() / R.sum()), ("Fire sales", -100 * second.sum() / R.sum()), ("Revaluation", -100 * third.sum() / R.sum())]
level = np.cumsum([v for _, v in steps])
fig, ax = plt.subplots(figsize=(6.2, 3.0))
ax.bar(0, steps[0][1], color=NAVY, width=0.6)
for i in range(1, len(steps)):
    ax.bar(i, -steps[i][1], bottom=level[i], color=GREY if i < 3 else AMBER, width=0.6)
    ax.text(i, level[i - 1] + 0.12, f"{steps[i][1]:.2f}".replace("-", "\N{MINUS SIGN}"), ha="center", fontsize=8)
ax.bar(len(steps), level[-1], color=NAVY, width=0.6)
for x, v in ((0, level[0]), (len(steps), level[-1])):
    ax.text(x, v + 0.12, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(range(len(steps) + 1), [n for n, _ in steps] + ["End"], fontsize=8)
ax.set_ylim(0, 18)
ax.set_ylabel("CET1 ratio (%)")
fig.tight_layout()
fig.savefig("figures/case_waterfall.pdf")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(6.0, 3.0))
for rule, color in zip(RULES, (NAVY, GREY, AMBER)):
    ax.plot(grid, curves[(rule, 0)], color=color, label=rule)
    ax.plot(grid, curves[(rule, RHO0)], color=color, ls="--")
ax.axvline(1, color=RED, lw=0.8, ls=":")
ax.set_xlabel("Price impact, multiple of the baseline")
ax.set_ylabel("Amplification factor")
ax.set_ylim(1, None)
ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.2, 1.0))
fig.tight_layout()
fig.savefig("figures/case_amplification.pdf")
plt.show()

# %% [markdown]
# ## 9. Export for the lecture notes

# %%
tex = lambda s: s.replace("&", "\\&")
SHORT = {"DZ Bank AG Deutsche Zentral-Genossenschaftsbank": "DZ Bank", "COMMERZBANK Aktiengesellschaft": "Commerzbank", "Norddeutsche Landesbank -Girozentrale-": "Nord/LB", "Landesbank Baden-Württemberg": "LBBW", "Bayerische Landesbank": "BayernLB", "Morgan Stanley Europe Holding SE": "Morgan Stanley Europe", "Bankinter, S.A.": "Bankinter", "Citibank Europe plc": "Citibank Europe"}
with open("tables/case_rounds.tex", "w", encoding="utf-8") as f:
    f.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nRule for sales & $\\rho_c$ & Fire sales & Revaluation & Amplification & CET1 ratio (\\%) & Banks below \\\\\n & & (EUR bn) & (EUR bn) & & & minimum \\\\\n\\midrule\n")
    for rule in RULES:
        for k, r in enumerate(rounds[rounds["rule"] == rule].itertuples()):
            f.write(f"{rule if k == 0 else ''} & {r.rho:.2f} & {r.second:.1f} & {r.third:.1f} & {r.amplification:.2f} & {r.ratio:.2f} & {r.below_minimum} \\\\\n")
        f.write("\\addlinespace\n" if rule != RULES[-1] else "")
    f.write("\\bottomrule\n\\end{tabular}\n")
with open("tables/case_years.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n & 2024 & 2025 & 2026 & 2027 \\\\\n\\midrule\n")
    for c, label, d in (("cet1", "CET1 capital (EUR billion)", 0), ("rwa", "Risk-weighted assets (EUR billion)", 0), ("ratio", "CET1 ratio (\\%)", 2)):
        f.write(label + " & " + " & ".join(f"{v:,.{d}f}".replace(",", "{,}") for v in years[c]) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
with open("tables/case_banks.tex", "w", encoding="utf-8") as f:
    f.write("\\begin{tabular}{@{}llrrrrr@{}}\n\\toprule\n & & \\multicolumn{2}{c}{Published CET1 ratio (\\%)} & Interbank & \\multicolumn{2}{c}{Later losses (\\% of $RWA$)} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(l){6-7}\nBank & Country & 2024 & Adverse 2027 & claims/CET1 & Fire sales & Revaluation \\\\\n\\midrule\n")
    for r in top.itertuples():
        f.write(f"{tex(SHORT.get(r.bank, r.bank))} & {r.country} & {r.start:.1f} & {r.adverse:.1f} & {r.interbank:.1f} & {r.second:.2f} & {r.third:.2f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
g = lambda rule, impact, c: sales[(sales["rule"] == rule) & (sales["impact"] == impact)][c].iloc[0]
q = lambda rule, rho, c: rounds[(rounds["rule"] == rule) & (rounds["rho"] == rho)][c].iloc[0]
show = lambda v: "none" if np.isinf(v) else f"{v:.0f}"
numbers = {"CaseDropLow": f"{bank_drop.quantile(0.1):.1f}", "CaseDropMid": f"{bank_drop.median():.1f}", "CaseDropHigh": f"{bank_drop.quantile(0.9):.1f}", "CaseFirstYear": f"{100*(years.cet1[2024]-years.cet1[2025])/(years.cet1[2024]-years.cet1[2027]):.0f}", "CaseAll": f"{len(data)}", "CaseStart": f"{start:.2f}", "CaseEnd": f"{end:.2f}", "CaseDepletion": f"{100*(start-end):.0f}", "CaseLossAll": f"{(c0-c1)/1000:.0f}", "CasePartCap": f"{part_capital:.2f}", "CasePartRwa": f"{part_rwa:.2f}", "CaseRwaGrowth": f"{100*(w1/w0-1):.1f}",
           "CaseShareRwa": f"{100*part_rwa/(start-end):.0f}", "CaseN": f"{N}", "CaseFirst": f"{first.sum()/1000:.0f}", "CaseEndSub": f"{system(E1):.2f}", "CaseGain": f"{int((first<0).sum())}", "CaseBelowBuffers": f"{int((ratio(E1)<ocr).sum())}", "CaseMargin": f"{margin.min():.1f}",
           "CaseHold": f"{H.sum()/1e6:.2f}", "CaseSold": f"{g(RULES[0],1,'sold'):.0f}", "CaseSoldReq": f"{g(RULES[1],1,'sold'):.0f}", "CaseSoldBonds": f"{g(RULES[2],1,'sold')/1000:.2f}", "CaseFall": f"{g(RULES[0],1,'largest_fall'):.1f}", "CaseFallBonds": f"{g(RULES[2],1,'largest_fall'):.1f}",
           "CaseFire": f"{g(RULES[0],1,'loss'):.0f}", "CaseFireReq": f"{g(RULES[1],1,'loss'):.0f}", "CaseFireBonds": f"{g(RULES[2],1,'loss'):.0f}", "CaseAmpTwo": f"{g(RULES[0],1,'amplification'):.2f}",
           "CaseThird": f"{base.third:.0f}", "CaseAmp": f"{base.amplification:.2f}", "CaseFinal": f"{base.ratio:.2f}", "CaseFinalDrop": f"{100*(system(E1)-base.ratio):.0f}", "CaseThirdHalf": f"{q(RULES[0],0.5,'third'):.0f}", "CaseAmpHalf": f"{q(RULES[0],0.5,'amplification'):.2f}", "CaseBreakHalf": f"{q(RULES[0],0.5,'below_minimum')}",
           "CaseAmpMin": f"{rounds['amplification'].min():.2f}".replace("1.00", "1.00"), "CaseAmpMax": f"{rounds['amplification'].max():.2f}", "CaseRatioMin": f"{rounds['ratio'].min():.1f}", "CaseEigen": f"{eigenvalue:.2f}", "CaseInter": f"{lent[:-1].sum()/1000:.0f}", "CaseInside": f"{100*network.sum()/lent[:-1].sum():.0f}",
           "CaseCritLev": show(critical.loc[RULES[0], 0]), "CaseCritReq": show(critical.loc[RULES[1], 0]), "CaseCritBonds": f"{critical.loc[RULES[2], 0]:.1f}", "CaseCritLevRho": show(critical.loc[RULES[0], RHO0]), "CaseCritReqRho": show(critical.loc[RULES[1], RHO0]), "CaseCritBondsRho": f"{critical.loc[RULES[2], RHO0]:.1f}",
           "CaseShareFive": f"{share_five:.0f}", "CaseTopOne": SHORT.get(top["bank"].iloc[0], top["bank"].iloc[0]), "CaseTopTwo": SHORT.get(top["bank"].iloc[1], top["bank"].iloc[1]), "CaseTopOneInter": f"{top['interbank'].iloc[0]:.1f}", "CaseTopTwoInter": f"{top['interbank'].iloc[1]:.1f}",
           "CaseMedianInter": f"{table['interbank'].median():.1f}", "CaseRankLater": f"{pd.Series(first / R).corr(table['later'], method='spearman'):.2f}"}
with open("numbers.tex", "w", encoding="utf-8") as f:
    f.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in numbers.items())
print(len(numbers), "macros written")

# %% [markdown]
# ## 10. Questions
# 1. Should second-round losses enter bank-level requirements? Consider which bank causes a loss and which bank suffers it.
# 2. Which of the three rounds would you drop first, and why?
# 3. The network is reconstructed. How would a concentrated network change the results of section 5?
#
# **Extension.** Let fire sales follow the revaluation of interbank claims and compare the final ratio with the baseline.
