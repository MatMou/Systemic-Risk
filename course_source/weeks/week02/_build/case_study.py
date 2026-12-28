# %% [markdown]
# # Week 2 study case: Northern Rock, 2007
#
# **Course:** Systemic Risk. **Accompanies:** chapter 5 of the lecture notes.
#
# **Question.** Which depositors and creditors ran on Northern Rock, and does the model of the week describe them?
#
# The data are **real**: published balance sheets of Northern Rock at 30 June and 31 December 2007, in GBP million.

# %% [markdown]
# ## 1. Setup
# There is no random draw in this notebook, so no seed is needed.

# %%
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAVY, AMBER, GREY, TEAL, RED, SAND = "#1F3A5F", "#C8860D", "#8A94A3", "#3B7F86", "#A23B3B", "#D9C9A3"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "pdf.fonttype": 42})
print("numpy", np.__version__, "| pandas", pd.__version__, "| matplotlib", matplotlib.__version__)

# %% [markdown]
# ## 2. Data
# Sheet `Case` lists each balance sheet item at both dates. We first check that assets equal liabilities plus equity.

# %%
data = pd.read_excel("week02_data.xlsx", sheet_name="Case", parse_dates=["date"])
wide = data.pivot_table(index=["side", "category", "item"], columns="date", values="amount", sort=False)
wide.columns = ["june", "december"]
totals = wide.groupby(np.where(wide.index.get_level_values("side") == "asset", "assets", "funding")).sum()
print(data.shape)
print(totals.round(1))
wide

# %% [markdown]
# ## 3. Funding by category
# We group liabilities by type. *Retail* and *wholesale* funding are the claims that holders could withdraw or decline to renew within a short period. Securitised notes and covered bonds have longer maturities and are backed by specific mortgages.

# %%
def funding_table(frame):
    """Funding by category at both dates, with changes."""
    t = frame[frame.index.get_level_values("side") != "asset"].groupby("category", sort=False).sum()
    t["change"] = t["december"] - t["june"]
    t["percent"] = 100 * t["change"] / t["june"].where(t["june"] > 0)
    return t


funding = funding_table(wide)
retail = wide.xs("retail", level="category").droplevel("side").copy()
retail["percent"] = 100 * (retail["december"] / retail["june"] - 1)
print(funding.round(1))
retail.round(1)

# %% [markdown]
# ## 4. Resources and claims in June 2007
# We map the balance sheet to the model. Let $Y$ be liquid assets, $X$ the long-term assets that are free to be sold, and $B$ the claims that can run. Equation (3.3) of the notes, multiplied by the size of the bank, gives the share of claims that exhausts the bank:
#
# $$\bar n=\frac{Y+\lambda X}{B}.$$
#
# Mortgages that back securitised notes and covered bonds are not available to other creditors. The balance sheet does not report them separately. We use three definitions:
#
# * **A:** liquid assets include securities; one pound of mortgages backs one pound of notes and covered bonds;
# * **B:** as A, but securities must be sold at the price $\lambda$;
# * **C:** as A, but each pound of notes and covered bonds is backed by 1.2 pounds of mortgages (an illustrative value).

# %%
june = wide["june"].groupby("category").sum()
B = june["retail"] + june["wholesale"]
backed = june["securitised"] + june["covered"]
DEFS = {"A": (june["liquid"] + june["securities"], june["loans"] - backed),
        "B": (june["liquid"], june["loans"] - backed + june["securities"]),
        "C": (june["liquid"] + june["securities"], june["loans"] - 1.2 * backed)}


def exhaustion_share(lam, liquid, free, claims):
    """Share of claims whose withdrawal exhausts the bank, notes eq. (3.3)."""
    return (liquid + lam * free) / claims


def critical_value(liquid, free, claims):
    """Liquidation value below which withdrawal of all claims exhausts the bank."""
    return (claims - liquid) / free


lams = np.array([0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
coverage = pd.DataFrame({k: 100 * exhaustion_share(lams, *v, B) for k, v in DEFS.items()}, index=lams)
critical = {k: critical_value(*v, B) for k, v in DEFS.items()}
print("Claims that can run:", round(B, 1))
print("Critical liquidation value:", {k: round(v, 3) for k, v in critical.items()})
coverage.round(1)

# %% [markdown]
# ## 5. Comparison with the observed outflow
# The observed outflow is the fall in retail and wholesale funding between the two dates. We also compute the critical liquidation value if retail deposits were fully insured and only wholesale creditors could run.

# %%
outflow = -(funding.loc["retail", "change"] + funding.loc["wholesale", "change"])
observed = outflow / B
needed = (observed * B - DEFS["A"][0]) / DEFS["A"][1]
insured = {k: critical_value(*v, june["wholesale"]) for k, v in DEFS.items()}
print(f"Outflow {outflow:.0f}, share of claims {observed:.3f}, liquidation value that covers it {needed:.2f}")
print("Critical value if retail deposits do not run:", {k: round(v, 2) for k, v in insured.items()})

# %% [markdown]
# ## 6. Figures

# %%
order = ["retail", "wholesale", "securitised", "covered", "official", "other", "equity"]
names = {"retail": "Retail deposits", "wholesale": "Wholesale funding", "securitised": "Securitised notes",
         "covered": "Covered bonds", "official": "Bank of England loan", "other": "Other liabilities", "equity": "Equity"}
colors = dict(zip(order, [NAVY, AMBER, GREY, SAND, RED, TEAL, "black"]))
fig, ax = plt.subplots(figsize=(6.3, 2.6))
for pos, col in ((1, "june"), (0, "december")):
    left = 0
    for c in order:
        v = funding.loc[c, col] / 1000
        ax.barh(pos, v, left=left, color=colors[c], height=0.6, edgecolor="white", lw=0.5, label=names[c] if pos else None)
        if v > 7:
            ax.text(left + v / 2, pos, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="black" if c in ("covered", "wholesale", "securitised") else "white")
        left += v
ax.set_yticks([1, 0], ["June 2007", "December 2007"])
ax.set_xlabel("GBP billion")
ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="lower center", bbox_to_anchor=(0.45, 1.0))
fig.tight_layout()
fig.savefig("figures/case_funding.pdf")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(6.0, 2.9))
grid = np.linspace(0, 1, 101)
for (k, v), c, s in zip(DEFS.items(), (NAVY, AMBER, TEAL), ("-", "--", "-.")):
    ax.plot(grid, 100 * exhaustion_share(grid, *v, B), color=c, ls=s, label=f"Definition {k}")
ax.axhline(100 * observed, color=RED, lw=1, label="Observed outflow, June to December")
ax.axhline(100, color="black", lw=0.8, ls=":")
ax.set_xlabel(r"Liquidation value of long-term assets, $\lambda$")
ax.set_ylabel(r"Share of claims, $\bar n$ (%)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 125)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig("figures/case_critical.pdf")
plt.show()

# %% [markdown]
# ## 7. Tables and numbers for the lecture notes

# %%
def write_table(lines, header, spec, path):
    """Write a booktabs tabular fragment."""
    with open(path, "w") as f:
        f.write("\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n" + header + " \\\\\n\\midrule\n")
        f.write("\n".join(line if line == "\\midrule" else " & ".join(line) + " \\\\" for line in lines))
        f.write("\n\\bottomrule\n\\end{tabular}\n")


num = lambda v: f"{v:,.0f}".replace(",", "{,}")
pct = lambda v: "--" if np.isnan(v) else f"${v:.1f}$"
rows = [[names[c], num(funding.loc[c, "june"]), num(funding.loc[c, "december"]),
         f"${num(funding.loc[c, 'change'])}$", pct(funding.loc[c, "percent"])] for c in order]
rows += ["\\midrule"] + [["\\quad " + i.replace("&", "\\&"), num(r.june), num(r.december), f"${num(r.december - r.june)}$", pct(r.percent)]
                          for i, r in retail.iterrows()]
write_table(rows, "Item & June & December & Change & Change (\\%)", "lrrrr", "tables/case_funding.tex")
rows = [[f"{l:.2f}"] + [f"{coverage.loc[l, k]:.1f}" for k in DEFS] for l in lams]
rows += ["\\midrule", ["Critical $\\lambda$, all claims run"] + [f"{critical[k]:.2f}" if critical[k] <= 1 else "above 1" for k in DEFS],
         ["Critical $\\lambda$, only wholesale runs"] + [f"{insured[k]:.2f}" for k in DEFS]]
write_table(rows, "Liquidation value $\\lambda$ & A & B & C", "lrrr", "tables/case_coverage.tex")

bn = lambda v: f"{abs(v) / 1000:.1f}"
macros = {
    "CaseTotal": bn(totals.loc["assets", "june"]), "CaseClaims": bn(B), "CaseLiquid": bn(DEFS["A"][0]), "CaseLiquidNarrow": bn(DEFS["B"][0]),
    "CaseFree": bn(DEFS["A"][1]), "CaseBacked": bn(backed),
    "CaseRetailShare": f"{100 * june['retail'] / totals.loc['assets', 'june']:.0f}",
    "CaseRetailJune": bn(june["retail"]), "CaseRetailDec": bn(funding.loc["retail", "december"]),
    "CaseWholeJune": bn(june["wholesale"]), "CaseWholeDec": bn(funding.loc["wholesale", "december"]),
    "CaseRetailFall": bn(funding.loc["retail", "change"]), "CaseWholeFall": bn(funding.loc["wholesale", "change"]),
    "CaseRetailPct": f"{-funding.loc['retail', 'percent']:.0f}", "CaseWholePct": f"{-funding.loc['wholesale', 'percent']:.0f}",
    "CaseWholeOfOutflow": f"{-100 * funding.loc['wholesale', 'change'] / outflow:.0f}",
    "CaseOutflow": bn(outflow), "CaseObserved": f"{100 * observed:.0f}", "CaseBoE": bn(funding.loc["official", "december"]),
    "CaseBoEShare": f"{100 * funding.loc['official', 'december'] / outflow:.0f}",
    "CaseSecPct": f"{-funding.loc['securitised', 'percent']:.0f}", "CaseCoverPct": f"{funding.loc['covered', 'percent']:.0f}",
    "CaseBranchPct": f"{-retail.loc['Branch accounts', 'percent']:.0f}", "CaseOffshorePct": f"{-retail.loc['Offshore accounts', 'percent']:.0f}",
    "CaseInternetPct": f"{-retail.loc['Internet accounts', 'percent']:.0f}", "CasePostalPct": f"{-retail.loc['Postal accounts', 'percent']:.0f}",
    "CaseCritA": f"{critical['A']:.2f}", "CaseCritB": f"{critical['B']:.2f}", "CaseInsA": f"{insured['A']:.2f}", "CaseInsC": f"{insured['C']:.2f}", "CaseInsB": f"{insured['B']:.2f}",
    "CaseZeroA": f"{coverage.loc[0.0, 'A']:.0f}", "CaseZeroB": f"{coverage.loc[0.0, 'B']:.0f}", "CaseOneC": f"{coverage.loc[1.0, 'C']:.0f}",
    "CaseNeeded": f"{needed:.2f}",
    "CaseWeekend": f"{100 * 4600 / june['retail']:.0f}",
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
# 1. Was partial insurance of retail deposits relevant to the outcome?
# 2. Which assumption of the model fits wholesale funding least well?
# 3. The balance sheets are six months apart. What does this imply for the claim that the retail queue caused the failure, or that it followed it?
#
# **Extension.** Change the factor 1.2 of definition C and find the value at which the bank can no longer survive a withdrawal of all claims at $\lambda=1$.
