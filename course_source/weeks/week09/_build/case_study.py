# %% [markdown]
# # Week 9 study case: the credit gap as a policy guide
#
# **Course:** Systemic Risk. **Accompanies:** chapter 5 of the lecture notes.
#
# **Question.** Would the credit-to-GDP gap have called for capital buffers in France, Germany, the Netherlands and Spain before the crisis of 2007 to 2009, and what does it recommend today?
#
# The data are **real**: credit-to-GDP ratios and gaps of the Bank for International Settlements, crisis dates of Lo Duca et al. (2017) and buffer rates notified to the European Systemic Risk Board.

# %% [markdown]
# ## 1. Setup
# The trend uses the smoothing parameter of the Basel guidance. The buffer guide starts at a gap of 2 percentage points and reaches its maximum of 2.5% at a gap of 10 points.

# %%
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.linalg import solveh_banded

LAMBDA, FIRST = 400_000, 40          # smoothing parameter; first trend after 40 quarters
HORIZON, LAGS, FIRST_REG = 20, 4, 60  # regression filter: horizon, number of lags, first estimate
NAMES = {"FR": "France", "DE": "Germany", "NL": "Netherlands", "ES": "Spain"}
NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "pdf.fonttype": 42})
print("numpy", np.__version__, "| pandas", pd.__version__, "| scipy", scipy.__version__, "| matplotlib", matplotlib.__version__)

# %% [markdown]
# ## 2. Data

# %%
data = pd.read_excel("week09_data.xlsx", sheet_name="Case")
data["quarter"] = pd.PeriodIndex(data["quarter"].str.replace("-", ""), freq="Q")
panel = {c: d.set_index("quarter") for c, d in data.groupby("country")}
crisis = {c: panel[c].index[panel[c]["crisis"] == 1][0] for c in NAMES}
buffers = pd.read_excel("week09_data.xlsx", sheet_name="Case_buffers", parse_dates=["applies_since"]).set_index("country")
for c in NAMES:
    index = panel[c].index
    assert len(index) == (index[-1] - index[0]).n + 1            # no missing quarter
    print(NAMES[c], index[0], "to", index[-1], "| crisis starts in", crisis[c])

# %% [markdown]
# ## 3. Trend and gap
# The trend solves a linear system (notes, eq. (4.2)) whose matrix has only five diagonals different from zero. The one-sided trend of a quarter uses data up to this quarter only (notes, eq. (4.3)).

# %%
def two_sided_trend(x, lam=LAMBDA):
    """Hodrick-Prescott trend of the whole sample."""
    T = len(x)
    main = np.full(T, 1 + 6.0 * lam)
    main[[0, -1]], main[[1, -2]] = 1 + lam, 1 + 5 * lam
    first = np.full(T, -4.0 * lam)
    first[[0, T - 2]] = -2 * lam
    second = np.full(T, float(lam))
    return solveh_banded(np.vstack([main, first, second]), x, lower=True)


def one_sided_trend(x):
    """Last value of the trend, recomputed in every quarter."""
    return np.array([two_sided_trend(x[:t + 1])[-1] if t + 1 >= FIRST else np.nan for t in range(len(x))])


for c in NAMES:
    x = panel[c]["credit_gdp"].to_numpy()
    panel[c]["trend"] = one_sided_trend(x)
    panel[c]["gap"] = x - panel[c]["trend"]
    panel[c]["gap_two"] = x - two_sided_trend(x)
difference = {c: float((panel[c]["gap"] - panel[c]["bis_gap"]).abs().max()) for c in NAMES}
print("Largest absolute difference to the published gap (percentage points):", {c: round(v, 5) for c, v in difference.items()})
assert max(difference.values()) < 0.001

# %% [markdown]
# ## 4. Regression filter
# The alternative of Hamilton (2018) regresses the ratio on its four most recent values five years earlier (notes, eq. (4.5)). The coefficients are re-estimated every quarter from past data.

# %%
def regression_gap(x):
    """Forecast error of a regression on values at least HORIZON quarters old, estimated from data up to each quarter."""
    out = np.full(len(x), np.nan)
    for t in range(FIRST_REG - 1, len(x)):
        y = x[:t + 1]
        rows = np.arange(HORIZON + LAGS - 1, t + 1)
        X = np.column_stack([np.ones(len(rows))] + [y[rows - HORIZON - j] for j in range(LAGS)])
        b = np.linalg.lstsq(X, y[rows], rcond=None)[0]
        out[t] = y[-1] - X[-1] @ b
    return out


def buffer_guide(gap, low=2.0, high=10.0, maximum=2.5):
    """Buffer guide in percent of risk-weighted assets (notes, eq. (4.4))."""
    return ((gap - low) * maximum / (high - low)).clip(0, maximum)


for c in NAMES:
    panel[c]["gap_reg"] = regression_gap(panel[c]["credit_gdp"].to_numpy())
    for g in ("gap", "gap_two", "gap_reg"):
        panel[c]["guide" + g[3:]] = buffer_guide(panel[c][g])

# %% [markdown]
# ## 5. The guide before the crisis
# The lead time is the number of consecutive quarters with a positive guide that end in the quarter before the crisis.

# %%
def lead_time(guide, start):
    past = guide[:start - 1].to_numpy()[::-1]
    return int(np.argmin(past > 0)) if (past <= 0).any() else len(past)


rows = {}
for c in NAMES:
    d, start = panel[c], crisis[c]
    rows[c] = {"crisis": str(start)}
    for tag in ("", "_two", "_reg"):
        before = d.loc[start - 12:start - 1]
        rows[c].update({f"lead{tag}": lead_time(d["guide" + tag], start), f"last{tag}": d.loc[start - 1, "guide" + tag], f"mean{tag}": before["guide" + tag].mean(), f"gap{tag}": d.loc[start - 1, "gap" + tag]})
before = pd.DataFrame(rows).T
print(before)

# %% [markdown]
# The database of Lo Duca et al. (2017) also records earlier systemic crises that begin in France in June 1991 and in Germany in January 2001. We apply the same calculation to them.

# %%
earlier = {"FR": pd.Period("1991Q2"), "DE": pd.Period("2001Q1")}
earlier = pd.DataFrame({c: {"start": str(q), "gap": panel[c].loc[q - 1, "gap"], "guide": panel[c].loc[q - 1, "guide"], "lead": lead_time(panel[c]["guide"], q), "history": int(panel[c]["gap"][:q - 1].notna().sum())} for c, q in earlier.items()}).T
earlier

# %% [markdown]
# ## 6. The guide today

# %%
last = panel["FR"].index[-1]
today = pd.DataFrame({c: {"ratio": panel[c].loc[last, "credit_gdp"], "gap": panel[c].loc[last, "gap"], "gap_reg": panel[c].loc[last, "gap_reg"], "guide": panel[c].loc[last, "guide"], "rate": buffers.loc[c, "rate"],
                          "since": next((panel[c].index[k + 1] for k in range(len(panel[c]) - 2, -1, -1) if panel[c]["guide"].iloc[k] > 0), None)} for c in NAMES}).T
print("Last quarter:", last)
print(today)

# %%
def required_rise(c):
    """Increase of the ratio in the next quarter that would make the guide positive."""
    x = panel[c]["credit_gdp"].to_numpy()
    low, high = 0.0, 200.0
    for _ in range(50):
        mid = (low + high) / 2
        gap = x[-1] + mid - two_sided_trend(np.r_[x, x[-1] + mid])[-1]
        low, high = (mid, high) if gap < 2 else (low, mid)
    return high


rise = {c: required_rise(c) for c in NAMES}
print("Increase of the ratio within one quarter that would activate the guide (points):", {c: round(v, 1) for c, v in rise.items()})

# %% [markdown]
# ## 7. Figures

# %%
fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.4), sharex=True)
for ax, c in zip(axes.ravel(), NAMES):
    d = panel[c]["1980Q1":]
    t = d.index.to_timestamp()
    ax.plot(t, d["credit_gdp"], color=NAVY, lw=1.2, label="Ratio")
    ax.plot(t, d["trend"], color=RED, lw=1.0, ls="--", label="One-sided trend")
    ax.axvline(crisis[c].to_timestamp(), color=GREY, lw=0.8, ls=":")
    ax.set_title(NAMES[c], fontsize=9)
for ax in axes[1]:
    ax.set_xticks(pd.to_datetime(["1980", "1990", "2000", "2010", "2020"]), ["1980", "1990", "2000", "2010", "2020"])
axes[0, 0].legend(frameon=False, fontsize=7, loc="upper left")
for ax in axes[:, 0]:
    ax.set_ylabel("Credit (% of GDP)", fontsize=8)
fig.tight_layout()
fig.savefig("figures/case_trend.pdf")
plt.show()

# %%
fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.2), sharex=True, sharey=True)
for ax, c in zip(axes.ravel(), NAMES):
    d = panel[c]["1990Q1":]
    t = d.index.to_timestamp()
    ax.fill_between(t, 0, d["guide"], step="mid", color=NAVY, alpha=0.75, lw=0, label="One-sided trend")
    ax.plot(t, d["guide_reg"], color=AMBER, lw=0.9, label="Regression filter")
    ax.axvline(crisis[c].to_timestamp(), color=RED, lw=0.9, ls=":")
    ax.set_title(NAMES[c], fontsize=9)
for ax in axes[1]:
    ax.set_xticks(pd.to_datetime(["1990", "2000", "2010", "2020"]), ["1990", "2000", "2010", "2020"])
axes[0, 1].legend(frameon=True, framealpha=1, edgecolor="none", fontsize=7, loc="center right", bbox_to_anchor=(0.86, 0.62))
for ax in axes[:, 0]:
    ax.set_ylabel("Buffer guide (% of RWA)", fontsize=8)
axes[0, 0].set_ylim(0, 2.8)
fig.tight_layout()
fig.savefig("figures/case_guide.pdf")
plt.show()

# %% [markdown]
# ## 8. Export for the lecture notes

# %%
fmt = lambda v, d=1: f"{v:.{d}f}".replace("-", "$-$")
quarter = lambda p: f"{p.year} Q{p.quarter}"
with open("tables/case_lead.tex", "w") as f:
    f.write("\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\n & & \\multicolumn{3}{c}{One-sided trend} & \\multicolumn{3}{c}{Regression filter} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\n"
            "Country & Crisis starts & Gap & Guide (\\%) & Lead & Gap & Guide (\\%) & Lead \\\\\n\\midrule\n")
    for c in NAMES:
        b = before.loc[c]
        f.write(f"{NAMES[c]} & {quarter(crisis[c])} & {fmt(b.gap)} & {b['last']:.2f} & {b.lead} & {fmt(b.gap_reg)} & {b.last_reg:.2f} & {b.lead_reg} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
with open("tables/case_today.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n & & \\multicolumn{2}{c}{Gap} & & Guide last & Rate in \\\\\n\\cmidrule(lr){3-4}\nCountry & Ratio & One-sided & Regression & Guide (\\%) & positive in & force (\\%) \\\\\n\\midrule\n")
    for c in NAMES:
        r = today.loc[c]
        f.write(f"{NAMES[c]} & {r.ratio:.1f} & {fmt(r.gap)} & {fmt(r.gap_reg)} & {r.guide:.2f} & {quarter(r.since - 1)} & {r.rate:.2f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
numbers = {f"CaseEarly{NAMES[c]}{k.title()}": (f"{earlier.loc[c, k]}" if k == "lead" else f"{earlier.loc[c, k]:.{1 if k == 'gap' else 2}f}") for c in earlier.index for k in ("gap", "guide", "lead")}
numbers.update({"CaseLast": quarter(last), "CaseMaxDiff": f"{max(difference.values()):.5f}"})
for c in NAMES:
    b, r = before.loc[c], today.loc[c]
    n = NAMES[c]
    numbers.update({f"Case{n}Lead": f"{b.lead}", f"Case{n}Gap": f"{b.gap:.1f}", f"Case{n}Guide": f"{b['last']:.2f}", f"Case{n}Mean": f"{b['mean']:.2f}", f"Case{n}LeadReg": f"{b.lead_reg}", f"Case{n}GuideReg": f"{b.last_reg:.2f}", f"Case{n}GapTwo": f"{b.gap_two:.1f}", f"Case{n}GapReg": f"{b.gap_reg:.1f}",
                    f"Case{n}Now": f"{r.gap:.1f}", f"Case{n}Rate": f"{r.rate:.2f}", f"Case{n}Rise": f"{rise[c]:.0f}", f"Case{n}Ratio": f"{r.ratio:.0f}", f"Case{n}Min": f"{panel[c]['gap'].min():.0f}", f"Case{n}MinQ": quarter(panel[c]["gap"].idxmin()), f"Case{n}Peak": f"{panel[c]['credit_gdp'].max():.0f}", f"Case{n}PeakQ": quarter(panel[c]["credit_gdp"].idxmax()), f"Case{n}Since": quarter(r.since - 1)})
with open("numbers.tex", "w") as f:
    f.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in numbers.items())
print(len(numbers), "macros written")

# %% [markdown]
# ## 9. Questions
# 1. Why is the guide for Spain at its maximum for years before the crisis, whereas that for the Netherlands is zero?
# 2. Which discretion would you give the authority when the guide and other information disagree?
# 3. Should the buffer be positive in normal times?
#
# **Extension.** Repeat the analysis with a smoothing parameter of 1,600 and explain why the gap changes sign more often.
