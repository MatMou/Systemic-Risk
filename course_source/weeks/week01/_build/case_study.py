# %% [markdown]
# # Week 1 study case: joint losses of financial industries
#
# **Course:** Systemic Risk. **Accompanies:** chapter 5 of the lecture notes.
#
# **Question.** Did extreme losses of banks, insurers, real estate firms and trading firms become more synchronised in 2007 to 2009, 2020 and 2023 than in calm periods?
#
# The data are **real**: daily returns from the Kenneth R. French Data Library.

# %% [markdown]
# ## 1. Setup
# We load the packages, fix the seed of the bootstrap and set the tail probability $q = 5\%$.

# %%
from itertools import combinations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import multivariate_normal, norm

SEED = 20260101
Q = 0.05
NAMES = ["Banks", "Insur", "RlEst", "Fin"]
LABELS = {"Banks": "Banks", "Insur": "Insurance", "RlEst": "Real estate", "Fin": "Trading", "Mkt": "Market"}
PAIRS = list(combinations(NAMES, 2))
PERIODS = {"2000--2006": ("2000", "2006"), "2007--2009": ("2007", "2009"),
           "2010--2019": ("2010", "2019"), "2020": ("2020", "2020"),
           "2021--2022": ("2021", "2022"), "2023": ("2023", "2023"),
           "2024--2025": ("2024", "2025")}
NAVY, AMBER, GREY = "#1F3A5F", "#C8860D", "#8A94A3"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "pdf.fonttype": 42})
print("numpy", np.__version__, "| pandas", pd.__version__, "| matplotlib", matplotlib.__version__)

# %% [markdown]
# ## 2. Data
# Sheet `Case` contains one row per trading day. Returns are in percent.

# %%
data = pd.read_excel("week01_data.xlsx", sheet_name="Case", index_col="date", parse_dates=True)
print(data.shape, data.index.min().date(), data.index.max().date())
data.head()

# %%
summary = pd.DataFrame({"mean": data.mean(), "sd": data.std(), "min": data.min(),
                        "q05": data.quantile(Q)})
summary.round(2)

# %% [markdown]
# ## 3. Tail days with a fixed threshold
# A tail day of an industry is a day on which its return lies at or below its 5% quantile. The threshold is first computed on the **full sample**. The indicator plays the role of the default indicator of chapter 3 of the notes.
#
# For a pair of industries, the joint tail ratio divides the observed frequency of joint tail days by $q^2$, the frequency under independence.

# %%
def tail_indicator(returns, thresholds):
    """1 on days when the return is at or below the threshold, 0 otherwise."""
    return (returns <= thresholds).astype(int)


def mean_joint_ratio(indicators):
    """Average over the six pairs of (joint tail frequency) / q^2."""
    joint = [(indicators[a] * indicators[b]).mean() for a, b in PAIRS]
    return np.mean(joint) / Q**2


tail_full = tail_indicator(data[NAMES], data[NAMES].quantile(Q))
all_four = tail_full.all(axis=1).astype(int)
print("Days on which all four industries are in their tail:", all_four.sum())

# %% [markdown]
# ## 4. Tail days with a threshold estimated inside each sub-period
# A fixed threshold captures two effects: higher volatility, which moves every industry below its threshold more often, and stronger dependence. If the threshold is estimated again inside each sub-period, every industry has about 5% of tail days by construction. The ratio then reflects dependence only.
#
# Short periods contain few tail days. We therefore compute a 95% interval with a block bootstrap: blocks of 20 consecutive days are drawn with replacement, and thresholds are estimated again in each replication.

# %%
def within_ratio(returns):
    """Joint tail ratio with thresholds estimated on the same sample."""
    return mean_joint_ratio(tail_indicator(returns, returns.quantile(Q)))


def bootstrap_interval(returns, rng, block=20, replications=1000):
    """95% block bootstrap interval of the within-period ratio."""
    values, n = returns.to_numpy(), len(returns)
    draws = []
    for _ in range(replications):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        rows = (starts[:, None] + np.arange(block)).ravel()[:n]
        sample = values[rows]
        tail = (sample <= np.quantile(sample, Q, axis=0)).astype(float)
        joint = tail.T @ tail / n
        draws.append(joint[np.triu_indices(4, 1)].mean() / Q**2)
    return np.quantile(draws, [0.025, 0.975])


rng = np.random.default_rng(SEED)
rows = {}
for label, (start, end) in PERIODS.items():
    r = data.loc[start:end, NAMES]
    fixed = tail_full.loc[start:end]
    low, high = bootstrap_interval(r, rng)
    rows[label] = {"days": len(r), "vol": data.loc[start:end, "Mkt"].std() * np.sqrt(252),
                   "single": 100 * fixed.to_numpy().mean(), "all4": 100 * all_four.loc[start:end].mean(),
                   "ratio_fixed": mean_joint_ratio(fixed), "ratio_within": within_ratio(r),
                   "low": low, "high": high}
periods = pd.DataFrame(rows).T
periods.round(2)

# %% [markdown]
# ## 5. Correlation implied by the one-factor model
# In the one-factor model, the joint tail probability of two industries is $\Phi_2(\Phi^{-1}(q),\Phi^{-1}(q);\rho)$. We search for the $\rho$ that reproduces the average within-period joint frequency, and compare it with the average sample correlation of returns. The two would be close if returns were jointly normal with a constant correlation.

# %%
def joint_probability(rho, q=Q):
    """Joint tail probability PD_2 of the one-factor model."""
    x = norm.ppf(q)
    return multivariate_normal.cdf([x, x], mean=[0, 0], cov=[[1, rho], [rho, 1]])


def implied_correlation(joint_frequency):
    """Correlation that reproduces a joint tail frequency."""
    return brentq(lambda rho: joint_probability(rho) - joint_frequency, 0.0, 0.9999)


def mean_correlation(returns):
    """Average of the six pairwise sample correlations."""
    return returns.corr().to_numpy()[np.triu_indices(4, 1)].mean()


periods["implied"] = [implied_correlation(x * Q**2) for x in periods["ratio_within"]]
periods["sample"] = [mean_correlation(data.loc[a:b, NAMES]) for a, b in PERIODS.values()]
full_ratio = within_ratio(data[NAMES])
full_implied, full_sample = implied_correlation(full_ratio * Q**2), mean_correlation(data[NAMES])
normal_ratio = joint_probability(full_sample) / Q**2
print(f"Full sample: ratio {full_ratio:.1f}, implied {full_implied:.2f}, sample {full_sample:.2f}")
print(f"Ratio predicted by a normal model with the sample correlation: {normal_ratio:.1f}")
periods[["implied", "sample"]].round(2)

# %% [markdown]
# ## 6. Figures
# Figure 1 counts, over the previous 250 trading days, the days on which all four industries were in their full-sample tail.

# %%
rolling = all_four.rolling(250).sum().dropna()
fig, ax = plt.subplots(figsize=(6.3, 2.7))
ax.fill_between(rolling.index, rolling, color=NAVY, alpha=0.25, lw=0)
ax.plot(rolling.index, rolling, color=NAVY, lw=1.2)
ax.set_ylabel("Days in the last 250")
ax.set_ylim(0)
ax.set_xlim(rolling.index[0], rolling.index[-1])
fig.tight_layout()
fig.savefig("figures/case_rolling.pdf")
plt.show()

# %% [markdown]
# Figure 2 shows both ratios by sub-period. Figure 3 compares the implied and the sample correlation.

# %%
ticks = [p.replace("--", "\u2013") for p in periods.index]
x = np.arange(len(periods))
fig, ax = plt.subplots(figsize=(6.3, 2.9))
ax.bar(x - 0.2, periods["ratio_fixed"], 0.38, color=NAVY, label="Full-sample threshold")
errors = np.abs(np.vstack([periods["ratio_within"] - periods["low"], periods["high"] - periods["ratio_within"]]))
ax.bar(x + 0.2, periods["ratio_within"], 0.38, color=AMBER, label="Within-period threshold")
ax.errorbar(x + 0.2, periods["ratio_within"], yerr=errors, fmt="none", ecolor="black", capsize=2.5, lw=0.8)
ax.axhline(1, color=GREY, lw=1, ls="--", label="Independence")
ax.set_xticks(x, ticks)
ax.set_ylabel("Joint tail ratio")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig("figures/case_ratios.pdf")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(6.3, 2.5))
ax.plot(x, periods["implied"], "o", color=AMBER, label="Implied by joint tail days")
ax.plot(x, periods["sample"], "s", color=NAVY, label="Sample correlation")
ax.set_xticks(x, ticks)
ax.set_ylim(0, 1)
ax.set_ylabel("Correlation")
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig("figures/case_correlation.pdf")
plt.show()

# %% [markdown]
# ## 7. Tables and numbers for the lecture notes

# %%
def write_table(lines, header, spec, path):
    """Write a booktabs tabular fragment."""
    with open(path, "w") as f:
        f.write("\\begin{tabular}{@{}" + spec + "@{}}\n\\toprule\n" + header + " \\\\\n\\midrule\n")
        f.write("\n".join(" & ".join(row) + " \\\\" for row in lines))
        f.write("\n\\bottomrule\n\\end{tabular}\n")


def signed(value):
    """Two decimals with a typeset minus sign."""
    return f"${value:.2f}$"


write_table([[LABELS[i]] + [signed(v) for v in row] for i, row in zip(summary.index, summary.to_numpy())],
            "Portfolio & Mean & Std. dev. & Minimum & 5\\% quantile", "lrrrr", "tables/case_summary.tex")
write_table([[p, f"{v.days:.0f}", f"{v.vol:.1f}", f"{v.single:.1f}", f"{v.all4:.1f}", f"{v.ratio_fixed:.1f}",
              f"{v.ratio_within:.1f}", f"[{v.low:.1f}, {v.high:.1f}]"] for p, v in periods.iterrows()],
            "Period & Days & Volatility & One tail & All four & Fixed & Within & 95\\% interval",
            "lrrrrrrc", "tables/case_periods.tex")

L = periods.loc
macros = {
    "CaseDays": f"{len(data):,}", "CaseAllFour": f"{all_four.sum()}",
    "CaseAllFourShare": f"{100 * all_four[(all_four.index.year >= 2007) & (all_four.index.year <= 2009)].sum() / all_four.sum():.0f}",
    "CaseMaxRolling": f"{rolling.max():.0f}", "CaseMaxRollingDate": rolling.idxmax().strftime("%B %Y"),
    "CaseIndepAll": f"{len(data) * Q**4:.2f}",
    "CaseCalmFixed": f"{L['2000--2006'].ratio_fixed:.1f}", "CaseCrisisFixed": f"{L['2007--2009'].ratio_fixed:.1f}",
    "CaseCovidFixed": f"{L['2020'].ratio_fixed:.1f}", "CaseRecentFixed": f"{L['2023'].ratio_fixed:.1f}",
    "CaseCalmWithin": f"{L['2000--2006'].ratio_within:.1f}", "CaseCrisisWithin": f"{L['2007--2009'].ratio_within:.1f}",
    "CaseTenWithin": f"{L['2010--2019'].ratio_within:.1f}",
    "CaseCovidWithin": f"{L['2020'].ratio_within:.1f}", "CaseRecentWithin": f"{L['2023'].ratio_within:.1f}",
    "CaseCalmLow": f"{L['2000--2006'].low:.1f}", "CaseCalmHigh": f"{L['2000--2006'].high:.1f}",
    "CaseCrisisLow": f"{L['2007--2009'].low:.1f}", "CaseCrisisHigh": f"{L['2007--2009'].high:.1f}",
    "CaseRecentLow": f"{L['2023'].low:.1f}", "CaseRecentHigh": f"{L['2023'].high:.1f}",
    "CaseCovidLow": f"{L['2020'].low:.1f}", "CaseCovidHigh": f"{L['2020'].high:.1f}",
    "CaseCrisisSingle": f"{L['2007--2009'].single:.1f}", "CaseCalmSingle": f"{L['2000--2006'].single:.1f}",
    "CaseCrisisVol": f"{L['2007--2009'].vol:.0f}", "CaseCovidVol": f"{L['2020'].vol:.0f}", "CaseRecentVol": f"{L['2023'].vol:.0f}",
    "CaseFullRatio": f"{full_ratio:.1f}", "CaseFullImplied": f"{full_implied:.2f}",
    "CaseFullSample": f"{full_sample:.2f}", "CaseNormalRatio": f"{normal_ratio:.1f}",
    "CaseCalmSample": f"{L['2000--2006']['sample']:.2f}", "CaseCrisisSample": f"{L['2007--2009']['sample']:.2f}",
    "CaseCalmImplied": f"{L['2000--2006'].implied:.2f}", "CaseCrisisImplied": f"{L['2007--2009'].implied:.2f}",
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
# 1. The within-period threshold removes differences in volatility between sub-periods, but not changes of volatility inside a sub-period. How could such changes raise the joint tail ratio even if dependence were constant?
# 2. Does the co-movement of returns establish contagion, common exposure, or neither?
# 3. Which conclusion about 2023 would be unsafe, given that the data are averages over whole industries?
#
# **Extension.** Set `Q = 0.01` in section 1 and run the notebook again. Compare the width of the bootstrap intervals.
