# %% [markdown]
# # Week 7 study case: which financial industry matters most for the market tail?
#
# **Course:** Systemic Risk. **Accompanies:** chapter 5 of the lecture notes.
#
# **Question.** Which of the four US financial industries has the largest association with the lower tail of the market, and is the ranking stable over time?
#
# The data are **real**: weekly returns from the Kenneth R. French Data Library and state variables from FRED (see sheet `README`).

# %% [markdown]
# ## 1. Setup
# VaR, ES and CoVaR are stated as positive numbers for losses, in percent per week. The tail probability is 5%.

# %%
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
from scipy.optimize import linprog
from scipy.stats import chi2, norm

SEED = 20260107
Q, WINDOW, BLOCK, DRAWS = 0.05, 260, 13, 1000
NAMES = ["Banks", "Insur", "RlEst", "Fin"]
LABELS = {"Banks": "Banking", "Insur": "Insurance", "RlEst": "Real estate", "Fin": "Trading"}
STATE = ["vix", "term_spread", "credit_spread"]
NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
COLORS = dict(zip(NAMES, (NAVY, AMBER, GREY, RED)))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "pdf.fonttype": 42})
print("numpy", np.__version__, "| pandas", pd.__version__, "| statsmodels", statsmodels.__version__, "| matplotlib", matplotlib.__version__)

# %% [markdown]
# ## 2. Data
# Returns are compounded from daily returns, from January 2000 to December 2025. The state variables are the last values of the previous week. The VIX and the credit spread are copyrighted, so the public workbook does not contain them. The notebook downloads them from FRED.

# %%
FRED = {"vix": "VIXCLS", "term_spread": "T10Y3M", "credit_spread": "BAA10Y"}


def add_state_variables(d):
    """Download state variables that the workbook does not contain: last value of the previous week."""
    for name, code in FRED.items():
        if name not in d.columns:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}&cosd=1999-12-01&coed=2025-12-31"
            s = pd.to_numeric(pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna()
            previous = d.index - pd.Timedelta(days=7)
            d[name] = s.reindex(s.index.union(previous)).ffill().reindex(previous).to_numpy()
    return d


data = add_state_variables(pd.read_excel("week07_data.xlsx", sheet_name="Case", parse_dates=["week"]).set_index("week"))
assert not data.isna().any().any() and data.index.is_monotonic_increasing
print(len(data), "weeks from", data.index.min().date(), "to", data.index.max().date())
data.describe().T[["mean", "std", "min", "max"]].round(2)

# %% [markdown]
# ## 3. Value at risk and its test
# The historical VaR is minus the 5% quantile (notes, eq. (1.1)). A test on the same sample would be meaningless, because the quantile fixes the number of exceptions. We therefore forecast VaR each week from the previous 260 weeks and apply the coverage test (notes, eq. (1.8)) to these forecasts.

# %%
def value_at_risk(r, q=Q):
    return -np.quantile(r, q)


def expected_shortfall(r, q=Q):
    r = np.asarray(r)
    return -r[r <= np.quantile(r, q)].mean()


def coverage_test(r, forecast, q=Q):
    """Number of exceptions, test statistic of Kupiec (1995) and p-value."""
    T, X = len(r), int((r < -forecast).sum())
    share = X / T
    LR = -2 * ((T - X) * np.log((1 - q) / (1 - share)) + X * np.log(q / share))
    return T, X, share, LR, chi2.sf(LR, 1)


rows = {}
for i in NAMES:
    forecast = -data[i].rolling(WINDOW).quantile(Q).shift(1)
    use = forecast.notna()
    rows[i] = (value_at_risk(data[i]), expected_shortfall(data[i]), *coverage_test(data[i][use], forecast[use]))
risk = pd.DataFrame(rows, index=["VaR", "ES", "T", "X", "share", "LR", "p"]).T
risk.round(3)

# %% [markdown]
# ## 4. Quantile regressions
# We regress the market return on the return of one industry at the 5% quantile and at the median (notes, eq. (2.4)). The problem is a linear programme (notes, eq. (2.5)). We solve its dual, which has one variable per week and one constraint per coefficient: the coefficients are the multipliers of the constraints. This is exact and fast. The package `statsmodels` serves as a check.

# %%
def quantile_regression(y, X, q):
    """Coefficients (constant first) of a linear quantile regression, from the dual linear programme."""
    X = np.column_stack([np.ones(len(y)), np.asarray(X)])
    solution = linprog(np.asarray(y), A_eq=X.T, b_eq=q * X.sum(axis=0), bounds=(0, 1), method="highs")
    assert solution.success
    return solution.eqlin.marginals


exact = quantile_regression(data["Mkt"], data["Banks"], Q)
package = sm.QuantReg(data["Mkt"], sm.add_constant(data["Banks"])).fit(q=Q).params.to_numpy()
print("Linear programme:", exact.round(3), "| statsmodels:", package.round(3))
assert np.allclose(exact, package, atol=0.02)
slopes = pd.DataFrame({i: {q: quantile_regression(data["Mkt"], data[i], q)[1] for q in (Q, 0.5)} for i in NAMES}).T
slopes.round(3)

# %% [markdown]
# ## 5. Change in CoVaR
# The estimator is the slope times the distance between distress and the median (notes, eq. (3.7)). The Gaussian value (notes, eq. (3.6)) uses only the correlation and the volatility of the market.

# %%
def delta_covar(y, x, q=Q):
    """Change in the CoVaR of y between the distress and the median state of x."""
    return quantile_regression(y, x, q)[1] * (np.median(x) - np.quantile(x, q))


def delta_gaussian(y, x, q=Q):
    return norm.ppf(1 - q) * np.corrcoef(x, y)[0, 1] * np.std(y, ddof=1)


market = data["Mkt"].to_numpy()
delta = pd.DataFrame({i: {"DCoVaR": delta_covar(market, data[i].to_numpy()), "Gaussian": delta_gaussian(market, data[i].to_numpy()),
                          "Reverse": delta_covar(data[i].to_numpy(), market)} for i in NAMES}).T
delta.round(2)

# %% [markdown]
# ## 6. Bootstrap
# Weekly returns are dependent over time, because volatile weeks follow each other. We therefore resample blocks of 13 consecutive weeks. All industries use the same blocks, so the differences between industries are estimated from pairs, as with the common random numbers of week 6. The run takes about a minute.

# %%
def block_index(T, rng):
    """Indices of a moving block bootstrap sample of length T."""
    starts = rng.integers(0, T - BLOCK + 1, int(np.ceil(T / BLOCK)))
    return (starts[:, None] + np.arange(BLOCK)).ravel()[:T]


def bootstrap(sample, rng):
    """Bootstrap draws of the change in CoVaR, one column per industry."""
    values = sample[NAMES + ["Mkt"]].to_numpy()
    draws = np.empty((DRAWS, len(NAMES)))
    for r in range(DRAWS):
        b = values[block_index(len(values), rng)]
        draws[r] = [delta_covar(b[:, -1], b[:, j]) for j in range(len(NAMES))]
    return pd.DataFrame(draws, columns=NAMES)


rng = np.random.default_rng(SEED)
samples = {"full": data, "early": data[:"2012"], "late": data["2013":]}
draws = {s: bootstrap(d, rng) for s, d in samples.items()}
estimate = pd.DataFrame({s: {i: delta_covar(d["Mkt"].to_numpy(), d[i].to_numpy()) for i in NAMES} for s, d in samples.items()})
low = pd.DataFrame({s: b.quantile(0.025) for s, b in draws.items()})
high = pd.DataFrame({s: b.quantile(0.975) for s, b in draws.items()})
first = pd.DataFrame({s: (b.eq(b.max(axis=1), axis=0)).mean() for s, b in draws.items()})
print("Weeks per sample:", {s: len(d) for s, d in samples.items()})
print("Estimates:\n", estimate.round(2), "\nShare of draws in which the industry ranks first:\n", first.round(2))

# %%
pairs = pd.DataFrame({s: {(a, b): (draws[s][a] - draws[s][b]).quantile([0.025, 0.975]).round(2).tolist() for a in NAMES for b in NAMES if NAMES.index(a) < NAMES.index(b)} for s in samples})
pairs

# %% [markdown]
# ## 7. Conditional estimates
# VaR, the median and CoVaR now depend on the lagged VIX, the term spread and the credit spread (notes, eq. (4.1) to (4.3)).

# %%
Z = data[STATE].to_numpy()
Zc = sm.add_constant(Z)
path, coefficient = {}, {}
for i in NAMES:
    var_t = -Zc @ quantile_regression(data[i], Z, Q)
    med_t = Zc @ quantile_regression(data[i], Z, 0.5)
    c = quantile_regression(data["Mkt"], np.column_stack([data[i], Z]), Q)
    coefficient[i] = c
    path[i] = c[1] * (var_t + med_t)
path = pd.DataFrame(path, index=data.index)
coefficient = pd.DataFrame(coefficient, index=["constant", "industry", *STATE]).T
print(coefficient.round(3))
print("Mean:", path.mean().round(2).to_dict(), "\nMaximum:", path.max().round(2).to_dict(), "\nWeek of the maximum:", path.idxmax().dt.date.to_dict())
leader = path.idxmax(axis=1).value_counts(normalize=True)
print("Share of weeks in which the industry ranks first:", leader.round(2).to_dict())
bank_weeks = path.idxmax(axis=1) == "Banks"
print("Average lagged VIX when banking ranks first and otherwise:", data["vix"][bank_weeks].mean().round(1), data["vix"][~bank_weeks].mean().round(1))

# %% [markdown]
# ## 8. Figures

# %%
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
for ax, i in zip(axes, ("Insur", "Fin")):
    ax.scatter(data[i], data["Mkt"], s=4, color=GREY, alpha=0.5, lw=0)
    g = np.array([data[i].min(), data[i].max()])
    for q, color, style in ((0.5, NAVY, "-"), (Q, RED, "--")):
        a, b = quantile_regression(data["Mkt"], data[i], q)
        ax.plot(g, a + b * g, color=color, ls=style, lw=1.3, label=f"$q={q:g}$")
    ax.axvline(-risk.loc[i, "VaR"], color=AMBER, lw=0.9, ls=":")
    ax.set_xlabel(f"{LABELS[i]}, weekly return (%)")
axes[0].set_ylabel("Market, weekly return (%)")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig("figures/case_regression.pdf")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(6.0, 2.9))
offsets = {"full": -0.22, "early": 0.0, "late": 0.22}
styles = {"full": ("o", NAVY, "2000 to 2025"), "early": ("s", AMBER, "2000 to 2012"), "late": ("^", RED, "2013 to 2025")}
for s, (marker, color, label) in styles.items():
    pos = np.arange(len(NAMES)) + offsets[s]
    e = estimate.loc[NAMES, s]
    ax.errorbar(pos, e, yerr=[e - low.loc[NAMES, s], high.loc[NAMES, s] - e], fmt=marker, ms=5, color=color, lw=1.1, label=label)
ax.set_xticks(range(len(NAMES)), [LABELS[i] for i in NAMES])
ax.set_ylabel(r"$\Delta CoVaR$ (% per week)")
ax.set_ylim(0, 6.2)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
fig.tight_layout()
fig.savefig("figures/case_intervals.pdf")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(6.4, 2.8))
for i in ("Banks", "Fin"):
    ax.plot(path.index, path[i], color=COLORS[i], lw=0.9, label=LABELS[i])
ax.set_ylabel(r"$\Delta CoVaR_{i,t}$ (% per week)")
ax.legend(frameon=False, fontsize=8)
ax.set_ylim(0, None)
fig.tight_layout()
fig.savefig("figures/case_path.pdf")
plt.show()

# %% [markdown]
# ## 9. Export for the lecture notes

# %%
with open("tables/case_var.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nIndustry & VaR & ES & Exceptions & Share (\\%) & $LR$ & $p$-value \\\\\n\\midrule\n")
    for i in NAMES:
        r = risk.loc[i]
        f.write(f"{LABELS[i]} & {r.VaR:.2f} & {r.ES:.2f} & {int(r.X)} & {100*r.share:.1f} & {r.LR:.2f} & {r.p:.3f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
with open("tables/case_covar.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n & & & \\multicolumn{3}{c}{$\\Delta CoVaR$ by quantile regression} & \\\\\n\\cmidrule(lr){4-6}\n"
            "Industry & $\\hat b_{0.05}$ & $\\hat b_{0.5}$ & 2000--2025 & 2000--2012 & 2013--2025 & Gaussian \\\\\n\\midrule\n")
    for i in NAMES:
        f.write(f"{LABELS[i]} & {slopes.loc[i, Q]:.2f} & {slopes.loc[i, 0.5]:.2f} & " + " & ".join(f"{estimate.loc[i, s]:.2f}" for s in samples) + f" & {delta.loc[i, 'Gaussian']:.2f} \\\\\n")
        f.write(" & & & " + " & ".join(f"[{low.loc[i, s]:.2f}, {high.loc[i, s]:.2f}]" for s in samples) + " & \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

numbers = {"CaseWeeks": f"{len(data)}", "CaseTest": f"{int(risk['T'].iloc[0])}", "CaseTail": f"{int(round(Q * len(data)))}", "CaseTailHalf": f"{int(round(Q * len(samples['early'])))}", "CaseExpected": f"{Q * risk['T'].iloc[0]:.0f}"}
numbers.update({"CaseVixBanks": f"{data['vix'][bank_weeks].mean():.0f}", "CaseVixOther": f"{data['vix'][~bank_weeks].mean():.0f}", "CaseBankWeeks": f"{int(bank_weeks.sum())}"})
for a, b, name in (("Fin", "Banks", "FinBanks"), ("Fin", "Insur", "FinInsur"), ("Fin", "RlEst", "FinRlEst")):
    gap = draws["full"][a] - draws["full"][b]
    numbers.update({f"CaseGap{name}Low": f"{gap.quantile(0.025):.2f}", f"CaseGap{name}High": f"{gap.quantile(0.975):.2f}"})
for i in NAMES:
    numbers.update({f"Case{i}VaR": f"{risk.loc[i, 'VaR']:.2f}", f"Case{i}ES": f"{risk.loc[i, 'ES']:.2f}", f"Case{i}Ratio": f"{risk.loc[i, 'ES'] / risk.loc[i, 'VaR']:.2f}", f"Case{i}X": f"{int(risk.loc[i, 'X'])}", f"Case{i}Share": f"{100 * risk.loc[i, 'share']:.1f}",
                    f"Case{i}D": f"{estimate.loc[i, 'full']:.2f}", f"Case{i}Early": f"{estimate.loc[i, 'early']:.2f}", f"Case{i}Late": f"{estimate.loc[i, 'late']:.2f}", f"Case{i}Rev": f"{delta.loc[i, 'Reverse']:.2f}",
                    f"Case{i}First": f"{100 * first.loc[i, 'full']:.0f}", f"Case{i}FirstEarly": f"{100 * first.loc[i, 'early']:.0f}", f"Case{i}FirstLate": f"{100 * first.loc[i, 'late']:.0f}",
                    f"Case{i}Mean": f"{path[i].mean():.1f}", f"Case{i}Max": f"{path[i].max():.1f}", f"Case{i}Leader": f"{100 * leader.get(i, 0):.0f}"})
with open("numbers.tex", "w") as f:
    f.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in numbers.items())
print(len(numbers), "macros written")

# %% [markdown]
# ## 10. Questions
# 1. Why is the bootstrap based on blocks of weeks and not on single weeks?
# 2. The market contains the four industries. Which part of $\Delta CoVaR$ does this create, and how could you remove it?
# 3. Would daily data change the answer? Consider the number of tail observations and the horizon that a regulator cares about.
#
# **Extension.** Repeat section 6 with a tail probability of 1% and compare the width of the intervals.
