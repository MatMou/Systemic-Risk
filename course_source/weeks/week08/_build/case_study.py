# %% [markdown]
# # Week 8 study case: capital shortfalls before and during 2008
#
# **Course:** Systemic Risk. **Accompanies:** chapter 5 of the lecture notes.
#
# **Question.** Did SRISK, measured in June 2007 and in June 2008, identify the banks that lacked most capital at the end of 2008?
#
# The eight banks are **fictitious** and their returns, market values and liabilities are **simulated**. Only the market return is real (Kenneth R. French Data Library). The results show how the measures behave in a system with known properties. They are not evidence about actual banks.

# %% [markdown]
# ## 1. Setup
# The capital ratio is 8%, the crisis is a market decline of 40%, and the tail probability is 5%.

# %%
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import norm

Q, KBAR, DECLINE = 0.05, 0.08, 0.40
DATES = {"2007": pd.Timestamp("2007-06-29"), "2008": pd.Timestamp("2008-06-30")}
END = pd.Timestamp("2008-12-31")
Z = norm.ppf(1 - Q)                  # multiple of volatility for VaR
E = norm.pdf(Z) / Q                  # multiple of volatility for expected shortfall
NAVY, AMBER, GREY, RED = "#1F3A5F", "#C8860D", "#8A94A3", "#A23B3B"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 110, "pdf.fonttype": 42})
print("numpy", np.__version__, "| pandas", pd.__version__, "| scipy", scipy.__version__, "| matplotlib", matplotlib.__version__)

# %% [markdown]
# ## 2. Data

# %%
data = pd.read_excel("week08_data.xlsx", sheet_name="Case", parse_dates=["date"])
returns = data.pivot(index="date", columns="bank", values="price_return")
value = data.pivot(index="date", columns="bank", values="market_cap")
debt = data.pivot(index="date", columns="bank", values="book_liabilities")
market = data[data["bank"] == "A"].set_index("date")["r_m"]
BANKS = list(returns.columns)
assert not returns.isna().any().any() and (value > 0).all().all()
print(len(market), "days from", market.index[0].date(), "to", market.index[-1].date())
overview = pd.DataFrame({"D 2007": debt.loc[DATES["2007"]], "V 2007": value.loc[DATES["2007"]], "D/V 2007": (debt / value).loc[DATES["2007"]],
                         "D/V 2008": (debt / value).loc[DATES["2008"]], "D/V end 2008": (debt / value).loc[END]})
overview.round(1)

# %% [markdown]
# ## 3. Volatility
# We estimate the asymmetric GARCH model (notes, eq. (2.2)) by maximum likelihood (notes, eq. (2.5)). The recursion for the variance is a linear filter, which makes the computation fast.

# %%
def variance_path(c, r):
    """Conditional variances of the GJR-GARCH model; the first value is the sample variance."""
    news = np.r_[np.var(r), c[0] + (c[1] + c[2] * (r[:-1] < 0)) * r[:-1]**2]
    return lfilter([1], [1, -c[3]], news)


def volatility_loss(c, r):
    """Minus the log-likelihood, without constants."""
    if min(c) < 0 or c[0] == 0 or c[1] + c[2] / 2 + c[3] >= 0.9999:
        return 1e10
    v = variance_path(c, r)
    return 0.5 * np.sum(np.log(v) + r**2 / v)


def fit_volatility(r):
    """Best result of two starting values."""
    v = np.var(r)
    fits = [minimize(volatility_loss, start, args=(r,), method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
            for start in ([0.02 * v, 0.03, 0.08, 0.90], [0.05 * v, 0.05, 0.10, 0.80])]
    return min(fits, key=lambda s: s.fun).x


parameters = pd.DataFrame({n: fit_volatility(r.to_numpy()) for n, r in [("market", market), *returns.items()]}, index=["c0", "c1", "c2", "c3"]).T
parameters["persistence"] = parameters["c1"] + parameters["c2"] / 2 + parameters["c3"]
parameters.round(3)

# %% [markdown]
# ## 4. Correlation
# The correlation between each bank and the market follows the DCC model (notes, eq. (2.6) to (2.8)), estimated from the standardised returns.

# %%
def correlation_path(d, eps):
    """Dynamic conditional correlation of two standardised series."""
    bar = eps.T @ eps / len(eps)

    def element(i, j):
        news = np.r_[bar[i, j], (1 - d[0] - d[1]) * bar[i, j] + d[0] * eps[:-1, i] * eps[:-1, j]]
        return lfilter([1], [1, -d[1]], news)

    return element(0, 1) / np.sqrt(element(0, 0) * element(1, 1))


def correlation_loss(d, eps):
    if min(d) < 0 or sum(d) >= 0.9999:
        return 1e10
    rho = correlation_path(d, eps)
    return 0.5 * np.sum(np.log(1 - rho**2) + (eps[:, 0]**2 + eps[:, 1]**2 - 2 * rho * eps[:, 0] * eps[:, 1]) / (1 - rho**2))


def dynamics(r_bank, r_market):
    """Volatility of the bank, volatility of the market and correlation, all days of the sample."""
    r_bank, r_market = np.asarray(r_bank), np.asarray(r_market)
    s_bank = np.sqrt(variance_path(fit_volatility(r_bank), r_bank))
    s_market = np.sqrt(variance_path(fit_volatility(r_market), r_market))
    eps = np.column_stack([r_bank / s_bank, r_market / s_market])
    d = minimize(correlation_loss, [0.03, 0.94], args=(eps,), method="Nelder-Mead").x
    return s_bank, s_market, correlation_path(d, eps)


# %% [markdown]
# ## 5. Measures at two dates
# For each date, the parameters are estimated from data up to that date only. The measures use no later information.

# %%
def shortfall(D, V, lrmes=0.0, k=KBAR):
    """Capital shortfall (notes, eq. (3.3)); with lrmes = 0, the shortfall today (notes, eq. (3.1))."""
    return k * D - (1 - k) * V * (1 - lrmes)


def long_run_mes(beta, decline=DECLINE):
    return 1 - np.exp(np.log(1 - decline) * beta)


def measures(date):
    rows = {}
    for i in BANKS:
        s_bank, s_market, rho = (x[-1] for x in dynamics(returns.loc[:date, i], market[:date]))
        D, V, beta = debt.loc[date, i], value.loc[date, i], rho * s_bank / s_market
        rows[i] = {"DCoVaR": Z * rho * s_market, "MES": E * rho * s_bank, "beta": beta, "LRMES": long_run_mes(beta),
                   "SRISK": shortfall(D, V, long_run_mes(beta)), "Today": shortfall(D, V), "Leverage": D / V, "Size": D}
    return pd.DataFrame(rows).T


result = {y: measures(d) for y, d in DATES.items()}
realised = shortfall(debt.loc[END], value.loc[END])
for y in result:
    print(y, "\n", result[y].round(2), "\n")
print("Shortfall at the end of 2008:\n", realised.round(1).to_dict())
market_fall = {y: 100 * (1 - (1 + market[market.index > d][:END] / 100).prod()) for y, d in DATES.items()}
print("Decline of the real market until the end of 2008 (%):", {y: round(float(v), 1) for y, v in market_fall.items()})

# %% [markdown]
# ## 6. Rankings
# We compare rankings with the coefficient of Spearman (notes, eq. (4.3)). The benchmark is the capital shortfall at the end of 2008.

# %%
KEYS = ["DCoVaR", "MES", "SRISK", "Today", "Leverage", "Size"]
ranks = {y: r[KEYS].rank(ascending=False).astype(int).assign(Realised=realised.rank(ascending=False).astype(int)) for y, r in result.items()}
spearman = {y: r.corr(method="spearman") for y, r in ranks.items()}
total = {y: r["SRISK"].clip(lower=0).sum() for y, r in result.items()}
print("Sum of positive SRISK:", {y: round(float(v), 1) for y, v in total.items()}, "| positive shortfalls at the end of 2008:", round(float(realised.clip(lower=0).sum()), 1))
for y in ranks:
    print(y, "\n", ranks[y], "\n", spearman[y].round(2), "\n")

# %% [markdown]
# ## 7. Sensitivity to the two policy parameters

# %%
rows = []
for k in (0.055, 0.08, 0.10):
    for decline in (0.20, 0.40):
        s = shortfall(debt.loc[DATES["2008"]], value.loc[DATES["2008"]], long_run_mes(result["2008"]["beta"], decline), k)
        rows.append((k, decline, s.clip(lower=0).sum(), s.corr(result["2008"]["SRISK"], method="spearman")))
sensitivity = pd.DataFrame(rows, columns=["k", "decline", "total", "rank_correlation"])
sensitivity.round(2)

# %% [markdown]
# ## 8. Aggregate SRISK over time
# This figure uses parameters estimated from the whole sample. It describes the past and was not available at the time.

# %%
series = {}
for i in BANKS:
    s_bank, s_market, rho = dynamics(returns[i], market)
    series[i] = shortfall(debt[i], value[i], long_run_mes(rho * s_bank / s_market))
series = pd.DataFrame(series)
aggregate = series.clip(lower=0).sum(axis=1)
today = pd.DataFrame({i: shortfall(debt[i], value[i]) for i in BANKS}).clip(lower=0).sum(axis=1)
peak = aggregate.idxmax()
print("Maximum:", round(float(aggregate.max()), 1), "on", peak.date())

# %%
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.plot(aggregate.index, aggregate, color=NAVY, lw=1.0, label="SRISK (market decline of 40%)")
ax.plot(today.index, today, color=AMBER, lw=1.0, label="Shortfall at current prices")
for d in DATES.values():
    ax.axvline(d, color=GREY, lw=0.8, ls=":")
ax.set_ylabel("Sum of positive values (USD billion)", fontsize=8)
ax.set_ylim(0, None)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig("figures/case_aggregate.pdf")
plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=True)
for ax, (key, title) in zip(axes, (("SRISK", "SRISK (USD billion)"), ("MES", "MES (% per day)"))):
    for y, color, marker in (("2007", AMBER, "s"), ("2008", NAVY, "o")):
        ax.scatter(result[y][key], realised, color=color, marker=marker, s=22, label=f"June {y}")
        for i in BANKS:
            ax.annotate(i, (result[y].loc[i, key], realised[i]), xytext=(4, 3), textcoords="offset points", fontsize=7, color=color)
    ax.axhline(0, color=GREY, lw=0.7)
    ax.set_xlabel(title)
axes[0].set_ylabel("Shortfall, end of 2008 (USD billion)", fontsize=8)
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig("figures/case_realised.pdf")
plt.show()

# %% [markdown]
# ## 9. Export for the lecture notes

# %%
with open("tables/case_ranks.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lrrrrrrrrr@{}}\n\\toprule\n & \\multicolumn{4}{c}{End of June 2007} & \\multicolumn{4}{c}{End of June 2008} & End of 2008 \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(l){10-10}\n"
            "Bank & $D/V$ & $\\Delta CoVaR$ & $MES$ & $SRISK$ & $D/V$ & $\\Delta CoVaR$ & $MES$ & $SRISK$ & Shortfall \\\\\n\\midrule\n")
    fmt = lambda v, d: f"{v:.{d}f}".replace("-", "$-$")
    for i in BANKS:
        cells = []
        for y in DATES:
            r, k = result[y].loc[i], ranks[y].loc[i]
            cells += [f"{r.Leverage:.1f}", f"{r.DCoVaR:.2f} ({k.DCoVaR})", f"{r.MES:.2f} ({k.MES})", f"{fmt(r.SRISK, 1)} ({k.SRISK})"]
        f.write(f"{i} & " + " & ".join(cells) + f" & {fmt(realised[i], 1)} ({ranks['2007'].loc[i, 'Realised']}) \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
names = {"DCoVaR": "$\\Delta CoVaR$", "MES": "$MES$", "SRISK": "$SRISK$", "Today": "Shortfall at current prices", "Leverage": "Leverage $D/V$", "Size": "Liabilities $D$"}
with open("tables/case_spearman.tex", "w") as f:
    f.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n & \\multicolumn{3}{c}{End of June 2007} & \\multicolumn{3}{c}{End of June 2008} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\n"
            "Measure & $MES$ & $SRISK$ & End of 2008 & $MES$ & $SRISK$ & End of 2008 \\\\\n\\midrule\n")
    for k in KEYS:
        f.write(names[k] + " & " + " & ".join(fmt(spearman[y].loc[k, c], 2) for y in DATES for c in ("MES", "SRISK", "Realised")) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
with open("tables/case_sensitivity.tex", "w") as f:
    f.write("\\begin{tabular}{@{}rrrr@{}}\n\\toprule\n$\\bar k$ (\\%) & $d$ (\\%) & Sum of positive SRISK & Rank correlation \\\\\n\\midrule\n")
    for r in sensitivity.itertuples():
        f.write(f"{100 * r.k:.1f} & {100 * r.decline:.0f} & {r.total:.1f} & {r.rank_correlation:.2f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
numbers = {"CaseDays": f"{len(market)}", "CaseTotalSeven": f"{total['2007']:.0f}", "CaseTotalEight": f"{total['2008']:.0f}", "CaseRealised": f"{realised.clip(lower=0).sum():.0f}", "CaseTodaySeven": f"{result['2007']['Today'].clip(lower=0).sum():.0f}", "CaseTodayEight": f"{result['2008']['Today'].clip(lower=0).sum():.0f}",
           "CasePeak": f"{aggregate.max():.0f}", "CasePeakDate": f"{peak:%B %Y}", "CasePersistence": f"{parameters.loc['market', 'persistence']:.3f}", "CaseAsym": f"{parameters.loc['market', 'c2']:.2f}", "CaseSym": f"{parameters.loc['market', 'c1']:.2f}",
           "CaseDeclineSeven": f"{market_fall['2007']:.0f}", "CaseDeclineEight": f"{market_fall['2008']:.0f}", "CaseSensLow": f"{sensitivity['total'].min():.0f}", "CaseSensHigh": f"{sensitivity['total'].max():.0f}", "CaseSensRank": f"{sensitivity['rank_correlation'].min():.2f}"}
for y, tag in (("2007", "Seven"), ("2008", "Eight")):
    for k in KEYS:
        numbers[f"CaseRho{k}{tag}"] = f"{spearman[y].loc[k, 'Realised']:.2f}"
    for i in BANKS:
        numbers.update({f"Case{i}Realised": f"{realised[i]:.0f}", f"Case{i}Srisk{tag}": f"{result[y].loc[i, 'SRISK']:.0f}", f"Case{i}Lr{tag}": f"{100 * result[y].loc[i, 'LRMES']:.0f}", f"Case{i}Lev{tag}": f"{result[y].loc[i, 'Leverage']:.1f}"})
with open("numbers.tex", "w") as f:
    f.writelines(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in numbers.items())
print(len(numbers), "macros written")

# %% [markdown]
# ## 10. Questions
# 1. Is a high SRISK before a crisis evidence of prediction or of size? Compare the last two rows of the rank correlations.
# 2. How would a merger of banks A and G change the sum of positive SRISK?
# 3. The simulated betas rise when the market is volatile. How would you find out whether actual betas do the same?
#
# **Extension.** Replace the sheet `Case` by real prices from a licensed source, keep the column names, and run the notebook again.
