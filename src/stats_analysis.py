"""Statistical testing & regression diagnostics (SciPy + Statsmodels)."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson


def distribution_summary(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = df[c].dropna()
        sample = s.sample(min(len(s), 500), random_state=0)
        p = stats.shapiro(sample).pvalue if len(sample) >= 3 else np.nan
        rows.append({
            "metric": c, "n": len(s), "mean": s.mean(), "std": s.std(),
            "skew": stats.skew(s), "kurtosis": stats.kurtosis(s),
            "shapiro_p": p, "looks_normal": bool(p > 0.05),
        })
    return pd.DataFrame(rows).round(4)


def ttest_between_sectors(df, metric, sector_a, sector_b) -> dict:
    a = df.loc[df.sector == sector_a, metric].dropna()
    b = df.loc[df.sector == sector_b, metric].dropna()
    t, p = stats.ttest_ind(a, b, equal_var=False)       # Welch's t-test
    pooled = np.sqrt((a.var() + b.var()) / 2)
    d = (a.mean() - b.mean()) / pooled if pooled else np.nan
    return {"t_stat": t, "p_value": p, "cohens_d": d,
            "mean_a": a.mean(), "mean_b": b.mean(), "significant": bool(p < 0.05)}


def anova_across_sectors(df, metric) -> dict:
    groups = [g[metric].dropna().values for _, g in df.groupby("sector")]
    f, p = stats.f_oneway(*groups)
    return {"f_stat": f, "p_value": p, "significant": bool(p < 0.05)}


def chi_square_sector_vs_risk(df) -> dict:
    table = pd.crosstab(df["sector"], df["high_risk"])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    return {"chi2": chi2, "p_value": p, "dof": dof,
            "significant": bool(p < 0.05), "table": table}


def regression_diagnostics(df, target="default_rate_pct", features=None) -> dict:
    features = features or ["inflation_pct", "credit_growth_pct", "margin_pct", "revenue_growth"]
    d = df[[target] + features].dropna()
    X = sm.add_constant(d[features])
    y = d[target]
    m = sm.OLS(y, X).fit()
    vif = pd.DataFrame({
        "feature": features,
        "VIF": [variance_inflation_factor(X.values, i + 1) for i in range(len(features))],
    })
    bp_p = het_breuschpagan(m.resid, X)[1]
    coef = pd.DataFrame({"coef": m.params, "std_err": m.bse, "p_value": m.pvalues})
    coef = coef.reset_index().rename(columns={"index": "term"})
    dw = durbin_watson(m.resid)

    notes = []
    if (vif["VIF"] > 5).any():
        notes.append("Some VIF values exceed 5 -> multicollinearity may distort coefficients.")
    if bp_p < 0.05:
        notes.append("Breusch-Pagan p < 0.05 -> residual variance is not constant (heteroscedasticity).")
    if dw < 1.5 or dw > 2.5:
        notes.append("Durbin-Watson is far from 2 -> residuals are autocorrelated (typical for time series).")
    if not notes:
        notes.append("No major regression assumption violations flagged.")

    return {"r2": m.rsquared, "adj_r2": m.rsquared_adj, "f_pvalue": m.f_pvalue,
            "n": int(m.nobs), "coefficients": coef.round(4), "vif": vif.round(3),
            "bp_pvalue": bp_p, "durbin_watson": dw, "fitted": m.fittedvalues,
            "resid": m.resid, "notes": notes}
