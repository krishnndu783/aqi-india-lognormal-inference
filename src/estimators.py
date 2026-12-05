"""Core statistical functions used by the analysis script and the dashboard.

Everything here returns plain dictionaries or arrays and prints nothing,
so the same code can be reused from a script, a notebook or the dashboard.
"""
import numpy as np
import pandas as pd
from scipy import stats


def clean_positive(x):
    """Drop missing values and non-positive values (the log is undefined there)."""
    x = pd.Series(x).dropna()
    return x[x > 0]


def descriptive_stats(x):
    x = clean_positive(x)
    y = np.log(x)
    mean = x.mean()
    std = x.std(ddof=1)
    return dict(
        n=len(x),
        mean=mean,
        median=x.median(),
        mode=x.mode().iloc[0],
        variance=x.var(ddof=1),
        std_dev=std,
        cv=std / mean * 100,
        data_range=x.max() - x.min(),
        iqr=x.quantile(0.75) - x.quantile(0.25),
        skewness=x.skew(),
        kurtosis=x.kurtosis(),
        log_mean=y.mean(),
        log_var=y.var(ddof=1),
        log_skew=y.skew(),
        log_kurt=y.kurtosis(),
    )


def lognormal_estimators(x):
    """MLE, method of moments, MVUE and Cramer-Rao lower bounds for LN(mu, sigma^2)."""
    x = clean_positive(x)
    n = len(x)
    y = np.log(x)

    ss = ((y - y.mean()) ** 2).sum()

    # Maximum likelihood
    mu_mle = y.mean()
    sigma2_mle = ss / n

    # Method of moments: E[X] = exp(mu + s2/2), E[X^2] = exp(2mu + 2s2)
    m1 = x.mean()
    m2 = (x ** 2).mean()
    sigma2_mme = np.log(m2) - 2 * np.log(m1)
    mu_mme = 2 * np.log(m1) - 0.5 * np.log(m2)

    # MVUE (unbiased, function of the complete sufficient statistic)
    mu_mvue = mu_mle
    sigma2_mvue = ss / (n - 1)

    # Cramer-Rao lower bounds, plugging in the MVUE of sigma^2
    crlb_mu = sigma2_mvue / n
    crlb_sigma2 = 2 * sigma2_mvue ** 2 / n

    # Actual variance of the MVUEs
    var_mu_mvue = sigma2_mvue / n
    var_sigma2_mvue = 2 * sigma2_mvue ** 2 / (n - 1)

    return dict(
        n=n,
        mu_mle=mu_mle, sigma2_mle=sigma2_mle,
        mu_mme=mu_mme, sigma2_mme=sigma2_mme,
        mu_mvue=mu_mvue, sigma2_mvue=sigma2_mvue,
        crlb_mu=crlb_mu, crlb_sigma2=crlb_sigma2,
        var_mu_mvue=var_mu_mvue, var_sigma2_mvue=var_sigma2_mvue,
    )


def stratified_sample(df, strata_col, n_total, seed=42):
    """Proportional-allocation stratified sample (at least one unit per stratum)."""
    rng = np.random.default_rng(seed)
    sizes = df[strata_col].value_counts()
    alloc = (sizes / sizes.sum() * n_total).round().astype(int).clip(lower=1)
    parts = []
    for stratum, k in alloc.items():
        grp = df[df[strata_col] == stratum]
        k = min(k, len(grp))
        parts.append(grp.iloc[rng.choice(len(grp), size=k, replace=False)])
    return pd.concat(parts)


def geometric_mean_test(x, mu0, alpha=0.05):
    """Two-sided t-test of H0: geometric mean = mu0, done on the log scale.

    If X is lognormal then ln X is normal with mean mu, and the geometric
    mean of X is exp(mu). So H0: GM = mu0 is the same as H0: mu = ln(mu0).
    """
    x = clean_positive(x)
    y = np.log(x)
    n = len(y)
    ybar, s = y.mean(), y.std(ddof=1)
    se = s / np.sqrt(n)
    t_stat = (ybar - np.log(mu0)) / se
    df = n - 1
    p_value = 2 * stats.t.sf(abs(t_stat), df)
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    lo, hi = ybar - t_crit * se, ybar + t_crit * se
    return dict(
        n=n, df=df, ybar=ybar, s=s, se=se,
        t_stat=t_stat, t_crit=t_crit, p_value=p_value,
        reject=abs(t_stat) > t_crit,
        gm_hat=np.exp(ybar), ci_gm=(np.exp(lo), np.exp(hi)), ci_log=(lo, hi),
    )
