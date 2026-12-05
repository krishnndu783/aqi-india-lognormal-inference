"""Interactive dashboard: lognormal modelling of PM2.5 / PM10 in India.

Run locally:   streamlit run app.py
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from scipy import stats

from src.estimators import (
    clean_positive,
    descriptive_stats,
    geometric_mean_test,
    lognormal_estimators,
    stratified_sample,
)

st.set_page_config(page_title="India AQI: lognormal inference", layout="wide")

POLLUTANTS = {"PM2.5": "pm2_5_ugm3", "PM10": "pm10_ugm3"}
DATA_CANDIDATES = ["data/aqi_sample.csv", "data/aqi_india_38cols_knn_final.csv"]


@st.cache_data(show_spinner="Loading data...")
def load_csv(path):
    return pd.read_csv(path)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Controls")
uploaded = st.sidebar.file_uploader("Upload a CSV (optional)", type="csv")

if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    path = next((p for p in DATA_CANDIDATES if os.path.exists(p)), None)
    if path is None:
        st.title("India AQI: lognormal inference")
        st.info(
            "No dataset found. Put `aqi_sample.csv` in the `data/` folder "
            "(see the README), or upload a CSV from the sidebar."
        )
        st.stop()
    df = load_csv(path)
    st.sidebar.caption(f"Using `{path}` ({len(df):,} rows)")

available = {k: v for k, v in POLLUTANTS.items() if v in df.columns}
if not available:
    st.error("The CSV needs a `pm2_5_ugm3` and/or `pm10_ugm3` column.")
    st.stop()

pollutant = st.sidebar.selectbox("Pollutant", list(available))
col = available[pollutant]
x = clean_positive(df[col])

guess = [c for c in df.columns if "state" in c.lower()]
state_options = ["(none)"] + guess + [c for c in df.columns if c not in guess]
state_col = st.sidebar.selectbox("State column (for strata)", state_options)
state_col = None if state_col == "(none)" else state_col

# ---------------------------------------------------------------- header
st.title("India AQI: lognormal modelling of particulate matter")
st.caption(
    "Fit a lognormal model, compare estimators (MLE, method of moments, MVUE), "
    "and test the geometric mean."
)

d = descriptive_stats(x)
est = lognormal_estimators(x)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Observations", f"{d['n']:,}")
c2.metric("Mean", f"{d['mean']:.2f}")
c3.metric("Median", f"{d['median']:.2f}")
c4.metric("Coeff. of variation", f"{d['cv']:.1f}%")
c5.metric("Skewness", f"{d['skewness']:.2f}")

tab_over, tab_fit, tab_est, tab_test, tab_state = st.tabs(
    ["Overview", "Lognormal fit", "Estimators", "Hypothesis test", "By state"]
)

# ---------------------------------------------------------------- overview
with tab_over:
    left, right = st.columns(2)
    cap = x.quantile(0.99)
    fig = px.histogram(x[x <= cap], nbins=100, histnorm="probability density",
                       title=f"{pollutant}: original scale (values above the 99th percentile hidden)")
    fig.update_layout(showlegend=False, xaxis_title="ug/m3", yaxis_title="Density")
    left.plotly_chart(fig, width="stretch")

    fig = px.histogram(np.log(x), nbins=100, histnorm="probability density",
                       title=f"{pollutant}: log scale")
    fig.update_layout(showlegend=False, xaxis_title="ln(concentration)", yaxis_title="Density")
    right.plotly_chart(fig, width="stretch")

    st.write(
        "The raw data is strongly right-skewed. After taking logs the shape is much closer "
        "to a bell curve, which is the first hint that a lognormal model is reasonable."
    )
    summary = pd.Series(d, name=pollutant).to_frame()
    st.dataframe(summary.style.format("{:.4f}"), width="stretch")

# ---------------------------------------------------------------- fit
with tab_fit:
    s, scale = np.sqrt(est["sigma2_mle"]), np.exp(est["mu_mle"])
    grid = np.linspace(max(x.min(), 0.1), x.quantile(0.99), 400)

    fig = go.Figure()
    fig.add_histogram(x=x[x <= x.quantile(0.99)], nbinsx=100, histnorm="probability density",
                      name="Data", opacity=0.55)
    fig.add_scatter(x=grid, y=stats.lognorm.pdf(grid, s=s, scale=scale),
                    mode="lines", name="Fitted lognormal", line=dict(width=3))
    fig.update_layout(title=f"{pollutant}: data with fitted lognormal density",
                      xaxis_title="ug/m3", yaxis_title="Density")
    st.plotly_chart(fig, width="stretch")

    # Q-Q plot of the logs against a normal distribution
    y = np.log(x)
    sample_n = min(len(y), 5000)
    ys = np.sort(y.sample(sample_n, random_state=1).to_numpy())
    theo = stats.norm.ppf((np.arange(1, sample_n + 1) - 0.5) / sample_n,
                          loc=est["mu_mle"], scale=s)
    fig = go.Figure()
    fig.add_scatter(x=theo, y=ys, mode="markers", name="Sample quantiles",
                    marker=dict(size=4, opacity=0.5))
    lo, hi = float(min(theo.min(), ys.min())), float(max(theo.max(), ys.max()))
    fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="y = x",
                    line=dict(dash="dash"))
    fig.update_layout(title="Normal Q-Q plot of ln(X) (a straight line supports the lognormal model)",
                      xaxis_title="Theoretical quantiles", yaxis_title="Sample quantiles")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Departures in the tails are common in real air-quality data. The middle of the "
        "distribution is where the lognormal model does its best work."
    )

# ---------------------------------------------------------------- estimators
with tab_est:
    table = pd.DataFrame(
        {
            "mu_hat": [est["mu_mle"], est["mu_mme"], est["mu_mvue"]],
            "sigma2_hat": [est["sigma2_mle"], est["sigma2_mme"], est["sigma2_mvue"]],
        },
        index=["MLE", "Method of moments", "MVUE"],
    )
    st.dataframe(table.style.format("{:.6f}"), width="stretch")

    left, right = st.columns(2)
    fig = px.bar(table.reset_index(names="Method"), x="Method", y="mu_hat",
                 title="Estimates of mu")
    left.plotly_chart(fig, width="stretch")
    fig = px.bar(table.reset_index(names="Method"), x="Method", y="sigma2_hat",
                 title="Estimates of sigma squared")
    right.plotly_chart(fig, width="stretch")

    st.subheader("Do the MVUEs reach the Cramer-Rao lower bound?")
    crlb = pd.DataFrame(
        {
            "CRLB": [est["crlb_mu"], est["crlb_sigma2"]],
            "Variance of MVUE": [est["var_mu_mvue"], est["var_sigma2_mvue"]],
        },
        index=["mu", "sigma squared"],
    )
    crlb["Ratio (variance / CRLB)"] = crlb["Variance of MVUE"] / crlb["CRLB"]
    st.dataframe(crlb.style.format("{:.4e}", subset=["CRLB", "Variance of MVUE"])
                 .format("{:.6f}", subset=["Ratio (variance / CRLB)"]),
                 width="stretch")
    st.write(
        "For mu the ratio is exactly 1, so the sample mean of the logs attains the bound. "
        "For sigma squared the ratio is n / (n - 1), slightly above 1: the unbiased estimator "
        "is the best unbiased one, but no unbiased estimator reaches the bound."
    )

# ---------------------------------------------------------------- test
with tab_test:
    st.write(
        "If X is lognormal, then ln X is normal with mean mu, and exp(mu) is the geometric "
        "mean of X. Testing H0: geometric mean = mu0 is the same as a one-sample t-test of "
        "H0: mu = ln(mu0) on the logged data."
    )
    a, b, c = st.columns(3)
    mu0 = a.number_input("Hypothesised geometric mean (ug/m3)", value=25.0, min_value=0.1)
    alpha = b.selectbox("Significance level", [0.05, 0.01, 0.10], index=0)
    mode_opts = ["Full dataset"] + (["Stratified sample (by state)"] if state_col else [])
    mode = c.radio("Data used", mode_opts)

    data_used = df[[col] + ([state_col] if state_col else [])].dropna()
    data_used = data_used[data_used[col] > 0]
    if mode != "Full dataset":
        n_s = st.slider("Sample size", 200, min(10000, len(data_used)), 1943, step=100)
        seed = st.number_input("Random seed", value=42, step=1)
        data_used = stratified_sample(data_used, state_col, n_s, int(seed))
        st.caption(f"Drew {len(data_used):,} records across {data_used[state_col].nunique()} strata.")

    r = geometric_mean_test(data_used[col], mu0, alpha)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("t statistic", f"{r['t_stat']:.3f}")
    m2.metric("Critical value", f"±{r['t_crit']:.3f}")
    m3.metric("p-value", f"{r['p_value']:.4g}")
    m4.metric("Decision", "Reject H0" if r["reject"] else "Do not reject H0")

    # t density with rejection regions
    lim = max(4.0, abs(r["t_stat"]) * 1.2)
    tt = np.linspace(-lim, lim, 600)
    dens = stats.t.pdf(tt, r["df"])
    fig = go.Figure()
    fig.add_scatter(x=tt, y=dens, mode="lines", name="t density", line=dict(width=2))
    for sign in (-1, 1):
        mask = (tt <= -r["t_crit"]) if sign == -1 else (tt >= r["t_crit"])
        fig.add_scatter(x=tt[mask], y=dens[mask], fill="tozeroy", mode="none",
                        name="Rejection region" if sign == -1 else None,
                        showlegend=(sign == -1))
    fig.add_vline(x=r["t_stat"], line_dash="dash",
                  annotation_text=f"observed t = {r['t_stat']:.2f}")
    fig.update_layout(title="Sampling distribution under H0 with rejection regions",
                      xaxis_title="t", yaxis_title="Density")
    st.plotly_chart(fig, width="stretch")

    # confidence intervals at 95% and 99%
    rows = []
    for conf in (0.95, 0.99):
        rr = geometric_mean_test(data_used[col], mu0, 1 - conf)
        rows.append(dict(level=f"{int(conf * 100)}%", low=rr["ci_gm"][0], high=rr["ci_gm"][1]))
    ci = pd.DataFrame(rows)
    fig = go.Figure()
    for _, row in ci.iterrows():
        fig.add_scatter(x=[row["low"], row["high"]], y=[row["level"]] * 2, mode="lines+markers",
                        line=dict(width=6), name=f"{row['level']} CI", showlegend=False)
    fig.add_vline(x=r["gm_hat"], line_dash="dot", annotation_text="estimate")
    fig.add_vline(x=mu0, line_color="red", annotation_text=f"H0: {mu0:g}",
                  annotation_position="bottom right")
    fig.update_layout(title="Confidence intervals for the geometric mean",
                      xaxis_title="ug/m3", yaxis_title="Confidence level", height=320)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(ci.style.format({"low": "{:.3f}", "high": "{:.3f}"}), width="stretch",
                 hide_index=True)
    inside = ci.iloc[0]["low"] <= mu0 <= ci.iloc[0]["high"]
    st.write(
        f"The estimated geometric mean is {r['gm_hat']:.3f} ug/m3. "
        f"The hypothesised value {mu0:g} is {'inside' if inside else 'outside'} the 95% interval, "
        "which matches the test decision at the 5% level."
    )

# ---------------------------------------------------------------- by state
with tab_state:
    if state_col is None:
        st.info("Pick the state column in the sidebar to see this tab.")
    else:
        g = df[[state_col, col]].dropna()
        g = g[g[col] > 0]
        g["ln"] = np.log(g[col])
        by = g.groupby(state_col).agg(n=("ln", "size"), mean_ln=("ln", "mean"))
        by["geometric_mean"] = np.exp(by["mean_ln"])
        by = by.sort_values("geometric_mean", ascending=False).reset_index()
        fig = px.bar(by, x=state_col, y="geometric_mean",
                     title=f"Geometric mean of {pollutant} by state",
                     hover_data=["n"])
        fig.update_layout(xaxis_title="", yaxis_title="ug/m3")
        st.plotly_chart(fig, width="stretch")

        top = by[state_col].head(12).tolist()
        fig = px.box(g[g[state_col].isin(top)], x=state_col, y=col, log_y=True, points=False,
                     title=f"Distribution in the 12 highest states (log axis)")
        fig.update_layout(xaxis_title="", yaxis_title="ug/m3")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(by[[state_col, "n", "geometric_mean"]].style.format({"geometric_mean": "{:.2f}"}),
                     width="stretch", hide_index=True)
