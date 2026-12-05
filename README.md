# Lognormal Modelling of PM2.5 and PM10 in India

A statistical inference project on Indian air-quality data. Starting from a dataset of
about 842,000 observations, the project picks a probability model for particulate
matter, estimates its parameters in three different ways, and then runs a hypothesis
test with confidence intervals on a stratified sample.

It was done for a Parametric Statistical Inference course (B.Stat, Amity University Kolkata).

## The question

Given data from an unknown distribution, which model fits, how do the Method of Moments
and Maximum Likelihood compare, and is the resulting estimator the MVUE?

## What the project does

**Part 1: model and estimators**

- Descriptive statistics on the raw and log scale (mean, variance, skewness, kurtosis).
  Both pollutants are strongly right-skewed, and taking logs removes most of that skew.
- A lognormal model is fitted to PM2.5 and PM10.
- Estimators of mu and sigma squared by MLE, Method of Moments and MVUE.
- Cramer-Rao lower bounds. The MVUE of mu attains the bound. The MVUE of sigma squared has
  variance 2 sigma^4 / (n - 1), which sits just above the bound 2 sigma^4 / n.

**Part 2: inference on the geometric mean**

1. Sample size chosen by calculation.
2. Stratified sample with states as strata (1,943 records over 29 states for PM2.5).
3. Best sampling distribution selected by maximised log-likelihood.
4. Hypothesis test on the log scale. If X is lognormal, exp(mu) is its geometric mean, so
   testing the geometric mean is a one-sample t-test on ln X.
5. Test statistic compared with the tabulated value, then 95% and 99% intervals.

Results for PM2.5:

| Hypothesis | Test statistic | p-value | Decision at 5% |
|---|---|---|---|
| geometric mean = 25 ug/m3 | t = -1.02 | 0.31 | not rejected |
| geometric mean = 15 ug/m3 | | | rejected |

| Confidence level | Interval for the geometric mean (ug/m3) |
|---|---|
| 95% | (23.86, 25.37) |
| 99% | (23.63, 25.62) |

## Dashboard

An interactive Streamlit dashboard lets you explore everything above: pick a pollutant,
see the fit and the Q-Q plot, compare estimators against the Cramer-Rao bound, run the
test with your own hypothesised value, and look at differences between states.

```bash
streamlit run app.py
```

## Repository layout

```
app.py                          Streamlit dashboard
src/estimators.py               estimators, test and sampling functions
src/part1_fit_and_estimate.py   Part 1 script (tables and Figure 1)
src/part2_hypothesis_test.py    Part 2 script (stratified sample, test, Figures 2-7)
scripts/make_sample.py          builds the small sample committed to the repo
data/                           dataset (see data/README.md)
figures/                        saved plots
```

## How to run

```bash
git clone https://github.com/<your-username>/aqi-india-lognormal-inference.git
cd aqi-india-lognormal-inference
pip install -r requirements.txt

# Part 1 on the full data
python src/part1_fit_and_estimate.py --csv data/aqi_india_38cols_knn_final.csv

# Dashboard
streamlit run app.py
```

## Methods used

Everything here stays within standard parametric inference: maximum likelihood, method
of moments, unbiasedness and sufficiency, the Cramer-Rao bound, one-sample t-tests,
confidence intervals and stratified sampling.

## Author

Krishnendu, Bachelor of Statistics, Amity University Kolkata.

## License

MIT. See `LICENSE`.
