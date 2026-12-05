# Data

The full dataset (`aqi_india_38cols_knn_final.csv`, about 842,000 rows and 38 columns) is
too large for a normal GitHub commit, so it is not stored here.

- Put the full file in this folder to run the analysis on everything. Git ignores it.
- `aqi_sample.csv` is a stratified sample (proportional by state, about 20,000 rows) made
  with `scripts/make_sample.py`. This one is committed so the dashboard works online.

Columns used by the code: `pm2_5_ugm3`, `pm10_ugm3`, and a state column for stratification.
