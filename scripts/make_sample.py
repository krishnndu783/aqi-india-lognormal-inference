"""Build a small stratified sample of the full dataset so it fits on GitHub.

The full file (~842k rows) is too big to commit. This writes data/aqi_sample.csv
(about 20,000 rows, proportional by state) which is enough for the dashboard to
run online.

Usage:
    python scripts/make_sample.py --csv data/aqi_india_38cols_knn_final.csv --state-col state
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.estimators import stratified_sample  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--state-col", required=True, help="name of the state column")
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--out", default="data/aqi_sample.csv")
a = ap.parse_args()

df = pd.read_csv(a.csv)
df = df.dropna(subset=["pm2_5_ugm3", "pm10_ugm3", a.state_col])
sample = stratified_sample(df, a.state_col, a.n)
sample.to_csv(a.out, index=False)
print(f"Wrote {len(sample):,} rows to {a.out}")
