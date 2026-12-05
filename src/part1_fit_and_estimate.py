"""Part 1: fit a lognormal model to PM2.5 and PM10 and compare estimators.

Usage (from the repository root):
    python src/part1_fit_and_estimate.py --csv data/aqi_india_38cols_knn_final.csv
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import lognorm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.estimators import clean_positive, descriptive_stats, lognormal_estimators  # noqa: E402

POLLUTANTS = {"PM2.5": "pm2_5_ugm3", "PM10": "pm10_ugm3"}


def main(csv_path, fig_dir, out_dir):
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    data = pd.read_csv(csv_path)
    series = {name: clean_positive(data[col]) for name, col in POLLUTANTS.items()}

    desc = {k: descriptive_stats(v) for k, v in series.items()}
    est = {k: lognormal_estimators(v) for k, v in series.items()}

    desc_table = pd.DataFrame(desc)
    est_table = pd.DataFrame(est)
    desc_table.to_csv(os.path.join(out_dir, "descriptive_stats.csv"))
    est_table.to_csv(os.path.join(out_dir, "lognormal_estimators.csv"))

    pd.set_option("display.float_format", lambda v: f"{v:.6g}")
    print("\nDescriptive statistics\n", desc_table, sep="")
    print("\nLognormal estimators\n", est_table, sep="")

    # Figure 1: histogram with fitted lognormal density (parameters from MLE)
    plt.figure(figsize=(10, 6))
    colours = {"PM2.5": ("skyblue", "b"), "PM10": ("lightgreen", "g")}
    upper = np.percentile(pd.concat(series.values()), 99)
    for name, x in series.items():
        fill, line = colours[name]
        sns.histplot(x, bins=100, stat="density", color=fill, alpha=0.5, label=f"{name} data")
        e = est[name]
        grid = np.linspace(0.1, np.percentile(x, 99), 300)
        pdf = lognorm.pdf(grid, s=np.sqrt(e["sigma2_mle"]), scale=np.exp(e["mu_mle"]))
        plt.plot(grid, pdf, line + "-", lw=2, label=f"{name} lognormal fit")
    plt.xlim(0, upper)
    plt.xlabel("Concentration (ug/m3)")
    plt.ylabel("Density")
    plt.title("Lognormal fit for PM2.5 and PM10")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig1_lognormal_fit.png"), dpi=200)
    plt.close()
    print(f"\nSaved results to {out_dir}/ and figures to {fig_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/aqi_india_38cols_knn_final.csv")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    main(a.csv, a.figures, a.results)
