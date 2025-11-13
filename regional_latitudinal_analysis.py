#!/usr/bin/env python3
"""
Regional & Latitudinal Analysis Module
--------------------------------------
Generates:
  - Climate-region performance tables (mean±std per model)
  - Latitudinal analysis: |lat| vs (MAE, R2) with linear fits
  - Paper-ready LaTeX tables
  - World scatter visualizations for selected metrics

USAGE (Windows PowerShell/CMD)
------------------------------
python regional_latitudinal_analysis.py ^
  --data_dir C:\ForecastingApp\data ^
  --metrics_csv C:\ForecastingApp\research_out\global_metrics_summary.csv ^
  --sites_csv C:\ForecastingApp\global_sites.csv ^
  --out_dir C:\ForecastingApp\research_out

DEPENDENCIES
------------
pip install pandas numpy matplotlib
"""

import argparse
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -------------------- Data Loading -------------------- #

def load_manifest(data_dir):
    manifest_path = os.path.join(data_dir, "dataset_index.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        man = json.load(f)
    return pd.DataFrame(man.get("datasets", []))


def load_sites(sites_csv):
    df = pd.read_csv(sites_csv)
    df["site_key"] = df["site"].astype(str).str.strip().str.lower()
    return df


def load_metrics(metrics_csv):
    m = pd.read_csv(metrics_csv)
    m["site_key"] = m["site"].astype(str).str.strip().str.lower()
    return m


def join_metrics_sites(metrics_df, sites_df):
    j = metrics_df.merge(
        sites_df[["site_key", "lat", "lon", "country", "climate"]],
        on="site_key",
        how="left"
    )
    missing = j["lat"].isna().sum()
    if missing > 0:
        print(f"[WARN] {missing} metric rows missing site metadata (lat/lon/climate).")
    return j


# -------------------- Climate-wise Tables -------------------- #

def climate_insight_table(joined):
    g = joined.groupby(["climate", "model"]).agg(
        mae_mean=("mae", "mean"),
        mae_std=("mae", "std"),
        r2_mean=("r2", "mean"),
        r2_std=("r2", "std"),
        rmse_mean=("rmse", "mean"),
        rmse_std=("rmse", "std"),
        mape_mean=("mape", "mean"),
        mape_std=("mape", "std"),
        unc_mean=("uncertainty", "mean"),
        unc_std=("uncertainty", "std"),
        n=("site", "count")
    ).reset_index()
    return g


def latex_table_climate(g, out_tex):
    models = g["model"].unique().tolist()
    climates = g["climate"].dropna().unique().tolist()
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Climate-wise performance (mean$\pm$std) across models.}")
    lines.append(r"\begin{tabular}{l l r r}")
    lines.append(r"\toprule")
    lines.append(r"Climate & Model & MAE (W/m$^2$) & $R^2$ \\")
    lines.append(r"\midrule")
    for c in climates:
        cg = g[g["climate"] == c]
        for i, m in enumerate(models):
            row = cg[cg["model"] == m]
            if row.empty:
                continue
            r = row.iloc[0]
            mae_str = (
                f"{r['mae_mean']:.1f}$\\pm${r['mae_std']:.1f}"
                if pd.notna(r["mae_std"])
                else f"{r['mae_mean']:.1f}"
            )
            r2_str = (
                f"{r['r2_mean']:.3f}$\\pm${r['r2_std']:.3f}"
                if pd.notna(r["r2_std"])
                else f"{r['r2_mean']:.3f}"
            )
            climate_label = c if i == 0 else ""
            lines.append(f"{climate_label} & {m} & {mae_str} & {r2_str} \\\\")
        lines.append(r"\midrule")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\label{tab:climate_performance}")
    lines.append(r"\end{table}")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# -------------------- Latitudinal Trends Figure -------------------- #

def latitudinal_analysis(joined, out_dir):
    """
    Create a single consolidated latitudinal trends figure:
      - Left:  MAE vs |latitude|
      - Right: R^2 vs |latitude|
    One scatter + trend line per model, with a shared legend.
    """
    os.makedirs(out_dir, exist_ok=True)

    df = joined.copy()
    df = df[~df["lat"].isna() & ~df["mae"].isna() & ~df["r2"].isna()]
    if df.empty:
        print("[WARN] No data available for latitudinal analysis.")
        return

    df["abs_lat"] = df["lat"].abs()
    models = sorted(df["model"].dropna().unique().tolist())
    if not models:
        print("[WARN] No models found for latitudinal analysis.")
        return

    # Modern, clean style (built-in matplotlib style)
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True)
    metrics = [("mae", "MAE (Wh/m$^2$)"), ("r2", r"$R^2$")]

    # Color cycle from matplotlib
    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", None)

    for ax, (metric_key, metric_label) in zip(axes, metrics):
        for idx, model in enumerate(models):
            sub = df[df["model"] == model]
            if sub.empty:
                continue

            x = sub["abs_lat"].values
            y = sub[metric_key].values

            color = colors[idx % len(colors)] if colors is not None else None

            # Scatter
            ax.scatter(
                x,
                y,
                s=40,
                alpha=0.85,
                edgecolor="white",
                linewidth=0.7,
                label=model,
                color=color,
            )

            # Linear fit
            if len(x) >= 2:
                coef = np.polyfit(x, y, 1)
                fit = np.poly1d(coef)
                xs = np.linspace(x.min(), x.max(), 100)
                ax.plot(
                    xs,
                    fit(xs),
                    linestyle="--",
                    linewidth=1.2,
                    color=color,
                    alpha=0.9,
                )

        ax.set_xlabel(r"$|\phi|$ (deg)")
        ax.set_ylabel(metric_label)
        ax.tick_params(axis="both", labelsize=9)

    axes[0].set_title("Latitudinal trend in MAE", fontsize=11)
    axes[1].set_title(r"Latitudinal trend in $R^2$", fontsize=11)

    # ---- Combined legend from both subplots (inside, not clipped) ---- #
    handles, labels = [], []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        for handle, label in zip(h, l):
            if label not in labels:
                handles.append(handle)
                labels.append(label)

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=min(4, len(labels)),
        frameon=False,
        fontsize=10,
    )

    plt.tight_layout()
    out_fig = os.path.join(out_dir, "fig_latitudinal_trends.png")
    fig.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Latitudinal trends figure saved to:", out_fig)


# -------------------- World Scatter & Rank Table -------------------- #

def world_scatter(joined, metric, model, out_path):
    sub = joined[
        (joined["model"] == model)
        & (~joined["lat"].isna())
        & (~joined["lon"].isna())
    ].copy()
    if sub.empty:
        print("[WARN] No data for world scatter.")
        return

    vals = sub[metric].values
    if metric.lower() in ["mae", "rmse", "mape", "uncertainty"]:
        ranks = pd.Series(vals).rank(ascending=True).values
    else:
        ranks = pd.Series(vals).rank(ascending=False).values
    sizes = 30 + 3 * ranks

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.figure(figsize=(6, 3.5))
    plt.scatter(
        sub["lon"].values,
        sub["lat"].values,
        s=sizes,
        alpha=0.8,
        edgecolor="white",
        linewidth=0.7,
    )
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title(f"{model} — {metric.upper()} (global sites)")
    plt.xlim(-180, 180)
    plt.ylim(-90, 90)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print("World scatter saved to:", out_path)


def latex_rank_table(joined, metric, out_tex):
    if metric.lower() in ["mae", "rmse", "mape", "uncertainty"]:
        order = joined.groupby("site")[metric].idxmin()
    else:
        order = joined.groupby("site")[metric].idxmax()
    best = joined.loc[order].sort_values("site")
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(rf"\caption{{Best model per site by {metric.upper()}.}}")
    lines.append(r"\begin{tabular}{l l r r r}")
    lines.append(r"\toprule")
    lines.append(r"Site & Model & MAE (W/m$^2$) & $R^2$ & Climate \\")
    lines.append(r"\midrule")
    for _, r in best.iterrows():
        lines.append(
            f"{r['site']} & {r['model']} & {r['mae']:.1f} & "
            f"{r['r2']:.3f} & {str(r['climate'])} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\label{tab:best_model_per_site}")
    lines.append(r"\end{table}")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# -------------------- Main -------------------- #

def main():
    ap = argparse.ArgumentParser(description="Regional & Latitudinal Analysis")
    ap.add_argument(
        "--data_dir",
        required=True,
        help="Folder containing dataset_index.json and app CSVs",
    )
    ap.add_argument(
        "--metrics_csv",
        required=True,
        help="global_metrics_summary.csv path",
    )
    ap.add_argument(
        "--sites_csv",
        required=True,
        help="global_sites.csv path with site,lat,lon,country,climate",
    )
    ap.add_argument(
        "--out_dir",
        required=True,
        help="Folder to write tables and figures",
    )
    ap.add_argument(
        "--scatter_model",
        default="Segmented Hybrid",
        help="Model to plot on world scatter",
    )
    ap.add_argument(
        "--scatter_metric",
        default="r2",
        help="Metric to plot on world scatter (e.g., mae, r2)",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    metrics_df = load_metrics(args.metrics_csv)
    sites_df = load_sites(args.sites_csv)
    joined = join_metrics_sites(metrics_df, sites_df)

    # Climate-wise summary
    g = climate_insight_table(joined)
    climate_csv = os.path.join(args.out_dir, "climate_metrics_summary.csv")
    g.to_csv(climate_csv, index=False)
    print("Wrote climate summary:", climate_csv)

    tex_climate = os.path.join(args.out_dir, "table_climate_performance.tex")
    latex_table_climate(g, tex_climate)
    print("Wrote LaTeX climate table:", tex_climate)

    # Single consolidated latitudinal trends figure
    latitudinal_analysis(joined, args.out_dir)

    # World scatter for a chosen model/metric
    scatter_png = os.path.join(
        args.out_dir,
        f"world_scatter_{args.scatter_model.replace(' ', '_')}_"
        f"{args.scatter_metric}.png",
    )
    world_scatter(joined, args.scatter_metric, args.scatter_model, scatter_png)

    # LaTeX rank table (best model per site by given metric)
    tex_best = os.path.join(args.out_dir, "table_best_model_per_site.tex")
    latex_rank_table(joined, args.scatter_metric, tex_best)
    print("Wrote LaTeX rank table:", tex_best)


if __name__ == "__main__":
    main()
