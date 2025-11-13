
#!/usr/bin/env python3
"""
Global Performance Analysis
---------------------------
Reads dataset_index.json from a data directory, loads each per-site CSV,
generates forecasts using the same simple models as your app (Segmented Hybrid,
Persistence, ARIMA-like moving average, Basic ML based on clear-sky index),
computes metrics (MAE, RMSE, R2, MAPE, Uncertainty), and saves summary CSV/plots.

USAGE
-----
python global_performance_analysis.py --data_dir C:\ForecastingApp\data --out_dir C:\ForecastingApp\research_out

DEPENDENCIES
------------
pip install pandas numpy matplotlib
(Optional for ARIMA-like windowed calc: only numpy/pandas are used)
"""

import argparse
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------- Models (lightweight replicas) ----------------

class ResearchSegmentedHybridModel:
    def __init__(self):
        self.config = {
            'segmentation': {
                'night_elev_deg': -2.0,
                'trans_start_deg': -2.0,
                'trans_end_deg': 3.0,
                'daytime_deg': 3.0
            }
        }
    def compute_segments(self, solar_elevation):
        seg = np.zeros(len(solar_elevation))
        c = self.config['segmentation']
        seg[solar_elevation <= c['night_elev_deg']] = 1
        trans = (solar_elevation > c['trans_start_deg']) & (solar_elevation <= c['trans_end_deg'])
        seg[trans] = 2
        seg[solar_elevation > c['daytime_deg']] = 3
        return seg
    def forecast(self, df):
        n = len(df)
        y = np.zeros(n)
        if n == 0: return y
        segs = self.compute_segments(df['solar_elevation'].values)
        # first point
        if segs[0] == 1: y[0] = 0.0
        elif segs[0] == 2: y[0] = self._transition(df, 0)
        else: y[0] = df['GHI_cs'].iloc[0] * 0.7
        for i in range(1, n):
            cur, prev = segs[i], segs[i-1]
            if cur == 1: y[i] = 0.0
            elif cur == 2: y[i] = self._transition(df, i)
            elif cur == 3:
                if prev < 3: y[i] = self._first_daylight(df, i)
                else: y[i] = self._daylight(df, i, y)
            else: y[i] = 0.0
        return y
    def _transition(self, df, i):
        elev = df['solar_elevation'].iloc[i]
        cs = df['GHI_cs'].iloc[i]
        bounds = [(0.0,0.0,0.0),(0.5,0.01,2.0),(1.0,0.02,5.0),
                  (1.5,0.04,10.0),(2.0,0.08,20.0),(2.5,0.15,35.0)]
        if elev <= 0.0: return 0.0
        for th, frac, cap in bounds:
            if elev <= th: return min(cs*frac, cap)
        return min(cs*0.25, 50.0)
    def _first_daylight(self, df, i):
        return df['GHI_cs'].iloc[i] * 0.7
    def _daylight(self, df, i, y):
        cs = df['GHI_cs'].iloc[i]
        prev_ghi = df['GHI'].iloc[i-1]
        prev_cs = df['GHI_cs'].iloc[i-1]
        if prev_cs > 20 and prev_ghi > 20:
            k = np.clip(prev_ghi/prev_cs, 0.3, 1.3)
            f = k * cs
        else:
            f = cs * 0.7
        if i > 1 and y[i-1] > 10:
            f = 0.7*f + 0.3*y[i-1]
        return f

class PersistenceModel:
    def forecast(self, df):
        n = len(df); y = np.zeros(n)
        if n == 0: return y
        y[0] = df['GHI'].iloc[0]
        for i in range(1, n): y[i] = df['GHI'].iloc[i-1]
        return y

class ARIMAModel:
    def __init__(self, window=3): self.window = window
    def forecast(self, df):
        n = len(df); y = np.zeros(n)
        if n == 0: return y
        y[0] = df['GHI'].iloc[0]
        for i in range(1, n):
            s = max(0, i-self.window)
            y[i] = df['GHI'].iloc[s:i].mean() if i > s else df['GHI'].iloc[i-1]
        return y

class MLModel:
    def forecast(self, df):
        n = len(df); y = np.zeros(n)
        if n == 0: return y
        y[0] = df['GHI'].iloc[0]
        for i in range(1, n):
            if df['GHI_cs'].iloc[i] > 0:
                s = max(0, i-3)
                vals = df['GHI'].iloc[s:i]
                cs = df['GHI_cs'].iloc[s:i]
                mask = (cs>0) & (vals>0)
                if np.any(mask):
                    csi = np.mean(vals[mask]/cs[mask])
                    csi = np.clip(csi, 0.2, 1.3)
                else:
                    csi = 0.7
                y[i] = csi * df['GHI_cs'].iloc[i]
            else:
                y[i] = 0.0
        return y

# ---------------- Metrics ----------------

def metrics(actual, pred):
    actual = np.nan_to_num(np.asarray(actual), nan=0.0)
    pred = np.nan_to_num(np.asarray(pred), nan=0.0)
    if len(actual) == 0 or len(pred) == 0 or len(actual) != len(pred):
        return dict(mae=0, rmse=0, r2=0, mape=0, uncertainty=0)
    mask = actual > 10  # daylight mask
    if mask.sum() == 0:
        return dict(mae=0, rmse=0, r2=0, mape=0, uncertainty=0)
    a = actual[mask]; p = pred[mask]
    mae = float(np.mean(np.abs(a-p)))
    rmse = float(np.sqrt(np.mean((a-p)**2)))
    ss_res = float(np.sum((a-p)**2))
    ss_tot = float(np.sum((a - np.mean(a))**2))
    r2 = float(1 - ss_res/ss_tot) if ss_tot > 0 else 0.0
    nonzero = a > 0
    mape = float(np.mean(np.abs((a[nonzero]-p[nonzero])/a[nonzero]))*100) if np.any(nonzero) else 0.0
    uncertainty = float(np.std(a-p)) if len(a) else 0.0
    return dict(mae=mae, rmse=rmse, r2=r2, mape=mape, uncertainty=uncertainty)

# ---------------- Main ----------------

def analyze(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(data_dir, "dataset_index.json")
    if not os.path.exists(manifest_path):
        raise SystemExit(f"Manifest not found: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    datasets = manifest.get("datasets", [])
    if not datasets:
        raise SystemExit("No datasets listed in manifest.")
    # Prepare models
    models = {
        "Segmented Hybrid": ResearchSegmentedHybridModel(),
        "Persistence": PersistenceModel(),
        "ARIMA": ARIMAModel(window=3),
        "ML (Basic)": MLModel()
    }
    rows = []
    for d in datasets:
        site = d.get("site")
        fpath = os.path.join(data_dir, d.get("file"))
        if not os.path.exists(fpath):
            print(f"[WARN] Missing file: {fpath}")
            continue
        df = pd.read_csv(fpath, parse_dates=["timestamp"], index_col="timestamp")
        # Ensure required columns
        required = ["GHI", "GHI_cs", "solar_elevation"]
        if not set(required).issubset(df.columns):
            print(f"[WARN] Skipping {site}: missing required columns.")
            continue
        actual = df["GHI"].values
        for mname, model in models.items():
            pred = model.forecast(df)
            m = metrics(actual, pred)
            m.update(site=site, model=mname, rows=len(df))
            rows.append(m)
    summary = pd.DataFrame(rows).sort_values(["site","model"]).reset_index(drop=True)
    out_csv = os.path.join(out_dir, "global_metrics_summary.csv")
    summary.to_csv(out_csv, index=False)
    print(f"Wrote metrics: {out_csv}")
    # Aggregate
    agg = summary.groupby("model")[["mae","rmse","r2","mape","uncertainty"]].mean().reset_index()
    out_agg = os.path.join(out_dir, "global_metrics_aggregate.csv")
    agg.to_csv(out_agg, index=False)
    print(f"Wrote aggregate: {out_agg}")
    # Plots (matplotlib, one per figure)
    # 1) MAE bar
    plt.figure()
    plt.bar(agg["model"], agg["mae"])
    plt.ylabel("MAE (W/m^2)")
    plt.xticks(rotation=20, ha="right")
    plt.title("Global Average MAE by Model")
    fig1 = os.path.join(out_dir, "fig_global_mae.png")
    plt.tight_layout(); plt.savefig(fig1, dpi=150)
    # 2) R2 bar
    plt.figure()
    plt.bar(agg["model"], agg["r2"])
    plt.ylabel("R^2")
    plt.xticks(rotation=20, ha="right")
    plt.title("Global Average R^2 by Model")
    fig2 = os.path.join(out_dir, "fig_global_r2.png")
    plt.tight_layout(); plt.savefig(fig2, dpi=150)
    # 3) Uncertainty bar
    plt.figure()
    plt.bar(agg["model"], agg["uncertainty"])
    plt.ylabel("Std of Residuals (W/m^2)")
    plt.xticks(rotation=20, ha="right")
    plt.title("Global Average Uncertainty by Model")
    fig3 = os.path.join(out_dir, "fig_global_uncertainty.png")
    plt.tight_layout(); plt.savefig(fig3, dpi=150)
    print("Saved figures:", fig1, fig2, fig3)
    return out_csv, out_agg, [fig1, fig2, fig3]

def main():
    import argparse
    ap = argparse.ArgumentParser(description="Global Performance Analysis across datasets.")
    ap.add_argument("--data_dir", required=True, help="Folder containing dataset_index.json and CSVs")
    ap.add_argument("--out_dir", required=True, help="Folder to write summaries and figures")
    args = ap.parse_args()
    analyze(args.data_dir, args.out_dir)

if __name__ == "__main__":
    main()
