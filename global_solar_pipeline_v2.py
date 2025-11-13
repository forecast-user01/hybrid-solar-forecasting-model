
#!/usr/bin/env python3
"""
Global Solar Data Pipeline (v2): Download + Preprocess + App Export
-------------------------------------------------------------------
Enhances v1 by adding:
- Data QC & preprocessing
- Daylight-aware interpolation & outlier handling
- Uniform hourly timeline & duplicate removal
- Optional copy/export of per-site CSVs into a Streamlit app data folder
- Manifest (dataset_index.json) for app discovery

USAGE (Windows PowerShell / CMD):
---------------------------------
python global_solar_pipeline_v2.py ^
  --sites_csv global_sites.csv ^
  --start 2024-01-01 --end 2024-03-31 ^
  --out_dir .\out_csv ^
  --timezone local ^
  --clearsky power ^
  --app_data_dir C:\ForecastingApp\data ^
  --write_manifest

DEPENDENCIES
------------
pip install pandas numpy requests pvlib tqdm pytz python-dateutil
"""

import argparse
import os
import sys
import time
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm
import pytz

# pvlib is only used for solar position & optional clearsky
try:
    import pvlib
    PVLIB_AVAILABLE = True
except Exception:
    PVLIB_AVAILABLE = False

POWER_BASE = "https://power.larc.nasa.gov/api/temporal/hourly/point"
POWER_PARAMS = [
    "ALLSKY_SFC_SW_DWN",
    "CLRSKY_SFC_SW_DWN",
    "T2M",
    "RH2M",
    "WS10M",
    "PS"
]

def to_yyyymmdd(date_str: str) -> str:
    return "".join(date_str.split("-"))

def fetch_power_hourly(lat: float, lon: float, start: str, end: str, retries: int = 3, sleep: int = 2):
    params = {
        "parameters": ",".join(POWER_PARAMS),
        "community": "RE",
        "longitude": lon,
        "latitude": lat,
        "start": to_yyyymmdd(start),
        "end": to_yyyymmdd(end),
        "format": "JSON",
        "time-standard": "UTC"
    }
    url = POWER_BASE
    last_err = None
    for _ in range(retries):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code != 200:
                last_err = RuntimeError(f"HTTP {r.status_code} - {r.text[:200]}")
                time.sleep(sleep); continue
            data = r.json()
            if "properties" not in data or "parameter" not in data["properties"]:
                raise RuntimeError(f"Unexpected POWER response format: {list(data.keys())}")
            param = data["properties"]["parameter"]
            frames = []
            for var in POWER_PARAMS:
                if var not in param: continue
                s = pd.Series(param[var], dtype="float64")
                s.index = pd.to_datetime(s.index, format="%Y%m%d%H", utc=True, errors="coerce")
                s = s.sort_index()
                frames.append(s.to_frame(var))
            if not frames:
                raise RuntimeError("No variables returned from POWER.")
            df = pd.concat(frames, axis=1).sort_index()
            # Pressure to hPa if in Pa
            if "PS" in df.columns and df["PS"].notna().any():
                ps_median = df["PS"].median(skipna=True)
                if ps_median > 2000:  # likely Pa
                    df["PS"] = df["PS"] / 100.0
            # Convert kWh/m^2 to W/m^2
            for k in ["ALLSKY_SFC_SW_DWN","CLRSKY_SFC_SW_DWN"]:
                if k in df.columns:
                    df[k] = df[k].astype(float).clip(lower=0) * 1000.0
            rename_map = {
                "ALLSKY_SFC_SW_DWN": "GHI",
                "CLRSKY_SFC_SW_DWN": "GHI_cs",
                "T2M": "temperature",
                "RH2M": "humidity",
                "WS10M": "wind_speed",
                "PS": "pressure"
            }
            df = df.rename(columns=rename_map)
            # Zero-out numerical noise at night
            for col in ["GHI","GHI_cs"]:
                if col in df.columns:
                    df.loc[df[col] < 1e-6, col] = 0.0
            return df
        except Exception as e:
            last_err = e; time.sleep(sleep)
    raise RuntimeError(f"POWER fetch failed after retries: {last_err}")

def compute_solar_features(df_utc: pd.DataFrame, lat: float, lon: float, tz_name: str = "UTC",
                           clearsky_mode: str = "power") -> pd.DataFrame:
    if df_utc.empty: return df_utc
    if df_utc.index.tz is None:
        df_utc = df_utc.tz_localize("UTC")
    else:
        df_utc = df_utc.tz_convert("UTC")
    try:
        tz = pytz.timezone(tz_name)
    except Exception:
        tz = pytz.UTC; tz_name = "UTC"
    if PVLIB_AVAILABLE:
        spa = pvlib.solarposition.get_solarposition(df_utc.index, lat, lon)
        df_utc["solar_elevation"] = spa["elevation"].astype(float)
    else:
        hour = df_utc.index.hour + df_utc.index.minute/60.0
        df_utc["solar_elevation"] = 50.0*np.sin(np.pi*(hour-6)/12.0)
        df_utc.loc[df_utc["solar_elevation"]<0,"solar_elevation"] = 0.0
    if clearsky_mode.lower()=="pvlib" and PVLIB_AVAILABLE:
        site = pvlib.location.Location(latitude=lat, longitude=lon, tz="UTC")
        cs = site.get_clearsky(df_utc.index, model="ineichen")
        if "ghi" in cs.columns:
            df_utc["GHI_cs"] = cs["ghi"].astype(float).clip(lower=0)
    # Proxy cloud cover from clearness index
    if "GHI" in df_utc.columns and "GHI_cs" in df_utc.columns:
        with np.errstate(divide='ignore', invalid='ignore'):
            kt = np.where(df_utc["GHI_cs"]>0, df_utc["GHI"]/df_utc["GHI_cs"], 0.0)
        kt = np.clip(kt, 0.0, 1.2)
        df_utc["cloud_cover"] = 1.0 - np.clip(kt/1.0, 0.0, 1.0)
    else:
        df_utc["cloud_cover"] = 0.5
    df_local = df_utc.tz_convert(tz)
    df_local["hour"] = df_local.index.hour
    df_local["day_of_year"] = df_local.index.dayofyear
    df_local["data_source"] = "NASA_POWER_hourly"
    # Ensure nights are zeros
    if "GHI" in df_local.columns and "solar_elevation" in df_local.columns:
        df_local.loc[df_local["solar_elevation"]<=0, "GHI"] = 0.0
    # Column order
    cols = ["GHI","GHI_cs","solar_elevation","temperature","humidity","wind_speed",
            "pressure","cloud_cover","hour","day_of_year","data_source"]
    out_cols = [c for c in cols if c in df_local.columns] + [c for c in df_local.columns if c not in cols]
    return df_local[out_cols]

def preprocess_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    """Lightweight QC & preprocessing for app readiness."""
    if df.empty: return df
    # Remove duplicates, sort index
    df = df[~df.index.duplicated(keep="first")].sort_index()
    # Enforce hourly frequency with reindex (keeps tz)
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="H", tz=df.index.tz)
    df = df.reindex(full_idx)
    # Clip negative physicals
    for col in ["GHI","GHI_cs","humidity","pressure","wind_speed","temperature"]:
        if col in df.columns:
            if col in ["GHI","GHI_cs","humidity","pressure","wind_speed"]:
                df[col] = df[col].clip(lower=0)
    # Daylight-aware interpolation for GHI, leave nights as zero
    if "GHI" in df.columns and "solar_elevation" in df.columns:
        day_mask = df["solar_elevation"]>0.0
        ghi_day = df.loc[day_mask, "GHI"].interpolate(limit=2, limit_direction="both")
        df.loc[day_mask, "GHI"] = ghi_day
        df.loc[~day_mask, "GHI"] = 0.0
    # Gentle spike filter on GHI (rolling median)
    if "GHI" in df.columns:
        med = df["GHI"].rolling(3, min_periods=1, center=True).median()
        df["GHI"] = np.where(df["GHI"] > 1.5*med, med*1.5, df["GHI"])
    # Recompute hour/day_of_year after potential reindex
    df["hour"] = df.index.hour
    df["day_of_year"] = df.index.dayofyear
    # Quality flag: 1 good, 0 filled
    df["quality_flag"] = np.where(df.isna().any(axis=1), 0, 1)
    # Fill remaining small gaps for met vars
    for col in ["temperature","humidity","wind_speed","pressure","cloud_cover","GHI_cs"]:
        if col in df.columns:
            df[col] = df[col].interpolate(limit=3, limit_direction="both")
    # Final fills
    df = df.fillna(method="ffill").fillna(method="bfill")
    return df

def write_csv_for_app(df_local: pd.DataFrame, site_name: str, out_dir: str) -> str:
    fname = f"{site_name.replace(' ','_').replace(',','')}.csv"
    out_path = os.path.join(out_dir, fname)
    # Ensure minimal columns required by the app
    required = ["GHI","GHI_cs","solar_elevation","hour","day_of_year","data_source"]
    for col in required:
        if col not in df_local.columns:
            if col in ["hour","day_of_year"]:
                df_local[col] = getattr(df_local.index, "hour" if col=="hour" else "dayofyear")
            elif col == "data_source":
                df_local[col] = "NASA_POWER_hourly"
            else:
                df_local[col] = 0.0
    df_local.to_csv(out_path, index_label="timestamp")
    return out_path

def copy_to_app_dir(src_path: str, app_data_dir: str):
    import shutil
    os.makedirs(app_data_dir, exist_ok=True)
    dst = os.path.join(app_data_dir, os.path.basename(src_path))
    shutil.copy2(src_path, dst)
    return dst

def append_manifest(manifest_path: str, entry: dict):
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                m = json.load(f)
        except Exception:
            m = {"datasets":[]}
    else:
        m = {"datasets":[]}
    m["datasets"] = [d for d in m["datasets"] if d.get("file") != entry.get("file")]
    m["datasets"].append(entry)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)

def main():
    ap = argparse.ArgumentParser(description="Global Solar Data Pipeline v2 (download + preprocess + app export).")
    ap.add_argument("--sites_csv", required=True, help="CSV with columns: site,lat,lon[,country,climate]")
    ap.add_argument("--start", required=True, help="Start date YYYY-MM-DD (UTC basis)")
    ap.add_argument("--end", required=True, help="End date YYYY-MM-DD (UTC basis)")
    ap.add_argument("--out_dir", default="./out_csv", help="Output directory for per-site CSVs (cleaned)")
    ap.add_argument("--timezone", choices=["UTC","local"], default="local", help="Output timezone per site")
    ap.add_argument("--clearsky", choices=["power","pvlib"], default="power",
                    help="Use POWER CLRSKY or recompute with pvlib Ineichen")
    ap.add_argument("--app_data_dir", default=None, help="If set, copy cleaned CSVs for the Streamlit app here")
    ap.add_argument("--write_manifest", action="store_true", help="Write/append dataset_index.json in app_data_dir")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    sites = pd.read_csv(args.sites_csv)
    required = {"site","lat","lon"}
    if not required.issubset(set(sites.columns)):
        raise SystemExit(f"sites_csv must contain columns: {required}")

    print(f"pvlib available: {PVLIB_AVAILABLE}")
    print(f"Rows in sites list: {len(sites)}")
    print(f"Date range: {args.start} → {args.end}")
    print(f"Timezone mode: {args.timezone} | Clearsky mode: {args.clearsky}")
    print(f"Clean output dir: {os.path.abspath(args.out_dir)}")
    if args.app_data_dir:
        print(f"App data dir: {os.path.abspath(args.app_data_dir)}")

    manifest_path = None
    if args.app_data_dir and args.write_manifest:
        manifest_path = os.path.join(args.app_data_dir, "dataset_index.json")

    outputs = []
    successes = 0

    for _, row in tqdm(sites.iterrows(), total=len(sites), desc="Processing sites"):
        site = row["site"]
        lat = float(row["lat"]); lon = float(row["lon"])
        # Determine timezone
        if args.timezone == "local":
            if PVLIB_AVAILABLE:
                tz_name = pvlib.location.Location(lat, lon).tz
            else:
                tz_name = "UTC"
        else:
            tz_name = "UTC"

        try:
            df_utc = fetch_power_hourly(lat, lon, args.start, args.end)
            df_local = compute_solar_features(df_utc, lat, lon, tz_name=tz_name, clearsky_mode=args.clearsky)
            df_clean = preprocess_timeseries(df_local)
            # Write per-site cleaned file to out_dir (timestamped filename)
            fname = f"{site.replace(' ','_').replace(',','')}_{args.start}_{args.end}_clean.csv"
            out_path = os.path.join(args.out_dir, fname)
            df_clean.to_csv(out_path, index_label="timestamp")
            app_dst = None
            if args.app_data_dir:
                # Write a simplified name for the app
                app_src = write_csv_for_app(df_clean, site, args.out_dir)
                app_dst = copy_to_app_dir(app_src, args.app_data_dir)
                # Manifest
                if manifest_path:
                    entry = {
                        "site": site,
                        "lat": lat,
                        "lon": lon,
                        "timezone": tz_name,
                        "rows": int(len(df_clean)),
                        "start": str(df_clean.index.min()),
                        "end": str(df_clean.index.max()),
                        "file": os.path.basename(app_dst)
                    }
                    append_manifest(manifest_path, entry)
            outputs.append((site, tz_name, len(df_clean), out_path, app_dst))
            successes += 1
        except Exception as e:
            print(f"[WARN] {site} failed: {e}", file=sys.stderr)
            continue
        time.sleep(0.3)

    print("\nSummary (clean)")
    print("----------------")
    for site, tz_used, n, path, app_dst in outputs:
        print(f"{site} [{tz_used}] -> {n} rows -> {path}")
        if app_dst:
            print(f"  ↳ Copied to app: {app_dst}")
    print(f"\nSuccess: {successes}/{len(sites)} sites.")
    if manifest_path:
        print(f"Manifest updated: {manifest_path}")

if __name__ == "__main__":
    main()
