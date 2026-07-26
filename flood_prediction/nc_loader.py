"""
nc_loader.py
============
Loads ERA5 NetCDF data and engineers features for precipitation prediction.

Data source: ECMWF ERA5 reanalysis NetCDF file (converted from GRIB).
Region: 73–78°E, 8–18°N (southern India / Kerala region).

ERA5 Variables
--------------
Instant (time, lat, lon):
  u10   – 10m U-component of wind (m/s)
  v10   – 10m V-component of wind (m/s)
  hcc   – High cloud cover (0–1)
  lcc   – Low cloud cover (0–1)

Accumulated (time, step, lat, lon):
  tp    – Total precipitation (metres)
  lsrr  – Large-scale rain rate (kg/m²·s)

Step dimension: forecast steps at +2h, +6h, +10h.

Output DataFrame Columns
-------------------------
  lat, lon                     – grid cell position
  wind_speed, wind_direction   – derived from u10, v10
  hcc, lcc, total_cloud_cover  – cloud cover features
  lsrr_mean                   – mean large-scale rain rate across steps
  tp_sum_mm                   – total precip summed across steps, in mm
  day_of_year, month, hour     – temporal features
  tp_lag_1, tp_lag_2           – previous time-step precipitation
  tp_rolling_6                 – rolling mean of tp over ~24h
  lsrr_rolling_6              – rolling mean of lsrr over ~24h
  wind_rolling_6              – rolling mean of wind speed over ~24h
  precip_next                 – TARGET: 1 if next-step tp > 0.1mm, else 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ── Constants ─────────────────────────────────────────────────────────────────

# Minimum precipitation (mm) to count as "rain occurred"
PRECIP_THRESHOLD_MM = 0.1

# Number of past time steps for rolling features (~4h per step → 6 steps ≈ 24h)
ROLLING_WINDOW = 6

# Number of lag steps
N_LAGS = 2


# ── Main loader ───────────────────────────────────────────────────────────────

def load_nc_dataset(
    nc_path: str | Path,
    *,
    sample_frac: Optional[float] = None,
    max_rows: Optional[int] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Load an ERA5 NetCDF file and return a feature-engineered DataFrame
    ready for precipitation prediction training.

    Parameters
    ----------
    nc_path : path to the .nc file
    sample_frac : if set, randomly sample this fraction of grid cells
                  (applied before flattening to keep memory manageable)
    max_rows : if set, cap the output DataFrame to this many rows
    verbose : print progress messages

    Returns
    -------
    pd.DataFrame with features + target column ``precip_next``
    """
    import xarray as xr

    nc_path = Path(nc_path)
    if not nc_path.exists():
        raise FileNotFoundError(f"NetCDF file not found: {nc_path}")

    if verbose:
        print(f"[NC_LOADER] Opening {nc_path.name} ({nc_path.stat().st_size / 1e6:.0f} MB)...")

    ds = xr.open_dataset(nc_path, engine="netcdf4")

    if verbose:
        print(f"[NC_LOADER] Variables: {list(ds.data_vars)}")
        print(f"[NC_LOADER] Dims: {dict(ds.sizes)}")
        print(f"[NC_LOADER] Time range: {ds['time'].values[0]} -> {ds['time'].values[-1]}")

    # ── Step 1: Aggregate step dimension for tp and lsrr ──────────────────
    if verbose:
        print("[NC_LOADER] Aggregating step dimension for tp and lsrr...")

    # tp: sum across forecast steps, convert metres → mm
    tp_sum = ds["tp"].sum(dim="step") * 1000.0  # (time, lat, lon) in mm
    tp_sum.name = "tp_sum_mm"

    # lsrr: mean across forecast steps
    lsrr_mean = ds["lsrr"].mean(dim="step")  # (time, lat, lon)
    lsrr_mean.name = "lsrr_mean"

    # ── Step 2: Build a merged dataset with all variables ─────────────────
    merged = xr.Dataset({
        "u10":       ds["u10"],
        "v10":       ds["v10"],
        "hcc":       ds["hcc"],
        "lcc":       ds["lcc"],
        "tp_sum_mm": tp_sum,
        "lsrr_mean": lsrr_mean,
    })

    ds.close()

    # ── Step 3: Optionally subsample grid cells ───────────────────────────
    if sample_frac is not None and sample_frac < 1.0:
        lats = merged["latitude"].values
        lons = merged["longitude"].values
        n_cells = len(lats) * len(lons)
        n_keep = max(1, int(n_cells * sample_frac))

        rng = np.random.default_rng(42)
        all_cells = [(la, lo) for la in lats for lo in lons]
        keep_idx = rng.choice(len(all_cells), size=n_keep, replace=False)
        keep_cells = [all_cells[i] for i in keep_idx]
        keep_lats = sorted(set(c[0] for c in keep_cells))
        keep_lons = sorted(set(c[1] for c in keep_cells))

        merged = merged.sel(latitude=keep_lats, longitude=keep_lons)
        if verbose:
            print(f"[NC_LOADER] Subsampled to {len(keep_lats)} lats × {len(keep_lons)} lons")

    # ── Step 4: Flatten to DataFrame ──────────────────────────────────────
    if verbose:
        print("[NC_LOADER] Flattening to DataFrame (this may take a moment)...")

    # Stack lat/lon into a single "cell" dimension, then convert to pandas
    stacked = merged.stack(cell=("latitude", "longitude"))
    df = stacked.to_dataframe().reset_index()

    # Extract lat/lon from the multi-index
    if "latitude" in df.columns and "longitude" in df.columns:
        df = df.rename(columns={"latitude": "lat", "longitude": "lon"})
    elif "cell" in df.columns:
        df["lat"] = df["cell"].apply(lambda c: c[0])
        df["lon"] = df["cell"].apply(lambda c: c[1])
        df = df.drop(columns=["cell"])

    # Drop unnecessary columns
    for col in ["number", "surface", "expver", "valid_time", "step"]:
        if col in df.columns:
            df = df.drop(columns=[col], errors="ignore")

    if verbose:
        print(f"[NC_LOADER] Raw DataFrame: {df.shape[0]:,} rows x {df.shape[1]} cols")
        nan_counts = df.isna().sum()
        for col in df.columns:
            if nan_counts[col] > 0:
                print(f"  NaN in {col}: {nan_counts[col]:,} ({nan_counts[col]/len(df)*100:.1f}%)")

    # ── Step 4b: Align timestamps via Daily Aggregation ───────────────────
    # ERA5 instant vars (u10, hcc) are provided at 00:00, 04:00, etc.
    # ERA5 forecast vars (tp) are initialised at 06:00, 18:00.
    # Because they exist on different timesteps, flattening them directly
    # creates rows with either 100% NaN weather or 100% NaN precipitation.
    # We fix this by aggregating to Daily data (1 row per day per grid cell).
    if verbose:
        print("[NC_LOADER] Aggregating mismatched timestamps to Daily frequency...")

    df["time"] = pd.to_datetime(df["time"])
    df["date"] = df["time"].dt.date

    # Group by cell and date, then aggregate
    df = df.groupby(["lat", "lon", "date"]).agg({
        "u10": "mean",
        "v10": "mean",
        "hcc": "mean",
        "lcc": "mean",
        "lsrr_mean": "mean",
        "tp_sum_mm": "sum"
    }).reset_index()

    # We now have a clean daily dataframe. We can drop any day that is entirely NaN,
    # and fill remaining precipitation NaN with 0.
    df = df.dropna(subset=["u10", "v10", "hcc", "lcc"]).reset_index(drop=True)
    df["tp_sum_mm"] = df["tp_sum_mm"].fillna(0.0)
    df["lsrr_mean"] = df["lsrr_mean"].fillna(0.0)

    # Rename 'date' back to 'time' for downstream temporal features
    df = df.rename(columns={"date": "time"})
    df["time"] = pd.to_datetime(df["time"])

    if verbose:
        print(f"[NC_LOADER] After Daily Aggregation: {df.shape[0]:,} rows")

    # ── Step 5: Derive features ───────────────────────────────────────────
    if verbose:
        print("[NC_LOADER] Computing derived features...")

    # Wind speed and direction
    df["wind_speed"] = np.sqrt(df["u10"] ** 2 + df["v10"] ** 2)
    df["wind_direction"] = np.degrees(np.arctan2(df["v10"], df["u10"])) % 360

    # Total cloud cover (simple average of high and low)
    df["total_cloud_cover"] = (df["hcc"] + df["lcc"]) / 2.0

    # Temporal features from the time column
    df["time"] = pd.to_datetime(df["time"])
    df["day_of_year"] = df["time"].dt.dayofyear
    df["month"] = df["time"].dt.month
    df["hour"] = df["time"].dt.hour

    # Sort for proper lag/rolling computation per grid cell
    df = df.sort_values(["lat", "lon", "time"]).reset_index(drop=True)

    # ── Step 6: Lag and rolling features (per grid cell) ──────────────────
    if verbose:
        print("[NC_LOADER] Computing lag and rolling features per grid cell...")

    group = df.groupby(["lat", "lon"], sort=False)

    # Precipitation lags
    for lag in range(1, N_LAGS + 1):
        df[f"tp_lag_{lag}"] = group["tp_sum_mm"].shift(lag)

    # Rolling means (~24h window)
    df["tp_rolling_6"] = group["tp_sum_mm"].transform(
        lambda s: s.rolling(ROLLING_WINDOW, min_periods=1).mean()
    )
    df["lsrr_rolling_6"] = group["lsrr_mean"].transform(
        lambda s: s.rolling(ROLLING_WINDOW, min_periods=1).mean()
    )
    df["wind_rolling_6"] = group["wind_speed"].transform(
        lambda s: s.rolling(ROLLING_WINDOW, min_periods=1).mean()
    )

    # ── Step 7: Target variable ───────────────────────────────────────────
    if verbose:
        print("[NC_LOADER] Computing target variable (precip_next)...")

    # Target: will precipitation occur at the NEXT time step?
    next_tp = group["tp_sum_mm"].shift(-1)
    # Keep NaN where next_tp is NaN (last row per group) so dropna catches it
    df["precip_next"] = np.where(next_tp.isna(), np.nan, (next_tp > PRECIP_THRESHOLD_MM).astype(float))

    # ── Step 8: Cleanup ───────────────────────────────────────────────────
    # Drop raw wind components (replaced by derived features)
    df = df.drop(columns=["u10", "v10"], errors="ignore")

    # Drop the time column (temporal info captured by day_of_year, month, hour)
    df = df.drop(columns=["time"], errors="ignore")

    # Drop rows where lag or target introduced NaN (first/last rows per group)
    lag_target_cols = [f"tp_lag_{i}" for i in range(1, N_LAGS + 1)] + ["precip_next"]
    before = len(df)
    df = df.dropna(subset=lag_target_cols).reset_index(drop=True)
    after = len(df)

    # Fill any remaining NaN in rolling features with 0
    df = df.fillna(0.0)

    if verbose:
        print(f"[NC_LOADER] Dropped {before - after:,} rows with NaN from lags/target")

    # Apply max_rows cap
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42).reset_index(drop=True)
        if verbose:
            print(f"[NC_LOADER] Capped to {max_rows:,} rows")

    if verbose:
        print(f"[NC_LOADER] Final DataFrame: {df.shape[0]:,} rows × {df.shape[1]} cols")
        print(f"[NC_LOADER] Columns: {list(df.columns)}")
        total = len(df)
        if "precip_next" in df.columns and total > 0:
            vc = df["precip_next"].value_counts()
            n_no  = int(vc.get(0, vc.get(0.0, 0)))
            n_yes = int(vc.get(1, vc.get(1.0, 0)))
            print(f"[NC_LOADER] Target distribution:")
            print(f"  No precip (0): {n_no:,} ({n_no/total*100:.1f}%)")
            print(f"  Precip    (1): {n_yes:,} ({n_yes/total*100:.1f}%)")

    return df


# ── Feature group definitions (for train_models.py) ──────────────────────────

ATMOSPHERIC_FEATURES = [
    "wind_speed",
    "wind_direction",
    "hcc",
    "lcc",
    "total_cloud_cover",
]

PRECIPITATION_FEATURES = [
    "lsrr_mean",
    "tp_sum_mm",
    "tp_lag_1",
    "tp_lag_2",
    "tp_rolling_6",
    "lsrr_rolling_6",
]

TEMPORAL_FEATURES = [
    "day_of_year",
    "month",
    "hour",
]

SPATIAL_FEATURES = [
    "lat",
    "lon",
]

WIND_FEATURES = [
    "wind_speed",
    "wind_direction",
    "wind_rolling_6",
]

ALL_FEATURES = (
    ATMOSPHERIC_FEATURES
    + PRECIPITATION_FEATURES
    + TEMPORAL_FEATURES
    + SPATIAL_FEATURES
    + ["wind_rolling_6"]
)

TARGET_COL = "precip_next"


# ── CLI for standalone testing ────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load ERA5 NetCDF and build training DataFrame")
    parser.add_argument(
        "--nc-path",
        type=str,
        default=r"D:\agentic ai\copernicus\data\54441459f2e553f1709def223543b8d.nc",
        help="Path to the ERA5 NetCDF file",
    )
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=None,
        help="Fraction of grid cells to sample (e.g. 0.1 for 10%%)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Maximum rows in the output DataFrame",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="If set, save the DataFrame to this CSV path",
    )
    args = parser.parse_args()

    df = load_nc_dataset(
        args.nc_path,
        sample_frac=args.sample_frac,
        max_rows=args.max_rows,
    )

    print(f"\n{'='*60}")
    print("  DataFrame Summary")
    print(f"{'='*60}")
    print(df.describe().to_string())

    if args.output_csv:
        df.to_csv(args.output_csv, index=False)
        print(f"\nSaved to {args.output_csv}")
