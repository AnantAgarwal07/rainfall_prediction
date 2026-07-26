"""
merge_and_train.py
==================
Merges September.nc and JJA_Data.nc ERA5 datasets, then trains
XGBoost and Random Forest regressors to predict total precipitation (tp)
from the other 5 parameters (u10, v10, hcc, lcc, lsrr).

Usage:
    cd "d:/agentic ai/flood_prediction"
    python merge_and_train.py
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
SEPTEMBER_NC = Path(r"D:\agentic ai\copernicus\data\September.nc")
JJA_NC = ROOT / "data" / "JJA_Data.nc"
MODELS_DIR = ROOT / "website" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ── Step 1: Load and merge NetCDF datasets ────────────────────────────────────

def load_and_merge() -> pd.DataFrame:
    """Load both .nc files, concatenate along time, and flatten to DataFrame."""

    print("=" * 70)
    print("  Step 1: Loading and merging NetCDF datasets")
    print("=" * 70)

    ds1 = xr.open_dataset(SEPTEMBER_NC, engine="netcdf4")
    ds2 = xr.open_dataset(JJA_NC, engine="netcdf4")

    print(f"  September.nc — {len(ds1['time'])} time steps")
    print(f"  JJA_Data.nc  — {len(ds2['time'])} time steps")

    # Concatenate along time dimension
    ds = xr.concat([ds1, ds2], dim="time")

    # Remove duplicate time steps
    _, unique_idx = np.unique(ds["time"].values, return_index=True)
    ds = ds.isel(time=sorted(unique_idx))

    print(f"  Merged       — {len(ds['time'])} time steps (duplicates removed)")
    print(f"  Variables    : {list(ds.data_vars)}")
    print(f"  Time range   : {str(ds['time'].values[0])[:10]} -> {str(ds['time'].values[-1])[:10]}")

    # ── Aggregate step dimension ──────────────────────────────────────────
    print("\n  Aggregating step dimension...")

    # tp: sum across forecast steps, convert metres → mm
    tp_sum = ds["tp"].sum(dim="step") * 1000.0
    tp_sum.name = "tp_sum_mm"

    # lsrr: mean across forecast steps
    lsrr_mean = ds["lsrr"].mean(dim="step")
    lsrr_mean.name = "lsrr_mean"

    merged = xr.Dataset({
        "u10": ds["u10"],
        "v10": ds["v10"],
        "hcc": ds["hcc"],
        "lcc": ds["lcc"],
        "tp_sum_mm": tp_sum,
        "lsrr_mean": lsrr_mean,
    })

    ds1.close()
    ds2.close()
    ds.close()

    # ── Flatten to DataFrame ──────────────────────────────────────────────
    print("  Flattening to DataFrame...")

    stacked = merged.stack(cell=("latitude", "longitude"))
    df = stacked.to_dataframe().reset_index()

    # Rename for clarity
    if "latitude" in df.columns:
        df = df.rename(columns={"latitude": "lat", "longitude": "lon"})

    # Drop unnecessary columns
    for col in ["number", "surface", "expver", "valid_time", "step", "cell"]:
        if col in df.columns:
            df = df.drop(columns=[col], errors="ignore")

    print(f"  Raw DataFrame: {df.shape[0]:,} rows × {df.shape[1]} cols")

    # ── Daily aggregation ─────────────────────────────────────────────────
    print("  Aggregating to daily granularity...")

    df["time"] = pd.to_datetime(df["time"])
    df["date"] = df["time"].dt.date

    df = df.groupby(["lat", "lon", "date"]).agg({
        "u10": "mean",
        "v10": "mean",
        "hcc": "mean",
        "lcc": "mean",
        "lsrr_mean": "mean",
        "tp_sum_mm": "sum",
    }).reset_index()

    # Drop rows with NaN in weather vars, fill precip NaN with 0
    df = df.dropna(subset=["u10", "v10", "hcc", "lcc"]).reset_index(drop=True)
    df["tp_sum_mm"] = df["tp_sum_mm"].fillna(0.0)
    df["lsrr_mean"] = df["lsrr_mean"].fillna(0.0)

    # Drop date column (not needed for training)
    df = df.drop(columns=["date"], errors="ignore")

    print(f"  Daily DataFrame: {df.shape[0]:,} rows × {df.shape[1]} cols")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Precipitation stats:")
    print(f"    Mean : {df['tp_sum_mm'].mean():.3f} mm")
    print(f"    Max  : {df['tp_sum_mm'].max():.3f} mm")
    print(f"    Zeros: {(df['tp_sum_mm'] == 0).sum():,} ({(df['tp_sum_mm'] == 0).mean()*100:.1f}%)")

    return df


# ── Step 2: Train models ─────────────────────────────────────────────────────

FEATURES = ["u10", "v10", "hcc", "lcc", "lsrr_mean"]
TARGET = "tp_sum_mm"


def train_and_evaluate(df: pd.DataFrame) -> dict:
    """Train XGBoost and RF regressors, evaluate, and save the best."""

    print("\n" + "=" * 70)
    print("  Step 2: Training regression models")
    print("=" * 70)

    # Prepare features and target
    X = df[FEATURES].values.astype(np.float32)
    y = df[TARGET].values.astype(np.float32)

    print(f"\n  Features: {FEATURES}")
    print(f"  Target  : {TARGET}")
    print(f"  Samples : {len(y):,}")

    # 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"  Train   : {len(y_train):,} samples (80%)")
    print(f"  Test    : {len(y_test):,} samples (20%)")

    # Fit scaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = {}

    # ── XGBoost Regressor ─────────────────────────────────────────────────
    print(f"\n  {'-' * 50}")
    print("  Training XGBoost Regressor...")

    dtrain = xgb.DMatrix(X_train_scaled, label=y_train, feature_names=FEATURES)
    dtest = xgb.DMatrix(X_test_scaled, label=y_test, feature_names=FEATURES)

    xgb_params = {
        "objective": "reg:squarederror",
        "eval_metric": ["rmse", "mae"],
        "max_depth": 8,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 5,
        "gamma": 0.1,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "seed": 42,
        "tree_method": "hist",
    }

    evals = [(dtrain, "train"), (dtest, "test")]
    xgb_model = xgb.train(
        xgb_params,
        dtrain,
        num_boost_round=500,
        evals=evals,
        early_stopping_rounds=30,
        verbose_eval=100,
    )

    y_pred_xgb = xgb_model.predict(dtest)
    xgb_rmse = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
    xgb_mae = mean_absolute_error(y_test, y_pred_xgb)
    xgb_r2 = r2_score(y_test, y_pred_xgb)

    print(f"\n  XGBoost Results:")
    print(f"    RMSE : {xgb_rmse:.4f}")
    print(f"    MAE  : {xgb_mae:.4f}")
    print(f"    R2   : {xgb_r2:.4f}")

    # Feature importance
    importance = xgb_model.get_score(importance_type="gain")
    total_imp = sum(importance.values())
    xgb_importance = {k: round(v / total_imp, 4) for k, v in sorted(importance.items(), key=lambda x: -x[1])}
    print(f"    Feature Importance: {xgb_importance}")

    results["xgboost"] = {
        "rmse": round(xgb_rmse, 4),
        "mae": round(xgb_mae, 4),
        "r2": round(xgb_r2, 4),
        "importance": xgb_importance,
    }

    # ── Random Forest Regressor ───────────────────────────────────────────
    print(f"\n  {'-' * 50}")
    print("  Training Random Forest Regressor...")

    rf_model = RandomForestRegressor(
        n_estimators=300,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
        oob_score=True,
    )
    rf_model.fit(X_train_scaled, y_train)
    print(f"    OOB Score: {rf_model.oob_score_:.4f}")

    y_pred_rf = rf_model.predict(X_test_scaled)
    rf_rmse = np.sqrt(mean_squared_error(y_test, y_pred_rf))
    rf_mae = mean_absolute_error(y_test, y_pred_rf)
    rf_r2 = r2_score(y_test, y_pred_rf)

    print(f"\n  Random Forest Results:")
    print(f"    RMSE : {rf_rmse:.4f}")
    print(f"    MAE  : {rf_mae:.4f}")
    print(f"    R2   : {rf_r2:.4f}")

    rf_importance = {FEATURES[i]: round(float(v), 4)
                     for i, v in enumerate(rf_model.feature_importances_)}
    rf_importance = dict(sorted(rf_importance.items(), key=lambda x: -x[1]))
    print(f"    Feature Importance: {rf_importance}")

    results["random_forest"] = {
        "rmse": round(rf_rmse, 4),
        "mae": round(rf_mae, 4),
        "r2": round(rf_r2, 4),
        "importance": rf_importance,
    }

    # ── Select best model ─────────────────────────────────────────────────
    print(f"\n  {'-' * 50}")

    if xgb_r2 >= rf_r2:
        best_name = "xgboost"
        best_model = xgb_model
        best_metrics = results["xgboost"]
        print(f"  * Best model: XGBoost (R2 = {xgb_r2:.4f})")
    else:
        best_name = "random_forest"
        best_model = rf_model
        best_metrics = results["random_forest"]
        print(f"  * Best model: Random Forest (R2 = {rf_r2:.4f})")

    # ── Save models ───────────────────────────────────────────────────────
    print(f"\n  Saving models to {MODELS_DIR}...")

    # Save scaler
    scaler_path = MODELS_DIR / "scaler.pkl"
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"    OK {scaler_path.name}")

    # Save XGBoost model
    xgb_path = MODELS_DIR / "xgb_regressor.json"
    xgb_model.save_model(str(xgb_path))
    print(f"    OK {xgb_path.name}")

    # Save Random Forest model
    rf_path = MODELS_DIR / "rf_regressor.pkl"
    with open(rf_path, "wb") as f:
        pickle.dump(rf_model, f)
    print(f"    OK {rf_path.name}")

    # Save best model reference and metadata
    meta = {
        "best_model": best_name,
        "features": FEATURES,
        "target": TARGET,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "results": results,
        "precipitation_stats": {
            "mean_mm": round(float(y.mean()), 3),
            "max_mm": round(float(y.max()), 3),
            "std_mm": round(float(y.std()), 3),
        },
    }
    meta_path = MODELS_DIR / "model_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"    OK {meta_path.name}")

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("  TRAINING COMPLETE - Summary")
    print(f"{'=' * 70}")
    print(f"  {'Model':<20} {'RMSE':>10} {'MAE':>10} {'R2':>10}")
    print(f"  {'-' * 50}")
    for name, m in results.items():
        marker = " *" if name == best_name else ""
        print(f"  {name:<20} {m['rmse']:>10.4f} {m['mae']:>10.4f} {m['r2']:>10.4f}{marker}")
    print(f"{'=' * 70}")

    return meta


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = load_and_merge()
    meta = train_and_evaluate(df)
    print("\n  Done! Models saved to:", MODELS_DIR)
