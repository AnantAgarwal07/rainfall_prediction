# RainCast AI — Complete Project Documentation

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Data Source & Acquisition](#2-data-source--acquisition)
3. [Data Pipeline — From Raw GRIB to Training-Ready DataFrame](#3-data-pipeline--from-raw-grib-to-training-ready-dataframe)
4. [Feature Engineering & Dataset Structure](#4-feature-engineering--dataset-structure)
5. [Machine Learning Models — Training & Evaluation](#5-machine-learning-models--training--evaluation)
6. [Risk Classification System (IMD Standards)](#6-risk-classification-system-imd-standards)
7. [Website Architecture](#7-website-architecture)
8. [API Reference](#8-api-reference)
9. [File Structure](#9-file-structure)
10. [How to Run](#10-how-to-run)

---

## 1. Project Overview

**RainCast AI** is an end-to-end precipitation prediction system that uses machine learning models trained on 15+ years of ERA5 climate reanalysis data to predict daily total rainfall over southern India. The system includes:

- A data pipeline that converts raw GRIB weather data to NetCDF and then to a structured DataFrame
- Two trained regression models (XGBoost and Random Forest) that predict precipitation from atmospheric parameters
- A web application where users can input atmospheric parameters and receive instant precipitation predictions with safety recommendations

**Region Covered:** Southern India (Kerala & surrounding regions)
- Latitude: 8.0°N to 18.0°N
- Longitude: 73.0°E to 78.0°E

**Time Period:** August 2010 to July 2026

---

## 2. Data Source & Acquisition

### Source: ECMWF ERA5 Reanalysis

The data comes from the **European Centre for Medium-Range Weather Forecasts (ECMWF)** via the **Copernicus Climate Data Store (CDS)**. ERA5 is the fifth-generation atmospheric reanalysis dataset providing hourly estimates of atmospheric, land, and oceanic variables globally at a 0.25° × 0.25° grid resolution.

### Raw Data Files

Two NetCDF files were used as input:

| File | Path | Size | Time Steps | Period |
|------|------|------|------------|--------|
| `September.nc` | `copernicus/data/September.nc` | 132.9 MB | 3,856 | Sep 2010 – Sep 2025 |
| `JJA_Data.nc` | `flood_prediction/data/JJA_Data.nc` | 416.1 MB | 12,075 | Jun 2010 – Jul 2026 |

Both files share the same spatial grid and contain identical variables.

### ERA5 Variables in the Dataset

The raw NetCDF files contain 6 meteorological variables:

| Variable | Full Name | Units | Type | Dimensions |
|----------|-----------|-------|------|------------|
| `u10` | 10-metre U-component of wind | m/s | Instantaneous | (time, lat, lon) |
| `v10` | 10-metre V-component of wind | m/s | Instantaneous | (time, lat, lon) |
| `hcc` | High cloud cover | 0–1 (fraction) | Instantaneous | (time, lat, lon) |
| `lcc` | Low cloud cover | 0–1 (fraction) | Instantaneous | (time, lat, lon) |
| `tp` | Total precipitation | metres | Accumulated | (time, step, lat, lon) |
| `lsrr` | Large-scale rain rate | kg/m²·s | Accumulated | (time, step, lat, lon) |

**Important distinction:**
- **Instantaneous variables** (`u10`, `v10`, `hcc`, `lcc`): Measured at specific time points (00:00, 04:00, 08:00, etc.)
- **Accumulated variables** (`tp`, `lsrr`): Accumulated over forecast steps. These have an extra `step` dimension with 3 values representing forecast steps at +2h, +6h, and +10h.

### Coordinate System

| Coordinate | Values | Description |
|------------|--------|-------------|
| `time` | 15,915 unique timestamps | Combined from both files |
| `latitude` | 41 values (8.0° to 18.0°, step 0.25°) | North-south grid points |
| `longitude` | 21 values (73.0° to 78.0°, step 0.25°) | East-west grid points |
| `step` | 3 values (+2h, +6h, +10h) | Forecast lead times |
| `number` | 1 value | Ensemble member (single) |
| `surface` | 1 value | Vertical level (surface only) |

### GRIB to NetCDF Conversion

The original data was downloaded from Copernicus CDS in **GRIB format** (a compact binary format used by meteorological agencies). The conversion to NetCDF was done using the script `copernicus/convert_grib_to_nc.py`:

**How it works:**
1. Uses the `cfgrib` library (Python binding to ECMWF's ecCodes) to read the GRIB file
2. GRIB files can contain multiple "datasets" internally (e.g., instant vs accumulated variables are stored separately). `cfgrib.open_datasets()` discovers all of them.
3. The datasets are merged with `xarray.merge()` into a single unified dataset
4. Written to NetCDF-4 format (lossless, no compression)

---

## 3. Data Pipeline — From Raw GRIB to Training-Ready DataFrame

The data pipeline is implemented in `flood_prediction/merge_and_train.py` and consists of 4 stages:

### Stage 1: Load and Concatenate

```
September.nc (3,856 time steps) ─┐
                                  ├─► xr.concat(dim="time") ─► 15,915 unique time steps
JJA_Data.nc  (12,075 time steps) ─┘
```

- Both files are opened with `xarray.open_dataset(engine="netcdf4")`
- Concatenated along the `time` dimension using `xr.concat()`
- Duplicate timestamps are removed using `np.unique()` on the time coordinate
- Result: a single xarray Dataset with 15,915 time steps

### Stage 2: Step Dimension Aggregation

The `tp` and `lsrr` variables have an extra `step` dimension (3 forecast steps: +2h, +6h, +10h). This must be collapsed:

| Variable | Aggregation | Output Name | Conversion |
|----------|-------------|-------------|------------|
| `tp` | `.sum(dim="step")` | `tp_sum_mm` | metres → mm (×1000) |
| `lsrr` | `.mean(dim="step")` | `lsrr_mean` | No conversion |

After this, all variables share the same dimensions: `(time, latitude, longitude)`.

### Stage 3: Flattening to DataFrame

The 3D xarray Dataset (time × lat × lon) is converted to a 2D pandas DataFrame:

1. `stack(cell=("latitude", "longitude"))` — combines lat/lon into a single multi-index
2. `.to_dataframe().reset_index()` — converts to pandas
3. Unnecessary columns removed: `number`, `surface`, `expver`, `valid_time`, `step`, `cell`
4. Result: **13,702,815 rows** (15,915 time steps × 41 lats × 21 lons = ~13.7M)

### Stage 4: Daily Aggregation

ERA5 provides data at sub-daily resolution (every 4–12 hours depending on the variable type). Because instantaneous and accumulated variables have different timestamps, merging them directly creates rows with partial NaN values. This is solved by aggregating to **daily granularity**:

```python
df.groupby(["lat", "lon", "date"]).agg({
    "u10": "mean",        # Average wind over the day
    "v10": "mean",        # Average wind over the day
    "hcc": "mean",        # Average cloud cover over the day
    "lcc": "mean",        # Average cloud cover over the day
    "lsrr_mean": "mean",  # Average rain rate over the day
    "tp_sum_mm": "sum",   # Total precipitation for the day
})
```

**After cleanup:**
- Rows with NaN in weather variables (`u10`, `v10`, `hcc`, `lcc`) are dropped
- `tp_sum_mm` and `lsrr_mean` NaN values filled with 0.0
- Final result: **1,711,668 rows** × 8 columns

### Final Dataset Statistics

| Statistic | Value |
|-----------|-------|
| Total rows | 1,711,668 |
| Grid cells | 861 (41 × 21) |
| Days per cell | ~1,989 (varies) |
| Mean precipitation | 2.310 mm/day |
| Max precipitation | 107.465 mm/day |
| Std deviation | 3.469 mm/day |
| Zero-precipitation days | 30,668 (1.8%) |

---

## 4. Feature Engineering & Dataset Structure

### Input Features (5 predictors)

| # | Feature | Description | Physical Meaning |
|---|---------|-------------|-----------------|
| 1 | `u10` | U-component of wind at 10m | East-west wind speed. Negative = blowing westward, positive = blowing eastward. During monsoon season, strong westerly winds bring moisture from the Arabian Sea. |
| 2 | `v10` | V-component of wind at 10m | North-south wind speed. Negative = blowing southward, positive = blowing northward. Southwesterly monsoon winds are a key rainfall driver. |
| 3 | `hcc` | High cloud cover (0–1) | Fraction of sky covered by high-altitude clouds (cirrus, cirrostratus). These are ice-crystal clouds above ~6km. High values alone don't guarantee rain but indicate atmospheric moisture at altitude. |
| 4 | `lcc` | Low cloud cover (0–1) | Fraction of sky covered by low-altitude clouds (stratus, stratocumulus, cumulus). These are water-droplet clouds below ~2km. Low clouds are directly associated with precipitation — high lcc strongly correlates with rain. |
| 5 | `lsrr_mean` | Large-scale rain rate (mean across steps) | The rate of rainfall from large-scale (non-convective) weather systems, measured in kg/m²·s. This is the most predictive feature because it directly captures ongoing rainfall processes — if it's raining at scale, more total precipitation is expected. |

### Target Variable

| Variable | Description | Units |
|----------|-------------|-------|
| `tp_sum_mm` | Total precipitation (sum across forecast steps, daily total) | mm/day |

### Why lsrr_mean Dominates Feature Importance

`lsrr_mean` captures **86.9% of the feature importance** because:
- It directly measures the rate of ongoing large-scale rainfall
- It has a near-linear relationship with total precipitation
- The other features (wind, clouds) are *precursors* or *correlates* of rain, while `lsrr` is a *component* of the precipitation process itself
- Think of it this way: lsrr is like measuring how fast a tap is running to predict how much water will fill the bucket — it's almost a direct measurement

### Feature Scaling

Before training, all features are **standardised** using `sklearn.preprocessing.StandardScaler`:

```
X_scaled = (X - mean) / std
```

The fitted scaler is saved as `scaler.pkl` and used at prediction time to transform user inputs.

---

## 5. Machine Learning Models — Training & Evaluation

### Train/Test Split

| Split | Samples | Percentage |
|-------|---------|------------|
| Training | 1,369,334 | 80% |
| Testing | 342,334 | 20% |

The split is performed using `sklearn.model_selection.train_test_split` with `random_state=42` for reproducibility.

---

### Model 1: XGBoost Regressor

**Algorithm:** Gradient Boosted Decision Trees (XGBoost library)

XGBoost builds an ensemble of decision trees sequentially, where each new tree tries to correct the errors of the previous ones. It uses gradient descent to minimise the loss function.

**Hyperparameters:**

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `objective` | `reg:squarederror` | Minimise squared error (standard regression) |
| `eval_metric` | `rmse`, `mae` | Track both metrics during training |
| `max_depth` | 8 | Maximum depth of each tree. Deeper = more complex patterns but risk overfitting |
| `learning_rate` | 0.05 | Step size for gradient descent. Smaller = more conservative updates |
| `subsample` | 0.85 | Each tree uses 85% of training data (random subset). Prevents overfitting |
| `colsample_bytree` | 0.85 | Each tree uses 85% of features (random subset) |
| `min_child_weight` | 5 | Minimum sum of instance weights in a leaf. Prevents too-specific splits |
| `gamma` | 0.1 | Minimum loss reduction to make a further partition. Pruning parameter |
| `reg_alpha` | 0.1 | L1 regularisation (encourages sparsity) |
| `reg_lambda` | 1.0 | L2 regularisation (penalises large weights) |
| `num_boost_round` | 500 | Maximum number of trees to build |
| `early_stopping_rounds` | 30 | Stop if test metric doesn't improve for 30 rounds |
| `tree_method` | `hist` | Histogram-based tree construction (fast for large datasets) |

**Training Progress:**

| Round | Train RMSE | Test RMSE | Train MAE | Test MAE |
|-------|-----------|-----------|-----------|----------|
| 0 | 3.330 | 3.334 | 2.163 | 2.161 |
| 100 | 1.464 | 1.508 | 0.850 | 0.858 |
| 200 | 1.441 | 1.501 | 0.839 | 0.853 |
| 300 | 1.421 | 1.499 | 0.833 | 0.851 |
| 400 | 1.406 | 1.498 | 0.827 | 0.850 |
| 499 | 1.392 | 1.497 | 0.823 | 0.850 |

Note: The gap between train and test RMSE (1.392 vs 1.497) shows mild overfitting, which is normal.

**Test Results:**
- RMSE: 1.4974 mm
- MAE: 0.8497 mm
- R²: 0.8140

---

### Model 2: Random Forest Regressor (Winner)

**Algorithm:** Ensemble of independent decision trees, each trained on a random bootstrap sample of the data. Final prediction = average of all trees.

**Hyperparameters:**

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `n_estimators` | 300 | Number of trees in the forest |
| `max_depth` | 15 | Maximum tree depth. Deeper than XGBoost because RF relies on averaging to reduce variance |
| `min_samples_split` | 10 | Minimum samples to split an internal node |
| `min_samples_leaf` | 5 | Minimum samples in a leaf node |
| `max_features` | `"sqrt"` | Each split considers sqrt(5) ≈ 2 random features. Forces tree diversity |
| `random_state` | 42 | Reproducibility |
| `n_jobs` | -1 | Use all CPU cores for parallel training |
| `oob_score` | True | Compute out-of-bag score (free validation using unsampled data) |

**Test Results:**
- RMSE: 1.4454 mm
- MAE: 0.8418 mm
- R²: 0.8267
- OOB Score: 0.8285

---

### Model Comparison

| Metric | XGBoost | Random Forest | Winner |
|--------|---------|---------------|--------|
| RMSE | 1.4974 mm | **1.4454 mm** | RF |
| MAE | 0.8497 mm | **0.8418 mm** | RF |
| R² | 0.8140 | **0.8267** | RF |

**Random Forest was selected** as the best model based on the highest R² score.

### Feature Importance Comparison

| Feature | XGBoost (gain-based) | Random Forest (impurity-based) |
|---------|---------------------|-------------------------------|
| `lsrr_mean` | 93.32% | 86.88% |
| `lcc` | 2.65% | 6.73% |
| `hcc` | 1.33% | 2.81% |
| `u10` | 1.52% | 2.00% |
| `v10` | 1.18% | 1.58% |

Both models agree: `lsrr_mean` is by far the most important feature, followed by `lcc`.

### Understanding the Metrics

| Metric | What It Measures | Interpretation for This Model |
|--------|-----------------|------------------------------|
| **R² = 0.8267** | Proportion of variance explained | The model explains 82.67% of the variation in daily precipitation. The remaining 17.33% is due to factors not in our features (convective processes, local topography, etc.) |
| **RMSE = 1.4454 mm** | Root mean squared error | Typical error magnitude is ~1.45mm. Since this penalises large errors more, it shows the model handles extremes reasonably |
| **MAE = 0.8418 mm** | Mean absolute error | On average, predictions are off by ~0.84mm. Given that mean precipitation is 2.31mm/day, this is about 36% relative error |
| **OOB = 0.8285** | Out-of-bag R² | Very close to test R² (0.8267), confirming the model generalises well and isn't overfitting |

### Saved Model Artefacts

| File | Size | Description |
|------|------|-------------|
| `rf_regressor.pkl` | ~200 MB | The full Random Forest model (300 trees, serialised with pickle) |
| `xgb_regressor.json` | ~2.5 MB | XGBoost model in JSON format (native XGBoost format) |
| `scaler.pkl` | ~1 KB | StandardScaler fitted on training data (stores mean and std for each feature) |
| `model_meta.json` | ~1 KB | All metrics, feature importance, and training configuration |

---

## 6. Risk Classification System (IMD Standards)

Predicted precipitation is classified into risk levels based on the **India Meteorological Department (IMD)** rainfall classification system. These thresholds are specifically designed for the Indian subcontinent.

| Category | Range (mm/day) | Severity | Colour Code | Description |
|----------|---------------|----------|-------------|-------------|
| No/Light Rain | 0 – 2.5 | Safe | Green (#4ade80) | Normal conditions, no action needed |
| Moderate Rain | 2.5 – 15.0 | Low | Blue (#60a5fa) | Carry umbrella, drive carefully |
| Heavy Rain | 15.0 – 65.0 | Moderate | Amber (#f59e0b) | Avoid travel, prepare emergency supplies |
| Very Heavy Rain | 65.0 – 115.0 | High | Red (#ef4444) | Avoid all travel, follow evacuation orders |
| Extremely Heavy Rain | > 115.0 | Extreme | Dark Red (#dc2626) | Life-threatening, evacuate immediately |

### Precautions per Level

Each risk level triggers a specific set of safety precautions displayed to the user:

**Safe (0–2.5 mm):**
- Normal conditions, no special precautions
- Good day for outdoor activities

**Low Risk (2.5–15 mm):**
- Carry waterproof jacket/umbrella
- Drive carefully on slippery roads
- Secure loose outdoor items

**Moderate Risk (15–65 mm):**
- Avoid unnecessary travel
- Stay away from rivers and drainage channels
- Move vehicles to higher ground
- Keep emergency supplies ready
- Charge all electronic devices

**High Risk (65–115 mm):**
- AVOID all travel
- Do NOT cross flooded roads
- Move to higher floors
- Disconnect electrical appliances at risk of flooding
- Keep documents in waterproof bags
- Follow evacuation orders

**Extreme Risk (>115 mm):**
- EXTREME DANGER — life-threatening
- EVACUATE immediately
- Move to highest point in building
- Do NOT enter floodwater
- Call emergency services (112 in India)
- Watch for landslides in hilly areas

---

## 7. Website Architecture

### Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Backend | Flask (Python) | REST API server, model inference, static file serving |
| Frontend | Vanilla HTML + CSS + JavaScript | No frameworks — fast, lightweight |
| Styling | Custom CSS with CSS Variables | Dark theme, glassmorphism, responsive design |
| Fonts | Google Fonts (Inter, Outfit) | Premium typography |
| Model | scikit-learn, XGBoost | ML inference at runtime |

### Backend (app.py)

The Flask application does three things:

1. **On startup:** Loads the trained model, scaler, and metadata from `website/models/`
2. **Serves the frontend:** All HTML, CSS, and JS files are served as static files
3. **Handles API requests:** Two endpoints for prediction and model information

**Prediction Flow:**
```
User Input (5 values)
    ↓
POST /predict (JSON body)
    ↓
Validate all 5 features present
    ↓
Scale inputs using saved StandardScaler
    ↓
Predict with Random Forest model
    ↓
Clamp negative predictions to 0
    ↓
Classify into IMD risk level
    ↓
Return: { precipitation_mm, risk: {category, severity, precautions} }
```

### Frontend Design

The website uses a **premium dark theme** with the following design elements:

- **Glassmorphism:** Cards use `backdrop-filter: blur(20px)` with semi-transparent backgrounds and subtle borders
- **Gradient accents:** Primary gradient from blue (#3b82f6) to purple (#8b5cf6) for buttons, text highlights, and bars
- **Rain particle effect:** HTML5 Canvas-based animation with 100 falling raindrops in the background
- **Animated gauge:** SVG circle with animated `stroke-dashoffset` to visualise precipitation as a ring gauge
- **Micro-animations:** `fadeInUp` on page load, `slideInLeft` for precaution items, counter animation for gauge value
- **Responsive:** CSS Grid with breakpoints at 1024px and 640px

### Page Sections

1. **Hero** — Animated title with "Predict Precipitation Before It Strikes", stats bar showing training samples, R² score, and feature count
2. **Prediction Form** — 5 input parameters with synchronised slider + number inputs, labels with units, and descriptive hints
3. **Results Panel** — Animated ring gauge showing predicted mm/day, colour-coded risk badge, severity description
4. **Safety Precautions** — Dynamic card with animated list items, colour-coded by severity
5. **Model Performance** — Four metric cards (RMSE, MAE, R², Best Model) and horizontal feature importance bars
6. **About** — Four information cards explaining data source, ML models, risk classification, and safety focus
7. **Footer** — Branding and attribution

---

## 8. API Reference

### POST /predict

Predict precipitation from atmospheric parameters.

**Request:**
```json
{
    "u10": -2.5,
    "v10": 3.0,
    "hcc": 0.8,
    "lcc": 0.7,
    "lsrr_mean": 0.001
}
```

**Response (200 OK):**
```json
{
    "precipitation_mm": 23.947,
    "risk": {
        "category": "Heavy Rain",
        "severity": "moderate",
        "color": "#f59e0b",
        "icon": "🌧️",
        "precautions": [
            "Avoid unnecessary travel, especially on waterlogged roads.",
            "Stay away from rivers, streams, and drainage channels.",
            ...
        ]
    },
    "input": {
        "u10": -2.5,
        "v10": 3.0,
        "hcc": 0.8,
        "lcc": 0.7,
        "lsrr_mean": 0.001
    }
}
```

### GET /model-info

Returns model metadata and training metrics.

**Response (200 OK):**
```json
{
    "best_model": "random_forest",
    "features": ["u10", "v10", "hcc", "lcc", "lsrr_mean"],
    "target": "tp_sum_mm",
    "train_samples": 1369334,
    "test_samples": 342334,
    "results": {
        "xgboost": { "rmse": 1.4974, "mae": 0.8497, "r2": 0.814, "importance": {...} },
        "random_forest": { "rmse": 1.4454, "mae": 0.8418, "r2": 0.8267, "importance": {...} }
    },
    "precipitation_stats": {
        "mean_mm": 2.31,
        "max_mm": 107.465,
        "std_mm": 3.469
    }
}
```

---

## 9. File Structure

```
flood_prediction/
├── merge_and_train.py           # Data merge + model training script
├── data/
│   └── JJA_Data.nc              # June-July-August ERA5 data (416 MB)
├── website/
│   ├── app.py                   # Flask backend (API + static serving)
│   ├── requirements.txt         # Python dependencies
│   ├── models/
│   │   ├── rf_regressor.pkl     # Trained Random Forest model
│   │   ├── xgb_regressor.json   # Trained XGBoost model
│   │   ├── scaler.pkl           # StandardScaler for feature scaling
│   │   └── model_meta.json      # Training metrics & metadata
│   ├── templates/
│   │   └── index.html           # Main HTML page
│   └── static/
│       ├── css/
│       │   └── style.css        # Premium dark theme styles
│       └── js/
│           └── app.js           # Frontend logic (rain effect, gauge, API)
└── ...

copernicus/
├── convert_grib_to_nc.py        # GRIB → NetCDF conversion script
├── data/
│   ├── September_Data.grib      # Raw GRIB file (31.6 MB)
│   └── September.nc             # Converted NetCDF (132.9 MB)
└── ...
```

---

## 10. How to Run

### Prerequisites

- Python 3.11+
- Virtual environment with packages: `flask`, `scikit-learn`, `xgboost`, `numpy`, `pandas`, `xarray`, `netcdf4`, `cfgrib`

### Retrain the Model

```bash
cd "d:/agentic ai/flood_prediction"
python merge_and_train.py
```

This takes ~3 minutes and will:
1. Load and merge the two NetCDF files
2. Train XGBoost and Random Forest regressors
3. Save models + scaler + metadata to `website/models/`

### Run the Website

```bash
cd "d:/agentic ai/flood_prediction/website"
python app.py
```

Then open **http://localhost:5000** in your browser.

### Convert a New GRIB File

```bash
cd "d:/agentic ai/copernicus"
python convert_grib_to_nc.py "path/to/input.grib" "path/to/output.nc"
```
