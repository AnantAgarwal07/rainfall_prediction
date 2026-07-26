# RainCast AI 🌧️

An end-to-end precipitation prediction system that uses machine learning models trained on 15+ years of ERA5 climate reanalysis data to predict daily total rainfall over southern India. 

The system features a **Random Forest regression model** capable of predicting precipitation (in mm/day) based on atmospheric parameters, complete with a **Flask-based interactive web application** that automatically classifies the predicted precipitation into IMD risk levels and provides dynamic safety precautions.

---

## 🎯 Key Features

- **Data Pipeline:** Automated processing of raw ECMWF ERA5 GRIB data into structured, daily NetCDF datasets.
- **Machine Learning Models:** XGBoost and Random Forest regressors trained on **1.7 million daily samples** (2010–2026).
- **Interactive UI:** Premium dark-themed, glassmorphism UI with real-time prediction and animated visualisations.
- **Risk Assessment:** Automatic classification of predicted rainfall against India Meteorological Department (IMD) standards, offering actionable safety precautions for extreme weather.

---

## 🚀 Quick Start

### 1. Requirements

Ensure you have Python 3.11+ installed. Set up your virtual environment and install the required dependencies:

```bash
cd flood_prediction/website
pip install -r requirements.txt
```

### 2. Generate the Models (Required)

Due to file size constraints, the trained models (`~200MB`) and raw NetCDF datasets (`~500MB`) are not included in the repository. You must generate them locally by running the training pipeline:

```bash
cd flood_prediction
python merge_and_train.py
```
*This script will load the local datasets (if present), merge them, train both XGBoost and Random Forest models, and save the best performer to the `website/models/` directory.*

### 3. Run the Web App

Once the models are generated, start the Flask web server:

```bash
cd flood_prediction/website
python app.py
```

Open your browser and navigate to: **[http://localhost:5000](http://localhost:5000)**

---

## 📚 Documentation

For a comprehensive deep dive into how everything works, including:
- Detailed breakdown of the **Data Source & Acquisition** (ERA5 variables)
- Explanation of **Feature Engineering** (why `lsrr_mean` is the most important feature)
- In-depth look at **Model Hyperparameters & Evaluation Metrics**
- The complete **IMD Risk Classification logic**
- Full **Website Architecture & API Reference**

Please see the full documentation:
👉 **[PROJECT_DOCUMENTATION.md](flood_prediction/PROJECT_DOCUMENTATION.md)**

---

## 🛠️ Project Structure Overview

```text
├── flood_prediction/
│   ├── PROJECT_DOCUMENTATION.md    # Complete system documentation
│   ├── merge_and_train.py          # Data preparation and model training pipeline
│   ├── data/                       # Raw datasets (ignored in git)
│   └── website/                    # Flask backend & Frontend application
│       ├── app.py                  # API endpoints and serving logic
│       ├── requirements.txt        # Python dependencies
│       ├── models/                 # Saved models (ignored in git)
│       ├── templates/              # HTML templates (index.html)
│       └── static/                 # CSS styles and JS logic
└── copernicus/
    └── convert_grib_to_nc.py       # Helper script to convert ERA5 GRIB to NetCDF
```
