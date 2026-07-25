import numpy as np
import pandas as pd
import glob
import os

input_dir = "raw_dataset_binary"
output_dir = "updated_dataset_binary"

os.makedirs(output_dir, exist_ok=True)

# Grid parameters for IMD 0.25 degree
lons = np.linspace(66.5, 100.0, 135)
lats = np.linspace(6.5, 38.5, 129)
lon_grid, lat_grid = np.meshgrid(lons, lats)

grd_files = glob.glob(os.path.join(input_dir, "*.grd"))

for file in grd_files:
    basename = os.path.basename(file)
    # Extract year, e.g., Rainfall_ind2015_rfp25.grd -> 2015
    try:
        year = int(basename.split("ind")[1][:4])
    except:
        print(f"Skipping {file} due to name parsing issue.")
        continue
    
    print(f"Processing {file} for year {year}...")
    
    days_in_year = 366 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 365
    
    # Read binary data
    data = np.fromfile(file, dtype=np.float32)
    expected_size = days_in_year * 129 * 135
    if len(data) != expected_size:
        print(f"  Warning: Expected {expected_size} points, got {len(data)}. Adjusting days or skipping.")
        if len(data) == 365 * 129 * 135:
            days_in_year = 365
        elif len(data) == 366 * 129 * 135:
            days_in_year = 366
        else:
            print(f"  Skipping {file} due to size mismatch.")
            continue
            
    data = data.reshape((days_in_year, 129, 135))
    
    dates = pd.date_range(start=f"{year}-01-01", periods=days_in_year, freq='D')
    
    times_repeated = np.repeat(dates, 129 * 135)
    lats_repeated = np.tile(lat_grid.flatten(), days_in_year)
    lons_repeated = np.tile(lon_grid.flatten(), days_in_year)
    rainfall_flat = data.flatten()
    
    df = pd.DataFrame({
        "TIME": times_repeated,
        "LATITUDE": lats_repeated,
        "LONGITUDE": lons_repeated,
        "RAINFALL": rainfall_flat
    })
    
    # Replace negative missing values like -999.0 with NaN
    df.loc[df['RAINFALL'] < 0, 'RAINFALL'] = np.nan
    
    df_cleaned = df.dropna(subset=['RAINFALL'])
    
    out_csv = os.path.join(output_dir, f"{year}_rainfall.csv")
    df_cleaned.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv} ({len(df_cleaned)} valid rows)")

print("Conversion complete.")
