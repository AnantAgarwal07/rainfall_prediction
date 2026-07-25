import xarray as xr
import pandas as pd
import sys
import os

def convert_extracted_nc_to_csv(extracted_dir, output_csv):
    nc_files = [os.path.join(extracted_dir, f) for f in os.listdir(extracted_dir) if f.endswith('.nc')]
    
    if not nc_files:
        print("No .nc files found in extracted directory.")
        return

    print(f"Loading {len(nc_files)} NetCDF files...")
    try:
        # Open multiple datasets and merge them
        datasets = [xr.open_dataset(f) for f in nc_files]
        ds = xr.merge(datasets, compat='override')
    except Exception as e:
        print(f"Error opening NetCDF files: {e}")
        return

    print("Converting to DataFrame (this may take a while depending on file size)...")
    df = ds.to_dataframe().reset_index()
    
    print(f"Saving to {output_csv}...")
    df.to_csv(output_csv, index=False)
    
    print("Conversion complete!")
    print(f"CSV saved at: {output_csv}")
    print(f"Rows: {len(df):,}")

if __name__ == "__main__":
    extracted_dir = r"D:\agentic ai\copernicus\data\era5_2000_02_extracted"
    output_csv = r"D:\agentic ai\copernicus\data\era5_2000_02.csv"
    convert_extracted_nc_to_csv(extracted_dir, output_csv)
