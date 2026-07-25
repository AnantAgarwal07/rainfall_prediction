import os
import pandas as pd
import glob

dataset_dir = "updated_dataset_netcdf"
csv_files = glob.glob(os.path.join(dataset_dir, "*.csv"))

print(f"Found {len(csv_files)} CSV files in {dataset_dir}. Starting cleaning process...")

for file in csv_files:
    print(f"Processing {file}...")
    # Read the CSV
    df = pd.read_csv(file)
    
    # Check original size
    orig_len = len(df)
    
    # Drop rows where RAINFALL is NaN
    df_cleaned = df.dropna(subset=['RAINFALL'])
    
    new_len = len(df_cleaned)
    print(f"  Rows before: {orig_len}, Rows after: {new_len}, Dropped: {orig_len - new_len}")
    
    # Save it back to the same file
    df_cleaned.to_csv(file, index=False)
    print(f"  Saved {file}.")

print("Cleaning complete.")
