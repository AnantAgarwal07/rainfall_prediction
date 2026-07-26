import xarray as xr
import pandas as pd
import numpy as np

ds = xr.open_dataset(r"D:\agentic ai\flood_prediction\data\54441459f2e553f1709def223543b8d.nc", engine="netcdf4")

# Pick a single location
ds_loc = ds.isel(latitude=0, longitude=0)
df = ds_loc.to_dataframe()
print("Raw columns:", df.columns)

print("First 10 rows:")
print(df.head(10)[['u10', 'tp', 'lsrr']])
