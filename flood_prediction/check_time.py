import xarray as xr
import pandas as pd
ds = xr.open_dataset(r"D:\agentic ai\flood_prediction\data\54441459f2e553f1709def223543b8d.nc", engine="netcdf4")

df = ds.isel(latitude=0, longitude=0).to_dataframe().reset_index()
print("Times where u10 is not null:")
print(df[~df['u10'].isna()]['time'].unique()[:10])
print("\nTimes where tp is not null:")
print(df[~df['tp'].isna()]['time'].unique()[:10])
