# pyrefly: ignore [missing-import]
import xarray as xr

ds = xr.open_dataset("raw_dataset/RF25_ind2010_rfp25.nc")

df = ds.to_dataframe().reset_index()

df.to_csv("2010_rainfall.csv", index=False)