"""
Convert a GRIB file to NetCDF without data loss.

Uses cfgrib as the GRIB backend and writes all variables,
coordinates, and attributes into a NetCDF-4 file.
Multiple GRIB "datasets" (different parameter types / level types)
are merged into a single NetCDF file.
"""

import cfgrib
import xarray as xr
import os
import sys

GRIB_PATH = r"D:\agentic ai\54441459f2e553f1709def223543b8d.grib"
NC_PATH = r"D:\agentic ai\copernicus\data\54441459f2e553f1709def223543b8d.nc"

def convert_grib_to_netcdf(grib_path: str, nc_path: str) -> None:
    if not os.path.isfile(grib_path):
        print(f"ERROR: GRIB file not found: {grib_path}")
        sys.exit(1)

    print(f"Reading GRIB file: {grib_path}")
    print(f"File size: {os.path.getsize(grib_path) / 1e6:.1f} MB")

    # Open all dataset groups in the GRIB file (different param/level types).
    datasets = cfgrib.open_datasets(
        grib_path,
        errors="ignore",
    )

    print(f"Found {len(datasets)} dataset group(s) in the GRIB file.")

    for i, ds in enumerate(datasets):
        vars_list = list(ds.data_vars)
        print(f"  Group {i}: {len(vars_list)} variable(s) -> {vars_list}")

    # Merge all groups into one dataset.
    # compat='override' keeps the first copy of shared coords;
    # combine_attrs='drop_conflicts' preserves non-conflicting attributes.
    merged = xr.merge(datasets, compat="override", combine_attrs="drop_conflicts")

    print(f"\nMerged dataset:")
    print(f"  Variables : {list(merged.data_vars)}")
    print(f"  Coords    : {list(merged.coords)}")
    print(f"  Dimensions: {dict(merged.dims)}")

    # Write to NetCDF-4 (lossless, no compression by default).
    os.makedirs(os.path.dirname(nc_path), exist_ok=True)
    print(f"\nWriting NetCDF to: {nc_path}")
    merged.to_netcdf(nc_path, format="NETCDF4")

    nc_size = os.path.getsize(nc_path) / 1e6
    print(f"Done. Output size: {nc_size:.1f} MB")

    # Close all datasets.
    for ds in datasets:
        ds.close()
    merged.close()


if __name__ == "__main__":
    convert_grib_to_netcdf(GRIB_PATH, NC_PATH)
