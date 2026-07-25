import cdsapi
import os
import time

dataset = "reanalysis-era5-single-levels"

years = [str(y) for y in range(2000, 2027)]
months = [f"{m:02d}" for m in range(1, 13)]

base_request = {
    "product_type": ["reanalysis"],
    "variable": [
        "10m_u_component_of_wind",
        "10m_v_component_of_wind",
        "total_precipitation",
        "high_cloud_cover",
        "low_cloud_cover",
        "large_scale_rain_rate",
    ],
    "day": [
        "01", "02", "03",
        "04", "05", "06",
        "07", "08", "09",
        "10", "11", "12",
        "13", "14", "15",
        "16", "17", "18",
        "19", "20", "21",
        "22", "23", "24",
        "25", "26", "27",
        "28", "29", "30",
        "31",
    ],
    "time": [
        "00:00", "01:00", "02:00",
        "03:00", "04:00", "05:00",
        "06:00", "07:00", "08:00",
        "09:00", "10:00", "11:00",
        "12:00", "13:00", "14:00",
        "15:00", "16:00", "17:00",
        "18:00", "19:00", "20:00",
        "21:00", "22:00", "23:00",
    ],
    "data_format": "netcdf",
    "download_format": "unarchived",
    "area": [18, 73, 8, 78],
}

output_dir = r"d:\agentic ai\copernicus\data"
os.makedirs(output_dir, exist_ok=True)

client = cdsapi.Client()

max_retries = 5
retry_delay = 60  # seconds

total = len(years) * len(months)
count = 0

for year in years:
    for month in months:
        count += 1
        filename = os.path.join(output_dir, f"era5_{year}_{month}.nc")

        # Skip if already downloaded
        if os.path.exists(filename):
            print(f"[{count}/{total}] Skipping {year}-{month} -- already downloaded.")
            continue

        request = base_request.copy()
        request["year"] = [year]
        request["month"] = [month]

        for attempt in range(1, max_retries + 1):
            try:
                print(f"[{count}/{total}] Downloading {year}-{month} (attempt {attempt}/{max_retries})...")
                client.retrieve(dataset, request).download(filename)
                print(f"[{count}/{total}] OK {year}-{month} saved to {filename}")
                break
            except Exception as e:
                print(f"[{count}/{total}] FAILED {year}-{month}: {e}")
                if attempt < max_retries:
                    wait = retry_delay * attempt
                    print(f"    Retrying in {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"    Giving up on {year}-{month} after {max_retries} attempts.")

print("\nDone.")
