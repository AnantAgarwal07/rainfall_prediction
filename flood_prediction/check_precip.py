import pandas as pd
from nc_loader import load_nc_dataset

df = load_nc_dataset(
    r"D:\agentic ai\flood_prediction\data\54441459f2e553f1709def223543b8d.nc",
    sample_frac=0.01
)

print(f"Max tp_sum_mm: {df['tp_sum_mm'].max()}")
print(f"Mean tp_sum_mm: {df['tp_sum_mm'].mean()}")
print(f"Precip > 0.1: {(df['tp_sum_mm'] > 0.1).sum()}")
