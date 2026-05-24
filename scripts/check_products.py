import polars as pl
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

PARQUET_PATH = BASE_DIR / "data" / "processed" / "products.parquet"

print("\nLoading parquet file...\n")

df = pl.read_parquet(PARQUET_PATH)

print("Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nSample Rows:")
print(df.head(5))

print("\nSchema:")
print(df.schema)