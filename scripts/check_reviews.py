import polars as pl
from pathlib import Path

# =========================================================
# PATH SETUP
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

REVIEWS_PATH = BASE_DIR / "data" / "processed" / "dumbReviews.parquet"

# =========================================================
# LOAD REVIEWS
# =========================================================

print("\nLoading review parquet file...\n")

df = pl.scan_parquet(REVIEWS_PATH)

# =========================================================
# BASIC INFO
# =========================================================

row_count = df.select(pl.len()).collect().item()

print("========================================")
print("REVIEW DATASET SUMMARY")
print("========================================\n")

print(f"Total Reviews: {row_count:,}")

print("\nColumns:")
print(df.collect_schema().names())

print("\nSchema:")
print(df.collect_schema())

# =========================================================
# SAMPLE ROWS
# =========================================================

print("\n========================================")
print("SAMPLE REVIEWS")
print("========================================\n")

print(df.head(5).collect())

# =========================================================
# QUICK STATISTICS
# =========================================================

print("\n========================================")
print("QUICK STATS")
print("========================================\n")

stats = df.select([
    pl.col("rating").mean().alias("Average Rating"),
    pl.col("helpful_vote").mean().alias("Average Helpful Votes"),
    pl.col("verified_purchase").sum().alias("Verified Purchases")
]).collect()

print(stats)