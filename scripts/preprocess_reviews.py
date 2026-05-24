import polars as pl
from pathlib import Path
import time

# =========================================================
# TIMER START
# =========================================================

start_time = time.time()

# =========================================================
# PATH SETUP
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_REVIEW_PATH = BASE_DIR / "data" / "raw" / "Electronics.jsonl.gz"

PRODUCTS_PATH = BASE_DIR / "data" / "processed" / "products.parquet"

OUTPUT_PATH = BASE_DIR / "data" / "processed" / "dumbReviews.parquet"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# =========================================================
# STEP 1 — LOAD PRODUCTS
# =========================================================

print("\n========================================")
print("[1/10] Loading valid products...")
print("========================================\n")

products_df = pl.read_parquet(PRODUCTS_PATH)

valid_product_ids = products_df.select("parent_asin")

print(f"Loaded {products_df.height:,} valid products\n")

# =========================================================
# STEP 2 — SCAN REVIEWS
# =========================================================

print("========================================")
print("[2/10] Scanning review dataset...")
print("========================================\n")

reviews_df = pl.scan_ndjson(RAW_REVIEW_PATH)

# =========================================================
# STEP 3 — SELECT IMPORTANT COLUMNS
# =========================================================

print("========================================")
print("[3/10] Selecting required columns...")
print("========================================\n")

required_columns = [
    "user_id",
    "parent_asin",
    "rating",
    "title",
    "text",
    "helpful_vote",
    "verified_purchase",
    "timestamp"
]

reviews_df = reviews_df.select(required_columns)

# =========================================================
# STEP 4 — REMOVE INVALID REVIEWS
# =========================================================

print("========================================")
print("[4/10] Removing invalid reviews...")
print("========================================\n")

reviews_df = reviews_df.filter(
    pl.col("parent_asin").is_not_null() &
    pl.col("text").is_not_null() &
    pl.col("rating").is_not_null()
)

reviews_df = reviews_df.filter(
    pl.col("text").str.strip_chars() != ""
)

# =========================================================
# STEP 5 — KEEP ONLY VALID PRODUCTS
# =========================================================

print("========================================")
print("[5/10] Enforcing relational integrity...")
print("========================================\n")

reviews_df = reviews_df.join(
    valid_product_ids.lazy(),
    on="parent_asin",
    how="inner"
)

# =========================================================
# STEP 6 — REMOVE DUPLICATES
# =========================================================

print("========================================")
print("[6/10] Removing duplicate reviews...")
print("========================================\n")

reviews_df = reviews_df.unique(
    subset=["user_id", "parent_asin", "text"]
)

# =========================================================
# STEP 7 — CLEAN TEXT
# =========================================================

print("========================================")
print("[7/10] Cleaning review text...")
print("========================================\n")

text_columns = ["title", "text"]

for col in text_columns:
    reviews_df = reviews_df.with_columns(
        pl.col(col)
        .fill_null("")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
        .alias(col)
    )

# =========================================================
# STEP 8 — CREATE COMBINED TEXT
# =========================================================

print("========================================")
print("[8/10] Creating combined review text...")
print("========================================\n")

reviews_df = reviews_df.with_columns(
    (
        pl.col("title") + " " + pl.col("text")
    ).alias("combined_review")
)

# =========================================================
# STEP 9 — OPTIMIZE DATATYPES
# =========================================================

print("========================================")
print("[9/10] Optimizing datatypes...")
print("========================================\n")

reviews_df = reviews_df.with_columns([
    pl.col("rating").cast(pl.Float32),
    pl.col("helpful_vote").fill_null(0).cast(pl.Int32),
    pl.col("verified_purchase").fill_null(False),
    pl.col("combined_review")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
])

# =========================================================
# STEP 10 — EXECUTE + SAVE
# =========================================================

print("========================================")
print("[10/10] Processing and saving parquet...")
print("========================================\n")

reviews_df.sink_parquet(OUTPUT_PATH)

print("\nParquet file successfully written.\n")

# =========================================================
# FINAL REPORT
# =========================================================

end_time = time.time()

print("\n========================================")
print("REVIEW PREPROCESSING COMPLETE")
print("========================================\n")

print("Saved File:")
print(OUTPUT_PATH)

# Reload lightweight parquet scan for reporting
result_df = pl.scan_parquet(OUTPUT_PATH)

row_count = result_df.select(pl.len()).collect().item()

print(f"\nTotal Reviews Processed: {row_count:,}")

print("\nColumns:")
print(result_df.collect_schema().names())

print("\nSample Rows:")
print(result_df.fetch(3))

print(f"\nTotal Processing Time: {end_time - start_time:.2f} seconds")