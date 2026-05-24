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

RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "meta_Electronics.jsonl.gz"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "products.parquet"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# =========================================================
# STEP 1 — LOAD DATA (LAZY)
# =========================================================

print("\n[1/8] Scanning metadata dataset...\n")

df = pl.scan_ndjson(RAW_DATA_PATH)

# =========================================================
# STEP 2 — KEEP IMPORTANT COLUMNS
# =========================================================

print("[2/8] Selecting required columns...\n")

required_columns = [
    "parent_asin",
    "title",
    "average_rating",
    "rating_number",
    "features",
    "description",
    "categories",
    "store"
]

df = df.select(required_columns)

# =========================================================
# STEP 3 — REMOVE INVALID PRODUCTS
# =========================================================

print("[3/8] Removing invalid products...\n")

df = df.filter(
    pl.col("parent_asin").is_not_null() &
    pl.col("title").is_not_null() &
    pl.col("categories").is_not_null()
)

df = df.filter(
    pl.col("title").str.strip_chars() != ""
)

# =========================================================
# STEP 4 — REMOVE DUPLICATES
# =========================================================

print("[4/8] Removing duplicate products...\n")

df = df.unique(subset=["parent_asin"])

# =========================================================
# STEP 5 — FLATTEN LIST COLUMNS
# =========================================================

print("[5/8] Flattening nested columns...\n")

def flatten_list_column(column_name):
    return (
        pl.when(pl.col(column_name).is_not_null())
        .then(pl.col(column_name).list.join(" "))
        .otherwise(pl.lit(""))
        .alias(column_name)
    )

df = df.with_columns([
    flatten_list_column("features"),
    flatten_list_column("description"),
    flatten_list_column("categories")
])

# =========================================================
# STEP 6 — CLEAN TEXT
# =========================================================

print("[6/8] Cleaning text columns...\n")

text_columns = [
    "title",
    "features",
    "description",
    "categories",
    "store"
]

for col in text_columns:
    df = df.with_columns(
        pl.col(col)
        .fill_null("")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
        .alias(col)
    )

# =========================================================
# STEP 7 — CREATE SEARCH FIELD
# =========================================================

print("[7/8] Creating combined search text...\n")

df = df.with_columns(
    (
        pl.col("title") + " " +
        pl.col("features") + " " +
        pl.col("description") + " " +
        pl.col("categories")
    ).alias("combined_text")
)

df = df.with_columns([
    pl.col("average_rating").cast(pl.Float32),
    pl.col("rating_number").cast(pl.Int32),
    pl.col("combined_text")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
])

# =========================================================
# STEP 8 — EXECUTE + SAVE
# =========================================================

print("[8/8] Processing and saving parquet file...\n")

final_df = df.collect(streaming=True)

print("Final Shape:", final_df.shape)

final_df.write_parquet(OUTPUT_PATH)

# =========================================================
# FINAL REPORT
# =========================================================

end_time = time.time()

print("\n========================================")
print("METADATA PREPROCESSING COMPLETE")
print("========================================\n")

print(f"Saved File:")
print(OUTPUT_PATH)

print("\nColumns:")
print(final_df.columns)

print("\nSample Data:")
print(final_df.head(3))

print(f"\nTotal Processing Time: {end_time - start_time:.2f} seconds")