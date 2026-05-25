import polars as pl
from pathlib import Path
import time

# =========================================================
# TIMER START
# =========================================================

start_time = time.time()

# =========================================================
# CONFIG
# =========================================================

TEST_PRODUCT_COUNT = 100

# Change this anytime:
# 1000
# 5000
# 10000

# =========================================================
# PATH SETUP
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PRODUCTS_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "products.parquet"
)

REVIEWS_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "dumbReviews2.parquet"
)

TEST_DATA_DIR = (
    BASE_DIR
    / "data"
    / "testData"
)

SMALL_PRODUCTS_PATH = (
    TEST_DATA_DIR
    / "smallProducts.parquet"
)

SMALL_REVIEWS_PATH = (
    TEST_DATA_DIR
    / "smallDumbReviews2.parquet"
)

# Create folder if missing
TEST_DATA_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# STEP 1 — RANDOM PRODUCT SAMPLE
# =========================================================

print("\n========================================")
print("[1/4] Creating smallProducts.parquet")
print("========================================\n")

products_df = pl.read_parquet(PRODUCTS_PATH)

small_products = products_df.sample(
    n=TEST_PRODUCT_COUNT,
    shuffle=True,
    seed=42
)

small_products.write_parquet(SMALL_PRODUCTS_PATH)

print(f"Saved {TEST_PRODUCT_COUNT:,} products")

# =========================================================
# STEP 2 — EXTRACT PRODUCT IDS
# =========================================================

print("\n========================================")
print("[2/4] Extracting product IDs")
print("========================================\n")

valid_ids = small_products.select("parent_asin")

print(f"Found {valid_ids.height:,} valid product IDs")

# =========================================================
# STEP 3 — FILTER MATCHING REVIEWS
# =========================================================

print("\n========================================")
print("[3/4] Creating smallDumbReviews.parquet")
print("========================================\n")

reviews_df = pl.scan_parquet(REVIEWS_PATH)

small_reviews = reviews_df.join(
    valid_ids.lazy(),
    on="parent_asin",
    how="inner"
)

# Save efficiently
small_reviews.sink_parquet(SMALL_REVIEWS_PATH)

print("Matching reviews extracted successfully")

# =========================================================
# STEP 4 — FINAL REPORT
# =========================================================

print("\n========================================")
print("[4/4] Generating report")
print("========================================\n")

products_check = pl.scan_parquet(SMALL_PRODUCTS_PATH)

reviews_check = pl.scan_parquet(SMALL_REVIEWS_PATH)

product_count = (
    products_check
    .select(pl.len())
    .collect()
    .item()
)

review_count = (
    reviews_check
    .select(pl.len())
    .collect()
    .item()
)

end_time = time.time()

print("========================================")
print("TEST DATASET CREATION COMPLETE")
print("========================================\n")

print(f"Products: {product_count:,}")
print(f"Reviews: {review_count:,}")

print("\nSaved Files:")

print(SMALL_PRODUCTS_PATH)
print(SMALL_REVIEWS_PATH)

print(f"\nTotal Time: {end_time - start_time:.2f} seconds")