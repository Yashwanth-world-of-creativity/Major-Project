import polars as pl
from pathlib import Path
import time

# =========================================================
# PATH SETUP
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "dumbReviews.parquet"
)

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "dumbReviews2.parquet"
)

# =========================================================
# CONFIG
# =========================================================

MAX_REVIEWS_PER_PRODUCT = 50

MIN_REVIEW_LENGTH = 20

# =========================================================
# START
# =========================================================

print("\n========================================")
print("SMART REVIEW DATASET CREATION")
print("========================================\n")

start_time = time.time()

# =========================================================
# LOAD DATASET
# =========================================================

print("[1/8] Loading review dataset...\n")

df = pl.scan_parquet(INPUT_PATH)

# =========================================================
# REMOVE SHORT / BAD REVIEWS
# =========================================================

print("[2/8] Removing low-quality reviews...\n")

df = df.with_columns(
    pl.col("text").str.len_chars().alias("review_length")
)

df = df.filter(
    pl.col("review_length") >= MIN_REVIEW_LENGTH
)

# =========================================================
# CREATE REVIEW QUALITY SCORE
# =========================================================

print("[3/8] Computing review quality scores...\n")

df = df.with_columns(

    (
        (pl.col("helpful_vote") * 2)

        +

        (
            pl.col("verified_purchase")
            .cast(pl.Int32) * 5
        )

        +

        (
            pl.col("review_length") / 100
        )

    ).alias("review_quality_score")

)

# =========================================================
# COUNT REVIEWS PER PRODUCT
# =========================================================

print("[4/8] Counting reviews per product...\n")

df = df.with_columns(

    pl.len()
    .over("parent_asin")
    .alias("product_review_count")

)

# =========================================================
# SORT REVIEWS WITHIN PRODUCTS
# =========================================================

print("[5/8] Ranking reviews within products...\n")

df = df.sort(
    by=[
        "parent_asin",
        "review_quality_score"
    ],
    descending=[False, True]
)

# =========================================================
# CREATE ROW NUMBER INSIDE EACH PRODUCT
# =========================================================

print("[6/8] Selecting top reviews...\n")

df = df.with_columns(

    pl.int_range(pl.len())
    .over("parent_asin")
    .alias("review_rank")

)

# =========================================================
# KEEP ONLY TOP 50 REVIEWS
# =========================================================

df = df.filter(

    (
        pl.col("product_review_count")
        <= MAX_REVIEWS_PER_PRODUCT
    )

    |

    (
        pl.col("review_rank")
        < MAX_REVIEWS_PER_PRODUCT
    )

)

# =========================================================
# REMOVE TEMP COLUMNS
# =========================================================

print("[7/8] Cleaning final dataset...\n")

df = df.drop([
    "review_length",
    "review_quality_score",
    "product_review_count",
    "review_rank"
])

# =========================================================
# SAVE FINAL DATASET
# =========================================================

print("[8/8] Saving smart review dataset...\n")

final_df = df.collect()

final_df.write_parquet(OUTPUT_PATH)

# =========================================================
# FINAL REPORT
# =========================================================

end_time = time.time()

print("\n========================================")
print("SMART REVIEW DATASET COMPLETE")
print("========================================\n")

print(f"Final Shape: {final_df.shape}")

print("\nSaved File:")
print(OUTPUT_PATH)

print("\nColumns:")
print(final_df.columns)

print("\nSample Data:")
print(final_df.head(5))

print(f"\nTotal Processing Time: {end_time - start_time:.2f} seconds")