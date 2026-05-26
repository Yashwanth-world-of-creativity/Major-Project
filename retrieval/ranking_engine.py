import polars as pl
from pathlib import Path
import numpy as np
import math

# =========================================================
# PATH SETUP
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PRODUCTS_PATH = (
    BASE_DIR
    / "data"
    / "testData"
    / "smallProducts.parquet"
)

REVIEWS_PATH = (
    BASE_DIR
    / "data"
    / "testData"
    / "smallSmartReviews.parquet"
)

# =========================================================
# RANKING CONFIG
# =========================================================

WEIGHTS = {

    "rating": 0.40,

    "sentiment": 0.35,

    "popularity": 0.10,

    "helpful_votes": 0.10,

    "verified_ratio": 0.05
}

NEGATIVE_PENALTY_WEIGHT = 0.05

# =========================================================
# SENTIMENT MAPPING
# =========================================================

SENTIMENT_MAP = {

    "1 star": 0.0,

    "2 stars": 0.25,

    "3 stars": 0.50,

    "4 stars": 0.75,

    "5 stars": 1.0
}

# =========================================================
# LOAD DATASETS
# =========================================================

print("\n========================================")
print("LOADING DATASETS")
print("========================================\n")

products_df = pl.read_parquet(PRODUCTS_PATH)

reviews_df = pl.read_parquet(REVIEWS_PATH)

print(f"Products Loaded: {products_df.height:,}")

print(f"Reviews Loaded: {reviews_df.height:,}")

# =========================================================
# CONVERT SENTIMENT LABELS TO NUMERIC
# =========================================================

print("\n========================================")
print("PROCESSING SENTIMENT VALUES")
print("========================================\n")

reviews_df = reviews_df.with_columns(

    pl.col("review_sentiment")
    .replace(SENTIMENT_MAP)
    .cast(pl.Float64)
    .alias("sentiment_numeric")

)

# =========================================================
# CREATE REVIEW FEATURES
# =========================================================

print("\n========================================")
print("CREATING REVIEW FEATURES")
print("========================================\n")

reviews_df = reviews_df.with_columns([

    # Weighted sentiment
    (
        pl.col("sentiment_numeric")
        * pl.col("sentiment_confidence")
    ).alias("weighted_sentiment"),

    # Negative review flag
    (
        pl.col("sentiment_numeric") <= 0.25
    ).cast(pl.Int8)
    .alias("is_negative"),

    # Verified purchase numeric
    (
        pl.col("verified_purchase")
        .cast(pl.Int8)
    ).alias("verified_numeric")
])

# =========================================================
# AGGREGATE PRODUCT FEATURES
# =========================================================

print("\n========================================")
print("AGGREGATING PRODUCT FEATURES")
print("========================================\n")

aggregated_df = reviews_df.group_by(
    "parent_asin"
).agg([

    # Total reviews
    pl.len().alias("review_count"),

    # Total helpful votes
    pl.col("helpful_vote")
    .sum()
    .alias("total_helpful_votes"),

    # Verified purchase ratio
    pl.col("verified_numeric")
    .mean()
    .alias("verified_ratio"),

    # Negative review ratio
    pl.col("is_negative")
    .mean()
    .alias("negative_ratio"),

    # Weighted sentiment numerator
    pl.col("weighted_sentiment")
    .sum()
    .alias("weighted_sentiment_sum"),

    # Confidence denominator
    pl.col("sentiment_confidence")
    .sum()
    .alias("confidence_sum")

])

# =========================================================
# FINAL WEIGHTED SENTIMENT
# =========================================================

print("\n========================================")
print("CALCULATING FINAL SENTIMENT")
print("========================================\n")

aggregated_df = aggregated_df.with_columns(

    (
        pl.col("weighted_sentiment_sum")
        / pl.col("confidence_sum")
    ).alias("final_sentiment")

)

# =========================================================
# MERGE PRODUCT DATA
# =========================================================

print("\n========================================")
print("MERGING PRODUCT DATA")
print("========================================\n")

products_df = products_df.join(
    aggregated_df,
    on="parent_asin",
    how="left"
)

# =========================================================
# NORMALIZE RATING
# =========================================================

print("\n========================================")
print("NORMALIZING FEATURES")
print("========================================\n")

products_df = products_df.with_columns(

    (
        (pl.col("average_rating") - 1.0)
        / 4.0
    ).clip(0, 1)
    .alias("normalized_rating")

)

# =========================================================
# LOG NORMALIZATION
# =========================================================

max_review_count = max(
    products_df["review_count"]
    .fill_null(1)
    .max(),
    1
)

max_helpful_votes = max(
    products_df["total_helpful_votes"]
    .fill_null(1)
    .max(),
    1
)

products_df = products_df.with_columns([

    # Popularity normalization
    (
        (
            pl.col("review_count")
            .fill_null(0)
            .map_elements(
                lambda x:
                math.log1p(x)
                / math.log1p(max_review_count),

                return_dtype=pl.Float64
            )
        )
    ).alias("normalized_popularity"),

    # Helpful vote normalization
    (
        (
            pl.col("total_helpful_votes")
            .fill_null(0)
            .map_elements(
                lambda x:
                math.log1p(x)
                / math.log1p(max_helpful_votes),

                return_dtype=pl.Float64
            )
        )
    ).alias("normalized_helpful_votes")

])

# =========================================================
# FILL NULLS
# =========================================================

products_df = products_df.with_columns([

    pl.col("final_sentiment")
    .fill_null(0.5),

    pl.col("verified_ratio")
    .fill_null(0.0),

    pl.col("negative_ratio")
    .fill_null(0.0),

    pl.col("normalized_popularity")
    .fill_null(0.0),

    pl.col("normalized_helpful_votes")
    .fill_null(0.0)
])

# =========================================================
# FINAL RANKING SCORE
# =========================================================

print("\n========================================")
print("CALCULATING FINAL RANKING SCORE")
print("========================================\n")

products_df = products_df.with_columns(

    (

        # Rating contribution
        (
            pl.col("normalized_rating")
            * WEIGHTS["rating"]
        )

        +

        # Sentiment contribution
        (
            pl.col("final_sentiment")
            * WEIGHTS["sentiment"]
        )

        +

        # Popularity contribution
        (
            pl.col("normalized_popularity")
            * WEIGHTS["popularity"]
        )

        +

        # Helpful votes contribution
        (
            pl.col("normalized_helpful_votes")
            * WEIGHTS["helpful_votes"]
        )

        +

        # Verified purchase contribution
        (
            pl.col("verified_ratio")
            * WEIGHTS["verified_ratio"]
        )

        -

        # Negative review penalty
        (
            pl.col("negative_ratio")
            * NEGATIVE_PENALTY_WEIGHT
        )

    ).alias("final_score")

)

# =========================================================
# SORT PRODUCTS
# =========================================================

products_df = products_df.sort(
    "final_score",
    descending=True
)

# =========================================================
# DISPLAY TOP PRODUCTS
# =========================================================

print("\n========================================")
print("TOP RANKED PRODUCTS")
print("========================================\n")

top_products = products_df.select([

    "title",

    "average_rating",

    "final_sentiment",

    "normalized_popularity",

    "normalized_helpful_votes",

    "verified_ratio",

    "negative_ratio",

    "final_score"

]).head(10)

print(top_products)

# =========================================================
# OPTIONAL SAVE
# =========================================================

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "testData"
    / "smallSmartProducts.parquet"
)

products_df.write_parquet(OUTPUT_PATH)

print("\n========================================")
print("SMART PRODUCT DATASET SAVED")
print("========================================\n")

print(OUTPUT_PATH)