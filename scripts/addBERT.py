import polars as pl
from pathlib import Path
from transformers import pipeline
import torch
import time
import math
import shutil

# =========================================================
# TIMER START
# =========================================================

total_start_time = time.time()

# =========================================================
# CONFIG
# =========================================================

CHUNK_SIZE = 5000

BATCH_SIZE = 16

MAX_LENGTH = 256

MODEL_NAME = "LiYuan/amazon-review-sentiment-analysis"

# =========================================================
# PATH SETUP
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "data"
    / "testData"
    / "smallDumbReviews2.parquet"
)

CHUNK_OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "testData"
    / "sentiment_chunks"
)

FINAL_OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "testData"
    / "smallSmartReviews.parquet"
)

# =========================================================
# CLEAN OLD CHUNKS
# =========================================================

if CHUNK_OUTPUT_DIR.exists():

    print("\n========================================")
    print("REMOVING OLD SENTIMENT CHUNKS")
    print("========================================\n")

    shutil.rmtree(CHUNK_OUTPUT_DIR)

# Create fresh folder
CHUNK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# DEVICE DETECTION
# =========================================================

print("\n========================================")
print("DEVICE DETECTION")
print("========================================\n")

if torch.cuda.is_available():

    device = 0

    gpu_name = torch.cuda.get_device_name(0)

    print(f"GPU Detected: {gpu_name}")

else:

    device = -1

    print("No GPU detected")
    print("Using CPU")

# =========================================================
# LOAD DATASET
# =========================================================

print("\n========================================")
print("LOADING AMAZON REVIEW DATASET")
print("========================================\n")

reviews_df = pl.read_parquet(INPUT_PATH)

total_reviews = reviews_df.height

print(f"Total Reviews Loaded: {total_reviews:,}")

# =========================================================
# LOAD AMAZON SENTIMENT MODEL
# =========================================================

print("\n========================================")
print("LOADING AMAZON REVIEW SENTIMENT MODEL")
print("========================================\n")

print(f"Model Name: {MODEL_NAME}")

model_load_start = time.time()

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model=MODEL_NAME,
    device=device
)

model_load_end = time.time()

print("\nModel Loaded Successfully")

print(
    f"Model Load Time: "
    f"{model_load_end - model_load_start:.2f} seconds"
)

# =========================================================
# VERIFY CUDA DEVICE
# =========================================================

print("\n========================================")
print("VERIFYING MODEL DEVICE")
print("========================================\n")

print(
    f"Model Running On: "
    f"{next(sentiment_pipeline.model.parameters()).device}"
)

# =========================================================
# CALCULATE CHUNKS
# =========================================================

total_chunks = math.ceil(total_reviews / CHUNK_SIZE)

print("\n========================================")
print("PROCESSING CONFIGURATION")
print("========================================\n")

print(f"Chunk Size: {CHUNK_SIZE:,}")

print(f"Batch Size: {BATCH_SIZE}")

print(f"Max Length: {MAX_LENGTH}")

print(f"Total Chunks: {total_chunks}")

print(f"Model: {MODEL_NAME}")

# =========================================================
# PROCESS CHUNKS
# =========================================================

all_chunk_paths = []

for chunk_number in range(total_chunks):

    chunk_start_time = time.time()

    print("\n========================================")
    print(f"PROCESSING CHUNK {chunk_number + 1}/{total_chunks}")
    print("========================================\n")

    # -----------------------------------------------------
    # SLICE CHUNK
    # -----------------------------------------------------

    start_idx = chunk_number * CHUNK_SIZE

    end_idx = min(
        start_idx + CHUNK_SIZE,
        total_reviews
    )

    chunk_df = reviews_df.slice(
        start_idx,
        end_idx - start_idx
    )

    print(f"Rows: {start_idx:,} -> {end_idx:,}")

    # -----------------------------------------------------
    # EXTRACT REVIEW TEXT
    # -----------------------------------------------------

    review_texts = (
        chunk_df["combined_review"]
        .fill_null("")
        .to_list()
    )

    # -----------------------------------------------------
    # RUN AMAZON SENTIMENT INFERENCE
    # -----------------------------------------------------

    print("\nRunning Amazon Review Sentiment Inference...\n")

    inference_start = time.time()

    predictions = sentiment_pipeline(
        review_texts,
        batch_size=BATCH_SIZE,
        truncation=True,
        max_length=MAX_LENGTH
    )

    inference_end = time.time()

    print(
        f"Inference Completed "
        f"in {inference_end - inference_start:.2f} seconds"
    )

    # -----------------------------------------------------
    # EXTRACT RESULTS
    # -----------------------------------------------------

    review_sentiments = [
        pred["label"]
        for pred in predictions
    ]

    sentiment_confidence = [
        float(pred["score"])
        for pred in predictions
    ]

    # -----------------------------------------------------
    # ADD SENTIMENT COLUMNS
    # -----------------------------------------------------

    chunk_df = chunk_df.with_columns([

        pl.Series(
            "review_sentiment",
            review_sentiments
        ),

        pl.Series(
            "sentiment_confidence",
            sentiment_confidence
        )

    ])

    # -----------------------------------------------------
    # SAVE CHUNK
    # -----------------------------------------------------

    chunk_output_path = (
        CHUNK_OUTPUT_DIR
        / f"chunk_{chunk_number + 1}.parquet"
    )

    chunk_df.write_parquet(chunk_output_path)

    all_chunk_paths.append(chunk_output_path)

    chunk_end_time = time.time()

    # -----------------------------------------------------
    # PROGRESS TRACKING
    # -----------------------------------------------------

    completed_reviews = end_idx

    progress_percent = (
        completed_reviews / total_reviews
    ) * 100

    elapsed_time = (
        chunk_end_time - total_start_time
    )

    reviews_per_second = (
        completed_reviews / elapsed_time
    )

    remaining_reviews = (
        total_reviews - completed_reviews
    )

    estimated_remaining_time = (
        remaining_reviews / reviews_per_second
    )

    print("\nChunk Saved Successfully")

    print(f"\nProgress: {progress_percent:.2f}%")

    print(
        f"Processed Reviews: "
        f"{completed_reviews:,}/{total_reviews:,}"
    )

    print(
        f"Processing Speed: "
        f"{reviews_per_second:.2f} reviews/sec"
    )

    print(
        f"Estimated Remaining Time: "
        f"{estimated_remaining_time / 60:.2f} minutes"
    )

    print(
        f"Chunk Time: "
        f"{chunk_end_time - chunk_start_time:.2f} seconds"
    )

# =========================================================
# MERGE ALL CHUNKS
# =========================================================

print("\n========================================")
print("MERGING SENTIMENT CHUNKS")
print("========================================\n")

merge_start = time.time()

chunk_dfs = [
    pl.read_parquet(path)
    for path in all_chunk_paths
]

final_df = pl.concat(chunk_dfs)

final_df.write_parquet(FINAL_OUTPUT_PATH)

merge_end = time.time()

print(
    f"Merging Completed "
    f"in {merge_end - merge_start:.2f} seconds"
)

# =========================================================
# FINAL REPORT
# =========================================================

total_end_time = time.time()

print("\n========================================")
print("AMAZON SENTIMENT DATASET COMPLETE")
print("========================================\n")

print(f"Final Shape: {final_df.shape}")

print("\nOutput File:")

print(FINAL_OUTPUT_PATH)

print("\nNew Columns Added:")

print("- review_sentiment")
print("- sentiment_confidence")

print("\nSample Data:")

print(
    final_df.select([
        "combined_review",
        "review_sentiment",
        "sentiment_confidence"
    ]).head(5)
)

print(
    f"\nTotal Processing Time: "
    f"{total_end_time - total_start_time:.2f} seconds"
)