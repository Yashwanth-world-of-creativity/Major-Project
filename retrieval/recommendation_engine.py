import polars as pl
from pathlib import Path
import time

# =========================================================
# IMPORT ENGINES
# =========================================================

from search_engine import search_products

# =========================================================
# PATH SETUP
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

SMART_PRODUCTS_PATH = (
    BASE_DIR
    / "data"
    / "testData"
    / "smallSmartProducts.parquet"
)

# =========================================================
# CONFIG
# =========================================================

TOP_K_SEARCH = 250

FINAL_RESULTS_COUNT = 10

# =========================================================
# LOAD SMART PRODUCT DATASET
# =========================================================

print("\n========================================")
print("LOADING SMART PRODUCT DATASET")
print("========================================\n")

smart_products_df = pl.read_parquet(
    SMART_PRODUCTS_PATH
)

print(
    f"Loaded {smart_products_df.height:,} smart products"
)

# =========================================================
# RECOMMENDATION FUNCTION
# =========================================================

def generate_recommendations(
    query,
    top_k_search=TOP_K_SEARCH,
    final_results=FINAL_RESULTS_COUNT
):

    """
    Main recommendation pipeline.

    Flow:
    Query
        ↓
    BM25 Search
        ↓
    Candidate Products
        ↓
    Ranking Intelligence
        ↓
    Final Recommendations
    """

    # -----------------------------------------------------
    # STEP 1 — SEARCH ENGINE
    # -----------------------------------------------------

    candidate_products = search_products(
        query=query,
        top_k=top_k_search
    )

    if not candidate_products:

        return []

    # -----------------------------------------------------
    # STEP 2 — EXTRACT PRODUCT IDS
    # -----------------------------------------------------

    candidate_ids = [

        item["parent_asin"]

        for item in candidate_products
    ]

    # -----------------------------------------------------
    # STEP 3 — FILTER SMART PRODUCTS
    # -----------------------------------------------------

    ranked_df = smart_products_df.filter(

        pl.col("parent_asin")
        .is_in(candidate_ids)

    )

    # -----------------------------------------------------
    # STEP 4 — ADD BM25 SCORES
    # -----------------------------------------------------

    bm25_map = {

        item["parent_asin"]:
        item["bm25_score"]

        for item in candidate_products
    }

    ranked_df = ranked_df.with_columns(

        pl.col("parent_asin")
        .map_elements(

            lambda x:
            bm25_map.get(x, 0.0),

            return_dtype=pl.Float64

        )
        .alias("bm25_score")

    )

    # -----------------------------------------------------
    # STEP 5 — NORMALIZE BM25
    # -----------------------------------------------------

    max_bm25 = max(
        ranked_df["bm25_score"].max(),
        1.0
    )

    ranked_df = ranked_df.with_columns(

        (
            pl.col("bm25_score")
            / max_bm25
        ).alias("normalized_bm25")

    )

    # -----------------------------------------------------
    # STEP 6 — FINAL HYBRID SCORE
    # -----------------------------------------------------

    ranked_df = ranked_df.with_columns(

        (

            # Recommendation intelligence
            (
                pl.col("final_score")
                * 0.75
            )

            +

            # Search relevance
            (
                pl.col("normalized_bm25")
                * 0.25
            )

        ).alias("hybrid_score")

    )

    # -----------------------------------------------------
    # STEP 7 — SORT FINAL RESULTS
    # -----------------------------------------------------

    ranked_df = ranked_df.sort(
        "hybrid_score",
        descending=True
    )

    # -----------------------------------------------------
    # STEP 8 — LIMIT RESULTS
    # -----------------------------------------------------

    ranked_df = ranked_df.head(
        final_results
    )

    # -----------------------------------------------------
    # STEP 9 — RETURN RESULTS
    # -----------------------------------------------------

    return ranked_df.to_dicts()

# =========================================================
# TERMINAL DEMO MODE
# =========================================================

if __name__ == "__main__":

    print("\n========================================")
    print("AI RECOMMENDATION ENGINE READY")
    print("========================================\n")

    while True:

        query = input(
            "\nEnter Product Query (or 'exit'): "
        )

        if query.lower() == "exit":

            break

        recommendation_start = time.time()

        recommendations = generate_recommendations(
            query=query
        )

        recommendation_end = time.time()

        print("\n========================================")
        print(
            f"TOP {len(recommendations)} RECOMMENDATIONS"
        )
        print("========================================\n")

        for i, item in enumerate(
            recommendations,
            start=1
        ):

            print(f"{i}. {item['title']}")

            print(
                f"   Hybrid Score: "
                f"{item['hybrid_score']:.4f}"
            )

            print(
                f"   Product Rating: "
                f"{item['average_rating']}"
            )

            print(
                f"   AI Sentiment: "
                f"{item['final_sentiment']:.4f}"
            )

            print(
                f"   Popularity: "
                f"{item['normalized_popularity']:.4f}"
            )

            print(
                f"   Helpful Votes: "
                f"{item['normalized_helpful_votes']:.4f}"
            )

            print(
                f"   Verified Ratio: "
                f"{item['verified_ratio']:.4f}"
            )

            print(
                f"   Negative Ratio: "
                f"{item['negative_ratio']:.4f}"
            )

            print(
                f"   BM25 Score: "
                f"{item['bm25_score']:.4f}"
            )

            print()

        print(
            f"Recommendation Time: "
            f"{recommendation_end - recommendation_start:.4f} seconds"
        )