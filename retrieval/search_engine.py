import polars as pl
from pathlib import Path
from rank_bm25 import BM25Okapi
import numpy as np
import pickle
import time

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

INDEX_DIR = (
    BASE_DIR
    / "indexes"
)

BM25_PATH = (
    INDEX_DIR
    / "bm25_index.pkl"
)

# =========================================================
# CREATE INDEX DIRECTORY
# =========================================================

INDEX_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# =========================================================
# CONFIG
# =========================================================

TOP_K_DEFAULT = 250

SIMILARITY_THRESHOLD = 1.0

# =========================================================
# LOAD PRODUCT DATASET
# =========================================================

print("\n========================================")
print("LOADING PRODUCT DATASET")
print("========================================\n")

products_df = pl.read_parquet(
    PRODUCTS_PATH
)

print(
    f"Loaded {products_df.height:,} products"
)

# =========================================================
# LOAD OR BUILD BM25 INDEX
# =========================================================

if BM25_PATH.exists():

    print("\n========================================")
    print("FOUND EXISTING BM25 INDEX")
    print("LOADING CACHED INDEX")
    print("========================================\n")

    load_start = time.time()

    with open(BM25_PATH, "rb") as f:

        bm25 = pickle.load(f)

    load_end = time.time()

    print(
        f"Index Load Time: "
        f"{load_end - load_start:.2f} seconds"
    )

else:

    print("\n========================================")
    print("NO BM25 INDEX FOUND")
    print("BUILDING BM25 INDEX")
    print("========================================\n")

    build_start = time.time()

    # -----------------------------------------------------
    # PREPARE SEARCH TEXT
    # -----------------------------------------------------

    product_texts = (
        products_df["combined_text"]
        .fill_null("")
        .to_list()
    )

    # -----------------------------------------------------
    # TOKENIZE DOCUMENTS
    # -----------------------------------------------------

    print("Tokenizing documents...\n")

    tokenized_corpus = [

        text.lower().split()

        for text in product_texts
    ]

    # -----------------------------------------------------
    # BUILD BM25 INDEX
    # -----------------------------------------------------

    print("Building BM25 engine...\n")

    bm25 = BM25Okapi(
        tokenized_corpus
    )

    # -----------------------------------------------------
    # SAVE INDEX
    # -----------------------------------------------------

    with open(BM25_PATH, "wb") as f:

        pickle.dump(bm25, f)

    build_end = time.time()

    print(
        f"Index Build Time: "
        f"{build_end - build_start:.2f} seconds"
    )

    print("\nBM25 Index Saved Successfully")

# =========================================================
# SEARCH FUNCTION
# =========================================================

def search_products(
    query,
    top_k=TOP_K_DEFAULT
):

    """
    Returns candidate products for ranking engine.

    Output:
    [
        {
            "parent_asin": "...",
            "bm25_score": ...
        }
    ]
    """

    query = query.strip().lower()

    if not query:

        return []

    # -----------------------------------------------------
    # TOKENIZE QUERY
    # -----------------------------------------------------

    tokenized_query = query.split()

    # -----------------------------------------------------
    # GET BM25 SCORES
    # -----------------------------------------------------

    scores = bm25.get_scores(
        tokenized_query
    )

    # -----------------------------------------------------
    # FAST TOP-K RETRIEVAL
    # -----------------------------------------------------

    top_indices = np.argpartition(
        scores,
        -top_k
    )[-top_k:]

    top_indices = top_indices[
        np.argsort(
            scores[top_indices]
        )[::-1]
    ]

    # -----------------------------------------------------
    # BUILD CANDIDATE RESULTS
    # -----------------------------------------------------

    results = []

    for idx in top_indices:

        bm25_score = float(
            scores[idx]
        )

        if bm25_score < SIMILARITY_THRESHOLD:

            continue

        product = products_df.row(
            idx,
            named=True
        )

        results.append({

            # Core identity
            "parent_asin":
            product["parent_asin"],

            # Search metadata
            "bm25_score":
            bm25_score,

            # Product metadata
            "title":
            product["title"],

            "store":
            product["store"],

            "average_rating":
            product["average_rating"],

            "rating_number":
            product["rating_number"]
        })

    return results

# =========================================================
# OPTIONAL DEMO MODE
# =========================================================

if __name__ == "__main__":

    print("\n========================================")
    print("BM25 SEARCH ENGINE READY")
    print("========================================\n")

    while True:

        query = input(
            "\nEnter Search Query (or 'exit'): "
        )

        if query.lower() == "exit":

            break

        search_start = time.time()

        results = search_products(query)

        search_end = time.time()

        print("\n========================================")
        print(
            f"FOUND {len(results)} PRODUCTS"
        )
        print("========================================\n")

        for i, item in enumerate(
            results[:10],
            start=1
        ):

            print(f"{i}. {item['title']}")

            print(
                f"   BM25 Score: "
                f"{item['bm25_score']:.4f}"
            )

            print(
                f"   Rating: "
                f"{item['average_rating']}"
            )

            print(
                f"   Reviews: "
                f"{item['rating_number']}"
            )

            print(
                f"   Store: "
                f"{item['store']}"
            )

            print()

        print(
            f"Search Time: "
            f"{search_end - search_start:.4f} seconds"
        )