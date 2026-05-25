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

INDEX_DIR = BASE_DIR / "indexes"

BM25_PATH = INDEX_DIR / "bm25_index.pkl"

CORPUS_PATH = INDEX_DIR / "tokenized_corpus.pkl"

# Create indexes folder if missing
INDEX_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# CONFIG
# =========================================================

TOP_K_DEFAULT = 250

SIMILARITY_THRESHOLD = 1.0

# =========================================================
# LOAD PRODUCT DATA
# =========================================================

print("\n========================================")
print("LOADING PRODUCT DATASET")
print("========================================\n")

products_df = pl.read_parquet(PRODUCTS_PATH)

print(f"Loaded {products_df.height:,} products")

# =========================================================
# LOAD OR BUILD BM25 INDEX
# =========================================================

if BM25_PATH.exists():

    print("\n========================================")
    print("FOUND EXISTING BM25 INDEX")
    print("LOADING CACHED FILES")
    print("========================================\n")

    start_time = time.time()

    with open(BM25_PATH, "rb") as f:
        bm25 = pickle.load(f)

    end_time = time.time()

    print(f"Index Load Time: {end_time - start_time:.2f} seconds")

else:

    print("\n========================================")
    print("NO BM25 INDEX FOUND")
    print("BUILDING BM25 INDEX")
    print("========================================\n")

    start_time = time.time()

    # -------------------------------------------------
    # PREPARE SEARCH TEXT
    # -------------------------------------------------

    product_texts = (
        products_df["combined_text"]
        .fill_null("")
        .to_list()
    )

    # -------------------------------------------------
    # TOKENIZE CORPUS
    # -------------------------------------------------

    print("\nTokenizing documents...\n")

    tokenized_corpus = [
        text.lower().split()
        for text in product_texts
    ]

    # -------------------------------------------------
    # BUILD BM25
    # -------------------------------------------------

    print("Building BM25 engine...\n")

    bm25 = BM25Okapi(tokenized_corpus)

    # -------------------------------------------------
    # SAVE BM25 INDEX
    # -------------------------------------------------

    with open(BM25_PATH, "wb") as f:
        pickle.dump(bm25, f)

    # Optional debug save
    with open(CORPUS_PATH, "wb") as f:
        pickle.dump(tokenized_corpus, f)

    end_time = time.time()

    print(f"Index Build Time: {end_time - start_time:.2f} seconds")

    print("\nBM25 Index Successfully Saved!")

# =========================================================
# SEARCH FUNCTION
# =========================================================

def search_products(query, top_k=TOP_K_DEFAULT):

    query = query.strip().lower()

    if not query:
        return []

    # -------------------------------------------------
    # TOKENIZE QUERY
    # -------------------------------------------------

    tokenized_query = query.split()

    # -------------------------------------------------
    # GET BM25 SCORES
    # -------------------------------------------------

    scores = bm25.get_scores(tokenized_query)

    # -------------------------------------------------
    # FAST TOP-K RETRIEVAL
    # -------------------------------------------------

    top_indices = np.argpartition(
        scores,
        -top_k
    )[-top_k:]

    top_indices = top_indices[
        np.argsort(scores[top_indices])[::-1]
    ]

    # -------------------------------------------------
    # BUILD RESULTS
    # -------------------------------------------------

    results = []

    for idx in top_indices:

        score = scores[idx]

        if score < SIMILARITY_THRESHOLD:
            continue

        product = products_df.row(idx, named=True)

        results.append({
            "parent_asin": product["parent_asin"],
            "title": product["title"],
            "average_rating": product["average_rating"],
            "rating_number": product["rating_number"],
            "store": product["store"],
            "score": float(score)
        })

    return results

# =========================================================
# DEMO LOOP
# =========================================================

print("\n========================================")
print("BM25 SEARCH ENGINE READY")
print("========================================\n")

while True:

    query = input("\nEnter Search Query (or 'exit'): ")

    if query.lower() == "exit":
        break

    start_search = time.time()

    results = search_products(query)

    end_search = time.time()

    print("\n========================================")
    print(f"FOUND {len(results)} RESULTS")
    print("========================================\n")

    for i, item in enumerate(results[:10], start=1):

        print(f"{i}. {item['title']}")
        print(f"   Score: {item['score']:.4f}")
        print(f"   Rating: {item['average_rating']}")
        print(f"   Reviews: {item['rating_number']}")
        print(f"   Store: {item['store']}")
        print()

    print(f"Search Time: {end_search - start_search:.4f} seconds")