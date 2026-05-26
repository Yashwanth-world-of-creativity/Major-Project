import polars as pl
from pathlib import Path
from rank_bm25 import BM25Okapi
import numpy as np
import pickle
import time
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

INDEX_DIR = (
    BASE_DIR
    / "indexes"
)

BM25_PATH = (
    INDEX_DIR
    / "bm25_index.pkl"
)

TOKENIZED_CORPUS_PATH = (
    INDEX_DIR
    / "tokenized_corpus.pkl"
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

FINAL_TOP_K = 250

FIRST_STAGE_TOP_K = 2500

SIMILARITY_THRESHOLD = 1.0

PRIMARY_TERM_COUNT = 2

FIRST_STAGE_BOOST_WEIGHT = 0.15

SECOND_STAGE_WEIGHT = 0.85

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

if BM25_PATH.exists() and TOKENIZED_CORPUS_PATH.exists():

    print("\n========================================")
    print("FOUND EXISTING BM25 INDEX")
    print("LOADING CACHED INDEX")
    print("========================================\n")

    load_start = time.time()

    with open(BM25_PATH, "rb") as f:

        bm25 = pickle.load(f)

    with open(TOKENIZED_CORPUS_PATH, "rb") as f:

        tokenized_corpus = pickle.load(f)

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

    product_texts = (
        products_df["combined_text"]
        .fill_null("")
        .to_list()
    )

    print("Tokenizing documents...\n")

    tokenized_corpus = [

        text.lower().split()

        for text in product_texts
    ]

    print("Building BM25 engine...\n")

    bm25 = BM25Okapi(
        tokenized_corpus
    )

    with open(BM25_PATH, "wb") as f:

        pickle.dump(bm25, f)

    with open(TOKENIZED_CORPUS_PATH, "wb") as f:

        pickle.dump(tokenized_corpus, f)

    build_end = time.time()

    print(
        f"Index Build Time: "
        f"{build_end - build_start:.2f} seconds"
    )

    print("\nBM25 Index Saved Successfully")

# =========================================================
# PRIMARY TERM EXTRACTION
# =========================================================

def extract_primary_terms(query_tokens):

    """
    Selects most discriminative query terms
    using BM25 IDF statistics.
    """

    token_scores = []

    for token in query_tokens:

        idf_score = bm25.idf.get(
            token,
            0
        )

        token_scores.append(

            (
                token,
                idf_score
            )
        )

    token_scores.sort(
        key=lambda x: x[1],
        reverse=True
    )

    primary_terms = [

        token

        for token, _ in
        token_scores[:PRIMARY_TERM_COUNT]
    ]

    return primary_terms

# =========================================================
# SOFT RANK BOOST
# =========================================================

def calculate_rank_boost(
    rank,
    max_rank
):

    """
    Smooth logarithmic retrieval boost.

    Top results receive soft preference
    without destroying lower-ranked products.
    """

    return 1 - (
        math.log(rank + 1)
        /
        math.log(max_rank + 1)
    )

# =========================================================
# SEARCH FUNCTION
# =========================================================

def search_products(
    query,
    top_k=FINAL_TOP_K
):

    query = query.strip().lower()

    if not query:

        return []

    # =====================================================
    # TOKENIZE QUERY
    # =====================================================

    query_tokens = query.split()

    # =====================================================
    # EXTRACT PRIMARY TERMS
    # =====================================================

    primary_terms = extract_primary_terms(
        query_tokens
    )

    # =====================================================
    # STAGE 1 RETRIEVAL
    # =====================================================

    stage1_scores = bm25.get_scores(
        primary_terms
    )

    stage1_indices = np.argpartition(
        stage1_scores,
        -FIRST_STAGE_TOP_K
    )[-FIRST_STAGE_TOP_K:]

    stage1_indices = stage1_indices[
        np.argsort(
            stage1_scores[stage1_indices]
        )[::-1]
    ]

    # =====================================================
    # CREATE STAGE-1 BOOST MAP
    # =====================================================

    stage1_boosts = {}

    for rank, idx in enumerate(
        stage1_indices,
        start=1
    ):

        boost = calculate_rank_boost(
            rank,
            FIRST_STAGE_TOP_K
        )

        stage1_boosts[idx] = boost

    # =====================================================
    # STAGE 2 FULL QUERY RERANKING
    # =====================================================

    candidate_docs = [

        tokenized_corpus[idx]

        for idx in stage1_indices
    ]

    candidate_bm25 = BM25Okapi(
        candidate_docs
    )

    stage2_scores = candidate_bm25.get_scores(
        query_tokens
    )

    # =====================================================
    # COMBINE SCORES
    # =====================================================

    combined_scores = []

    for local_idx, global_idx in enumerate(
        stage1_indices
    ):

        stage2_score = float(
            stage2_scores[local_idx]
        )

        normalized_stage2 = (
            stage2_score
            /
            (
                np.max(stage2_scores)
                + 1e-9
            )
        )

        stage1_boost = stage1_boosts[
            global_idx
        ]

        final_search_score = (

            SECOND_STAGE_WEIGHT
            *
            normalized_stage2

            +

            FIRST_STAGE_BOOST_WEIGHT
            *
            stage1_boost
        )

        combined_scores.append(

            (
                global_idx,
                final_search_score,
                stage2_score,
                stage1_boost
            )
        )

    # =====================================================
    # FINAL SORT
    # =====================================================

    combined_scores.sort(
        key=lambda x: x[1],
        reverse=True
    )

    combined_scores = combined_scores[
        :top_k
    ]

    # =====================================================
    # BUILD RESULTS
    # =====================================================

    results = []

    for rank, (
        idx,
        final_score,
        bm25_score,
        stage1_boost
    ) in enumerate(
        combined_scores,
        start=1
    ):

        if bm25_score < SIMILARITY_THRESHOLD:

            continue

        product = products_df.row(
            idx,
            named=True
        )

        results.append({

            "parent_asin":
            product["parent_asin"],

            "search_score":
            final_score,

            "bm25_score":
            bm25_score,

            "stage1_boost":
            stage1_boost,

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
# DEMO MODE
# =========================================================

if __name__ == "__main__":

    print("\n========================================")
    print("TWO-STAGE SEARCH ENGINE READY")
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
                f"   Search Score: "
                f"{item['search_score']:.4f}"
            )

            print(
                f"   BM25 Score: "
                f"{item['bm25_score']:.4f}"
            )

            print(
                f"   Stage1 Boost: "
                f"{item['stage1_boost']:.4f}"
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