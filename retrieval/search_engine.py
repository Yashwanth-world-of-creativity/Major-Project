import polars as pl
from pathlib import Path
from rank_bm25 import BM25Okapi
import numpy as np
import pickle
import time
import math
import re

from rapidfuzz import process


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
# GLOBAL SEARCH CONFIG
# =========================================================

FINAL_TOP_K = 250

SIMILARITY_THRESHOLD = 1.0

# =========================================================
# QUERY UNDERSTANDING CONFIG
# =========================================================

IDF_WEIGHT = 1.0

POSITION_DECAY_FACTOR = 0.15

IDF_INFLUENCE = 0.4

POSITION_INFLUENCE = 0.6

# =========================================================
# PRIMARY TERM CONFIG
# =========================================================

ENABLE_DYNAMIC_PRIMARY_TERMS = True

SMALL_QUERY_PRIMARY_COUNT = 1

MEDIUM_QUERY_PRIMARY_COUNT = 2

LARGE_QUERY_PRIMARY_COUNT = 3

# =========================================================
# STAGE 1 RETRIEVAL CONFIG
# =========================================================

FIRST_STAGE_TOP_K = 2500

# =========================================================
# STAGE 1 BOOST CONFIG
# =========================================================

FIRST_STAGE_BOOST_WEIGHT = 0.20

# =========================================================
# STAGE 2 RETRIEVAL CONFIG
# =========================================================

SECOND_STAGE_WEIGHT = 0.55

# =========================================================
# PROXIMITY CONFIG
# =========================================================

PROXIMITY_WEIGHT = 0.25

BIGRAM_WEIGHT = 1.0

TRIGRAM_WEIGHT = 2.0

TOKEN_GAP_WEIGHT = 1.0

MAX_TOKEN_GAP = 2

# =========================================================
# FUZZY MATCH CONFIG
# =========================================================

FUZZY_MATCH_THRESHOLD = 90

# =========================================================
# TEXT NORMALIZATION
# =========================================================

def normalize_text(text):

    text = text.lower()

    text = re.sub(
        r'[^a-z0-9\s]',
        '',
        text
    )

    return text

# =========================================================
# DYNAMIC PRIMARY TERM COUNT
# =========================================================

def get_primary_term_count(total_tokens):

    if not ENABLE_DYNAMIC_PRIMARY_TERMS:

        return MEDIUM_QUERY_PRIMARY_COUNT

    if total_tokens <= 2:

        return SMALL_QUERY_PRIMARY_COUNT

    elif total_tokens <= 5:

        return MEDIUM_QUERY_PRIMARY_COUNT

    return LARGE_QUERY_PRIMARY_COUNT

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

        normalize_text(text).split()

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
# BUILD VOCABULARY
# =========================================================

vocabulary = set()

for doc in tokenized_corpus:

    vocabulary.update(doc)

print(
    f"\nVocabulary Size: "
    f"{len(vocabulary):,}"
)

# =========================================================
# TOKEN RESOLUTION
# =========================================================

def resolve_token(token):

    if token in vocabulary:

        return token

    match = process.extractOne(
        token,
        vocabulary
    )

    if match:

        matched_token = match[0]

        similarity = match[1]

        if similarity >= FUZZY_MATCH_THRESHOLD:

            print(
                f"\n[FUZZY MATCH]"
                f" {token}"
                f" → {matched_token}"
                f" ({similarity:.2f})"
            )

            return matched_token

    return token

# =========================================================
# PRIMARY TERM EXTRACTION
# =========================================================

def extract_primary_terms(query_tokens):

    token_scores = []

    total_tokens = len(query_tokens)

    primary_term_count = get_primary_term_count(
        total_tokens
    )

    for position, token in enumerate(query_tokens):

        # =================================================
        # IDF SIGNAL
        # =================================================

        raw_idf = bm25.idf.get(
            token,
            0
        )

        max_idf = max(
            bm25.idf.values()
        )

        normalized_idf = (
            raw_idf
            /
            (max_idf + 1e-9)
        )

        position_weight = (

            1

            /

            (
                1
                +
                (
                    POSITION_DECAY_FACTOR
                    *
                    position
                )
            )
        )

        primary_score = (

            normalized_idf
            *
            IDF_INFLUENCE

            +

            position_weight
            *
            POSITION_INFLUENCE
        )

        token_scores.append(

            (
                token,
                primary_score,
                normalized_idf,
                position_weight
            )
        )

    token_scores.sort(
        key=lambda x: x[1],
        reverse=True
    )

    print("\n========================================")
    print("PRIMARY TERM ANALYSIS")
    print("========================================\n")

    for token, score, idf, pos_weight in token_scores:

        print(
            f"{token}"
            f" | IDF={idf:.4f}"
            f" | PositionWeight={pos_weight:.4f}"
            f" | FinalScore={score:.4f}"
        )

    primary_terms = [

        token

        for token, _, _, _
        in token_scores[:primary_term_count]
    ]

    return primary_terms

# =========================================================
# SOFT RANK BOOST
# =========================================================

def calculate_rank_boost(
    rank,
    max_rank
):

    return 1 - (

        math.log(rank + 1)

        /

        math.log(max_rank + 1)
    )

# =========================================================
# QUERY TOKEN DENSITY PENALTY
# =========================================================

def calculate_density_penalty(
    query_tokens,
    document_tokens
):

    total_matches = 0

    unique_matches = 0

    for token in query_tokens:

        count = document_tokens.count(token)

        if count > 0:

            unique_matches += 1

            total_matches += count

    if unique_matches == 0:

        return 1.0

    density_ratio = (

        total_matches
        /
        unique_matches
    )

    # =====================================================
    # HEALTHY DENSITY
    # =====================================================

    if density_ratio <= 2:

        return 1.0

    # =====================================================
    # DYNAMIC EXPONENTIAL PENALTY
    # =====================================================

    excess_density = (
        density_ratio
        -
        2
    )

    penalty = math.exp(

        -0.35
        *
        (
            excess_density
            **
            2
        )
    )

    return penalty

# =========================================================
# NGRAM GENERATION
# =========================================================

def generate_ngrams(
    tokens,
    n
):

    return [

        " ".join(tokens[i:i+n])

        for i in range(
            len(tokens) - n + 1
        )
    ]

# =========================================================
# PROXIMITY SCORING
# =========================================================

def calculate_proximity_score(
    query_tokens,
    document_tokens
):

    document_text = " ".join(
        document_tokens
    )

    score = 0.0

    # =====================================================
    # BIGRAMS
    # =====================================================

    bigrams = generate_ngrams(
        query_tokens,
        2
    )

    for phrase in bigrams:

        if phrase in document_text:

            score += BIGRAM_WEIGHT

    # =====================================================
    # TRIGRAMS
    # =====================================================

    if len(query_tokens) >= 3:

        trigrams = generate_ngrams(
            query_tokens,
            3
        )

        for phrase in trigrams:

            if phrase in document_text:

                score += TRIGRAM_WEIGHT

    # =====================================================
    # TOKEN GAP PROXIMITY
    # =====================================================

    token_positions = []

    for token in query_tokens:

        positions = [

            idx

            for idx, word in enumerate(
                document_tokens
            )

            if word == token
        ]

        if positions:

            token_positions.append(
                positions[0]
            )

    if len(token_positions) >= 2:

        for i in range(
            len(token_positions) - 1
        ):

            gap = abs(

                token_positions[i+1]
                -
                token_positions[i]
            )

            if gap <= MAX_TOKEN_GAP:

                score += TOKEN_GAP_WEIGHT

    return score

# =========================================================
# SEARCH FUNCTION
# =========================================================

def search_products(
    query,
    top_k=FINAL_TOP_K
):

    query = query.strip()

    if not query:

        return []

    normalized_query = normalize_text(
        query
    )

    raw_query_tokens = normalized_query.split()

    query_tokens = [

        resolve_token(token)

        for token in raw_query_tokens
    ]

    primary_terms = extract_primary_terms(
        query_tokens
    )

    print("\nResolved Query Tokens:")
    print(query_tokens)

    print("\nPrimary Terms:")
    print(primary_terms)

    secondary_terms = [

        token

        for token in query_tokens

        if token not in primary_terms
    ]

    print("\nSecondary Terms:")
    print(secondary_terms)

    # =====================================================
    # STAGE 1 RETRIEVAL
    # =====================================================

    raw_stage1_scores = bm25.get_scores(
        primary_terms
    )

    stage1_scores = np.zeros_like(
        raw_stage1_scores
    )

    for idx, score in enumerate(
        raw_stage1_scores
    ):

        document_tokens = tokenized_corpus[idx]

        density_penalty = calculate_density_penalty(
            primary_terms,
            document_tokens
        )

        adjusted_score = (
            score
            *
            density_penalty
        )

        stage1_scores[idx] = adjusted_score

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
    # STAGE 1 BOOSTS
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
    # STAGE 2 RETRIEVAL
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

    max_stage2 = np.max(
        stage2_scores
    ) + 1e-9

    # =====================================================
    # FINAL SEARCH FUSION
    # =====================================================

    combined_scores = []

    for local_idx, global_idx in enumerate(
        stage1_indices
    ):

        document_tokens = candidate_docs[
            local_idx
        ]

        bm25_score = float(
            stage2_scores[local_idx]
        )

        normalized_bm25 = (
            bm25_score
            /
            max_stage2
        )

        stage1_boost = stage1_boosts[
            global_idx
        ]

        proximity_score = calculate_proximity_score(
            query_tokens,
            document_tokens
        )

        normalized_proximity = (

            proximity_score

            /

            (
                len(query_tokens)
                + 1e-9
            )
        )

        final_search_score = (

            SECOND_STAGE_WEIGHT
            *
            normalized_bm25

            +

            FIRST_STAGE_BOOST_WEIGHT
            *
            stage1_boost

            +

            PROXIMITY_WEIGHT
            *
            normalized_proximity
        )

        combined_scores.append(

            (
                global_idx,
                final_search_score,
                bm25_score,
                stage1_boost,
                normalized_proximity
            )
        )

    combined_scores.sort(
        key=lambda x: x[1],
        reverse=True
    )

    combined_scores = combined_scores[
        :top_k
    ]

    results = []

    for rank, (
        idx,
        final_score,
        bm25_score,
        stage1_boost,
        proximity_score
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

            "proximity_score":
            proximity_score,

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
    print("ADVANCED TWO-STAGE SEARCH ENGINE READY")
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
                f"   Final Score: "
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
                f"   Proximity Score: "
                f"{item['proximity_score']:.4f}"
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