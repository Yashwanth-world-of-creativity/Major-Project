import json

from recommendation_engine import (
    generate_recommendations
)

# =========================================================
# LOAD EVALUATION QUERIES
# =========================================================

with open(
    "evaluation_queries.json",
    "r",
    encoding="utf-8"
) as file:

    evaluation_queries = json.load(
        file
    )

# =========================================================
# METRICS
# =========================================================

total_queries = 0

successful_hits = 0

total_precision = 0.0

total_mrr = 0.0

# =========================================================
# EVALUATION LOOP
# =========================================================

print("\n========================================")
print("RUNNING SEARCH ENGINE EVALUATION")
print("========================================\n")

for item in evaluation_queries:

    query = item["query"]

    expected_keywords = [

        keyword.lower()

        for keyword in item[
            "expected_keywords"
        ]
    ]

    print(f"Query: {query}")

    # =====================================================
    # RUN SEARCH ENGINE
    # =====================================================

    results_df = generate_recommendations(
        query=query,
        top_k_search=2500,
        final_results=10
    )

    titles = [

        item["title"]

        for item in results_df
    ]

    # =====================================================
    # EVALUATION
    # =====================================================

    relevant_count = 0

    first_relevant_rank = None

    for rank, title in enumerate(
        titles,
        start=1
    ):

        title_lower = title.lower()

        is_relevant = any(

            keyword in title_lower

            for keyword in expected_keywords
        )

        if is_relevant:

            relevant_count += 1

            if first_relevant_rank is None:

                first_relevant_rank = rank

    # =====================================================
    # HIT@10
    # =====================================================

    hit = relevant_count > 0

    if hit:

        successful_hits += 1

    # =====================================================
    # PRECISION@10
    # =====================================================

    precision = (
        relevant_count
        /
        10
    )

    total_precision += precision

    # =====================================================
    # MRR
    # =====================================================

    if first_relevant_rank is not None:

        mrr = (
            1
            /
            first_relevant_rank
        )

    else:

        mrr = 0.0

    total_mrr += mrr

    # =====================================================
    # LOGGING
    # =====================================================

    status = "PASS" if hit else "FAIL"

    print(f"[{status}]")

    print(f"Relevant Results: {relevant_count}/10")

    print(f"Precision@10: {precision:.2f}")

    print(f"MRR: {mrr:.2f}")

    print("----------------------------------------")

    total_queries += 1

# =========================================================
# FINAL METRICS
# =========================================================

hit_at_10 = (
    successful_hits
    /
    total_queries
)

average_precision = (
    total_precision
    /
    total_queries
)

average_mrr = (
    total_mrr
    /
    total_queries
)

print("\n========================================")
print("FINAL EVALUATION RESULTS")
print("========================================\n")

print(f"Total Queries: {total_queries}")

print(f"Hit@10: {hit_at_10:.2%}")

print(f"Average Precision@10: {average_precision:.2f}")

print(f"Average MRR: {average_mrr:.2f}")

print("\n========================================")