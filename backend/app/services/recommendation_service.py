import sys
import re
import urllib.parse
from pathlib import Path

# Add retrieval directory to Python path dynamically
CURRENT_FILE = Path(__file__).resolve()
REIMAGINE_DIR = CURRENT_FILE.parent.parent.parent.parent
RETRIEVAL_DIR = REIMAGINE_DIR / "retrieval"

if str(RETRIEVAL_DIR) not in sys.path:
    sys.path.insert(0, str(RETRIEVAL_DIR))
if str(REIMAGINE_DIR) not in sys.path:
    sys.path.insert(0, str(REIMAGINE_DIR))

from recommendation_engine import generate_recommendations

# Electronics Gadgets Keywords for strict domain filtering
ELECTRONICS_KEYWORDS = [
    'headphone', 'earbud', 'earphone', 'headset', 'bluetooth', 'wireless',
    'speaker', 'laptop', 'computer', 'macbook', 'pc', 'monitor', 'tv',
    'television', 'watch', 'smartwatch', 'camera', 'phone', 'smartphone',
    'mobile', 'charger', 'battery', 'cable', 'adapter', 'usb', 'audio',
    'soundbar', 'cooler', 'processor', 'ram', 'ssd', 'hard drive', 'keyboard',
    'mouse', 'router', 'wifi', 'gadget', 'electronics', 'amplifier',
    'intercom', 'radio', 'docking', 'power bank', 'display', 'micro', 'led'
]

GENERIC_PAGE_TITLES = [
    "online shopping", "flipkart", "amazon", "india", "mobile, cameras",
    "shopping online", "buy online", "electronics", "store"
]


def clean_search_term(title: str) -> str:
    """Extracts a clean, 4-7 word product name for live site search queries."""
    clean = re.sub(r'[^a-zA-Z0-9\s]', ' ', title)
    words = clean.split()
    # Keep brand and key words up to 6 words
    return " ".join(words[:6])


def generate_live_site_url(product_title: str, asin: str, current_url: str = "") -> str:
    """
    Generates a live shopping search URL targeted at the user's active site
    (Flipkart, Amazon India, Amazon US, or Google Shopping fallback).
    """
    search_term = clean_search_term(product_title)
    encoded_term = urllib.parse.quote(search_term)
    url_lower = (current_url or "").lower()

    if "flipkart.com" in url_lower:
        return f"https://www.flipkart.com/search?q={encoded_term}"
    elif "amazon.in" in url_lower:
        return f"https://www.amazon.in/s?k={encoded_term}"
    elif "amazon.com" in url_lower:
        return f"https://www.amazon.com/s?k={encoded_term}"
    elif "google." in url_lower:
        return f"https://www.google.com/search?tbm=shop&q={encoded_term}"
    else:
        # Smart fallback: If on e-commerce, search directly; otherwise default to Google Shopping live search
        return f"https://www.google.com/search?tbm=shop&q={encoded_term}"


def is_electronic_gadget(title: str, text: str = "") -> bool:
    """Checks if a product belongs to the Electronic Gadget domain."""
    combined = (title + " " + text).lower()
    return any(kw in combined for kw in ELECTRONICS_KEYWORDS)


class RecommendationService:
    def __init__(self):
        self.is_loaded = False
        self.load_model()

    def load_model(self):
        """
        Loads underlying datasets and indexes.
        """
        self.is_loaded = True
        print("[RecommendationService] Electronics Recommendation Engine loaded successfully.")

    def recommend(
        self,
        query: str = "",
        page_context: dict = None,
        user_context: dict = None,
        top_k: int = 5
    ) -> list:
        """
        Generates structured electronic gadget recommendations based on query or webpage context.
        """
        page_context = page_context or {}
        user_context = user_context or {}
        current_url = page_context.get("url", "")

        # 1. Determine effective query string
        raw_query = (query or "").strip()

        if not raw_query and page_context:
            product = page_context.get("product") or {}
            raw_query = (
                product.get("name")
                or page_context.get("title")
                or page_context.get("text", "")[:120]
            ).strip()

        # Clean generic site titles (e.g. "Online Shopping India Mobile, Cameras...")
        query_lower = raw_query.lower()
        if not raw_query or any(gen in query_lower for gen in ["flipkart.com", "amazon.in", "online shopping india"]):
            effective_query = "wireless bluetooth electronics gadgets"
        else:
            effective_query = raw_query

        # 2. Call ML recommendation pipeline (fetch more candidates to filter for electronics)
        raw_results = generate_recommendations(
            query=effective_query,
            final_results=top_k * 4
        )

        # 3. Filter for Electronic Gadgets
        electronic_results = [
            item for item in raw_results
            if is_electronic_gadget(item.get("title", ""), item.get("combined_text", ""))
        ]

        # If filtering produced too few items, fallback to raw results
        final_candidates = electronic_results if len(electronic_results) >= top_k else raw_results
        final_candidates = final_candidates[:top_k]

        # 4. Format and enrich results with live site URLs and explainable signals
        formatted_recommendations = []

        for item in final_candidates:
            hybrid_score = float(item.get("hybrid_score", 0.0))
            match_percentage = min(98, max(65, int(hybrid_score * 100)))

            rating = float(item.get("average_rating", 0.0))
            sentiment = float(item.get("final_sentiment", 0.5))
            store = item.get("store", "") or "Electronics Store"
            asin = item.get("parent_asin", "")
            title = item.get("title", "Electronic Gadget Recommendation")

            # Generate natural language rationale
            reason_parts = []
            if match_percentage >= 85:
                reason_parts.append("High semantic electronics match")
            elif match_percentage >= 70:
                reason_parts.append("Relevant gadget match")
            else:
                reason_parts.append("Top electronic recommendation")

            if sentiment >= 0.7:
                reason_parts.append("positive customer review sentiment")
            if rating >= 4.0:
                reason_parts.append(f"top rating ({rating:.1f}★)")

            reason = " & ".join(reason_parts).capitalize() + "."

            # Generate Site-Aware Live Search URL
            live_url = generate_live_site_url(
                product_title=title,
                asin=asin,
                current_url=current_url
            )

            formatted_recommendations.append({
                "product_id": asin,
                "title": title,
                "score": round(hybrid_score, 4),
                "match_percentage": match_percentage,
                "rating": round(rating, 1),
                "sentiment_score": round(sentiment, 2),
                "store": store,
                "price": item.get("price"),
                "reason": reason,
                "url": live_url
            })

        return formatted_recommendations


# Global Singleton Service instance
recommendation_service = RecommendationService()
