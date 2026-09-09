import logging
import sys
from pathlib import Path
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Ensure backend package can be resolved
BACKEND_APP_DIR = Path(__file__).resolve().parent
if str(BACKEND_APP_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_APP_DIR))

from schemas import (
    RecommendRequest,
    RecommendResponse,
    ErrorResponse,
    ErrorDetail,
    FeedbackRequest,
    FeedbackResponse,
    ModelInfo
)
from services.recommendation_service import recommendation_service

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("suggestion_backend")

app = FastAPI(
    title="Intelligent Suggestion System API",
    description="FastAPI Backend for Browser Extension Semantic Recommendations",
    version="1.0.0"
)

# CORS Middleware setup for Chrome Extensions & Local Web Pages
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
@app.get("/health")
def health_check():
    return {
        "status": "online",
        "service": "Intelligent Suggestion System API",
        "version": "1.0.0"
    }


@app.post(
    "/api/v1/recommend",
    response_model=RecommendResponse,
    responses={
        400: {"model": ErrorResponse},
        500: {"model": ErrorResponse}
    }
)
def get_recommendations(payload: RecommendRequest):
    try:
        query = payload.query or ""
        page_ctx = payload.page_context.dict() if payload.page_context else {}
        user_ctx = payload.user_context.dict() if payload.user_context else {}
        top_k = payload.top_k or 5

        # Check if any query or usable page context was supplied
        has_query = bool(query.strip())
        has_context = bool(
            page_ctx.get("title")
            or page_ctx.get("text")
            or (page_ctx.get("product") and page_ctx["product"].get("name"))
        )

        if not has_query and not has_context:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "success": False,
                    "error": {
                        "code": "INVALID_INPUT",
                        "message": "Neither query nor usable webpage context was provided."
                    }
                }
            )

        # Run recommendation service
        results = recommendation_service.recommend(
            query=query,
            page_context=page_ctx,
            user_context=user_ctx,
            top_k=top_k
        )

        return RecommendResponse(
            success=True,
            recommendations=results,
            model=ModelInfo(
                name="Reimagine Hybrid BM25+Sentiment",
                version="1.0"
            )
        )

    except Exception as e:
        logger.error(f"Error serving recommendation: {str(e)}", exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "success": False,
                "error": {
                    "code": "SERVER_ERROR",
                    "message": f"Failed to generate recommendations: {str(e)}"
                }
            }
        )


@app.post("/api/v1/feedback", response_model=FeedbackResponse)
def log_feedback(payload: FeedbackRequest):
    logger.info(
        f"[FEEDBACK] Product ID: {payload.product_id} | "
        f"Feedback: {payload.feedback_type} | "
        f"Query/URL: {payload.query or payload.page_url}"
    )
    return FeedbackResponse(
        success=True,
        message=f"Logged '{payload.feedback_type}' feedback for product {payload.product_id}"
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
