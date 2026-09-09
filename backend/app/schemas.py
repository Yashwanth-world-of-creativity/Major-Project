from typing import List, Optional, Any, Dict
from pydantic import BaseModel, Field


class ProductDetails(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    price: Optional[Any] = None
    rating: Optional[Any] = None
    category: Optional[str] = None


class PageContext(BaseModel):
    url: Optional[str] = None
    title: Optional[str] = None
    text: Optional[str] = None
    description: Optional[str] = None
    price: Optional[Any] = None
    rating: Optional[Any] = None
    category: Optional[str] = None
    product: Optional[ProductDetails] = None


class UserContext(BaseModel):
    session_id: Optional[str] = "anonymous-session"
    preferences: Optional[List[str]] = Field(default_factory=list)


class RecommendRequest(BaseModel):
    query: Optional[str] = ""
    page_context: Optional[PageContext] = None
    user_context: Optional[UserContext] = None
    top_k: Optional[int] = 5


class RecommendationItem(BaseModel):
    product_id: str
    title: str
    score: float
    match_percentage: int
    rating: float
    sentiment_score: float
    store: str
    price: Optional[Any] = None
    reason: str
    url: Optional[str] = None


class ModelInfo(BaseModel):
    name: str = "Reimagine Hybrid BM25+Sentiment"
    version: str = "1.0"


class RecommendResponse(BaseModel):
    success: bool = True
    recommendations: List[RecommendationItem] = Field(default_factory=list)
    model: ModelInfo = Field(default_factory=ModelInfo)


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    success: bool = False
    error: ErrorDetail


class FeedbackRequest(BaseModel):
    product_id: str
    feedback_type: str  # "useful" or "not_useful"
    page_url: Optional[str] = None
    query: Optional[str] = None


class FeedbackResponse(BaseModel):
    success: bool = True
    message: str = "Feedback logged successfully"
