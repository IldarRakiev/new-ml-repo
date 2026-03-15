"""Pydantic schemas for VectorDB API."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "ok"


class VersionsResponse(BaseModel):
    """Response for listing versions."""
    namespace: str
    active_version: Optional[str] = None
    versions: List[str]


class BuildItem(BaseModel):
    """Single item to index."""
    id: int = Field(..., description="Unique integer ID for the item")
    vector: List[float] = Field(..., description="Embedding vector")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Optional metadata")


class BuildRequest(BaseModel):
    """Request to build a new index version."""
    dim: int = Field(default=100, description="Vector dimension")
    metric: Literal["cosine"] = Field(default="cosine", description="Similarity metric")
    index_type: Literal["flat_ip"] = Field(default="flat_ip", description="Index type")
    items: List[BuildItem] = Field(..., min_length=1, description="Items to index")
    
    @field_validator("items")
    @classmethod
    def validate_items_not_empty(cls, v: List[BuildItem]) -> List[BuildItem]:
        if not v:
            raise ValueError("items cannot be empty")
        return v


class BuildResponse(BaseModel):
    """Response after building an index."""
    namespace: str
    version: str
    dim: int
    count_indexed: int
    index_path: str
    meta_path: str


class ActivateResponse(BaseModel):
    """Response after activating a version."""
    namespace: str
    active_version: str


class SearchRequest(BaseModel):
    """Request to search for similar vectors."""
    query_vector: List[float] = Field(..., description="Query embedding vector")
    top_k: int = Field(default=20, ge=1, le=1000, description="Number of results to return")
    return_metadata: bool = Field(default=False, description="Whether to include metadata")


class SearchResult(BaseModel):
    """Single search result."""
    id: int
    score: float
    metadata: Optional[Dict[str, Any]] = None


class SearchResponse(BaseModel):
    """Response from search query."""
    namespace: str
    active_version: str
    top_k: int
    results: List[SearchResult]


class ErrorResponse(BaseModel):
    """Error response."""
    error: str
    detail: Optional[str] = None

