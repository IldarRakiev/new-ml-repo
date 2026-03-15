"""
VectorDB FAISS - FastAPI Application

Vector similarity search microservice using FAISS.
Supports blue/green versioning for zero-downtime index updates.
"""

import logging
from contextlib import asynccontextmanager
from typing import Union

from fastapi import FastAPI, HTTPException, Path, status
from fastapi.responses import JSONResponse

from vector_store.config import settings
from vector_store.schemas import (
    HealthResponse,
    VersionsResponse,
    BuildRequest,
    BuildResponse,
    ActivateResponse,
    SearchRequest,
    SearchResponse,
    ErrorResponse,
)
from vector_store.service import (
    VectorDBService,
    VectorDBError,
    NamespaceNotFoundError,
    VersionNotFoundError,
    IndexNotReadyError,
    ValidationError,
)

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Global service instance
service = VectorDBService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    await service.startup()
    yield
    # Shutdown
    await service.shutdown()


# Create FastAPI app
app = FastAPI(
    title="VectorDB FAISS",
    description=(
        "Vector similarity search microservice using FAISS. "
        "Supports cosine similarity via L2-normalized inner product, "
        "blue/green versioning for zero-downtime updates, "
        "and file-based persistence."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# =============================================================================
# Exception Handlers
# =============================================================================

@app.exception_handler(NamespaceNotFoundError)
async def namespace_not_found_handler(request, exc: NamespaceNotFoundError):
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={"error": "namespace_not_found", "detail": str(exc)}
    )


@app.exception_handler(VersionNotFoundError)
async def version_not_found_handler(request, exc: VersionNotFoundError):
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={"error": "version_not_found", "detail": str(exc)}
    )


@app.exception_handler(IndexNotReadyError)
async def index_not_ready_handler(request, exc: IndexNotReadyError):
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"error": "index_not_ready", "detail": str(exc)}
    )


@app.exception_handler(ValidationError)
async def validation_error_handler(request, exc: ValidationError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"error": "validation_error", "detail": str(exc)}
    )


@app.exception_handler(VectorDBError)
async def vectordb_error_handler(request, exc: VectorDBError):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "internal_error", "detail": str(exc)}
    )


# =============================================================================
# Health Endpoint
# =============================================================================

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Health check"
)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.
    
    Returns OK if the service is running.
    """
    return HealthResponse(status="ok")


# =============================================================================
# Version Management Endpoints
# =============================================================================

@app.get(
    "/v1/{namespace}/versions",
    response_model=VersionsResponse,
    tags=["Versions"],
    summary="List all versions",
    responses={
        404: {"model": ErrorResponse, "description": "Namespace not found"}
    }
)
async def list_versions(
    namespace: str = Path(..., description="Namespace (user or dish)")
) -> VersionsResponse:
    """
    List all available versions for a namespace.
    
    Returns the active version and list of all built versions.
    """
    return await service.get_versions(namespace)


# =============================================================================
# Build Endpoint
# =============================================================================

@app.post(
    "/v1/{namespace}/build/{version}",
    response_model=BuildResponse,
    tags=["Index"],
    summary="Build new index version",
    responses={
        400: {"model": ErrorResponse, "description": "Validation error"},
        404: {"model": ErrorResponse, "description": "Namespace not found"},
        409: {"model": ErrorResponse, "description": "Build already in progress"}
    }
)
async def build_index(
    namespace: str = Path(..., description="Namespace (user or dish)"),
    version: str = Path(..., description="Version string (e.g., v0, v2025-12-27)"),
    request: BuildRequest = ...
) -> BuildResponse:
    """
    Build a new index version.
    
    This creates a new version directory with:
    - index.faiss: FAISS index file
    - meta.jsonl: Metadata for each indexed item
    
    The build does NOT automatically activate the new version.
    Use POST /v1/{namespace}/activate/{version} to activate.
    
    Building can run in parallel with searches on the active version.
    """
    try:
        return await service.build_index(
            namespace=namespace,
            version=version,
            dim=request.dim,
            items=request.items
        )
    except RuntimeError as e:
        if "lock" in str(e).lower():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Build already in progress for {namespace}/{version}"
            )
        raise


# =============================================================================
# Activate Endpoint
# =============================================================================

@app.post(
    "/v1/{namespace}/activate/{version}",
    response_model=ActivateResponse,
    tags=["Versions"],
    summary="Activate a version",
    responses={
        404: {"model": ErrorResponse, "description": "Namespace or version not found"}
    }
)
async def activate_version(
    namespace: str = Path(..., description="Namespace (user or dish)"),
    version: str = Path(..., description="Version to activate")
) -> ActivateResponse:
    """
    Activate a version for a namespace.
    
    This atomically switches the active version and reloads the index into memory.
    Searches will immediately start using the new version after activation.
    
    The previous version remains on disk for potential rollback.
    """
    return await service.activate_version(namespace, version)


# =============================================================================
# Search Endpoint
# =============================================================================

@app.post(
    "/v1/{namespace}/search",
    response_model=SearchResponse,
    tags=["Search"],
    summary="Search for similar vectors",
    responses={
        400: {"model": ErrorResponse, "description": "Validation error"},
        404: {"model": ErrorResponse, "description": "Namespace not found"},
        503: {"model": ErrorResponse, "description": "Index not ready"}
    }
)
async def search(
    namespace: str = Path(..., description="Namespace (user or dish)"),
    request: SearchRequest = ...
) -> SearchResponse:
    """
    Search for similar vectors in the active index.
    
    The query vector is L2-normalized before search.
    Results are sorted by cosine similarity (highest first).
    
    Set return_metadata=true to include metadata for each result
    (may be slower on large datasets).
    """
    return await service.search(
        namespace=namespace,
        query_vector=request.query_vector,
        top_k=request.top_k,
        return_metadata=request.return_metadata
    )


# =============================================================================
# Main Entry Point
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level=settings.LOG_LEVEL.lower()
    )

