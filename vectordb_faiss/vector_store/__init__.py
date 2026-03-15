"""VectorDB FAISS - Vector similarity search microservice."""

from .config import settings
from .service import VectorDBService

__all__ = ["settings", "VectorDBService"]

