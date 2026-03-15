"""Configuration for VectorDB FAISS service."""

import os
from typing import Set


class Settings:
    """Application settings loaded from environment variables."""
    
    def __init__(self):
        self.DATA_DIR: str = os.getenv("VECTORDB_DATA_DIR", "./data")
        self.DIM: int = int(os.getenv("VECTORDB_DIM", "100"))
        self.NAMESPACES: Set[str] = {"user", "dish"}
        self.DEFAULT_TOP_K: int = int(os.getenv("VECTORDB_DEFAULT_TOP_K", "20"))
        self.ACTIVE_POLL_SECONDS: float = float(os.getenv("VECTORDB_ACTIVE_POLL_SECONDS", "3"))
        self.LOG_LEVEL: str = os.getenv("VECTORDB_LOG_LEVEL", "INFO")
    
    def get_namespace_dir(self, namespace: str) -> str:
        """Get the directory path for a namespace."""
        return os.path.join(self.DATA_DIR, namespace)
    
    def get_version_dir(self, namespace: str, version: str) -> str:
        """Get the directory path for a specific version."""
        return os.path.join(self.DATA_DIR, namespace, version)
    
    def get_active_file(self, namespace: str) -> str:
        """Get the path to active.txt for a namespace."""
        return os.path.join(self.DATA_DIR, namespace, "active.txt")
    
    def get_index_path(self, namespace: str, version: str) -> str:
        """Get the path to index.faiss for a version."""
        return os.path.join(self.DATA_DIR, namespace, version, "index.faiss")
    
    def get_meta_path(self, namespace: str, version: str) -> str:
        """Get the path to meta.jsonl for a version."""
        return os.path.join(self.DATA_DIR, namespace, version, "meta.jsonl")


settings = Settings()

