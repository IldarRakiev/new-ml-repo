"""FAISS backend for vector indexing and search."""

import logging
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import faiss
import numpy as np

from .utils import normalize_vectors, vectors_from_list

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Result from FAISS search."""
    ids: np.ndarray  # Shape (n_queries, top_k)
    scores: np.ndarray  # Shape (n_queries, top_k)


class FAISSIndex:
    """
    FAISS index wrapper for cosine similarity search.
    
    Uses IndexIDMap2(IndexFlatIP) with L2-normalized vectors
    to achieve cosine similarity via inner product.
    """
    
    def __init__(self, dim: int):
        """
        Initialize FAISS index.
        
        Args:
            dim: Vector dimension
        """
        self.dim = dim
        self._index: Optional[faiss.Index] = None
        self._create_index()
    
    def _create_index(self):
        """Create a new empty index."""
        # IndexFlatIP for inner product (cosine after L2 normalization)
        base_index = faiss.IndexFlatIP(self.dim)
        # IndexIDMap2 to support custom int64 IDs
        self._index = faiss.IndexIDMap2(base_index)
        logger.debug(f"Created new FAISS index with dim={self.dim}")
    
    @property
    def ntotal(self) -> int:
        """Number of vectors in the index."""
        return self._index.ntotal if self._index else 0
    
    def add_with_ids(self, vectors: np.ndarray, ids: np.ndarray):
        """
        Add vectors with corresponding IDs.
        
        Args:
            vectors: Array of shape (n, dim), will be L2-normalized
            ids: Array of shape (n,) with int64 IDs
        """
        if vectors.shape[0] == 0:
            return
        
        # Ensure correct types
        vectors = vectors.astype(np.float32)
        ids = ids.astype(np.int64)
        
        # L2-normalize for cosine similarity
        normalized = normalize_vectors(vectors)
        
        # Add to index
        self._index.add_with_ids(normalized, ids)
        logger.debug(f"Added {len(ids)} vectors to index, total now: {self.ntotal}")
    
    def search(self, query_vectors: np.ndarray, top_k: int) -> SearchResult:
        """
        Search for nearest neighbors.
        
        Args:
            query_vectors: Array of shape (n, dim), will be L2-normalized
            top_k: Number of results per query
            
        Returns:
            SearchResult with ids and scores (cosine similarity)
        """
        if self.ntotal == 0:
            n_queries = query_vectors.shape[0] if query_vectors.ndim > 1 else 1
            return SearchResult(
                ids=np.array([[-1] * top_k] * n_queries, dtype=np.int64),
                scores=np.array([[-1.0] * top_k] * n_queries, dtype=np.float32)
            )
        
        # Ensure 2D
        if query_vectors.ndim == 1:
            query_vectors = query_vectors.reshape(1, -1)
        
        # Ensure float32
        query_vectors = query_vectors.astype(np.float32)
        
        # L2-normalize query
        normalized_query = normalize_vectors(query_vectors)
        
        # Limit top_k to available vectors
        actual_k = min(top_k, self.ntotal)
        
        # Search
        scores, ids = self._index.search(normalized_query, actual_k)
        
        # Pad results if needed (when ntotal < top_k)
        if actual_k < top_k:
            n_queries = scores.shape[0]
            padded_scores = np.full((n_queries, top_k), -1.0, dtype=np.float32)
            padded_ids = np.full((n_queries, top_k), -1, dtype=np.int64)
            padded_scores[:, :actual_k] = scores
            padded_ids[:, :actual_k] = ids
            scores, ids = padded_scores, padded_ids
        
        return SearchResult(ids=ids, scores=scores)
    
    def save(self, path: str):
        """
        Save index to disk.
        
        Args:
            path: Path to save index file
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        faiss.write_index(self._index, path)
        logger.info(f"Saved FAISS index to {path}, ntotal={self.ntotal}")
    
    @classmethod
    def load(cls, path: str, dim: int) -> "FAISSIndex":
        """
        Load index from disk.
        
        Args:
            path: Path to index file
            dim: Expected dimension
            
        Returns:
            Loaded FAISSIndex instance
        """
        instance = cls.__new__(cls)
        instance.dim = dim
        instance._index = faiss.read_index(path)
        logger.info(f"Loaded FAISS index from {path}, ntotal={instance.ntotal}")
        return instance


def build_index(
    dim: int,
    ids: List[int],
    vectors: List[List[float]]
) -> FAISSIndex:
    """
    Build a new FAISS index from vectors.
    
    Args:
        dim: Vector dimension
        ids: List of integer IDs
        vectors: List of vectors (each vector is a list of floats)
        
    Returns:
        Built FAISSIndex
    """
    index = FAISSIndex(dim)
    
    if not ids:
        return index
    
    # Convert to numpy arrays
    vectors_arr = vectors_from_list(vectors)
    ids_arr = np.array(ids, dtype=np.int64)
    
    # Add to index
    index.add_with_ids(vectors_arr, ids_arr)
    
    return index

