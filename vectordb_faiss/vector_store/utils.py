"""Utility functions for VectorDB."""

import logging
import os
import threading
from contextlib import contextmanager
from typing import Generator, List

import faiss
import numpy as np

# fcntl is Unix-only, handle Windows gracefully
try:
    import fcntl
    HAS_FCNTL = True
except ImportError:
    fcntl = None  # type: ignore
    HAS_FCNTL = False

logger = logging.getLogger(__name__)


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """
    L2-normalize vectors for cosine similarity via inner product.
    
    After L2-normalization, inner product equals cosine similarity.
    
    Args:
        vectors: Array of shape (n, dim) with float32 vectors
        
    Returns:
        L2-normalized vectors of the same shape
    """
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    
    # Ensure float32 for FAISS
    vectors = vectors.astype(np.float32)
    
    # FAISS normalize_L2 works in-place, so we make a copy
    vectors_copy = vectors.copy()
    faiss.normalize_L2(vectors_copy)
    
    return vectors_copy


def vectors_from_list(vectors: List[List[float]]) -> np.ndarray:
    """Convert list of vectors to numpy array."""
    return np.array(vectors, dtype=np.float32)


def validate_vector_dim(vector: List[float], expected_dim: int) -> bool:
    """Check if vector has expected dimension."""
    return len(vector) == expected_dim


class RWLock:
    """
    Simple Read-Write lock for concurrent access.
    
    Allows multiple readers OR single writer.
    Used for index reload during search operations.
    """
    
    def __init__(self):
        self._read_ready = threading.Condition(threading.Lock())
        self._readers = 0
        self._writers_waiting = 0
        self._writer_active = False
    
    @contextmanager
    def read_lock(self) -> Generator[None, None, None]:
        """Acquire read lock."""
        with self._read_ready:
            while self._writer_active or self._writers_waiting > 0:
                self._read_ready.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._read_ready:
                self._readers -= 1
                if self._readers == 0:
                    self._read_ready.notify_all()
    
    @contextmanager
    def write_lock(self) -> Generator[None, None, None]:
        """Acquire write lock."""
        with self._read_ready:
            self._writers_waiting += 1
            while self._readers > 0 or self._writer_active:
                self._read_ready.wait()
            self._writers_waiting -= 1
            self._writer_active = True
        try:
            yield
        finally:
            with self._read_ready:
                self._writer_active = False
                self._read_ready.notify_all()


class FileLock:
    """
    File-based lock for preventing concurrent builds of same version.
    
    Uses fcntl on Unix systems. On Windows, falls back to a simple file existence check.
    """
    
    def __init__(self, lock_path: str):
        self.lock_path = lock_path
        self._lock_file = None
        self._use_fcntl = HAS_FCNTL
    
    def acquire(self) -> bool:
        """
        Try to acquire the lock.
        
        Returns:
            True if lock acquired, False otherwise
        """
        try:
            os.makedirs(os.path.dirname(self.lock_path), exist_ok=True)
            
            if not self._use_fcntl:
                # Windows/non-fcntl fallback: try to create exclusive file
                if os.path.exists(self.lock_path):
                    return False
                self._lock_file = open(self.lock_path, 'x')
                return True
            else:
                # Unix: use fcntl
                self._lock_file = open(self.lock_path, 'w')
                fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return True
        except (IOError, OSError, FileExistsError):
            if self._lock_file:
                self._lock_file.close()
                self._lock_file = None
            return False
    
    def release(self):
        """Release the lock."""
        if self._lock_file:
            try:
                if self._use_fcntl and fcntl:
                    fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
                self._lock_file.close()
            except Exception:
                pass
            finally:
                self._lock_file = None
            
            # Clean up lock file
            try:
                os.remove(self.lock_path)
            except OSError:
                pass
    
    def __enter__(self):
        if not self.acquire():
            raise RuntimeError(f"Could not acquire lock: {self.lock_path}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False


@contextmanager
def file_lock(lock_path: str) -> Generator[None, None, None]:
    """Context manager for file locking."""
    lock = FileLock(lock_path)
    if not lock.acquire():
        raise RuntimeError(f"Could not acquire build lock: {lock_path}")
    try:
        yield
    finally:
        lock.release()

