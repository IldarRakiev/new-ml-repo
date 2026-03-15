"""VectorDB service - main business logic."""

import asyncio
import logging
from typing import Any, Dict, List, Optional

import numpy as np

from .config import settings
from .faiss_backend import FAISSIndex, build_index
from .schemas import (
    BuildItem,
    BuildResponse,
    SearchResult,
    SearchResponse,
    VersionsResponse,
    ActivateResponse,
)
from .storage import (
    ensure_version_dir,
    get_active_version,
    set_active_version,
    list_versions,
    version_exists,
    write_metadata,
    get_metadata_for_ids,
    get_lock_path,
)
from .utils import RWLock, file_lock, validate_vector_dim

logger = logging.getLogger(__name__)


class VectorDBError(Exception):
    """VectorDB service error."""
    pass


class NamespaceNotFoundError(VectorDBError):
    """Namespace not found."""
    pass


class VersionNotFoundError(VectorDBError):
    """Version not found."""
    pass


class IndexNotReadyError(VectorDBError):
    """Index not loaded or ready."""
    pass


class ValidationError(VectorDBError):
    """Validation error."""
    pass


class VectorDBService:
    """
    Main VectorDB service.
    
    Manages FAISS indexes for multiple namespaces with blue/green versioning.
    """
    
    def __init__(self):
        """Initialize service."""
        self._indexes: Dict[str, FAISSIndex] = {}
        self._active_versions: Dict[str, str] = {}
        self._locks: Dict[str, RWLock] = {}
        self._running = False
        self._poll_task: Optional[asyncio.Task] = None
        
        # Initialize locks for each namespace
        for ns in settings.NAMESPACES:
            self._locks[ns] = RWLock()
    
    async def startup(self):
        """
        Initialize service on startup.
        
        Loads active indexes for all namespaces.
        """
        logger.info("VectorDB service starting up...")
        
        for namespace in settings.NAMESPACES:
            await self._load_active_index(namespace)
        
        # Start background polling
        self._running = True
        self._poll_task = asyncio.create_task(self._poll_active_versions())
        
        logger.info("VectorDB service started")
    
    async def shutdown(self):
        """Clean shutdown."""
        logger.info("VectorDB service shutting down...")
        
        self._running = False
        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        
        self._indexes.clear()
        logger.info("VectorDB service stopped")
    
    async def _load_active_index(self, namespace: str) -> bool:
        """
        Load active index for a namespace.
        
        Args:
            namespace: Namespace name
            
        Returns:
            True if loaded successfully
        """
        version = get_active_version(namespace)
        
        if not version:
            logger.warning(f"No active version for namespace {namespace}")
            self._active_versions[namespace] = ""
            return False
        
        if not version_exists(namespace, version):
            logger.warning(f"Active version {version} not found for {namespace}")
            self._active_versions[namespace] = ""
            return False
        
        # Load index
        index_path = settings.get_index_path(namespace, version)
        try:
            index = await asyncio.to_thread(
                FAISSIndex.load, index_path, settings.DIM
            )
            
            # Swap under lock
            with self._locks[namespace].write_lock():
                self._indexes[namespace] = index
                self._active_versions[namespace] = version
            
            logger.info(f"Loaded index for {namespace}/{version}, ntotal={index.ntotal}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load index for {namespace}/{version}: {e}")
            return False
    
    async def _poll_active_versions(self):
        """Background task to poll for version changes."""
        logger.info(f"Starting version polling (interval={settings.ACTIVE_POLL_SECONDS}s)")
        
        while self._running:
            try:
                await asyncio.sleep(settings.ACTIVE_POLL_SECONDS)
                
                for namespace in settings.NAMESPACES:
                    current_active = self._active_versions.get(namespace, "")
                    disk_active = get_active_version(namespace) or ""
                    
                    if disk_active and disk_active != current_active:
                        logger.info(
                            f"Detected version change for {namespace}: "
                            f"{current_active} -> {disk_active}"
                        )
                        await self._load_active_index(namespace)
                        
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in version polling: {e}")
    
    def _validate_namespace(self, namespace: str):
        """Validate namespace exists."""
        if namespace not in settings.NAMESPACES:
            raise NamespaceNotFoundError(
                f"Unknown namespace: {namespace}. "
                f"Valid namespaces: {settings.NAMESPACES}"
            )
    
    async def get_versions(self, namespace: str) -> VersionsResponse:
        """
        Get all versions for a namespace.
        
        Args:
            namespace: Namespace name
            
        Returns:
            VersionsResponse with active version and all versions
        """
        self._validate_namespace(namespace)
        
        versions = await asyncio.to_thread(list_versions, namespace)
        active = get_active_version(namespace)
        
        return VersionsResponse(
            namespace=namespace,
            active_version=active,
            versions=versions
        )
    
    async def build_index(
        self,
        namespace: str,
        version: str,
        dim: int,
        items: List[BuildItem]
    ) -> BuildResponse:
        """
        Build a new index version.
        
        Args:
            namespace: Namespace name
            version: Version string
            dim: Vector dimension
            items: Items to index
            
        Returns:
            BuildResponse with build results
        """
        self._validate_namespace(namespace)
        
        # Validate dimension
        if dim != settings.DIM:
            raise ValidationError(
                f"Dimension mismatch: got {dim}, expected {settings.DIM}"
            )
        
        # Validate items
        if not items:
            raise ValidationError("Items list cannot be empty")
        
        # Validate all vectors
        for item in items:
            if not validate_vector_dim(item.vector, dim):
                raise ValidationError(
                    f"Item {item.id} has wrong vector dimension: "
                    f"got {len(item.vector)}, expected {dim}"
                )
        
        # Get lock path and ensure directory exists
        ensure_version_dir(namespace, version)
        lock_path = get_lock_path(namespace, version)
        
        # Build under file lock
        try:
            with file_lock(lock_path):
                # Extract data
                ids = [item.id for item in items]
                vectors = [item.vector for item in items]
                
                # Build FAISS index
                index = await asyncio.to_thread(
                    build_index, dim, ids, vectors
                )
                
                # Save index
                index_path = settings.get_index_path(namespace, version)
                await asyncio.to_thread(index.save, index_path)
                
                # Write metadata
                meta_items = [
                    {"id": item.id, "metadata": item.metadata}
                    for item in items
                ]
                meta_path = await asyncio.to_thread(
                    write_metadata, namespace, version, meta_items
                )
                
                logger.info(
                    f"Built index for {namespace}/{version}: "
                    f"{len(items)} items indexed"
                )
                
                return BuildResponse(
                    namespace=namespace,
                    version=version,
                    dim=dim,
                    count_indexed=len(items),
                    index_path=index_path,
                    meta_path=meta_path
                )
                
        except RuntimeError as e:
            raise VectorDBError(f"Build failed (lock error): {e}")
    
    async def activate_version(
        self,
        namespace: str,
        version: str
    ) -> ActivateResponse:
        """
        Activate a version for a namespace.
        
        Args:
            namespace: Namespace name
            version: Version to activate
            
        Returns:
            ActivateResponse with new active version
        """
        self._validate_namespace(namespace)
        
        # Check version exists
        if not version_exists(namespace, version):
            raise VersionNotFoundError(
                f"Version {version} not found for namespace {namespace}. "
                f"Build it first with POST /v1/{namespace}/build/{version}"
            )
        
        # Atomically set active version
        await asyncio.to_thread(set_active_version, namespace, version)
        
        # Reload index immediately (don't wait for poll)
        await self._load_active_index(namespace)
        
        return ActivateResponse(
            namespace=namespace,
            active_version=version
        )
    
    async def search(
        self,
        namespace: str,
        query_vector: List[float],
        top_k: int = None,
        return_metadata: bool = False
    ) -> SearchResponse:
        """
        Search for similar vectors.
        
        Args:
            namespace: Namespace name
            query_vector: Query vector
            top_k: Number of results
            return_metadata: Whether to include metadata
            
        Returns:
            SearchResponse with search results
        """
        self._validate_namespace(namespace)
        
        if top_k is None:
            top_k = settings.DEFAULT_TOP_K
        
        # Validate query vector dimension
        if not validate_vector_dim(query_vector, settings.DIM):
            raise ValidationError(
                f"Query vector has wrong dimension: "
                f"got {len(query_vector)}, expected {settings.DIM}"
            )
        
        # Get active version
        active_version = self._active_versions.get(namespace, "")
        if not active_version:
            raise IndexNotReadyError(
                f"No active index for namespace {namespace}. "
                f"Build and activate an index first."
            )
        
        # Get index under read lock
        with self._locks[namespace].read_lock():
            index = self._indexes.get(namespace)
            if not index:
                raise IndexNotReadyError(
                    f"Index not loaded for namespace {namespace}"
                )
            
            # Perform search
            query_arr = np.array([query_vector], dtype=np.float32)
            result = index.search(query_arr, top_k)
        
        # Build results
        results = []
        found_ids = []
        
        for i in range(top_k):
            id_ = int(result.ids[0][i])
            score = float(result.scores[0][i])
            
            # Skip invalid results (padding)
            if id_ < 0:
                continue
            
            found_ids.append(id_)
            results.append(SearchResult(
                id=id_,
                score=round(score, 6)
            ))
        
        # Fetch metadata if requested
        if return_metadata and found_ids:
            metadata_map = await asyncio.to_thread(
                get_metadata_for_ids, namespace, active_version, found_ids
            )
            for result in results:
                if result.id in metadata_map:
                    result.metadata = metadata_map[result.id]
        
        return SearchResponse(
            namespace=namespace,
            active_version=active_version,
            top_k=top_k,
            results=results
        )

