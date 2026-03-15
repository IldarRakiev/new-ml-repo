"""File storage layer for VectorDB."""

import json
import logging
import os
from typing import Any, Dict, List, Optional

from .config import settings

logger = logging.getLogger(__name__)


class StorageError(Exception):
    """Storage operation error."""
    pass


def ensure_namespace_dir(namespace: str) -> str:
    """
    Ensure namespace directory exists.
    
    Args:
        namespace: Namespace name
        
    Returns:
        Path to namespace directory
    """
    path = settings.get_namespace_dir(namespace)
    os.makedirs(path, exist_ok=True)
    return path


def ensure_version_dir(namespace: str, version: str) -> str:
    """
    Ensure version directory exists.
    
    Args:
        namespace: Namespace name
        version: Version string
        
    Returns:
        Path to version directory
    """
    path = settings.get_version_dir(namespace, version)
    os.makedirs(path, exist_ok=True)
    return path


def get_active_version(namespace: str) -> Optional[str]:
    """
    Get currently active version for a namespace.
    
    Args:
        namespace: Namespace name
        
    Returns:
        Active version string or None if not set
    """
    active_file = settings.get_active_file(namespace)
    
    if not os.path.exists(active_file):
        return None
    
    try:
        with open(active_file, 'r', encoding='utf-8') as f:
            version = f.read().strip()
            return version if version else None
    except IOError as e:
        logger.error(f"Error reading active.txt for {namespace}: {e}")
        return None


def set_active_version(namespace: str, version: str) -> None:
    """
    Atomically set active version for a namespace.
    
    Uses write-to-temp + rename pattern for atomicity.
    
    Args:
        namespace: Namespace name
        version: Version to activate
    """
    ensure_namespace_dir(namespace)
    active_file = settings.get_active_file(namespace)
    tmp_file = active_file + ".tmp"
    
    try:
        # Write to temp file
        with open(tmp_file, 'w', encoding='utf-8') as f:
            f.write(version)
            f.flush()
            os.fsync(f.fileno())
        
        # Atomic rename
        os.replace(tmp_file, active_file)
        logger.info(f"Activated version {version} for namespace {namespace}")
        
    except IOError as e:
        # Clean up temp file if it exists
        if os.path.exists(tmp_file):
            try:
                os.remove(tmp_file)
            except OSError:
                pass
        raise StorageError(f"Failed to set active version: {e}")


def list_versions(namespace: str) -> List[str]:
    """
    List all available versions for a namespace.
    
    A version is valid if it has an index.faiss file.
    
    Args:
        namespace: Namespace name
        
    Returns:
        List of version strings
    """
    namespace_dir = settings.get_namespace_dir(namespace)
    
    if not os.path.exists(namespace_dir):
        return []
    
    versions = []
    try:
        for entry in os.listdir(namespace_dir):
            entry_path = os.path.join(namespace_dir, entry)
            # Check if it's a directory with an index file
            if os.path.isdir(entry_path):
                index_path = os.path.join(entry_path, "index.faiss")
                if os.path.exists(index_path):
                    versions.append(entry)
    except OSError as e:
        logger.error(f"Error listing versions for {namespace}: {e}")
    
    return sorted(versions)


def version_exists(namespace: str, version: str) -> bool:
    """
    Check if a version exists (has index.faiss).
    
    Args:
        namespace: Namespace name
        version: Version string
        
    Returns:
        True if version exists
    """
    index_path = settings.get_index_path(namespace, version)
    return os.path.exists(index_path)


def write_metadata(
    namespace: str,
    version: str,
    items: List[Dict[str, Any]]
) -> str:
    """
    Write metadata to JSONL file.
    
    Args:
        namespace: Namespace name
        version: Version string
        items: List of metadata items (each has id, metadata)
        
    Returns:
        Path to meta.jsonl file
    """
    ensure_version_dir(namespace, version)
    meta_path = settings.get_meta_path(namespace, version)
    
    try:
        with open(meta_path, 'w', encoding='utf-8') as f:
            for item in items:
                record = {
                    "id": item["id"],
                    "namespace": namespace,
                    "version": version,
                    "metadata": item.get("metadata", {})
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        
        logger.debug(f"Wrote {len(items)} metadata records to {meta_path}")
        return meta_path
        
    except IOError as e:
        raise StorageError(f"Failed to write metadata: {e}")


def load_metadata(namespace: str, version: str) -> Dict[int, Dict[str, Any]]:
    """
    Load metadata from JSONL file.
    
    Args:
        namespace: Namespace name
        version: Version string
        
    Returns:
        Dict mapping id to metadata
    """
    meta_path = settings.get_meta_path(namespace, version)
    
    if not os.path.exists(meta_path):
        return {}
    
    metadata = {}
    try:
        with open(meta_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                metadata[record["id"]] = record.get("metadata", {})
        
        logger.debug(f"Loaded {len(metadata)} metadata records from {meta_path}")
        return metadata
        
    except (IOError, json.JSONDecodeError) as e:
        logger.error(f"Error loading metadata from {meta_path}: {e}")
        return {}


def get_metadata_for_ids(
    namespace: str,
    version: str,
    ids: List[int]
) -> Dict[int, Dict[str, Any]]:
    """
    Get metadata for specific IDs.
    
    Args:
        namespace: Namespace name
        version: Version string
        ids: List of IDs to get metadata for
        
    Returns:
        Dict mapping id to metadata (only for found IDs)
    """
    all_metadata = load_metadata(namespace, version)
    return {id_: all_metadata[id_] for id_ in ids if id_ in all_metadata}


def get_lock_path(namespace: str, version: str) -> str:
    """
    Get path for build lock file.
    
    Args:
        namespace: Namespace name
        version: Version string
        
    Returns:
        Path to lock file
    """
    return os.path.join(settings.get_version_dir(namespace, version), ".build.lock")

