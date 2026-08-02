"""
Storage backend utilities for handling local and GCS file operations.

Provides unified interface for:
- Path resolution (local paths vs gs:// URIs)
- Metadata operations (exists, list_dirs)
- GCS client management (lazy initialization, pickling support)

File reading is handled directly by rasterio in the dataloader.
"""

import abc 
import logging
import os
from pathlib import Path
from typing import Optional

from wildfire_spread import git_util

import numpy as np
import rasterio

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

_APPROXIMATE_FILE_SIZE = 4 # MB


class LRUCache:
  """
  Least Recently Used (LRU) cache for GeoTIFF file data.

  Stores recently accessed files in memory to avoid repeated network/disk
  reads. When the cache reaches capacity, the least recently used item is
  evicted.
  """

  def __init__(self, max_size: int = 1000):
    """
    Initialize LRU cache.

    Args:
        max_size: Maximum number of items to cache
    """
    from collections import OrderedDict

    self.cache = OrderedDict()
    self.max_size = max_size
    self.hits = 0
    self.misses = 0

    logger.debug(f"Initialized LRUCache with max_size={max_size}")

  def get(self, key: str) -> Optional[np.ndarray]:
    """
    Retrieve item from cache.

    If item exists, it's marked as recently used (moved to end).
    Updates hit/miss statistics.

    Args:
        key: Cache key (filepath or filepath|window)

    Returns:
        Cached numpy array if found, None otherwise
    """
    if key in self.cache:
      # Cache hit: move to end (mark as recently used)
      self.cache.move_to_end(key)
      self.hits += 1
      logger.debug(f"Cache HIT: {key}")
      return self.cache[key]
    else:
      # Cache miss
      self.misses += 1
      logger.debug(f"Cache MISS: {key}")
      return None

  def put(self, key: str, value: np.ndarray) -> None:
    """
    Add item to cache.

    If key already exists, it's updated and marked as recently used.
    If cache is at capacity, the least recently used item is evicted.

    Args:
        key: Cache key (filepath or filepath|window)
        value: Numpy array to cache
    """
    if key in self.cache:
      # Update existing item and mark as recently used
      self.cache.move_to_end(key)
      self.cache[key] = value
      logger.debug(f"Cache UPDATE: {key}")
    else:
      # Add new item
      self.cache[key] = value
      logger.debug(
          f"Cache PUT: {key} (size: {len(self.cache)}/{self.max_size})"
      )

      # Evict oldest item if over capacity
      if len(self.cache) > self.max_size:
        # First item is oldest
        oldest_key = next(iter(self.cache))
        evicted_value = self.cache.pop(oldest_key)
        logger.debug(f"Cache EVICT: {oldest_key}")

        # Free memory explicitly
        del evicted_value

  def get_stats(self) -> dict[str, any]:
    """
    Get cache statistics.

    Returns:
        Dictionary with cache performance metrics:
    """
    total_accesses = self.hits + self.misses
    hit_rate = self.hits / total_accesses if total_accesses > 0 else 0.0

    # Estimate memory usage (assuming ~4MB per cached item)
    # This is approximate -- actual size depends on tile size and dtype
    estimated_memory_mb = len(self.cache) * _APPROXIMATE_FILE_SIZE

    return {
        'size': len(self.cache),
        'capacity': self.max_size,
        'hits': self.hits,
        'misses': self.misses,
        'hit_rate': hit_rate,
        'memory_mb': estimated_memory_mb,
    }

  def clear(self) -> None:
    """
    Clear all items from cache and reset statistics.
    """
    num_items = len(self.cache)
    self.cache.clear()
    self.hits = 0
    self.misses = 0
    logger.info(f"Cache cleared: removed {num_items} items")

  def __len__(self) -> int:
    """Return current number of cached items."""
    return len(self.cache)

  def __contains__(self, key: str) -> bool:
    """Check if key exists in cache (without updating access order)."""
    return key in self.cache


class StorageBackend(abc.ABC):
  """Abstract base class for storage backends."""

  def __init__(self, use_cache: bool = True, cache_size: int = 2000):
    """Initialize storage backend with optional caching"""
    # Initialize cache
    if use_cache:
      self.cache = LRUCache(max_size=cache_size)
      estimated_mem_gb = (cache_size * _APPROXIMATE_FILE_SIZE) / 1024
      logger.info(
          f"Storage cache enabled: {cache_size=} (estimated memory "
          f"footprint: {estimated_mem_gb:.3f} GB)"
      )
    else:
      self.cache = None
      logger.info("Local storage cache disabled")

  @abc.abstractmethod
  def exists(self, path: str) -> bool:
    """Check if a path exists."""
    raise NotImplementedError('Calling an abstract method.')

  @abc.abstractmethod
  def list_dirs(self, path: str) -> list[str]:
    """List all directories in a path."""
    raise NotImplementedError('Calling an abstract method.')

  @abc.abstractmethod
  def list_files(self, path: str) -> list[str]:
    """List all files in a path (non-recursively)."""
    raise NotImplementedError('Calling an abstract method.')

  @abc.abstractmethod
  def resolve(self, path: str) -> str:
    """Convert path to full path suitable for rasterio.open()."""
    raise NotImplementedError('Calling an abstract method.')

  def read_geotiff(
    self,
    filepath: str,
    window: Optional[tuple[int, int, int, int]] = None,
  ) -> np.ndarray:
    """
    Read GeoTIFF file from local storage with caching support.

    Checks cache first. If not found, reads from storage and caches result.

    Args:
        filepath: Path to GeoTIFF file relative to root_path
        window: Optional window (row_off, col_off, height, width)

    Returns:
        Numpy array with shape (height, width) and dtype float32

    Raises:
        FileNotFoundError: If file doesn't exist locally
        ValueError: If window is out of bounds
    """
    # Build cache key (include window to cache tiles separately)
    if window is not None:
      cache_key = f"{filepath}|{window}"
    else:
      cache_key = filepath

    # Check cache if enabled
    if self.cache is not None:
      cached_data = self.cache.get(cache_key)
      if cached_data is not None:
        # Cache hit, return immediately
        return cached_data

    # Cache miss (or cache disabled), read from storage
    data = self._read_from_storage(filepath, window)

    # Store in cache if enabled
    if self.cache is not None:
      self.cache.put(cache_key, data)

    return data

  def _read_from_storage(
    self,
    filepath: str,
    window: Optional[tuple[int, int, int, int]] = None,
  ) -> np.ndarray:
    """
    Read GeoTIFF file from storage backend (bypasses cache).

    Uses read_geotiff() for cache-aware reading.

    Args:
        filepath: Path to GeoTIFF file relative to root_path
        window: Optional window (row_off, col_off, height, width)

    Returns:
        Numpy array with shape (height, width)

    Raises:
        FileNotFoundError: If file doesn't exist locally
        ValueError: If window is out of bounds
    """
    # Construct full path
    full_path = self.resolve(filepath)

    # Check if file exists (GCS or local storage)
    if not self.exists(full_path):
        raise FileNotFoundError(f"File not found: {full_path}")

    try:
      with rasterio.open(full_path) as src:
        if window is not None:
          # Windowed read
          row_off, col_off, height, width = window

          # Validate window bounds
          if (row_off < 0 or col_off < 0 or
            row_off + height > src.height or
            col_off + width > src.width):
            raise ValueError(
                f"Window {window} out of bounds for image "
                f"size ({src.height}, {src.width})"
            )

          # Read windowed data
          from rasterio.windows import Window
          rasterio_window = Window(col_off, row_off, width, height)
          data = src.read(1, window=rasterio_window)
        else:
          # Read full image
          data = src.read(1)

        # Handle nodata values: Convert nodata to NaN, do not zero-fill
        nodata = src.nodata
        if np.issubdtype(data.dtype, np.floating) and nodata is not None:
          data[data == nodata] = np.nan

        return data

    except rasterio.errors.RasterioIOError as e:
      logger.error(f"Failed to read GeoTIFF from local storage: {full_path}")
      raise FileNotFoundError(f"Could not read {filepath}: {e}")

  def get_cache_stats(self) -> dict:
    """
    Get cache statistics.

    Returns:
        Dictionary with cache statistics (size, hits, misses, hit_rate, etc.)
        or empty dict if caching is disabled.
    """
    if self.cache is not None:
      return self.cache.get_stats()
    return {}


class LocalStorageBackend(StorageBackend):
  """Storage backend for local filesystem."""
  
  def __init__(
      self,
      root_path: str,
      use_cache: bool = True,
      cache_size: int = 2000,
  ):
    """Initialize local storage backend."""
    # Initialize cache in parent class
    super().__init__(use_cache=use_cache, cache_size=cache_size)

    self.root_path = root_path
    logger.info(f"Initialized LocalStorageBackend with root: {root_path}")

  def exists(self, path: str) -> bool:
    """Check if a local path exists."""
    full_path = self._make_absolute(path)
    return Path(full_path).exists()

  def list_dirs(self, path: str) -> list[str]:
    """List directories in a local path."""
    full_path = self._make_absolute(path)
    path_obj = Path(full_path)
    
    if not path_obj.exists():
        return []
    
    return sorted([d.name for d in path_obj.iterdir() if d.is_dir()])

  def list_files(self, path: str) -> list[str]:
    """List all files in a local path (non-recursively)."""
    full_path = self._make_absolute(path)
    path_obj = Path(full_path)

    if not path_obj.exists():
        return []

    return sorted([f.name for f in path_obj.iterdir() if f.is_file()])

  def resolve(self, path: str) -> str:
    """Resolve to absolute local path."""
    return self._make_absolute(path)

  def _make_absolute(self, path: str) -> str:
    """Convert relative path to absolute path."""
    # If already absolute, return as-is
    if Path(path).is_absolute():
      return path

    # Join with root_path
    return str(Path(self.root_path) / path)


class GCSStorageBackend(StorageBackend):
  """Storage backend for Google Cloud Storage."""

  def __init__(
      self,
      gcs_path: str,
      use_cache: bool = True,
      cache_size: int = 2000,
  ):
    """
    Args:
        gcs_path: Path to the GCS bucket
        use_cache: Whether to cache read files in memory
        cache_size: Maximum number of files to cache
    """
    # Initialize cache in parent class
    super().__init__(use_cache=use_cache, cache_size=cache_size)

    if not gcs_path.startswith('gs://'):
        raise ValueError(f"GCS root_path must start with 'gs://', got: "
                         f"{gcs_path}")

    self.root_path = gcs_path
    self.bucket_name = self.root_path[5:].split("/", 1)[0]

    # Lazy initialization
    self.client = None
    self.bucket = None

    logger.info(f"Initialized GCSStorageBackend")
    logger.info(f"  Root path: {self.root_path}")
    logger.info(f"  Bucket_name: {self.bucket_name}")

  def _initialize_client(self):
    """Lazy initialization of GCS client (called in each worker process)."""
    if self.client is None:
      from google.cloud import storage
      self.client = storage.Client()
      self.bucket = self.client.bucket(self.bucket_name)
      logger.debug(f"Initialized GCS client for bucket: {self.bucket_name}")

  def _to_gs_uri(self, path: str) -> str:
    """
    Convert path to gs:// URI for rasterio.
    
    Args:
        path: Relative path or gs:// URI
        
    Returns:
        Full gs:// URI
    """
    # Already a gs:// URI
    if path.startswith('gs://'):
        return path
    
    # Remove leading slash
    path = path.lstrip('/')
    
    # Construct gs:// URI
    return f"gs://{self.bucket_name}/{path}"

  def _normalize_path(self, path: str) -> str:
    """Remove leading `gs://` and bucket name from path."""
    #path = path.lstrip('/')
    # Remove bucket name if it's at the start of the path
    if path.startswith(f"gs://{self.bucket_name}/"):
      path = path.split(f"gs://{self.bucket_name}/", 1)[1]

    path = path.lstrip("/")
    logger.debug(f"  --> Path after normalization: {path}")

    return path

  def exists(self, path: str) -> bool:
    """Check if a path (blob or prefix) exists in GCS."""
    self._initialize_client()
    normalized = self._normalize_path(path)

    # Check if it's a blob
    blob = self.bucket.blob(normalized)
    if blob.exists():
      return True

    # Check if it's a prefix (directory)
    # list blobs with this prefix and check if any exist
    blobs = list(self.bucket.list_blobs(prefix=normalized, max_results=1))
    return len(blobs) > 0

  def list_dirs(self, path: str) -> list[str]:
    """List all 'directories' (prefixes) in a GCS path."""
    self._initialize_client()
    normalized = self._normalize_path(path)
    if not normalized.endswith("/"):
      normalized += "/"

    # Use delimiter to get "directories"
    blobs = self.bucket.list_blobs(prefix=normalized, delimiter="/")

    # Consume the iterator to get prefixes
    _ = list(blobs)

    # Extract directory names from prefixes
    dirs = []
    if blobs.prefixes:
      for prefix in blobs.prefixes:
        # Remove the parent path and trailing slash
        dir_name = prefix[len(normalized):].rstrip("/")
        if dir_name:
          dirs.append(dir_name)

    return sorted(dirs)

  def list_files(self, path: str) -> list[str]:
    """
    List all files in a GCS path (non-recursive).

    Args:
        path: Relative path or gs:// URI

    Returns:
        List of filenames (basenames only, not full paths)
    """
    self._initialize_client()
    normalized = self._normalize_path(path)

    # Ensure path ends with / for prefix listing
    if not normalized.endswith('/'):
        normalized += '/'

    # Use delimiter to get only files in this "directory" (non-recursive)
    blobs = self.bucket.list_blobs(prefix=normalized, delimiter="/")

    # Extract filenames
    files = []
    for blob in blobs:
        # blob.name is the full path, extract just the filename
        filename = blob.name[len(normalized):]
        if filename and not filename.endswith('/'):
            # Skip "directories"
            files.append(filename)

    return sorted(files)

  def resolve(self, path: str) -> str:
    """
    Resolve to full gs:// URI for rasterio.

    Args:
        path: Relative path or gs:// URI

    Returns:
        Full gs:// URI
    """
    return self._to_gs_uri(path)

  def __getstate__(self):
    """Custom pickle support - don't pickle the client with multiple workers."""
    state = self.__dict__.copy()
    # Remove unpicklable client and bucket
    state["client"] = None
    state["bucket"] = None

    # Save cache config, but not cache contents
    if isinstance(self.cache, LRUCache):
      state["_cache_config"] = {
          "enabled": True,
          "max_size": self.cache.max_size,
      }
      # Don't pickle contents
      state["cache"] = None
    else:
      state["_cache_config"] = {"enabled": False}
      state["cache"] = None

    return state

  def __setstate__(self, state):
    """Custom unpickle support - client will be lazily reinitialized."""
    # Restore cache configuration
    cache_config = state.pop("_cache_config", {"enabled": False})

    self.__dict__.update(state)

    # Reinitialize GCS client
    from google.cloud import storage
    self.client = storage.Client()
    self.bucket = self.client.bucket(self.bucket_name)

    # Reinitialize cache (empty, but with correct type)
    if cache_config["enabled"]:
        self.cache = LRUCache(max_size=cache_config["max_size"])
        logger.debug(
            f"Reinitialized cache in worker process: "
            f"max_size={cache_config['max_size']}"
        )
    else:
        self.cache = None


# Factory function
def create_storage_backend(
  root_path: str,
  use_cache: bool = True,
  cache_size: int = 2000,
) -> StorageBackend:
  """
  Factory function to create appropriate storage backend.

  Args:
      root_path: Root path (local or gs://)
      use_cache: Enable file-level caching
      cache_size: Maximum number of files to cache

  Returns:
      LocalStorageBackend or GCSStorageBackend instance

  Raises:
      ValueError: If root_path format is invalid
  """
  if root_path.startswith("gs://"):
      return GCSStorageBackend(
          root_path,
          use_cache=use_cache,
          cache_size=cache_size,
      )
  else:
      return LocalStorageBackend(
          root_path,
          use_cache=use_cache,
          cache_size=cache_size,
      )


if __name__ == "__main__":
  print("Storage Backend Testing")
  
  # Test local backend
  print("\nTesting LocalStorageBackend:")
  local_backend = create_storage_backend("../../dataloaders/data/processed")

  test_path = "perimeters/linestrings"
  print(f"  exists('{test_path}'): {local_backend.exists(test_path)}")
  print(f"  list_dirs('{test_path}'): "
        f"{local_backend.list_dirs(test_path)[:3]}")

  massden_feature = "hrrr/Dixie/2021-07-26/feature_MASSDEN.tif"
  print(f"  resolve('{massden_feature}'):")
  print(f"    {local_backend.resolve(massden_feature)}")
  
  # Test GCS backend
  from dotenv import load_dotenv

  print("\nTesting GCSStorageBackend:")
  try:
      load_dotenv()
      gcs_backend = create_storage_backend("gs://stanford-deepfire")
      
      test_path = "perimeters/linestrings"
      print(f"  exists('{test_path}'): {gcs_backend.exists(test_path)}")
      print(f"  list_dirs('{test_path}'): "
            f"{gcs_backend.list_dirs(test_path)[:3]}")
      print(f"  resolve('{massden_feature}'):")
      print(f"    {gcs_backend.resolve(massden_feature)}")

      cache_stats = gcs_backend.get_cache_stats()
      for key, value in cache_stats.items():
          print(f"{key}: {value}")
  except Exception as e:
      print(f"  GCS test skipped: {e}")
