"""Resolve the storage backend and manifest for a training / inference run.

Kaggle is the source of truth for the processed dataset
(``jacobhedenmalm/deepfire-wildfire-spread``). There are two supported ways to
read it, chosen automatically from ``root_path="kaggle"`` (the default):

1. **On Kaggle** -- add the dataset to your notebook and it is mounted read-only
   at ``/kaggle/input/deepfire-wildfire-spread``; we read it directly (no download).
2. **Off Kaggle** -- the dataset is **bulk-downloaded once** via ``kagglehub``
   (a single request, cached under ``KAGGLEHUB_CACHE`` / ``~/.cache/kagglehub``)
   and then read from local disk.

Per-file streaming is intentionally **not** supported: it issues one Kaggle API
request per file and quickly hits Kaggle's rate limits. ``root_path`` may also be
an explicit local directory or a ``gs://`` bucket.
"""

import logging
import os
from typing import Optional

from wildfire_spread import dataloader_util as _backends

logger = logging.getLogger(__name__)

KAGGLE_DATASET = "jacobhedenmalm/deepfire-wildfire-spread"
KAGGLE_INPUT = "/kaggle/input/deepfire-wildfire-spread"
MANIFEST_REL = "catalog/training_manifest.csv"

# Values (in the config's ``data.root_path``) that mean "use the Kaggle dataset".
_KAGGLE_SENTINELS = (None, "", "kaggle", "kaggle://")


def _mounted_root() -> Optional[str]:
    """Return the attached Kaggle-notebook mount path, if present and populated."""
    if os.path.isdir(KAGGLE_INPUT) and os.listdir(KAGGLE_INPUT):
        return KAGGLE_INPUT
    return None


def download_dataset() -> str:
    """Bulk-download the full dataset via kagglehub and return the local root.

    A single request (not per-file), cached on disk. Downloads the whole dataset
    (large) the first time; subsequent calls return the cached path.
    """
    import kagglehub

    return kagglehub.dataset_download(KAGGLE_DATASET)


def _kaggle_root() -> str:
    """Local root for the Kaggle dataset: the notebook mount when running on
    Kaggle, otherwise a bulk download (cached)."""
    mount = _mounted_root()
    if mount is not None:
        logger.info("Using attached Kaggle dataset mount: %s", mount)
        return mount
    logger.info(
        "Bulk-downloading the Kaggle dataset '%s' (one-time, large; cached under "
        "KAGGLEHUB_CACHE / ~/.cache/kagglehub). Pre-fetch with `wildfire-fetch-data`, "
        "or set data.root_path to a local copy.", KAGGLE_DATASET,
    )
    return download_dataset()


def resolve_backend(
    root_path,
    training_manifest_path: Optional[str] = None,
    *,
    use_cache: bool = True,
    cache_size: int = 2000,
):
    """Resolve ``root_path`` to a ``(storage_backend, root, manifest_path)`` triple.

    All reads are from local disk (the Kaggle mount, a bulk-downloaded copy, or an
    explicit directory), except the optional ``gs://`` backend. ``manifest_path``
    is a local CSV readable by :class:`wildfire_spread.manifest.Manifest`.
    """
    manifest = training_manifest_path or None

    if root_path in _KAGGLE_SENTINELS:
        root = _kaggle_root()
        storage = _backends.LocalStorageBackend(root, use_cache, cache_size)
        return storage, root, manifest or os.path.join(root, MANIFEST_REL)

    if str(root_path).startswith("gs://"):
        storage = _backends.GCSStorageBackend(root_path, use_cache, cache_size)
        # For GCS the manifest is expected to be provided as a local path
        # (Manifest reads it with pandas), matching the original pipeline.
        return storage, root_path, manifest

    # Explicit local directory.
    storage = _backends.LocalStorageBackend(root_path, use_cache, cache_size)
    return storage, root_path, manifest or os.path.join(root_path, MANIFEST_REL)
