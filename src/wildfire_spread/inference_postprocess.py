"""
Turns RAW reassembled model outputs into display-ready, physical-unit records
and computes per-sample statistics. Shared by the inference run and by
regenerate_figures(), so a cached run can be re-analyzed (e.g. a different
smoky_threshold) without re-inferring.

All math delegates to metrics.py.
"""
from __future__ import annotations
import os
from typing import Optional

from wildfire_spread import metrics as M

import pickle
import numpy as np


CACHE_VERSION = 1

def _to_2d(arr) -> np.ndarray:
    """Reassembled arrays carry a singleton channel (1, H, W) -> (H, W)."""
    return np.squeeze(np.asarray(arr))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Overflow-safe logistic sigmoid."""
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0,
                    1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)))


def read_prev_fire(dataset, incident: str, date: str) -> np.ndarray:
    """Previous-day perimeter as a boolean full-image mask.

    Reads the raw polygons_feature raster (1-or-NaN) straight from
    storage via the dataset's own reader, which bypasses __getitem__ and the
    categorical embedding.
    """
    raw = dataset._read_geotiff(M.prev_fire_relpath(incident, date),
                                window=None)
    return M.prev_fire_mask_from_raw(raw)


def build_display_record(
    pred_raw: dict[str, np.ndarray],
    target_raw: dict[str, np.ndarray],
    prev_fire: np.ndarray,
    features: Optional[dict[str, np.ndarray]] = None,
) -> dict:
    """Convert one image's RAW reassembled outputs into display-ready, physical
    arrays. This dict is the unit stored in the regeneration cache.

        polygon : logits     -> probability
        pm25    : normalized -> ug/m^3   (NaN preserved at missing pixels)

    All arrays are 2-D (H, W).
    """
    record = {
        "polygon_pred": _sigmoid(
            _to_2d(pred_raw["polygon"])).astype(np.float32),
        "polygon_target": _to_2d(target_raw["polygon"]).astype(np.float32),
        "pm25_pred": M.denormalize_pm25(
            _to_2d(pred_raw["pm25"])).astype(np.float32),
        "pm25_target": M.denormalize_pm25(
            _to_2d(target_raw["pm25"])).astype(np.float32),
        "prev_fire": np.asarray(np.squeeze(prev_fire), dtype=bool),
    }

    # Hard alignment check: the raw prev-fire raster is read straight from
    # storage (native feature.tif) while the polygon arrays are the reassembled
    # image. `area_increase` and the spread mask compare these element-wise, so a
    # shape mismatch is a silent-error trap -- fail loudly instead.
    if record["prev_fire"].shape != record["polygon_target"].shape:
        raise ValueError(
            "prev_fire / reassembled-polygon shape mismatch: prev_fire "
            f"{record['prev_fire'].shape} vs polygon {record['polygon_target'].shape}. "
            "The raw prev-fire raster must have the same shape as the reassembled "
            "image (area-increase is only defined on aligned arrays)."
        )

    if features:
        record["features"] = {k: _to_2d(v).astype(np.float32)
                              for k, v in features.items()}
    return record


def compute_sample_stats(record: dict, smoky_threshold: float = 35.0) -> dict:
    """Per-sample stats from a display-ready record (all physical units).

    Recomputed from the pixel arrays, so regenerate_figures() can pass any
    smoky_threshold without re-running inference.
    """
    return {
        "polygon": M.polygon_metrics(record["polygon_pred"],
                                     record["polygon_target"]),
        "pm25": M.pm25_metrics(record["pm25_pred"], record["pm25_target"],
                               smoky_threshold=smoky_threshold),
        "area": M.area_increase(
            record["polygon_pred"],
            record["polygon_target"],
            record["prev_fire"]
        ),
    }


# --------------------------------------------------------------------------- #
# Regeneration cache  (single pickle keyed by (incident, date))
# --------------------------------------------------------------------------- #
def save_cache(path: str, records: dict, per_sample_stats: dict,
               meta: dict) -> str:
    """Pickle the regeneration cache.

        records: {(incident, date): display_record}
        per_sample_stats: {(incident, date): stats}  -- snapshot at the
          inference-time smoky_threshold; regenerate_figures
          recomputes from `records`, so this is convenience only
        meta: run-level info (denorm_stats, threshold,
          pixel_area_m2, smoky_threshold, checkpoint, ...)

    Tuple keys pickle fine, so per-image access can be done as follows:
      cache["images"][("Dixie", "2021-08-15")].
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "version": CACHE_VERSION,
        "images": records,
        "per_sample_stats": per_sample_stats,
        "meta": meta,
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved regeneration cache ({len(records)} images) -> "
          f"{os.path.abspath(path)}")
    return path


def load_cache(path: str) -> dict:
    """Load the regeneration cache written by save_cache()."""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    version = payload.get("version")
    if version != CACHE_VERSION:
        print(f"Warning: cache version {version} != expected {CACHE_VERSION}; "
              f"structure may have changed.")
    return payload
