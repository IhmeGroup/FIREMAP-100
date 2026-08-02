"""
Shared metric + (de)normalization primitives for training and inference.

Performs the following operations:
  - denormalize_pm25 : invert the MASSDEN forward pipeline -> physical ug/m^3
  - pm25_metrics     : regression metrics on PHYSICAL (ug/m^3) arrays
  - polygon_metrics  : binary metrics; optional `mask` is the spread hook
  - area_increase    : predicted & true fire-area growth vs the prior perimeter
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.metrics import precision_recall_curve, auc

from wildfire_spread import feature_manifest

THRESHOLD = 0.5
PM25_FEATURE = "hrrr_MASSDEN"
# EPSG:5070, 100 m x 100 m pixels
PIXEL_AREA_M2 = 100.0 * 100.0
M2_PER_HA = 1e4
M2_PER_KM2 = 1e6


# --------------------------------------------------------------------------- #
# PM2.5 (de)normalization
# --------------------------------------------------------------------------- #
def denormalize_pm25(arr, feature_name: str = PM25_FEATURE,
                     stats: Optional[dict] = None):
    """Invert the forward pipeline to physical ug/m^3.

        forward:  clip(raw, 0, clip_max) -> [log1p] -> (x - mean) / std
        inverse:  x * std + mean -> [expm1] -> clip(0, clip_max)

    For log-transformed features `mean`/`std` are LOG-space stats. NaN is
    preserved (missing target pixels stay NaN and are dropped by the metrics).
    """
    if stats is None:
        stats = feature_manifest.NORMALIZATION_VALUES[feature_name]
    x = np.asarray(arr, dtype=np.float64) * stats["std"] + stats["mean"]
    if feature_name in feature_manifest.LOG_TRANSFORM_FEATURES:
        x = np.expm1(x)
    return np.clip(x, 0.0, stats.get("clip_max"))


# --------------------------------------------------------------------------- #
# PM2.5 metrics  (operate on PHYSICAL ug/m^3 arrays)
# --------------------------------------------------------------------------- #
def pm25_metrics(pred_ugm3, target_ugm3, smoky_threshold: float = 35.0) -> dict:
    """Regression metrics over finite target pixels only, plus a clear-vs-smoky
    RMSE split at `smoky_threshold` ug/m^3."""
    pred = np.asarray(pred_ugm3, dtype=np.float64).reshape(-1)
    target = np.asarray(target_ugm3, dtype=np.float64).reshape(-1)

    finite = np.isfinite(target) & np.isfinite(pred)
    pred, target = pred[finite], target[finite]

    nan = float("nan")
    if pred.size == 0:
        return {"rmse": nan, "mae": nan, "medae": nan, "rmse_log": nan,
                "r2_log": nan, "rmse_clear": nan, "rmse_smoky": nan,
                "smoky_threshold": smoky_threshold, "n_valid": 0}

    resid = pred - target
    lp, lt = np.log1p(pred), np.log1p(target)
    ss_tot = float(np.sum((lt - lt.mean()) ** 2))

    smoky = target >= smoky_threshold
    clear = ~smoky

    return {
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "mae": float(np.mean(np.abs(resid))),
        "medae": float(np.median(np.abs(resid))),
        "rmse_log": float(np.sqrt(np.mean((lp - lt) ** 2))),
        "r2_log": float(1 - np.sum((lt - lp) ** 2) / ss_tot) if ss_tot > 0 else nan,
        "rmse_smoky": float(np.sqrt(np.mean(resid[smoky] ** 2))) if smoky.any() else nan,
        "rmse_clear": float(np.sqrt(np.mean(resid[clear] ** 2))) if clear.any() else nan,
        "smoky_threshold": smoky_threshold,
        "n_valid": int(pred.size),
    }


# --------------------------------------------------------------------------- #
# Polygon metrics  (pred is PROBABILITY; optional mask = spread hook)
# --------------------------------------------------------------------------- #
def polygon_metrics(pred_prob, target, mask=None,
                    threshold: float = THRESHOLD) -> dict:
    """Binary metrics on probabilities.

    mask: optional boolean array. If given, metrics are restricted to
          mask==True pixels -- this is the spread hook:
          spread == polygon_metrics(pred, target, mask=(prev_fire == 0)).
    """
    prob = np.asarray(pred_prob, dtype=np.float64).reshape(-1)
    tgt = np.asarray(target, dtype=np.float64).reshape(-1)

    if mask is not None:
        m = np.asarray(mask).reshape(-1).astype(bool)
        prob, tgt = prob[m], tgt[m]

    valid = (tgt == 0) | (tgt == 1)          # keep only clean binary labels
    prob, tgt = prob[valid], tgt[valid].astype(int)

    empty = {
        "auc_pr": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "iou": 0.0,
    }
    if tgt.size == 0 or np.unique(tgt).size < 2:
        return empty

    precision, recall, _ = precision_recall_curve(tgt, prob)
    auc_pr = float(auc(recall, precision))

    pred_bin = (prob > threshold).astype(int)
    tp = int(np.sum((pred_bin == 1) & (tgt == 1)))
    fp = int(np.sum((pred_bin == 1) & (tgt == 0)))
    fn = int(np.sum((pred_bin == 0) & (tgt == 1)))

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    return {"auc_pr": auc_pr, "precision": prec, "recall": rec,
            "f1": f1, "iou": iou}


# --------------------------------------------------------------------------- #
# Area increase  (predicted & true) vs the prior-day perimeter
# --------------------------------------------------------------------------- #
def _areas(mask_bool, pixel_area_m2):
    m2 = int(np.count_nonzero(mask_bool)) * pixel_area_m2
    return m2 / M2_PER_HA, m2 / M2_PER_KM2


def area_increase(
    pred_prob,
    target,
    prev_fire,
    threshold: float = THRESHOLD,
    pixel_area_m2: float = PIXEL_AREA_M2,
) -> dict:
    """Predicted and ground-truth fire-area growth relative to the previous day.

        prev_fire : boolean full-image mask (raw polygons_feature == 1)
        net       : area(fire) - area(prev)          (can be negative)
        newly     : area(fire & ~prev)               (>= 0)

    Returned in hectares and km^2 for both prediction and target.
    """
    prev = np.squeeze(np.asarray(prev_fire)).astype(bool)
    pred_fire = np.squeeze(np.asarray(pred_prob)) > threshold
    true_fire = np.squeeze(np.asarray(target)) > 0.5

    prev_ha, prev_km2 = _areas(prev, pixel_area_m2)
    out = {"prev_ha": prev_ha, "prev_km2": prev_km2}
    for name, fire in (("pred", pred_fire), ("true", true_fire)):
        fire_ha, fire_km2 = _areas(fire, pixel_area_m2)
        new_ha, new_km2 = _areas(fire & ~prev, pixel_area_m2)
        out[f"{name}_net_ha"] = fire_ha - prev_ha
        out[f"{name}_net_km2"] = fire_km2 - prev_km2
        out[f"{name}_newly_burned_ha"] = new_ha
        out[f"{name}_newly_burned_km2"] = new_km2
    return out


# --------------------------------------------------------------------------- #
# Raw previous-day perimeter
# --------------------------------------------------------------------------- #
def prev_fire_relpath(incident: str, date: str) -> str:
    """Path (relative to root_path) of the raw previous-day polygon raster.
    File contains 1-or-NaN."""
    return f"data/perimeters/polygons/{incident}/{date}/feature.tif"


def prev_fire_mask_from_raw(raw_raster) -> np.ndarray:
    """Raw polygons_feature is 1-or-NaN -> boolean previous-day fire mask."""
    arr = np.squeeze(np.asarray(raw_raster))
    return np.isfinite(arr) & (arr == 1)
