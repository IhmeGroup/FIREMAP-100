"""
Tile reassembly utilities for wildfire prediction inference.

This module provides functions to reassemble tiled predictions back into
full-size images for evaluation and visualization.
"""

import logging
from typing import Any, Optional, Union

from wildfire_spread.feature_manifest import CATEGORICAL_FEATURES
from wildfire_spread.feature_manifest import get_feature_channel_mapping
from wildfire_spread.feature_manifest import NORMALIZATION_VALUES
from wildfire_spread.model import CNNAutoencoder
from wildfire_spread import inference_postprocess as pp
from wildfire_spread.viz.base_plotters import get_feature_plotters
from wildfire_spread.viz.base_plotters import PolygonPlotter
from wildfire_spread.viz.base_plotters import PM25Plotter
from wildfire_spread.viz.visualizer import visualize_image_grid
from wildfire_spread.viz.visualizer import visualize_reassembled_image

import numpy as np
import torch
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wildfire_spread.viz import plot_spec
from wildfire_spread.json_utils import make_json_serializable

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _reassemble_single_output(
    data_array: np.ndarray,
    metadata: list[dict],
    sample_size: int,
    tile_size: int,
    tiles_per_dim: int,
) -> dict[tuple, np.ndarray]:
    """
    Helper to reassemble tiles for a single data array (e.g., one output type).
    Preserves the singleton channel dimension in the reassembled output.
    """
    images = {}
    tile_counts = {}
    expected_tile_shape = (1, tile_size, tile_size)

    for idx, meta in enumerate(metadata):
        if not meta.get("is_tiled", False):
            continue

        key = (meta["incident"], meta["date"])
        tile_row, tile_col = meta["tile_row"], meta["tile_col"]

        # Initialize storage for the new image if it's the first tile we see
        if key not in images:
            images[key] = {
                "data": np.zeros((1, sample_size, sample_size),
                                 dtype=np.float32),
                "tile_mask": np.zeros((tiles_per_dim, tiles_per_dim),
                                      dtype=bool),
            }
            tile_counts[key] = 0

        # Validate tile and check for duplicates
        tile = data_array[idx]
        if tile.shape != expected_tile_shape:
            if tile.shape == (tile_size, tile_size):
                logger.debug(f"  Tile for incident {key[0]} on date {key[1]} "
                             f"has shape {tile.shape}, which is not "
                             f"{expected_tile_shape}. If this is a feature, "
                             f"this is expected.")
            else:
                raise ValueError(
                    f"Tile at index {idx} has shape {tile.shape}, "
                    f"but expected {expected_tile_shape}"
                )
        if images[key]["tile_mask"][tile_row, tile_col]:
            raise ValueError(f"Duplicate tile for {key} at "
                             f"[{tile_row}, {tile_col}]")

        # Place the 2D tile data into the correct location in the 3D image array
        row_start, col_start = tile_row * tile_size, tile_col * tile_size
        row_end, col_end = row_start + tile_size, col_start + tile_size

        images[key]["data"][0, row_start:row_end, col_start:col_end] = tile[0]
        images[key]["tile_mask"][tile_row, tile_col] = True
        tile_counts[key] += 1

    # Final validation for completeness
    expected_tiles = tiles_per_dim ** 2
    for key, count in tile_counts.items():
        if count != expected_tiles:
            raise ValueError(f"Incomplete image {key}: "
                             f"Found {count}/{expected_tiles} tiles.")

    return {key: img["data"] for key, img in images.items()}


def reassemble_tiles_to_images(
    predictions: dict[str, torch.Tensor | np.ndarray],
    targets: dict[str, torch.Tensor | np.ndarray],
    metadata: list[dict],
    sample_size: int = 1024,
    tile_size: Optional[int] = None,
    features: Optional[dict[str, torch.Tensor | np.ndarray]] = None,
) -> tuple[dict, dict, list, Optional[dict]]:
    """
    Reassemble tiled data into full-size images.

    Takes predictions and targets from individual tiles and reconstructs the
    original full-size images by placing each tile at its correct position.
    Optionally also reassembles input features for visualization.

    Args:
        predictions: Prediction arrays, shape [N_tiles, 1, tile_H, tile_W]
                    Can be numpy array or torch tensor
        targets: Target arrays, shape [N_tiles, 1, tile_H, tile_W]
                Can be numpy array or torch tensor
        metadata: List of metadata dicts, one per tile, containing:
                 - 'incident': Incident name
                 - 'date': Date string
                 - 'tile_row': Row index of tile
                 - 'tile_col': Column index of tile
                 - 'tile_size': Size of the tile
                 - 'is_tiled': Boolean indicating if tiled
        sample_size: Original image size (e.g., 1024)
        tile_size: Expected tile size (if None, inferred from metadata)
        features: Optional dict mapping feature names to feature arrays
          Each array shape: [N_tiles, tile_H, tile_W]

    Returns:
        Tuple of (reassembled_predictions, reassembled_targets, image_keys):
        - reassembled_predictions: Dict mapping (incident, date) to prediction
            array. Each array shape [1, sample_size, sample_size]
        - reassembled_targets: Dict mapping (incident, date) to target array
            Each array shape [1, sample_size, sample_size]
        - image_keys: List of (incident, date) tuples in order
        - reassembled_features: Dict mapping feature_name to dict of
            (incident, date) -> array [sample_size, sample_size] or None if
            features not provided

    Raises:
        ValueError: If metadata is inconsistent or tiles don't fit properly
    """
    output_keys = list(predictions.keys())
    num_samples = len(metadata)
    logging.info(f"  Begin reassembly for {num_samples} tiles and outputs: "
                 f"{output_keys}")

    # Convert to numpy
    def to_numpy_dict(
        data_dict: dict[str, torch.Tensor | np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Convert inputs to Numpy on CPU"""
        np_dict = {}
        for key, value in data_dict.items():
            if isinstance(value, torch.Tensor):
                np_dict[key] = value.cpu().numpy()
            else:
                np_dict[key] = value
            if len(np_dict[key]) != num_samples:
                raise ValueError(
                    f"Length of data for key `{key}` ({len(np_dict[key])}) "
                    f"does not match metadata length ({num_samples})."
            )
        return np_dict

    predictions_np, targets_np = [to_numpy_dict(d)
                                  for d in (predictions, targets)]
    features_np = to_numpy_dict(features) if features else None

    # Non-tiled case
    if not any(m.get("is_tiled", False) for m in metadata):
        logger.warning("No tiled samples found. "
                       "Reorganizing full images by key.")

        final_preds, final_targets, final_features = {}, {}, {}
        all_img_keys = set()

        for idx, meta in enumerate(metadata):
            img_key = (meta['incident'], meta['date'])
            all_img_keys.add(img_key)

            # Initialize nested dicts on first encounter
            if img_key not in final_preds:
                final_preds[img_key] = {}
                final_targets[img_key] = {}
                if features_np: final_features[img_key] = {}

            # Populate data
            for key in output_keys:
                final_preds[img_key][key] = predictions_np[key][idx]
                final_targets[img_key][key] = targets_np[key][idx]
            if features_np:
                for key in features_np:
                    final_features[img_key][key] = features_np[key][idx]

        return (
            final_preds,
            final_targets,
            sorted(list(all_img_keys)),
            final_features if features_np else None
        )

    if tile_size is None:
        tile_sizes = {
            m["tile_size"]
            for m in metadata if m.get("is_tiled") and m.get("tile_size")
        }
        if len(tile_sizes) != 1:
            raise ValueError(f"Could not infer a single, consistent tile_size: "
                             f"{tile_sizes}")
        tile_size = tile_sizes.pop()

    if sample_size % tile_size != 0:
        raise ValueError(f"tile_size ({tile_size}) must perfectly divide "
                         f"sample_size ({sample_size})")

    tiles_per_dim = sample_size // tile_size
    logger.info(f"Reassembling with {tiles_per_dim}x{tiles_per_dim} grid of "
                f"{tile_size}x{tile_size} tiles.")

    def _create_empty_image_dict(keys, shape, dtype):
        """Creates a dictionary of named, empty NumPy arrays."""
        return {key: np.zeros(shape, dtype=dtype) for key in keys}

    final_preds, final_targets, final_features = {}, {}, {}

    for idx, meta in enumerate(metadata):
        if not meta.get("is_tiled", False):
            continue

        img_key = (meta["incident"], meta["date"])
        tile_row, tile_col = meta["tile_row"], meta["tile_col"]

        # If this is the first tile for an image, create all necessary empty
        # arrays
        if img_key not in final_preds:
            shape = (1, sample_size, sample_size)
            dtype = np.float32

            final_preds[img_key] = _create_empty_image_dict(
                predictions_np.keys(), shape, dtype
            )
            final_targets[img_key] = _create_empty_image_dict(
                targets_np.keys(), shape, dtype
            )
            if features_np:
                final_features[img_key] = _create_empty_image_dict(
                        features_np.keys(), shape, dtype
                )

        # Calculate where to place the tile
        row_start, col_start = tile_row * tile_size, tile_col * tile_size
        row_end, col_end = row_start + tile_size, col_start + tile_size

        # Place tiles for predictions, targets, and features in one go
        for key, data_array in predictions_np.items():
            final_preds[img_key][key][
                0, row_start:row_end, col_start:col_end
            ] = data_array[idx][0]

        for key, data_array in targets_np.items():
            final_targets[img_key][key][
                0, row_start:row_end, col_start:col_end
            ] = data_array[idx][0]

        if features_np:
            for key, data_array in features_np.items():
                final_features[img_key][key][
                    0, row_start:row_end, col_start:col_end
                ] = data_array[idx]

    image_keys = sorted(final_preds.keys())

    logger.info(f"Successfully reassembled {len(image_keys)} images from "
                f"{num_samples} tiles.")

    return final_preds, final_targets, image_keys, final_features


def run_inference_with_reassembly(
    model: CNNAutoencoder,
    dataloader: DataLoader,
    device: torch.device,
    sample_size: int = 1024,
    tile_size: Optional[int] = None,
    threshold: float = 0.5,
    save_tile_predictions: bool = False,
    save_reassembled_predictions: bool = True,
    output_dir: Optional[str] = None,
    visualize_tiles: bool = False,
    visualize_reassembled: bool = True,
    num_visualizations: int = 4,
    show_probability: bool = False,
    features_to_visualize: Optional[list[str]] = None,
    feature_title: Optional[dict[str, str]] = None,
    smoky_threshold: float = 35.0,
) -> dict[str, Any]:
    """
    Run inference on tiled data and reassemble into full images.

    This is the main orchestrator function that:
    1. Runs inference on all tiles
    2. Reassembles tiles into full images
    3. Computes both tile-level and full-image metrics
    4. Creates visualizations
    5. Saves results

    Args:
        model: The neural network model (should be in eval mode)
        dataloader: DataLoader providing tiled data
        device: Device to run inference on
        sample_size: Original image size (e.g., 1024)
        tile_size: Size of tiles (if None, inferred from metadata)
        threshold: Threshold for binary predictions
        save_tile_predictions: Whether to save individual tile predictions
        save_reassembled_predictions: Whether to save reassembled predictions
        output_dir: Directory to save outputs (required if saving anything)
        visualize_tiles: Whether to create tile-grid visualizations
        visualize_reassembled: Whether to create full-image visualizations
        num_visualizations: Number of images to visualize
        show_probability: Whether to show probability maps in visualizations
        features_to_visualize: List of feature names to visualize (e.g., 
            ["data/perimeters/polygons_feature", "hrrr_TMP"])
        feature_title: Mapping to overwrite specific feature names with custom
            names for titles in plots
        smoky_threshold: ug/m^3 boundary for the clear-vs-smoky split

    Returns:
        Dictionary containing:
        - 'tile_predictions': Predictions for individual tiles
             [N_tiles, 1, H, W]
        - 'tile_targets': Targets for individual tiles [N_tiles, 1, H, W]
        - 'tile_metadata': List of metadata dicts
        - 'tile_metrics': Metrics computed on tiles
        - 'reassembled_predictions': Dict of reassembled predictions
        - 'reassembled_targets': Dict of reassembled targets
        - 'image_keys': List of (incident, date) tuples
        - 'full_image_metrics': Metrics computed on full images

    Raises:
        ValueError: If saving is requested but output_dir is None
    """
    import os
    from tqdm import tqdm

    # Validate inputs
    if (save_tile_predictions or save_reassembled_predictions or 
        visualize_tiles or visualize_reassembled):
        if output_dir is None:
            raise ValueError(
                "output_dir must be provided when saving predictions or "
                "visualizations"
            )
        os.makedirs(output_dir, exist_ok=True)

    logger.info("=" * 70)
    logger.info("Running inference with reassembly")
    logger.info("=" * 70)

    # Prepare feature extraction
    feature_info = None
    all_features_data = None

    # Always add previous-day's polygons to compute spread metrics
    if "data/perimeters/polygons_feature" not in features_to_visualize:
        features_to_visualize += ["data/perimeters/polygons_feature"]
        logger.info(" Added previous-day fire polygons to compute spread "
                    "metrics")

    if features_to_visualize is not None and len(features_to_visualize) > 0:
        logger.info(f"\nFeature visualization requested for: "
                    f"{features_to_visualize}")

        # Get feature names from dataset
        continuous_names = dataloader.dataset.continuous_feature_names
        categorical_names = dataloader.dataset.categorical_feature_names

        # Get channel mapping
        feature_info = get_feature_channel_mapping(
            feature_names=features_to_visualize,
            continuous_feature_names=continuous_names,
            categorical_feature_names=categorical_names,
            on_missing="warn",
        )

        for feat_name, info in feature_info.items():
            logger.info(f"  {feat_name}: {info['type']}, channel "
                        f"{info['channel']}")

        # Initialize storage for features
        all_features_data = {
            feat_name: [] for feat_name in feature_info.keys()
        }

        # Create default labels if not provided
        if feature_title is None:
            feature_title = {feat: feat for feat in features_to_visualize}
        else:
            # Fill in missing labels with feature name
            for feat in features_to_visualize:
                if feat not in feature_title:
                    feature_title[feat] = feat

    # -------------------------------------------------------------------------
    # Step 1: Run inference on tiles
    # -------------------------------------------------------------------------
    logger.info("\nStep 1: Running inference on tiles...")

    model.eval()

    all_predictions = {"polygon": [], "pm25": []}
    all_targets = {"polygon": [], "pm25": []}
    all_metadata = []

    with torch.no_grad():
        for features, labels_dict, metadata in tqdm(dataloader,
                                                    desc="Inference"):
            # Move features to device
            features_device = {
                "continuous": features["continuous"].to(device),
                "categorical": (
                    features["categorical"].to(device)
                    if features["categorical"].numel() > 0
                    else features["categorical"]
                )
            }

            targets_polygon = labels_dict[
                "polygon"
            ].unsqueeze(1).float().to(device)
            targets_pm25 = labels_dict[
                "MASSDEN"
            ].unsqueeze(1).float().to(device)

            # Forward pass
            outputs = model(features_device)
            #predictions = torch.sigmoid(outputs)

            # Store results
            all_predictions["polygon"].append(outputs["polygon"])
            all_predictions["pm25"].append(outputs["pm25"])
            all_targets["polygon"].append(targets_polygon)
            all_targets["pm25"].append(targets_pm25)

            # Store metadata (convert from batched format)
            batch_size = len(features["continuous"])
            for i in range(batch_size):
                meta_dict = {
                    "incident": metadata["incident"][i],
                    "date": metadata["date"][i],
                    "tile_row": (
                        make_json_serializable(metadata['tile_row'][i])
                    ),
                    "tile_col": (
                        make_json_serializable(metadata['tile_col'][i])
                    ),
                    "tile_size": (
                        make_json_serializable(metadata['tile_size'][i])
                    ),
                    "is_tiled": metadata["is_tiled"][i],
                }
                all_metadata.append(meta_dict)

            # Extract requested features
            if feature_info is not None:
                for feat_name, info in feature_info.items():
                    if info['type'] == 'continuous':
                        # Extract from continuous features
                        feat_data = (
                            features['continuous'][:, info['channel'], :, :]
                            .cpu().numpy())
                    else:
                        # Extract from categorical features
                        feat_data = (
                            features['categorical'][:, info['channel'], :, :]
                            .cpu().numpy())

                    all_features_data[feat_name].append(feat_data)

    # Concatenate predictions and targets
    tile_predictions = {
        "polygon": torch.cat(all_predictions["polygon"], dim=0),
        "pm25": torch.cat(all_predictions["pm25"], dim=0),
    }
    tile_targets = {
        "polygon": torch.cat(all_targets["polygon"], dim=0),
        "pm25": torch.cat(all_targets["pm25"], dim=0),
    }

    logger.info(f"  Processed {len(tile_predictions['polygon'])} tiles")
    logger.info(f"  Tile shape: {tile_predictions['polygon'].shape}")

    # Concatenate features if collected
    if all_features_data is not None:
        for feat_name in feature_info.keys():
            all_features_data[feat_name] = np.concatenate(
                all_features_data[feat_name], axis=0
            )
            logger.info(f"  Feature '{feat_name}' shape: "
                        f"{all_features_data[feat_name].shape}")

    # -------------------------------------------------------------------------
    # Step 2: Compute tile-level metrics
    # -------------------------------------------------------------------------
    logger.info("\nStep 2: Computing tile-level metrics...")

    from wildfire_spread.training_loop import compute_metrics
    from wildfire_spread.training_loop import compute_spread_metrics

    # NO LONGER APPLY INVERSE SIGMOID SINCE torch.sigmoid is commented out!!!!
    # Apply inverse sigmoid to get logits (compute_metrics expects logits)
    #logits = torch.logit(tile_predictions["polygon"].clamp(1e-7, 1 - 1e-7))

    # tile_metrics = compute_metrics(logits, target_tensor)
    tile_metrics = compute_metrics(
        tile_predictions,
        tile_targets,
        denorm_stats=NORMALIZATION_VALUES["hrrr_MASSDEN"])

    # Compute spread-only metrics (previously-non-fire pixels)
    all_prev_fire = all_features_data["data/perimeters/polygons_feature"]
    prev_fire_tensor = torch.from_numpy(all_prev_fire).unsqueeze(1)

    spread_metrics = compute_spread_metrics(
        tile_predictions["polygon"], tile_targets["polygon"], prev_fire_tensor
    )
    tile_metrics["polygon"].update(spread_metrics)

    logger.info(f"  Tile-level Polygon AUC-PR: "
                f"{tile_metrics['polygon']['auc_pr']:.4f}")
    logger.info(f"  Tile-level Polygon Precision: "
                f"{tile_metrics['polygon']['precision']:.4f}")
    logger.info(f"  Tile-level Polygon Recall: "
                f"{tile_metrics['polygon']['recall']:.4f}")
    logger.info(f"  Tile-level Spread AUC-PR: "
                f"{tile_metrics['polygon']['spread_auc_pr']:.4f}")
    logger.info(f"  Tile-level Spread Precision: "
                f"{tile_metrics['polygon']['spread_precision']:.4f}")
    logger.info(f"  Tile-level Spread Recall: "
                f"{tile_metrics['polygon']['spread_recall']:.4f}")
    logger.info(f"  Tile-level PM2.5 RMSE: "
                f"{tile_metrics['pm25']['rmse']:.4f}")

    # -------------------------------------------------------------------------
    # Step 3: Reassemble tiles into full images
    # -------------------------------------------------------------------------
    logger.info("\nStep 3: Reassembling tiles into full images...")

    (
        reassembled_preds,
        reassembled_targets,
        image_keys,
        reassembled_features,
    ) = reassemble_tiles_to_images(
        predictions=tile_predictions,
        targets=tile_targets,
        metadata=all_metadata,
        sample_size=sample_size,
        tile_size=tile_size,
        features=all_features_data,
    )

    logger.info(f"  Reassembled {len(image_keys)} images")
    if reassembled_features is not None:
        logger.info(f"  Reassembled {len(reassembled_features[image_keys[0]])} "
                    f"features")

    # -------------------------------------------------------------------------
    # Step 4: Compute full-image metrics
    # -------------------------------------------------------------------------
    logger.info("\nStep 4: Computing full-image metrics...")

    # Collect keys for predicted quantities, i.e., `polygon`, `pm25`
    output_keys = list(reassembled_preds[image_keys[0]].keys())
    logger.info(f"Preparing {len(image_keys)} full images for metric "
                f"computation on keys: {output_keys}")

    preds_tensor_dict = {}
    targets_tensor_dict = {}

    for key in output_keys:
        # Create a list of [1, H, W] arrays for this key
        pred_list = [
            reassembled_preds[img_key][key] for img_key in image_keys
        ]
        target_list = [
            reassembled_targets[img_key][key] for img_key in image_keys
        ]

        # Stack into a [N, 1, H, W] array and convert to tensor
        preds_tensor_dict[key] = torch.from_numpy(np.concatenate(pred_list,
                                                                 axis=0))
        targets_tensor_dict[key] = torch.from_numpy(np.concatenate(target_list,
                                                                   axis=0))

    # Compute polygon and PM2.5 metrics
    full_image_metrics = compute_metrics(
        predictions=preds_tensor_dict,
        targets=targets_tensor_dict,
        denorm_stats=NORMALIZATION_VALUES["hrrr_MASSDEN"],
    )

    # For spread metrics, get polygons_feature from all samples and convert to
    # torch.Tensor of shape [N, 1, H, W]
    prev_polygon = [
        reassembled_features[img_key]["data/perimeters/polygons_feature"]
        for img_key in image_keys
    ]
    prev_polygon_tensor = torch.from_numpy(
        np.concatenate(prev_polygon, axis=0)
    )

    # Compute spread metrics
    full_image_spread_metrics = compute_spread_metrics(
        predictions=preds_tensor_dict["polygon"],
        targets=targets_tensor_dict["polygon"],
        prev_fire_masks=prev_polygon_tensor,
    )

    full_image_metrics["polygon"].update(full_image_spread_metrics)

    # -------------------------------------------------------------------------
    # Step 4b: Build display-ready records + per-sample stats (physical units)
    # -------------------------------------------------------------------------
    # These records ARE the regeneration-cache unit (see inference_postprocess).
    # Each record holds 2D physical arrays (polygon probability, pm25 ug/m^3),
    # the raw prev-fire mask, and any requested display features. Per-sample
    # stats are recomputed from the pixel arrays, so a cached run can later be
    # re-analyzed at a different smoky_threshold without re-inferring.
    logger.info("\nStep 4b: Building display records and per-sample stats...")
    logger.info(f"  smoky_threshold = {smoky_threshold} ug/m^3")

    display_records: dict[tuple, dict] = {}
    per_sample_stats: dict[tuple, dict] = {}

    for img_key in image_keys:
        incident, date = img_key

        # Raw previous-day perimeter straight from storage (bypasses
        # __getitem__/embedding). build_display_record hard-checks that its
        # shape matches the reassembled image and raises on mismatch.
        prev_fire = pp.read_prev_fire(dataloader.dataset, incident, date)

        record = pp.build_display_record(
            pred_raw=reassembled_preds[img_key],
            target_raw=reassembled_targets[img_key],
            prev_fire=prev_fire,
            features=(reassembled_features or {}).get(img_key),
        )
        display_records[img_key] = record
        per_sample_stats[img_key] = pp.compute_sample_stats(
            record, smoky_threshold=smoky_threshold
        )

    # Surface the tile-vs-reassembled gap (full-image - tile-level) so the
    # boundary effect from tiling is visible at a glance.
    _gap_keys = ("auc_pr", "precision", "recall", "f1", "iou")
    metric_gap = {
        k: float(full_image_metrics["polygon"].get(k, float("nan"))
                 - tile_metrics["polygon"].get(k, float("nan")))
        for k in _gap_keys
    }
    logger.info("\n  Tile-vs-reassembled gap (full-image - tile-level):")
    for k in _gap_keys:
        logger.info(f"    {k:9s}: {metric_gap[k]:+.4f}")

    # -------------------------------------------------------------------------
    # Step 5: Save predictions
    # -------------------------------------------------------------------------
    if save_tile_predictions or save_reassembled_predictions:
        logger.info("\nStep 5: Saving predictions...")

        if save_tile_predictions:
            tile_dir = os.path.join(output_dir, "tiles")
            os.makedirs(tile_dir, exist_ok=True)

            np.save(os.path.join(tile_dir, "predictions.npy"), tile_predictions)
            np.save(os.path.join(tile_dir, "targets.npy"), tile_targets)

            # Save metadata as JSON
            import json

            # Convert metadata to JSON-serializable format
            serializable_metadata = [
                    make_json_serializable(meta) for meta in all_metadata
            ]

            with open(os.path.join(tile_dir, "metadata.json"), "w") as f:
                json.dump(serializable_metadata, f, indent=2)

            logger.info(f"  Saved tile predictions to: {tile_dir}")

        if save_reassembled_predictions:
            full_dir = os.path.join(output_dir, "full_images")
            os.makedirs(full_dir, exist_ok=True)

            # Save each image separately
            for key in image_keys:
                incident, date = key
                filename = f"{incident}_{date}"

                np.save(
                    os.path.join(full_dir, f"{filename}_prediction.npy"),
                    reassembled_preds[key]
                )
                np.save(
                    os.path.join(full_dir, f"{filename}_target.npy"),
                    reassembled_targets[key]
                )

            # Save image keys
            import json
            with open(os.path.join(full_dir, "image_keys.json"), "w") as f:
                json.dump([list(key) for key in image_keys], f, indent=2)

            logger.info(f"  Saved reassembled predictions to: {full_dir}")

    # -------------------------------------------------------------------------
    # Step 6: Create visualizations
    # -------------------------------------------------------------------------
    if visualize_tiles or visualize_reassembled:
        logger.info("\nStep 6: Creating visualizations...")

        viz_dir = os.path.join(output_dir, "visualizations")
        os.makedirs(viz_dir, exist_ok=True)

        # Plotters are shared by both figure types; define once so the
        # reassembled matrix works even when tile-grid viz is disabled.
        task_plotters = [PolygonPlotter(), PM25Plotter()]
        feature_plotters = get_feature_plotters(feature_info.keys())

        if visualize_tiles:
            logger.info("  Creating tile-grid visualizations...")

            # Tile-grid still works from raw tile arrays: polygon -> probability
            # for display; per-tile metrics are computed inline in the grid.
            tile_predictions_prob = {
                "polygon": torch.sigmoid(tile_predictions["polygon"]),
                "pm25": tile_predictions["pm25"],
            }
            num_to_viz = min(num_visualizations, len(image_keys))

            visualize_image_grid(
                predictions=tile_predictions_prob,
                targets=tile_targets,
                metadata=all_metadata,
                task_plotters=task_plotters,
                feature_plotters=feature_plotters,
                save_dir=viz_dir,
                threshold=threshold,
                features=all_features_data,
                denorm_stats=NORMALIZATION_VALUES["hrrr_MASSDEN"],
                max_images=num_to_viz,
                smoky_threshold=smoky_threshold,
            )

        if visualize_reassembled:
            logger.info("  Creating full-image visualizations...")

            # Driven entirely by the display records + per-sample stats, i.e.
            # the exact cache unit (same path regenerate_figures() uses).
            visualize_reassembled_image(
                records=display_records,
                per_sample_stats=per_sample_stats,
                image_keys=image_keys,
                task_plotters=task_plotters,
                feature_plotters=feature_plotters,
                save_dir=viz_dir,
                threshold=threshold,
            )

            logger.info(f"    Saved reassembled visualization to: {viz_dir}")

    # -------------------------------------------------------------------------
    # Step 7: Compile results
    # -------------------------------------------------------------------------
    logger.info("\n" + "=" * 70)
    logger.info("Inference with reassembly complete!")
    logger.info("=" * 70)
    logger.info("\nSummary:")
    logger.info(f"  Total tiles processed: {len(tile_predictions)}")
    logger.info(f"  Total images reassembled: {len(image_keys)}")

    if reassembled_features is not None:
        logger.info(
            f"  Features visualized: {list(reassembled_features.keys())}"
        )

    logger.info(f"\n  Tile-level metrics:")
    logger.info(f"    AUC-PR:    {tile_metrics['polygon']['auc_pr']:.4f}")
    logger.info(f"    Precision: {tile_metrics['polygon']['precision']:.4f}")
    logger.info(f"    Recall:    {tile_metrics['polygon']['recall']:.4f}")
    logger.info(f"\n  Full-image metrics:")
    logger.info(f"    AUC-PR:    {full_image_metrics['polygon']['auc_pr']:.4f}")
    logger.info(f"    Precision: {full_image_metrics['polygon']['precision']:.4f}")
    logger.info(f"    Recall:    {full_image_metrics['polygon']['recall']:.4f}")
    logger.info(f"    F1:        {full_image_metrics['polygon']['f1']:.4f}")
    logger.info(f"    IoU:       {full_image_metrics['polygon']['iou']:.4f}")

    if 'spread_auc_pr' in full_image_metrics["polygon"]:
        logger.info(
            f"    Spread AUC-PR:    "
            f"{full_image_metrics['polygon']['spread_auc_pr']:.4f}"
        )
        logger.info(f"    Spread Precision: "
                    f"{full_image_metrics['polygon']['spread_precision']:.4f}")
        logger.info(
            f"    Spread Recall:    "
            f"{full_image_metrics['polygon']['spread_recall']:.4f}"
        )
        logger.info(
            f"    Spread F1:        "
            f"{full_image_metrics['polygon']['spread_f1']:.4f}"
        )
        logger.info(
            f"    Spread IoU:       "
            f"{full_image_metrics['polygon']['spread_iou']:.4f}"
        )
    logger.info("=" * 70)

    # Return all results
    results = {
        "tile_predictions": tile_predictions,
        "tile_targets": tile_targets,
        "tile_metadata": all_metadata,
        "tile_metrics": tile_metrics,
        "reassembled_predictions": reassembled_preds,
        "reassembled_targets": reassembled_targets,
        "image_keys": image_keys,
        "full_image_metrics": full_image_metrics,
        "metric_gap": metric_gap,
        "display_records": display_records,
        "per_sample_stats": per_sample_stats,
        "smoky_threshold": smoky_threshold,
        'reassembled_features': reassembled_features,
        'feature_labels': feature_title,
    }

    return results
