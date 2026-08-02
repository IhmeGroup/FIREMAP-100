import logging
import os
from pathlib import Path
from typing import Optional

from wildfire_spread import metrics as M
from wildfire_spread.viz.base_plotters import BaseFeaturePlotter
from wildfire_spread.viz.base_plotters import BaseTaskPlotter

import numpy as np
import torch

import matplotlib.pyplot as plt


logger = logging.getLogger(__name__)


def _tile_task_metrics(
    task_name: str,
    pred_tile: np.ndarray,
    target_tile: np.ndarray,
    smoky_threshold: float,
) -> dict[str, dict[str, float]]:
    """Per-tile metrics computed directly from the (2-D) tile arrays via the
    metrics.py primitives -- no dummy-tensor round-trip through compute_metrics.

    Returns a `{task_name: {...}}` dict shaped for
    ``BaseTaskPlotter.get_prediction_title``. Only the requested task is
    computed (the grid loops one task at a time).

        polygon : `pred_tile` is a PROBABILITY, `target_tile` is binary.
        pm25    : both arrays are normalized-log; denormalize to physical
                  ug/m^3 before scoring so RMSE is in real units.
    """
    if task_name == "pm25":
        return {
            "pm25": M.pm25_metrics(
                M.denormalize_pm25(pred_tile),
                M.denormalize_pm25(target_tile),
                smoky_threshold=smoky_threshold,
            )
        }
    return {task_name: M.polygon_metrics(pred_tile, target_tile)}


def visualize_image_grid(
    predictions: dict[str, torch.Tensor | np.ndarray],
    targets: dict[str, torch.Tensor | np.ndarray],
    metadata: list[dict[str, any]],
    task_plotters: list[BaseTaskPlotter],
    feature_plotters: list[BaseFeaturePlotter],
    save_dir: str,
    threshold: float = 0.5,
    features: Optional[dict[str, torch.Tensor | np.ndarray]] = None,
    denorm_stats: Optional[dict] = None,
    max_images: int = 5,
    smoky_threshold: float = 35.0,
) -> None:
    """Handles tiled grid visualizations for multiple images and tasks.

    Args:
        predictions: Dict mapping task name to a tensor/array of tiled
            predictions.
        targets: Dict mapping task name to a tensor/array of tiled targets.
        metadata: List of metadata dicts, one for each tile in the batch.
        task_plotters: A list of instantiated TaskPlotter objects to use
            for visualization.
        feature_plotters: A list of instantiated FeaturePlotter objects.
        save_dir: The directory where the output PNG files will be saved.
        threshold: The float threshold used for binary classification tasks.
        features: Optional dict mapping feature name to a tensor/array of
            tiled features.
        denorm_stats: Optional dict with denormalization stats for metrics
            (e.g., PM2.5).
        max_images: The maximum number of images to visualize to prevent
            creating too many files.
    """
    if not task_plotters:
        print("Warning: No task plotters provided. Skipping visualization.")
        return

    # --- 1. Data Preparation and Input Validation ---
    def to_numpy_dict(
        data_dict: dict[str, torch.Tensor | np.ndarray]
    ) -> dict[str, np.ndarray]:
        return {
            key: value.cpu().numpy()
            if isinstance(value, torch.Tensor)
            else value
            for key, value in data_dict.items()
        }

    preds_np = to_numpy_dict(predictions)
    targs_np = to_numpy_dict(targets)
    feats_np = to_numpy_dict(features) if features else {}

    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # --- 2. Discover Unique Image Keys ---
    all_image_keys = sorted(
        list(set((m['incident'], m['date']) for m in metadata))
    )
    if not all_image_keys:
        print("Warning: No image keys found in metadata. Skipping.")
        return

    keys_to_visualize = all_image_keys[:max_images]
    print(
        f"Found {len(all_image_keys)} images. Visualizing up to "
        f"{max_images}: {keys_to_visualize}"
    )

    # --- 3. Outer Loop: Iterate Through Each Image ---
    for image_key in keys_to_visualize:
        incident, date = image_key

        tile_info = [
            {"idx": i, "row": m["tile_row"], "col": m["tile_col"]}
            for i, m in enumerate(metadata)
            if (m["incident"], m["date"]) == image_key and m.get("is_tiled")
        ]
        if not tile_info:
            print(f"Warning: No tiled data for image {image_key}. Skipping.")
            continue

        grid_rows = max(ti["row"] for ti in tile_info) + 1
        grid_cols = max(ti["col"] for ti in tile_info) + 1

        # --- 4. Inner Loop: Iterate Through Each Task to Create a Figure ---
        for task_plotter in task_plotters:
            task_name = task_plotter.task_name
            print(f"  - Generating '{task_name}' plot for image {image_key}...")

            # --- 5. Figure and Grid Setup ---
            num_plot_cols = len(feature_plotters) + 3
            fig = plt.figure(figsize=(4 * num_plot_cols, 4 * grid_rows))
            fig.suptitle(
                f"Tiled View: {incident} - {date}\n"
                f"Task: {task_name.upper()} | Grid: {grid_rows}x{grid_cols}",
                fontsize=16,
                fontweight='bold',
            )

            gs = fig.add_gridspec(
                grid_rows, grid_cols * num_plot_cols, hspace=0.4, wspace=0.1
            )

            # --- 6. Innermost Loop: Plot Each Tile ---
            for ti in tile_info:
                idx, tile_row, tile_col = ti["idx"], ti["row"], ti["col"]
                base_col_idx = tile_col * num_plot_cols

                pred_tile = preds_np[task_name][idx, 0]
                target_tile = targs_np[task_name][idx, 0]

                tile_metrics = _tile_task_metrics(
                    task_name, pred_tile, target_tile, smoky_threshold
                )

                # A. Plot Features
                for i, feat_plotter in enumerate(feature_plotters):
                    ax = fig.add_subplot(gs[tile_row, base_col_idx + i])
                    feat_data = feats_np.get(feat_plotter.feature_name, [])[idx]
                    feat_plotter.plot(ax, feat_data)

                    title = (f"[{tile_row},{tile_col}]\n"
                             f"{feat_plotter.display_title}")
                    if i > 0:
                        title = feat_plotter.display_title
                    ax.set_title(title, fontsize=9)

                # B. Plot Ground Truth
                offset = len(feature_plotters)
                ax = fig.add_subplot(gs[tile_row, base_col_idx + offset])
                task_plotter.plot(ax, 'ground_truth', target_tile)
                title = "Ground Truth"
                if not feature_plotters:
                    title = f"[{tile_row},{tile_col}]\n{title}"
                ax.set_title(title, fontsize=9)

                # C. Plot Prediction
                ax = fig.add_subplot(gs[tile_row, base_col_idx + offset + 1])
                pred_title = task_plotter.get_prediction_title(tile_metrics)

                pred_to_plot = pred_tile
                if task_name != 'pm25':
                    pred_to_plot = (pred_tile > threshold)
                task_plotter.plot(ax, 'prediction', pred_to_plot)
                ax.set_title(pred_title, fontsize=9)

                # D. Plot Error
                ax = fig.add_subplot(gs[tile_row, base_col_idx + offset + 2])
                error_map = task_plotter.get_error(
                    pred_tile, target_tile, threshold
                )
                task_plotter.plot(ax, 'error', error_map)
                ax.set_title("Error", fontsize=9)

            # --- 7. Save and Clean Up ---
            save_path = Path(save_dir) / f"tiles_{incident}_{date}_{task_name}.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)


def visualize_reassembled_image(
    records: dict[tuple, dict],
    per_sample_stats: dict[tuple, dict],
    image_keys: list[tuple[str, str]],
    task_plotters: list[BaseTaskPlotter],
    feature_plotters: list[BaseFeaturePlotter],
    save_dir: str,
    threshold: float = 0.5,
) -> None:
    """Matrix plot (one row per reassembled image) from display-ready records.

    Consumes the same records that get pickled into the regeneration cache, so
    figures can be recreated from cache without re-inferring. Every array in a
    record is 2-D (H, W) and in physical/display units already:

        <task>_pred / <task>_target : polygon = probability / binary,
                                      pm25    = ug/m^3 (NaN preserved)
        prev_fire                   : boolean mask
        features                    : {feature_name: 2-D array}

    Prediction-title metrics come straight from `per_sample_stats[key]` (shaped
    `{'polygon': {...}, 'pm25': {...}, 'area': {...}}`) -- no dummy-tensor
    round-trip through compute_metrics.

    Args:
        records: {(incident, date): display_record}.
        per_sample_stats: {(incident, date): stats} at the active smoky_threshold.
        image_keys: Ordered (incident, date) tuples -> figure rows.
        task_plotters: Instantiated TaskPlotter objects (one figure each).
        feature_plotters: Instantiated FeaturePlotter objects (leading columns).
        save_dir: Output directory for the PNGs.
        threshold: Binary threshold for segmentation predictions.
    """
    if not task_plotters or not image_keys:
        print("Warning: No tasks or images to visualize. Skipping.")
        return

    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # --- 1. Outer Loop: Iterate Through Each Task ---
    for task_plotter in task_plotters:
        task_name = task_plotter.task_name
        print(f"Generating reassembled matrix plot for task: '{task_name}'...")

        # --- 2. Figure and Grid Setup ---
        num_rows = len(image_keys)
        num_cols = len(feature_plotters) + 3  # Features + GT + Pred + Error

        fig, axes = plt.subplots(
            num_rows,
            num_cols,
            figsize=(5 * num_cols, 5 * num_rows),
            squeeze=False, # Always return a 2D array for axes
        )
        fig.suptitle(
            f"Reassembled Images: Task '{task_name.upper()}'",
            fontsize=20,
            fontweight='bold',
        )

        # --- 3. Inner Loop: Iterate Through Each Image (Row) ---
        for i, image_key in enumerate(image_keys):
            incident, date = image_key
            record = records[image_key]

            # 2-D physical/display arrays for the current task
            pred_data = record[f"{task_name}_pred"]
            target_data = record[f"{task_name}_target"]

            # Metrics for titles come from the precomputed per-sample stats
            image_metrics = per_sample_stats[image_key]
            feats = record.get("features", {})

            # Set a y-label on the first column to identify the row
            row_label = f"{incident}\n{date}"
            axes[i, 0].set_ylabel(row_label, fontsize=14, rotation=0,
                                  labelpad=80, va='center')

            # --- 4. Plot Each Column in the Current Row ---

            # A. Plot Features
            for j, feat_plotter in enumerate(feature_plotters):
                ax = axes[i, j]
                feat_data = feats.get(
                    feat_plotter.feature_name, np.zeros_like(pred_data)
                )
                feat_plotter.plot(ax, feat_data)
                if i == 0:  # Set column headers on the first row
                    ax.set_title(feat_plotter.display_title, fontsize=16)

            # B. Plot Ground Truth
            offset = len(feature_plotters)
            ax = axes[i, offset]
            task_plotter.plot(ax, 'ground_truth', target_data)

            # For first row, create full plot tile
            sup_info = task_plotter.get_target_title(target_data) 
            if i == 0:
                ax.set_title(
                    f"Ground Truth\n{incident} - {date}\n{sup_info}",
                    fontsize=16
                )
            else:
                # Subsequent rows only contain row-specific info
                ax.set_title(f"{incident} - {date}\n{sup_info}", fontsize=16)

            # C. Plot Prediction
            ax = axes[i, offset + 1]
            pred_title = task_plotter.get_prediction_title(image_metrics)

            pred_to_plot = pred_data
            if task_name != 'pm25': # Plot binary for segmentation tasks
                pred_to_plot = (pred_data > threshold)
            task_plotter.plot(ax, 'prediction', pred_to_plot)
            if i == 0:
                ax.set_title(pred_title, fontsize=16)
            else: # Update titles for other rows with their specific metrics
                ax.set_title(pred_title, fontsize=12)


            # D. Plot Error
            ax = axes[i, offset + 2]
            error_map = task_plotter.get_error(
                pred_data, target_data, threshold
            )

            task_plotter.plot(ax, 'error', error_map)

            # Compute additional stats for polygon prediction for plot title
            if task_name == "polygon":
                num_fp = np.sum(error_map > 0)
                num_fn = np.sum(error_map < 0)
                num_correct = np.sum(error_map == 0)
                title_str = (
                    "{}"
                    "FP: {:,} (red), FN: {:,} (blue)\n"
                    "Correct: {:,} "
                    "({:.1%})"
                ).format(
                    "Error Map\n" if i == 0 else "",
                    num_fp,
                    num_fn,
                    num_correct,
                    num_correct / error_map.size,
                )
                ax.set_title(title_str, fontsize=16)
            else:
                ax.set_title("Error Map", fontsize=16)

        # --- 5. Final Adjustments and Saving ---
        plt.tight_layout(rect=[0.02, 0, 1, 0.97]) # Adjust for suptitle
        save_path = Path(save_dir) / f"reassembled_{task_name}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
