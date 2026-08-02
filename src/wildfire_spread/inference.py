"""Inference module for wildfire spread prediction model."""

import argparse
from datetime import datetime
import json
import os
from typing import Literal, Optional

from wildfire_spread import git_util
from wildfire_spread.config import ExperimentConfig
from wildfire_spread import dataloader
from wildfire_spread.feature_manifest import NORMALIZATION_VALUES
from wildfire_spread.model import create_model
from wildfire_spread.training_loop import compute_metrics
from wildfire_spread import inference_postprocess as pp
from wildfire_spread.viz.base_plotters import get_feature_plotters
from wildfire_spread.viz.base_plotters import PolygonPlotter
from wildfire_spread.viz.base_plotters import PM25Plotter
from wildfire_spread.viz.visualizer import visualize_reassembled_image

import numpy as np
import torch
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt



def load_model_from_checkpoint(checkpoint_path, device):
    """Load model from checkpoint and extract configuration.

    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on

    Returns:
        Dictionary containing:
        - 'checkpoint': Full checkpoint data
        - 'tiling_config': Tiling configuration (enable_tiling, tile_size,
             sample_size)
        - 'hyperparameters': All hyperparameters from checkpoint
        - 'has_tiling_info': Boolean indicating if tiling info is available
    """
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu",
                           weights_only=False)

    # Print checkpoint info
    print(f"\n  Checkpoint info:")
    print(f"    Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"    Train Loss: {checkpoint.get('train_loss_total'):.4f}")
    print(f"    Train Loss Polygon: {checkpoint.get('train_loss_polygon'):.4f}")
    print(f"    Train Loss PM2.5: {checkpoint.get('train_loss_pm25'):.4f}")
    print(f"    Eval Loss: {checkpoint.get('eval_loss_total'):.4f}")
    print(f"    Eval Loss Polygon: {checkpoint.get('eval_loss_polygon'):.4f}")
    print(f"    Eval Loss PM2.5: {checkpoint.get('eval_loss_pm25'):.4f}")
    print(f"    Polygon AUC-PR: {checkpoint.get('polygon_auc_pr'):.4f}")
    print(f"    PM2.5 RMSE: {checkpoint.get('pm25_rmse'):.4f}")
    print(f"    Timestamp: {checkpoint.get('timestamp', 'N/A')}")
    print(f"    Spread AUC-PR: {checkpoint.get('spread_auc_pr', 'N/A')}")
    print(f"    Spread precision: "
          f"{checkpoint.get('spread_precision', 'N/A')}")
    print(f"    Spread recall: {checkpoint.get('spread_recall', 'N/A')}")

    # Get hyperparameters if available
    hyperparams = checkpoint.get("hyperparameters", {})
    print(f"    Hyperparameters: {hyperparams}")

    # Extract tiling configuration
    has_tiling_info = False
    tiling_config = {
        "enable_tiling": False,
        "tile_size": None,
        "sample_size": 1024,  # Default
    }

    if hyperparams:
        # Check if checkpoint has tiling information
        if "enable_tiling" in hyperparams:
            has_tiling_info = True
            tiling_config["enable_tiling"] = hyperparams["enable_tiling"]
            tiling_config["tile_size"] = hyperparams.get("tile_size", None)
            tiling_config["sample_size"] = hyperparams.get("sample_size", 1024)

            print(f"\n  Tiling configuration from checkpoint:")
            print(f"    Enable tiling: {tiling_config['enable_tiling']}")
            if tiling_config["enable_tiling"]:
                print(f"    Tile size: {tiling_config['tile_size']}")
                print(f"    Sample size: {tiling_config['sample_size']}")
                tiles_per_dim = (
                    tiling_config["sample_size"] // tiling_config["tile_size"])
                print(f"    Tiles per image: {tiles_per_dim}x{tiles_per_dim} = "
                      f"{tiles_per_dim**2}")
        else:
            print(f"\n  Warning: Checkpoint missing tiling information")
            print(f"    This may be a legacy checkpoint")
            print(f"    Assuming no tiling (will use config file settings)")
    else:
        print(f"\n  Warning: Checkpoint missing hyperparameters")
        print(f"    Cannot determine training configuration")
        print(f"    Will use config file settings")

    return {
        "checkpoint": checkpoint,
        "tiling_config": tiling_config,
        "hyperparameters": hyperparams,
        "has_tiling_info": has_tiling_info,
    }


def run_inference(
    model,
    dataloader,
    device,
    save_predictions=False,
    predictions_dir=None,
):
    """Run inference on a dataset.

    Args:
        model: The neural network model
        dataloader: Dataloader to run inference on
        device: Device to run inference on
        save_predictions: Whether to save raw predictions
        predictions_dir: Directory to save predictions

    Returns:
        Dictionary containing:
            - predictions: Array of predictions [N, 1, H, W]
            - targets: Array of targets [N, 1, H, W]
            - metadata: List of metadata dicts
            - features: List of feature dictionaries (if save_predictions=True)
            - metrics: Computed metrics (tile-level)
    """
    model.eval()

    all_predictions = []
    all_targets = []
    all_metadata = []
    all_features = []

    print("Running inference...")
    with torch.no_grad():
        for batch_data in tqdm(dataloader, desc="Inference"):
            # Unpack batch - handle both 2-element and 3-element returns
            if len(batch_data) == 3:
                features, labels_dict, metadata = batch_data
            else:
                # Legacy support: if only 2 elements, create empty metadata
                features, labels_dict = batch_data
                metadata = None

            # Move features to device
            features_device = {
                "continuous": features["continuous"].to(device),
                "categorical": (
                    features["categorical"].to(device)
                    if features["categorical"].numel() > 0 
                    else features["categorical"]
                )
            }

            targets = labels_dict["polygon"].unsqueeze(1).float().to(device)

            # Forward pass
            outputs = model(features_device)
            predictions = torch.sigmoid(outputs)

            # Store results
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

            # Store metadata if available
            if metadata is not None:
                from wildfire_spread.json_utils import make_json_serializable

                # Metadata comes from DataLoader as batched dictionaries
                # Convert from batched format to list of individual dicts
                batch_size = len(features["continuous"])
                for i in range(batch_size):
                    meta_dict = {
                        'incident': metadata['incident'][i],
                        'date': metadata['date'][i],
                        'tile_row': make_json_serializable(
                            metadata['tile_row'][i]
                        ), 
                        'tile_col': make_json_serializable(
                            metadata['tile_col'][i]
                        ),
                        'tile_size': make_json_serializable(
                            metadata['tile_size'][i]
                        ),
                        'is_tiled': metadata['is_tiled'][i],
                    }
                    all_metadata.append(meta_dict)

            # Optionally store features for visualization
            if save_predictions:
                all_features.append({
                    "continuous": features["continuous"].cpu().numpy(),
                    "categorical": (features["categorical"].cpu().numpy()
                                   if features["categorical"].numel() > 0 
                                   else None),
                })

    # Concatenate results
    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    print(f"\nInference complete:")
    print(f"  Total samples: {len(all_predictions)}")
    print(f"  Prediction shape: {all_predictions.shape}")

    # Check if we have metadata
    has_metadata = len(all_metadata) > 0
    if has_metadata:
        print(f"  Metadata collected: {len(all_metadata)} entries")

        # Check if samples are tiled
        num_tiled = sum(1 for m in all_metadata if m.get('is_tiled', False))
        if num_tiled > 0:
            print(f"  Tiled samples: {num_tiled}/{len(all_metadata)}")

            # Get unique images
            unique_images = set(
                (m['incident'], m['date']) for m in all_metadata)
            print(f"  Unique images: {len(unique_images)}")
    else:
        print(f"  No metadata collected (legacy dataset)")

    # Compute metrics
    predictions_tensor = torch.from_numpy(all_predictions)
    targets_tensor = torch.from_numpy(all_targets)

    # Apply inverse sigmoid for metric computation (expects logits)
    logits = torch.logit(predictions_tensor.clamp(1e-7, 1 - 1e-7))
    metrics = compute_metrics(logits, targets_tensor)

    print(f"\nTile-level Metrics:")
    print(f"  AUC-PR:    {metrics['auc_pr']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    if "spread_auc_pr" in polygon_metrics:  # present only when a fire mask is given
        print(f"  Spread AUC-PR:    {polygon_metrics['spread_auc_pr']:.4f}")
        print(f"  Spread Precision: {polygon_metrics['spread_precision']:.4f}")
        print(f"  Spread Recall:    {polygon_metrics['spread_recall']:.4f}")
    if "pm25" in metrics:
        print(f"  PM2.5 RMSE: {metrics['pm25']['rmse']:.2f} ug/m^3")

    results = {
        "predictions": all_predictions,
        "targets": all_targets,
        "metadata": all_metadata if has_metadata else None,
        "metrics": metrics,
    }

    if save_predictions:
        results["features"] = all_features

        # Save predictions to disk
        if predictions_dir:
            os.makedirs(predictions_dir, exist_ok=True)

            np.save(
                os.path.join(predictions_dir, "predictions.npy"),
                all_predictions
            )
            np.save(
                os.path.join(predictions_dir, "targets.npy"),
                all_targets
            )

            # Save metadata if available
            if has_metadata:
                import json
                from wildfire_spread.json_utils import make_json_serializable

                serializable_metadata = [
                    make_json_serializable(meta) for meta in all_metadata
                ]

                with open(
                    os.path.join(predictions_dir, "metadata.json"),
                    "w"
                ) as f:
                    json.dump(all_metadata, f, indent=2)
                print(f"\nSaved predictions and metadata to: {predictions_dir}")
            else:
                print(f"\nSaved predictions to: {predictions_dir}")

    return results


def _key_str(image_key: tuple[str, str]) -> str:
    """(incident, date) -> 'incident|date' for JSON keys and tick labels."""
    return f"{image_key[0]} - {image_key[1]}"


def _series(per_sample_stats: dict, image_keys: list, task: str,
            metric: str) -> np.ndarray:
    """Pull one metric across images as a float array (NaN where missing)."""
    return np.array(
        [per_sample_stats[k][task].get(metric, float("nan"))
         for k in image_keys],
        dtype=float,
    )


def create_summary_plots(
    records: dict,
    per_sample_stats: dict,
    save_dir: str,
    smoky_threshold: float = 35.0,
) -> None:
    """Summary figures + JSON from display records and per-sample stats.

    Per-image granularity: one data point per reassembled (incident, date). All
    inputs are the regeneration-cache unit, so this runs identically at
    inference time and from a cached run via regenerate_figures().

    Outputs are: 
      - prediction-probability distributions
      - per-sample precision/recall/F1/IoU
      - predicted-vs-true area increase (net + newly-burned)
      - IoU and net-area error vs previous-day fire size
      - per-sample PM2.5 MEDAE and R^2 (log space)
      - clear-vs-smoky PM2.5 RMSE split at `smoky_threshold`

    Args:
        records: {(incident, date): display_record} (2-D physical arrays).
        per_sample_stats: {(incident, date): stats} at `smoky_threshold`.
        save_dir: Output directory for PNGs and per_sample_summary.json.
        smoky_threshold: ug/m^3 boundary for the clear-vs-smoky split (title +
            JSON only; the stats were computed with this value upstream).
    """
    os.makedirs(save_dir, exist_ok=True)

    image_keys = sorted(records.keys())
    if not image_keys:
        print("Warning: no records to summarize. Skipping summary plots.")
        return
    labels = [_key_str(k) for k in image_keys]
    x = np.arange(len(image_keys))

    # ----------------------------------------------------------------- #
    # 1. Prediction-probability distributions (preserved)
    # ----------------------------------------------------------------- #
    fire_bits, nonfire_bits = [], []
    for k in image_keys:
        rec = records[k]
        prob, tgt = rec["polygon_pred"], rec["polygon_target"]
        fire_bits.append(prob[tgt == 1])
        nonfire_bits.append(prob[tgt == 0])
    fire_preds = (np.concatenate(fire_bits) if fire_bits
                  else np.array([], dtype=float))
    non_fire_preds = (np.concatenate(nonfire_bits) if nonfire_bits
                      else np.array([], dtype=float))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(fire_preds, bins=50, alpha=0.7, color="red",
                 edgecolor="black")
    axes[0].set_title("Prediction Distribution: Fire Pixels")
    axes[1].hist(non_fire_preds, bins=50, alpha=0.7, color="blue",
                 edgecolor="black")
    axes[1].set_title("Prediction Distribution: Non-Fire Pixels")
    for ax in axes:
        ax.set_xlabel("Predicted Probability")
        ax.set_ylabel("Count")
        ax.axvline(0.5, color="black", linestyle="--", label="Threshold=0.5")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "prediction_distributions.pdf"))
    plt.close(fig)

    # ----------------------------------------------------------------- #
    # 2. Per-sample polygon metrics (preserved)
    # ----------------------------------------------------------------- #
    poly = {m: _series(per_sample_stats, image_keys, "polygon", m)
            for m in ("precision", "recall", "f1", "iou")}

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for idx, metric in enumerate(("precision", "recall", "f1", "iou")):
        ax = axes[idx // 2, idx % 2]
        values = poly[metric]
        ax.plot(x, values, marker="o", alpha=0.7, linewidth=1)
        ax.axhline(np.nanmean(values), color="red", linestyle="--",
                   label=f"Mean: {np.nanmean(values):.3f}")
        ax.set_xlabel("Image Index")
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f"Per-Sample {metric.capitalize()}")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "per_sample_metrics.pdf"))
    plt.close(fig)

    # ----------------------------------------------------------------- #
    # 3. Predicted-vs-true area increase (net + newly-burned), hectares
    # ----------------------------------------------------------------- #
    area = [per_sample_stats[k]["area"] for k in image_keys]
    pred_net = np.array([a["pred_net_ha"] for a in area], dtype=float)
    true_net = np.array([a["true_net_ha"] for a in area], dtype=float)
    pred_new = np.array([a["pred_newly_burned_ha"] for a in area], dtype=float)
    true_new = np.array([a["true_newly_burned_ha"] for a in area], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, (pv, tv, name) in zip(
        axes,
        ((pred_net, true_net, "Net area change"),
         (pred_new, true_new, "Newly-burned area")),
    ):
        ax.scatter(tv, pv, alpha=0.7, edgecolor="black")
        finite = np.isfinite(tv) & np.isfinite(pv)
        if finite.any():
            lo = float(min(tv[finite].min(), pv[finite].min()))
            hi = float(max(tv[finite].max(), pv[finite].max()))
            ax.plot([lo, hi], [lo, hi], "k--", alpha=0.6, label="y = x")
        ax.set_xlabel(f"True {name} (ha)")
        ax.set_ylabel(f"Predicted {name} (ha)")
        ax.set_title(f"{name}: predicted vs true")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "area_increase_scatter.pdf"))
    plt.close(fig)

    # ----------------------------------------------------------------- #
    # 4. IoU and net-area error vs previous-day fire size
    # ----------------------------------------------------------------- #
    prev_ha = np.array([a["prev_ha"] for a in area], dtype=float)
    net_area_err = pred_net - true_net  # signed ha

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    axes[0].scatter(prev_ha, poly["iou"], alpha=0.7, edgecolor="black")
    axes[0].set_ylabel("IoU")
    axes[0].set_title("IoU vs previous-day fire size")
    axes[1].scatter(prev_ha, net_area_err, alpha=0.7, edgecolor="black",
                    color="darkorange")
    axes[1].axhline(0.0, color="black", linestyle="--", alpha=0.6)
    axes[1].set_ylabel("Net-area error (pred - true, ha)")
    axes[1].set_title("Net-area error vs previous-day fire size")
    for ax in axes:
        ax.set_xlabel("Previous-day fire size (ha)")
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "iou_area_vs_prevfire.pdf"))
    plt.close(fig)

    # ----------------------------------------------------------------- #
    # 5. Per-sample PM2.5 MEDAE and R^2 (log space)
    # ----------------------------------------------------------------- #
    medae = _series(per_sample_stats, image_keys, "pm25", "medae")
    r2log = _series(per_sample_stats, image_keys, "pm25", "r2_log")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].bar(x, medae, color="teal", edgecolor="black", alpha=0.8)
    axes[0].axhline(np.nanmean(medae), color="red", linestyle="--",
                    label=f"Mean: {np.nanmean(medae):.2f}")
    axes[0].set_ylabel("MEDAE (ug/m^3)")
    axes[0].set_title("Per-Sample PM2.5 MEDAE")
    axes[1].bar(x, r2log, color="slateblue", edgecolor="black", alpha=0.8)
    axes[1].axhline(np.nanmean(r2log), color="red", linestyle="--",
                    label=f"Mean: {np.nanmean(r2log):.3f}")
    axes[1].set_ylabel("R^2 (log space)")
    axes[1].set_title("Per-Sample PM2.5 R^2 (log)")
    for ax in axes:
        ax.set_xlabel("Image")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.legend()
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "pm25_medae_r2log.pdf"))
    plt.close(fig)

    # ----------------------------------------------------------------- #
    # 6. Clear-vs-smoky PM2.5 RMSE
    # ----------------------------------------------------------------- #
    rmse_clear = _series(per_sample_stats, image_keys, "pm25", "rmse_clear")
    rmse_smoky = _series(per_sample_stats, image_keys, "pm25", "rmse_smoky")

    fig, ax = plt.subplots(figsize=(max(8, 0.6 * len(image_keys)), 5))
    w = 0.4
    ax.bar(x - w / 2, rmse_clear, width=w, label="Clear", color="skyblue",
           edgecolor="black")
    ax.bar(x + w / 2, rmse_smoky, width=w, label="Smoky", color="firebrick",
           edgecolor="black")
    ax.set_xlabel("Image")
    ax.set_ylabel("RMSE (ug/m^3)")
    ax.set_title(f"PM2.5 RMSE: clear vs smoky "
                 f"(threshold = {smoky_threshold:g} ug/m^3)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "pm25_clear_vs_smoky.pdf"))
    plt.close(fig)

    # ----------------------------------------------------------------- #
    # 7. JSON summary (per-image + aggregates)
    # ----------------------------------------------------------------- #
    def _agg(arr: np.ndarray) -> dict:
        return {
            "mean": float(np.nanmean(arr)) if arr.size else float("nan"),
            "std": float(np.nanstd(arr)) if arr.size else float("nan"),
            "min": float(np.nanmin(arr)) if arr.size else float("nan"),
            "max": float(np.nanmax(arr)) if arr.size else float("nan"),
        }

    summary = {
        "smoky_threshold": smoky_threshold,
        "num_images": len(image_keys),
        "images": {_key_str(k): per_sample_stats[k] for k in image_keys},
        "aggregates": {
            "polygon": {m: _agg(poly[m])
                        for m in ("precision", "recall", "f1", "iou")},
            "pm25": {
                "rmse": _agg(_series(per_sample_stats, image_keys,
                                     "pm25", "rmse")),
                "medae": _agg(medae),
                "r2_log": _agg(r2log),
                "rmse_clear": _agg(rmse_clear),
                "rmse_smoky": _agg(rmse_smoky),
            },
            "area": {
                "net_ha_error": _agg(net_area_err),
                "newly_burned_ha_error": _agg(pred_new - true_new),
            },
        },
    }
    with open(os.path.join(save_dir, "per_sample_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nPer-sample summary (mean +/- std):")
    for m in ("precision", "recall", "f1", "iou"):
        a = summary["aggregates"]["polygon"][m]
        print(f"  {m.capitalize()}: {a['mean']:.4f} +/- {a['std']:.4f}")
    print(f"\nSaved summary plots to: {save_dir}")


def regenerate_figures(
    cache_path: str,
    smoky_threshold: Optional[float] = None,
    save_dir: Optional[str] = None,
    regenerate_matrix: bool = True,
) -> str:
    """Recreate figures from a pickled regeneration cache -- no re-inference.

    Loads the records, recomputes per-sample stats at `smoky_threshold` (falling
    back to the cached value), and regenerates the summary plots. When
    `regenerate_matrix` is set, the per-image reassembled matrix figures are
    rebuilt too, straight from the same records.

    Args:
        cache_path: Path to the pickle written by
            inference_postprocess.save_cache.
        smoky_threshold: Override the clear-vs-smoky split; if None, use the
            value stored in the cache meta (default 35.0).
        save_dir: Output directory; defaults to a sibling of the cache named
            'regenerated_st<threshold>'.
        regenerate_matrix: Also rebuild the reassembled matrix PDFs.

    Returns:
        The directory the regenerated figures were written to.
    """
    payload = pp.load_cache(cache_path)
    records = payload["images"]
    meta = payload.get("meta", {}) or {}

    st = (smoky_threshold if smoky_threshold is not None
          else meta.get("smoky_threshold", 35.0))
    image_keys = sorted(records.keys())

    per_sample_stats = {
        k: pp.compute_sample_stats(records[k], smoky_threshold=st)
        for k in image_keys
    }

    if save_dir is None:
        base = os.path.dirname(os.path.abspath(cache_path))
        save_dir = os.path.join(base, f"regenerated_st{st:g}")
    os.makedirs(save_dir, exist_ok=True)

    print(f"Regenerating figures from cache: {cache_path}")
    print(f"  images={len(image_keys)}  smoky_threshold={st:g}  -> {save_dir}")

    create_summary_plots(records, per_sample_stats, save_dir,
                         smoky_threshold=st)

    if regenerate_matrix and image_keys:
        feat_names = list(records[image_keys[0]].get("features", {}).keys())
        task_plotters = [PolygonPlotter(), PM25Plotter()]
        feature_plotters = get_feature_plotters(feat_names)
        visualize_reassembled_image(
            records=records,
            per_sample_stats=per_sample_stats,
            image_keys=image_keys,
            task_plotters=task_plotters,
            feature_plotters=feature_plotters,
            save_dir=save_dir,
            threshold=meta.get("threshold", 0.5),
        )

    return save_dir


def main(
    config: Optional[ExperimentConfig] = None,
    checkpoint_path: str = "checkpoints/best_model.pt",
    root_path: str = "kaggle",
    training_manifest_path: Optional[str] = None,
    batch_size: int = 32,
    num_workers: int = 2,
    output_dir: str = "inference_results",
    num_vis_samples: int = 8,
    save_predictions: bool = True,
    incidents: list[str] = None,
    split_method: Literal["date", "incident", "none"] = "date",
    clip_and_normalize: bool = False,
    device: torch.device = None,
    random_state: int = 42,
    categorical_embedding_dim: int = 16,
    out_channels: int = 1,
    dropout_rate: float = 0.1,
    use_checkpoint_config: bool = True,
    smoky_threshold: float = 35.0,
) -> dict[str, np.ndarray]:
    """Main inference function.

    Args:
        config: ExperimentConfig object (if provided, takes precedence over
          other arguments)
        checkpoint_path: Path to model checkpoint
        root_path: Path to data directory
        training_manifest_path: Path to training manifest
        batch_size: Batch size for inference
        num_workers: Number of data loading workers
        output_dir: Directory to save results
        num_vis_samples: Number of samples to visualize
        save_predictions: Whether to save raw predictions
        incidents: List of incident names (None for all)
        split_method: How data was split (by 'date' or 'incident'). Only use
          'none' for inference on a completely unseen dataset.
        clip_and_normalize: Whether to clip and normalize features
        device: Device to run on (auto-detect if None)
        random_state: Random state for reproducibility
        categorical_embedding_dim: Embedding dimension for categorical features
        out_channels: Number of output channels (should be 1)
        dropout_rate: Dropout rate for model
        use_checkpoint_config: Whether to use checkpoint's tiling config
        smoky_threshold: PM2.5 concentration in ug/m^3
    """
    # If config is provided, extract parameters from it
    if config is not None:
        print("Reading parameters from config file")

        checkpoint_path = config.testing.checkpoint
        root_path = config.data.root_path
        training_manifest_path = config.training.training_manifest
        batch_size = config.data.batch_size
        num_workers = config.data.num_workers
        output_dir = config.testing.output_dir
        num_vis_samples = config.testing.num_vis_samples
        save_predictions = not config.testing.no_save_predictions
        features_to_visualize = config.testing.features_to_visualize
        incidents = config.data.incidents
        split_method = config.data.split_method
        clip_and_normalize = config.data.clip_and_normalize
        device = config.training.device
        random_state = config.data.random_state
        categorical_embedding_dim = config.model.categorical_embedding_dim
        dropout_rate = config.model.dropout_rate
        out_channels = config.model.out_channels
        smoky_threshold = config.testing.smoky_threshold

        # Get tiling config from config file
        config_enable_tiling = config.data.enable_tiling
        config_tile_size = config.data.tile_size
        config_sample_size = config.data.sample_size

    # Setup device
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif (torch.backends.mps.is_available()
              and torch.backends.mps.is_built()):
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    print(f"Using device: {device}")

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir_full = os.path.join(output_dir, f"inference_{timestamp}")
    os.makedirs(output_dir_full, exist_ok=True)

    # =========================================================================
    # Load checkpoint and extract tiling configuration
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 1: Loading checkpoint and extracting configuration")
    print("=" * 70)

    checkpoint_data = load_model_from_checkpoint(checkpoint_path, device)
    checkpoint = checkpoint_data['checkpoint']
    checkpoint_tiling_config = checkpoint_data['tiling_config']
    has_tiling_info = checkpoint_data['has_tiling_info']

    # =========================================================================
    # Resolve tiling configuration (checkpoint vs config file)
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 2: Resolving tiling configuration")
    print("=" * 70)

    # Determine final tiling configuration
    if has_tiling_info and use_checkpoint_config:
        # Use checkpoint configuration (recommended)
        print("\nUsing tiling configuration from checkpoint:")
        enable_tiling = checkpoint_tiling_config['enable_tiling']
        tile_size = checkpoint_tiling_config['tile_size']
        sample_size = checkpoint_tiling_config['sample_size']

        print(f"  Enable tiling: {enable_tiling}")
        if enable_tiling:
            print(f"  Tile size: {tile_size}")
            print(f"  Sample size: {sample_size}")

        # Check if config differs from checkpoint
        if config is not None:
            if (config_enable_tiling != enable_tiling or 
                config_tile_size != tile_size):
                print("\n  Note: Config file tiling settings differ from "
                      "checkpoint:")
                print(f"   Config: enable_tiling={config_enable_tiling}, "
                      f"tile_size={config_tile_size}")
                print(f"   Checkpoint: enable_tiling={enable_tiling}, "
                      f"tile_size={tile_size}")
                print(f"   Using checkpoint settings for consistency")

    elif config is not None:
        # Use config file configuration
        print("\nUsing tiling configuration from config file:")
        enable_tiling = config_enable_tiling
        tile_size = config_tile_size
        sample_size = config_sample_size

        print(f"  Enable tiling: {enable_tiling}")
        if enable_tiling:
            print(f"  Tile size: {tile_size}")
            print(f"  Sample size: {sample_size}")

        if not has_tiling_info:
            print("\n  Note: Checkpoint has no tiling info (legacy checkpoint)")
            print(f"   Using config file settings")
        else:
            print("\n  Note: Overriding checkpoint tiling config with config "
                  f"file")
            print(f"   (use_checkpoint_config=False)")

    else:
        # Fallback: no tiling
        print("\nNo tiling configuration available:")
        print("  No config file and no checkpoint tiling info")
        print("  Defaulting to no tiling")
        enable_tiling = False
        tile_size = None
        sample_size = 1024

    # Auto-resolve: If model was trained with tiling, force tiling for inference
    if has_tiling_info and checkpoint_tiling_config['enable_tiling'] and not enable_tiling:
        print("\n" + "!" * 70)
        print("AUTO-RESOLUTION: Model trained with tiling but inference has "
              "tiling disabled")
        print("!" * 70)
        print(f"\nModel was trained on {checkpoint_tiling_config['tile_size']}x"
              f"{checkpoint_tiling_config['tile_size']} tiles")
        print(f"Automatically enabling tiling for inference to match training")
        print(f"  Setting enable_tiling=True")
        print(f"  Setting tile_size={checkpoint_tiling_config['tile_size']}")
        print(f"  Setting sample_size="
              f"{checkpoint_tiling_config['sample_size']}")
        print("\nFull-image metrics will be computed via tile reassembly")
        print("!" * 70)

        enable_tiling = True
        tile_size = checkpoint_tiling_config['tile_size']
        sample_size = checkpoint_tiling_config['sample_size']

    # =========================================================================
    # Create dataloaders with resolved configuration
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 3: Creating dataloaders")
    print("=" * 70)

    print("\nDataloader configuration:")
    print(f"  Root path: {root_path}")
    print(f"  Batch size: {batch_size}")
    print(f"  Split method: {split_method}")
    print(f"  Enable tiling: {enable_tiling}")
    if enable_tiling:
        print(f"  Tile size: {tile_size}")
        print(f"  Sample size: {sample_size}")

    _, _, test_loader = dataloader.create_dataloaders(
        root_path=root_path,
        training_manifest_path=training_manifest_path,
        batch_size=batch_size,
        split_method=split_method,
        num_workers=num_workers,
        random_crop=False,
        center_crop=False,
        clip_and_normalize=clip_and_normalize,
        normalize_values=NORMALIZATION_VALUES,
        random_state=random_state,
        incidents=incidents,
        enable_tiling=enable_tiling,
        tile_size=tile_size,
        sample_size=sample_size,
    )

    # Get feature dimensions and categorical info
    feature_dims = dataloader.get_feature_dimensions(test_loader)
    categorical_info = dataloader.get_categorical_info(test_loader.dataset)

    print(f"\nDataset info:")
    print(f"  Test samples: {len(test_loader.dataset)}")
    print(f"  Continuous channels: {feature_dims['num_continuous_channels']}")
    print(f"  Categorical channels: {feature_dims['num_categorical_channels']}")
    print(f"  Spatial size: {feature_dims['spatial_size']}")

    # =========================================================================
    # Create model and load weights
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 4: Creating model and loading weights")
    print("=" * 70)

    # Create categorical configs for model
    categorical_configs = {}
    if categorical_info:
        for feat_name, info in categorical_info.items():
            categorical_configs[feat_name] = {
                "num_classes": info["num_classes"],
                "embedding_dim": categorical_embedding_dim,
            }

    # Create model with same architecture
    print("\nCreating model...")
    model = create_model(
        num_continuous_channels=feature_dims["num_continuous_channels"],
        categorical_configs=(
            categorical_configs if categorical_configs else None),
        out_channels=out_channels,
        dropout_rate=dropout_rate,
    )

    # Load weights
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    print(f"  Model loaded successfully")

    # =========================================================================
    # Run inference (with or without reassembly)
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 5: Running inference")
    print("=" * 70)

    # Check if we need reassembly
    needs_reassembly = enable_tiling

    if needs_reassembly:
        print("\n  Inference mode: TILED with REASSEMBLY")
        print(f"    Tiles will be reassembled into full "
              f"{sample_size}x{sample_size} images")
        print(f"    Both tile-level and full-image metrics will be computed")

        # Use the reassembly
        from wildfire_spread.viz.reassembly import run_inference_with_reassembly

        # Add some default visualization features if none are provided
        if features_to_visualize is None:
            features_to_visualize = [
                "data/perimeters/polygons_feature",
                "hrrr_MASSDEN",
                "hrrr_TMP",
                "landfire_slope",
                "landfire_elevation",
            ]
        else:
            features_to_visualize = (
                [features_to_visualize]
                if not isinstance(features_to_visualize, list)
                else features_to_visualize
            )

        results = run_inference_with_reassembly(
            model=model,
            dataloader=test_loader,
            device=device,
            sample_size=sample_size,
            tile_size=tile_size,
            threshold=0.5,
            save_tile_predictions=save_predictions,
            save_reassembled_predictions=save_predictions,
            output_dir=output_dir_full,
            visualize_tiles=True,
            visualize_reassembled=True,
            num_visualizations=num_vis_samples,
            show_probability=False,
            features_to_visualize=features_to_visualize,
            smoky_threshold=smoky_threshold,
        )

        # Extract results
        tile_metrics = results['tile_metrics']
        full_image_metrics = results['full_image_metrics']

        # =====================================================================
        # STEP 6: Regeneration cache + summary plots (run unconditionally)
        # =====================================================================
        print("\n" + "=" * 70)
        print("STEP 6: Caching records and creating summary plots")
        print("=" * 70)

        # Single pickle keyed by (incident, date); records are the cache unit.
        cache_meta = {
            "denorm_stats": NORMALIZATION_VALUES["hrrr_MASSDEN"],
            "threshold": 0.5,
            "pixel_area_m2": pp.M.PIXEL_AREA_M2,
            "smoky_threshold": smoky_threshold,
            "checkpoint": checkpoint_path,
            "checkpoint_epoch": checkpoint.get("epoch"),
            "timestamp": timestamp,
        }
        cache_path = os.path.join(output_dir_full, "regeneration_cache.pkl")
        pp.save_cache(
            cache_path,
            results["display_records"],
            results["per_sample_stats"],
            cache_meta,
        )

        # Summary plots from the same records/stats -> regenerate_figures()
        # reproduces these from the cache alone.
        create_summary_plots(
            records=results["display_records"],
            per_sample_stats=results["per_sample_stats"],
            save_dir=os.path.join(output_dir_full, "summary_plots"),
            smoky_threshold=smoky_threshold,
        )
    else:
        print("\n  Inference mode: STANDARD (no tiling)")
        print(f"    Processing full {sample_size}x{sample_size} images")

        # Run standard inference
        results = run_inference(
            model=model,
            dataloader=test_loader,
            device=device,
            save_predictions=save_predictions,
            predictions_dir=(
                os.path.join(output_dir_full, "predictions")
                if save_predictions
                else None
            ),
        )

        tile_metrics = results['metrics']
        full_image_metrics = None

        # The records-based summary plots require reassembled, physical-unit
        # per-image records (polygon probability, PM2.5 ug/m^3, prev-fire),
        # which the standard polygon-only path does not produce. Enable tiling
        # to get summary plots / the regeneration cache.
        print("\n  Note: summary plots and the regeneration cache are only "
              "produced on the tiled/reassembly path; skipping here.")

    # =========================================================================
    # Save metrics summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 7: Saving metrics summary")
    print("=" * 70)

    import json
    from wildfire_spread.json_utils import make_json_serializable

    metrics_summary = {
        "checkpoint": checkpoint_path,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "timestamp": timestamp,
        "configuration": {
            "enable_tiling": enable_tiling,
            "tile_size": tile_size if enable_tiling else None,
            "sample_size": sample_size,
            "num_test_samples": len(test_loader.dataset),
        },
        "tile_metrics": make_json_serializable(tile_metrics),
    }

    if full_image_metrics is not None:
        metrics_summary["full_image_metrics"] = make_json_serializable(
            full_image_metrics)

        # Also include comparison
        metrics_summary["metric_comparison"] = {
            "auc_pr_difference":
                float(full_image_metrics['polygon']['auc_pr'] -
                      tile_metrics['polygon']['auc_pr']),
            "precision_difference":
                float(full_image_metrics['polygon']['precision'] -
                      tile_metrics['polygon']['precision']),
            "recall_difference":
                float(full_image_metrics['polygon']['recall'] -
                      tile_metrics['polygon']['recall']),
        }

    metrics_path = os.path.join(output_dir_full, "metrics_summary.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics_summary, f, indent=2)

    print(f"\n  Saved metrics summary to: {metrics_path}")

    # =========================================================================
    # Print final summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("INFERENCE COMPLETE - SUMMARY")
    print("=" * 70)

    print(f"\nConfiguration:")
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Test samples: {len(test_loader.dataset)}")
    print(f"  Tiling: {'Enabled' if enable_tiling else 'Disabled'}")
    if enable_tiling:
        print(f"  Tile size: {tile_size}×{tile_size}")
        print(f"  Sample size: {sample_size}×{sample_size}")

    print(f"\nTile-level Metrics:")
    print(f"  AUC-PR:    {tile_metrics['polygon']['auc_pr']:.4f}")
    print(f"  Precision: {tile_metrics['polygon']['precision']:.4f}")
    print(f"  Recall:    {tile_metrics['polygon']['recall']:.4f}")

    if full_image_metrics is not None:
        print(f"\nFull-image Metrics (reassembled):")
        print(f"  AUC-PR:    {full_image_metrics['polygon']['auc_pr']:.4f}")
        print(f"  Precision: {full_image_metrics['polygon']['precision']:.4f}")
        print(f"  Recall:    {full_image_metrics['polygon']['recall']:.4f}")
        print(f"  F1:        {full_image_metrics['polygon']['f1']:.4f}")
        print(f"  IoU:       {full_image_metrics['polygon']['iou']:.4f}")

        print(f"\nMetric Differences (Full-image - Tile-level):")
        print(f"  AUC-PR:    "
              f"{full_image_metrics['polygon']['auc_pr'] - tile_metrics['polygon']['auc_pr']:+.4f}")
        delta_precision = (
            full_image_metrics['polygon']['precision'] - tile_metrics['polygon']['precision']
        )
        print(f"  Precision: {delta_precision:+.4f}")
        print(f"  Recall:    "
              f"{full_image_metrics['polygon']['recall'] - tile_metrics['polygon']['recall']:+.4f}")

    print(f"\nOutputs saved to: {output_dir_full}")
    print("=" * 70 + "\n")

    return results


def cli():
    parser = argparse.ArgumentParser(
        description="Run inference with trained wildfire model"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config_template.yaml",
        help="Path to YAML config file"
    )
    parser.add_argument(
        "--use_checkpoint_config",
        type=bool,
        default=True,
        help="Whether to use checkpoint's tiling configuration (recommended)"
    )

    args = parser.parse_args()

    # Load configuration from YAML
    config = ExperimentConfig.from_yaml(args.config)

    print("=" * 70)
    print(f"Inference Configuration (from {args.config})")
    print("=" * 70)
    print(f"Experiment: {config.experiment_name}")
    if config.description:
        print(f"Description: {config.description}")
    print(f"\nCheckpoint: {config.testing.checkpoint}")
    print(f"Output directory: {config.testing.output_dir}")
    print(f"Use checkpoint config: {args.use_checkpoint_config}")
    print("=" * 70)
    print()

    main(config=config, use_checkpoint_config=args.use_checkpoint_config)


if __name__ == "__main__":
    cli()
