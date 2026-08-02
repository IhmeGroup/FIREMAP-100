"""
Training loop for wildfire spread prediction model.
Supports CPU, GPU and TPU training.
"""

from datetime import datetime
import logging
import os
from typing import Optional, Union

import numpy as np
from sklearn.metrics import precision_recall_curve, auc
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from wildfire_spread import cnn_types
from wildfire_spread.config import ExperimentConfig
from wildfire_spread.dataloader import create_dataloaders
from wildfire_spread.dataloader import get_categorical_info
from wildfire_spread.dataloader import get_dataset_from_loader
from wildfire_spread.dataloader import get_feature_dimensions
from wildfire_spread.feature_manifest import get_feature_channel_mapping
from wildfire_spread.feature_manifest import LOG_TRANSFORM_FEATURES
from wildfire_spread.feature_manifest import NORMALIZATION_VALUES
from wildfire_spread.model import CNNAutoencoder
from wildfire_spread.model import create_model
import wildfire_spread.metrics as M
from wildfire_spread import tile_utils
#from visualization.visualizer import visualize_multi_task_predictions


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


TaskMetrics = cnn_types.TaskMetrics
TaskLosses = cnn_types.TaskLosses
EvaluationResult = cnn_types.EvaluationResult
SplitMethod = cnn_types.SplitMethod


THRESHOLD = 0.5


def _reduce_op(average_loss, device: torch.device, loss_name: str) -> float:
    """Computes average over all TPU cores"""
    import torch_xla.core.xla_model as xm

    avg_loss_tensor = torch.tensor([average_loss], device=device)
    reduced_loss = xm.mesh_reduce(
        loss_name,
        avg_loss_tensor,
        lambda x: sum(x) / len(x),
    )

    return reduced_loss.item()


def _get_polygon_channel_index(
    dataloader: DataLoader,
    target_name: list[str] = ["data/perimeters/polygons_feature"],
) -> int:
    """Get channel index of data/perimeters/polygons_feature.

    Returns:
        Integer index into the continuous channels dimension.

    Raises:
        ValueError: If more than one `target_name` is provided.
        ValueError: If perimeters/polygon_feature is not found in dataloader.
    """
    # Validate target_name
    if len(target_name) > 1:
        raise ValueError(f"`target_name` must be exactly one feature name, "
                         f"got: {target_name}")

    # Get feature names from dataset
    dataset = get_dataset_from_loader(dataloader)
    continuous_names = dataset.continuous_feature_names
    categorical_names = dataset.categorical_feature_names

    # Get channel mapping
    feature_info = get_feature_channel_mapping(
        feature_names=target_name,
        continuous_feature_names=continuous_names,
        categorical_feature_names=categorical_names,
        on_missing="raise",
    )

    return feature_info[target_name[0]]["channel"]


class MaskedMSELoss(nn.Module):
    """MSE over finite target pixels only.

    NaN targets excluded from loss/grad.
    """
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = torch.isfinite(target).float()
        target = torch.nan_to_num(target, nan=0.0)
        se = (pred - target) ** 2 * valid
        return se.sum() / valid.sum().clamp_min(1.0)


def compute_spread_metrics(predictions, targets, prev_fire_masks):
    """Compute precision, recall, and AUC-PR on fire-spread pixels only.

    Masks to previously-non-fire pixels (prev_fire == 0) so metrics reflect
    the model's ability to predict *new* fire spread, excluding trivially
    correct persistent-fire and non-fire pixels.

    Args:
        predictions: Raw logits, shape [N, 1, H, W]
        targets: Ground truth, shape [N, 1, H, W]
        prev_fire_masks: Previous-day fire mask, shape [N, 1, H, W]

    Returns:
        Dictionary with spread_auc_pr, spread_precision, spread_recall,
        spread_f1, spread_iou.
        Values are float('nan') if fewer than 2 classes in the subset.
    """
    nan = float("nan")
    default = {
        "spread_auc_pr": nan,
        "spread_precision": nan,
        "spread_recall": nan,
        "spread_f1": nan,
        "spread_iou": nan,
    }

    # Ensure CPU tensors
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu()
    if isinstance(targets, torch.Tensor):
        targets = targets.cpu()
    if isinstance(prev_fire_masks, torch.Tensor):
        prev_fire_masks = prev_fire_masks.cpu()

    # Mask: pixels that were NOT fire at time t
    non_fire_mask = (prev_fire_masks <= 0.5).reshape(-1).numpy().astype(bool)

    probs = torch.sigmoid(predictions).reshape(-1).numpy()
    targets_flat = targets.reshape(-1).numpy()

    # Apply mask
    probs = probs[non_fire_mask]
    targets_flat = targets_flat[non_fire_mask]

    # Filter invalid labels
    valid = (targets_flat == 0) | (targets_flat == 1)
    probs = probs[valid]
    targets_flat = targets_flat[valid].astype(int)

    if len(targets_flat) == 0 or len(np.unique(targets_flat)) < 2:
        return default

    # AUC-PR
    precision_curve, recall_curve, _ = precision_recall_curve(
        targets_flat, probs
    )
    spread_auc_pr = auc(recall_curve, precision_curve)

    # Precision / recall at threshold
    pred_binary = (probs > THRESHOLD).astype(int)
    tp = np.sum((pred_binary == 1) & (targets_flat == 1))
    fp = np.sum((pred_binary == 1) & (targets_flat == 0))
    fn = np.sum((pred_binary == 0) & (targets_flat == 1))

    spread_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    spread_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    spread_f1 = (2 * spread_precision * spread_recall /
                 (spread_precision + spread_recall)
                 if (spread_precision + spread_recall) > 0 else 0.0)

    spread_iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0


    return {
        "spread_auc_pr": spread_auc_pr,
        "spread_precision": spread_precision,
        "spread_recall": spread_recall,
        "spread_f1": spread_f1,
        "spread_iou": spread_iou,
    }


def compute_metrics(
    predictions: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    mask: Optional[dict[str, torch.Tensor]] = None,
    denorm_stats: Optional[dict[str, dict]] = None,
    pm25_feature_name: str = "hrrr_MASSDEN",
) -> TaskMetrics:
    """Compute metrics for both polygon and PM2.5 prediction tasks.

    Args:
        predictions: Dict with `polygon` and `pm25` model predictions
          - polygon: shape [batch, 1, H, W] (logits)
          - pm25: shape [batch, 1, H, W] (normalized values)
        targets: Dict with `polygon` and `pm25` ground truth labels
          - polygon: shape [batch, 1, H, W] (binary)
          - pm25: shape [batch, 1, H, W] (normalized values)
        mask: Optional dict with mask for each task
        denorm_stats: Dict with denormalization statistics for PM2.5
          Expected keys: 'mean', 'std', 'clip_min', 'clip_max'
          Note: If PM2.5 is log-transformed, 'mean' and 'std' should be stats of
          log-transformed values, but 'clip_min' and 'clip_max' should still be
          raw values
          pm25_feature_name: Name of PM2.5 feature in feature_manifest
          (used for inverse transform lookup)

    Returns:
        Dictionary with metrics for each task:
        {
            'polygon': {'auc_pr': float, 'precision': float, 'recall': float},
            'pm25': {'rmse': float, 'rmse_log': float, 'mae': float,
                     'medae': float, 'r2_log': float},
        }
    """
    out = {}

    # Polygon: model emits logits -> probabilities for the metric primitives
    poly_mask = mask.get("polygon") if mask is not None else None
    if poly_mask is not None:
        poly_mask = poly_mask.detach().cpu().numpy()
    out["polygon"] = M.polygon_metrics(
        torch.sigmoid(predictions["polygon"]).detach().cpu().numpy(),
        targets["polygon"].detach().cpu().numpy(),
        mask=poly_mask,
        threshold=THRESHOLD,
    )

    # PM2.5: normalized-log -> physical ug/m^3, then metrics on physical arrays
    pred_phys = M.denormalize_pm25(
        predictions["pm25"].detach().cpu().numpy(),
        pm25_feature_name,
        denorm_stats
    )
    tgt_phys = M.denormalize_pm25(
        targets["pm25"].detach().cpu().numpy(), pm25_feature_name, denorm_stats)
    out["pm25"] = M.pm25_metrics(pred_phys, tgt_phys)

    return out


def train_epoch(
    model: CNNAutoencoder,
    dataloader: DataLoader,
    criterion_bce: nn.BCEWithLogitsLoss,
    criterion_mse: MaskedMSELoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    loss_weights: dict[str, float],
    accumulation_steps: int = 1,
    use_tpu: bool = False,
    is_master: bool = True,
) -> TaskLosses:
    """Train for one epoch.

    Args:
        model: The neural network model
        dataloader: Training dataloader
        criterion_bce: Loss function for polygon task (BCEWithLogitsLoss)
        criterion_mse: Loss function for PM2.5 task (MaskedMSELoss)
        optimizer: Optimizer
        device: Device to train on
        epoch: Current epoch number
        loss_weights: Dict with `polygon` and `pm25` loss weights
        accumulation_steps: Number of batches to accumulate gradients over
        use_tpu: Whether training on TPU
        is_master: Whether this is the master process

    Returns:
        Dict with average losses for the epoch:
        {'total': float, 'polygon': float, 'pm25': float}
    """
    model.train()

    # Track losses separately
    total_loss_sum = 0
    polygon_loss_sum = 0
    pm25_loss_sum = 0
    num_batches = 0

    # Extract loss weights
    w_polygon = loss_weights["polygon"]
    w_pm25 = loss_weights["pm25"]

    # Import TPU utilities if needed
    if use_tpu:
        import torch_xla.core.xla_model as xm

    # Show progress bar on master only
    if is_master:
        pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    else:
        pbar = dataloader

    for batch_idx, batch_data in enumerate(pbar):
        if len(batch_data) == 3:
            # Metadata is collected but not used during training
            features, labels_dict, metadata = batch_data
        else:
            # No metadata found
            features, labels_dict = batch_data

        # Move features to device
        features_device = {
            "continuous": features["continuous"].to(device),
            "categorical": (
                features["categorical"].to(device)
                if features["categorical"].numel() > 0
                else features["categorical"]
            )
        }

        # Move targets to device
        targets_polygon = labels_dict["polygon"].unsqueeze(1).float().to(device)
        targets_pm25 = labels_dict["MASSDEN"].unsqueeze(1).float().to(device)

        # Forward pass (returns dict: {'polygon': ..., 'pm25': ...})
        outputs = model(features_device)

        # Combine losses for each task
        loss_polygon = criterion_bce(outputs['polygon'], targets_polygon)
        loss_pm25 = criterion_mse(outputs['pm25'], targets_pm25)

        # Combine losses with weights
        loss_total = w_polygon * loss_polygon + w_pm25 * loss_pm25

        # Normalize by accumulation steps
        loss_total = loss_total / accumulation_steps

        # Backward pass
        loss_total.backward()

        # Only update weights every accumulation_steps batches
        if (batch_idx + 1) % accumulation_steps == 0:
            optimizer.step()

            # Mark step for TPU (triggers actual computation)
            if use_tpu:
                xm.mark_step()

            optimizer.zero_grad()

        # Update metrics (store unnormalized losses for logging)
        total_loss_sum += loss_total.item() * accumulation_steps
        polygon_loss_sum += loss_polygon.item()
        pm25_loss_sum += loss_pm25.item()
        num_batches += 1

        # Update progress bar
        if is_master:
            pbar.set_postfix({
                "loss total": loss_total.item() * accumulation_steps,
                "poly": loss_polygon.item(),
                "pm25": loss_pm25.item(),
            })

    # Handle any remaining gradients at epoch end
    if (batch_idx + 1) % accumulation_steps != 0:
        optimizer.step()

        # Mark step for TPU
        if use_tpu:
            xm.mark_step()

        optimizer.zero_grad()

    # Calculate average loss over all batches
    # For TPU: aggregate loss across all cores
    if use_tpu:
        # Reduce loss across all cores (sum then divide by world_size)
        return {
            "total": _reduce_op(
                total_loss_sum / num_batches, device, "loss_total_reduce"
            ),
            "polygon": _reduce_op(
                polygon_loss_sum / num_batches, device, "loss_polygon_reduce"
            ),
            "pm25": _reduce_op(
                pm25_loss_sum / num_batches, device, "loss_pm25_reduce"
            ),
        }
    else:
        # Return average loss over all batches
        return {
            "total": total_loss_sum / num_batches,
            "polygon": polygon_loss_sum / num_batches,
            "pm25": pm25_loss_sum / num_batches,
        }


def evaluate(
    model: CNNAutoencoder,
    dataloader: DataLoader,
    criterion_bce: nn.BCEWithLogitsLoss,
    criterion_mse: MaskedMSELoss,
    device: torch.device,
    loss_weights: dict[str, float],
    denorm_stats: dict[str, float],
    split: str = "eval",
    use_tpu: bool = False,
    is_master: bool = True,
) -> EvaluationResult:
    """Evaluate the model on multi-task learning.

    Args:
        model: The neural network model
        dataloader: Evaluation dataloader
        criterion_bce: Loss function for polygon task (BCEWithLogitsLoss)
        criterion_mse: Loss function for PM2.5 task (MaskedMSELoss)
        device: Device to evaluate on
        loss_weights: Dict with 'polygon' and 'pm25' loss weights
        denorm_stats: Dict with denormalization statistics for PM2.5
        split: Name of the split (for logging)
        use_tpu: Whether training on TPU
        is_master: Whether this is the master process

    Returns:
        Dictionary with loss and metrics:
          {'loss_total': float, 'loss_polygon': float, 'loss_pm25': float,
           'polygon': {'auc_pr': ..., 'precision': ..., 'recall': ...},
           'pm25': {'rmse': ...}
          }
    """
    model.eval()
    total_loss_sum = 0
    polygon_loss_sum = 0
    pm25_loss_sum = 0
    num_batches = 0

    # Extract loss weights
    w_polygon = loss_weights["polygon"]
    w_pm25 = loss_weights["pm25"]

    # Store predictions and targets for metrics computation
    all_predictions = {"polygon": [], "pm25": []}
    all_targets = {"polygon": [], "pm25": []}
    all_prev_fire = []
    polygon_idx = _get_polygon_channel_index(dataloader)

    # Import TPU utilities if needed
    if use_tpu:
        import torch_xla.core.xla_model as xm
        import torch_xla.runtime as xr

    # Progress bar (only show on master)
    if is_master:
        pbar = tqdm(dataloader, desc=f"[{split.capitalize()}]")
    else:
        pbar = dataloader

    with torch.no_grad():
        for batch_data in pbar:
            # Unpack batch
            if len(batch_data) == 3:
                features, labels_dict, metadata = batch_data
            else:
                features, labels_dict = batch_data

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

            # Compute losses for each task
            loss_polygon = criterion_bce(outputs["polygon"], targets_polygon)
            loss_pm25 = criterion_mse(outputs["pm25"], targets_pm25)

            # Combine losses with weights
            loss_total = w_polygon * loss_polygon + w_pm25 * loss_pm25

            # Update loss tracking
            total_loss_sum += loss_total.item()
            polygon_loss_sum += loss_polygon.item()
            pm25_loss_sum += loss_pm25.item()
            num_batches += 1

            # Store for metrics
            all_predictions["polygon"].append(outputs["polygon"])
            all_predictions["pm25"].append(outputs["pm25"])
            all_targets["polygon"].append(targets_polygon)
            all_targets["pm25"].append(targets_pm25)

            # Extract previous-day fire mask
            prev_fire = features["categorical"][
                :, polygon_idx:polygon_idx+1, :, :
            ]
            all_prev_fire.append(prev_fire)

            # Update progress bar
            if is_master and hasattr(pbar, "set_postfix"):
                pbar.set_postfix({
                    "total loss": loss_total.item(),
                    "poly": loss_polygon.item(),
                    "pm25": loss_pm25.item(),
                })

    # Mark step for TPU after evaluation loop
    if use_tpu:
        xm.mark_step()
        xm.rendezvous("eval_loop_done")

    # Concatenate all predictions and targets
    all_predictions["polygon"] = torch.cat(all_predictions["polygon"], dim=0)
    all_predictions["pm25"] = torch.cat(all_predictions["pm25"], dim=0)
    all_targets["polygon"] = torch.cat(all_targets["polygon"], dim=0)
    all_targets["pm25"] = torch.cat(all_targets["pm25"], dim=0)
    all_prev_fire = torch.cat(all_prev_fire, dim=0)

    # For TPU: gather predictions and targets from all cores
    if use_tpu:
        xm.rendezvous("pre_all_gather")

        # Gather tensors from all cores
        for key in all_predictions.keys():
            all_predictions[key] = xm.all_gather(all_predictions[key], dim=0)
            all_targets[key] = xm.all_gather(all_targets[key], dim=0)

        all_prev_fire = xm.all_gather(all_prev_fire, dim=0)

        # Mark step after all_gather
        xm.mark_step()
        xm.rendezvous("post_all_gather")

        # Aggregate losses across cores
        result = {
            "loss_total": _reduce_op(
                total_loss_sum / num_batches, device, "loss_total_reduce"
            ),
            "loss_polygon": _reduce_op(
                polygon_loss_sum / num_batches, device, "polygon_loss_reduce"
            ),
            "loss_pm25": _reduce_op(
                pm25_loss_sum / num_batches, device, "pm25_loss_reduce"
            )
        }

        xm.mark_step()
    else:
        result = {
            "loss_total": total_loss_sum / num_batches,
            "loss_polygon": polygon_loss_sum / num_batches,
            "loss_pm25": pm25_loss_sum / num_batches,
        }

    # Compute metrics (polygon and PM2.5)
    metrics = compute_metrics(
        all_predictions,
        all_targets,
        denorm_stats=denorm_stats,
        pm25_feature_name="hrrr_MASSDEN",
)

    # Compute spread-only metrics (previously-non-fire pixels)
    spread_metrics = compute_spread_metrics(
        all_predictions["polygon"], all_targets["polygon"], all_prev_fire
    )
    metrics["polygon"].update(spread_metrics)

    if use_tpu and is_master:
        print(f"   DEBUG: Metrics computed on "
              f"{all_predictions['polygon'].shape[0]} samples")

    if use_tpu:
        xm.rendezvous("eval_complete")

    result.update(
        {
            "polygon": metrics["polygon"],
            "pm25": metrics["pm25"],
        }
    )

    return result


def train(
    config: Optional[ExperimentConfig] = None,
    num_epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 0.0001,
    pos_weight: float = 3.0,
    accumulation_steps: int = 1,
    clip_and_normalize: bool = False,
    device: torch.device = None,
    training_manifest_path: Optional[str] = None,
    checkpoint_dir: str = "checkpoints",
    log_dir: str = "logs",
    resume_from: str = None,
    root_path: str = "kaggle",
    incidents: list[str] = None,
    split_method: SplitMethod = "date",
    num_workers: int = 4,
    augment: bool = False,
    random_crop: bool = False,
    crop_size: int = 256,
    enable_tiling: bool = False,
    tile_size: int = None,
    sample_size: int = 1024,
    use_cache: bool = True,
    cache_size: int = 2000,
):
    """Main training function.

    Args:
        config: ExperimentConfig object (if provided, takes precedence over
          other args)
        num_epochs: Number of epochs to train (paper uses 1000)
        batch_size: Batch size (paper uses 32-256, we default to 32)
        learning_rate: Learning rate (paper uses 0.0001)
        pos_weight: Weight for positive class (paper uses 3.0)
        accumulation_steps: Number of batches to accumulate gradients over
        clip_and_normalize: Clip and normalize features using predefined values
        device: Device to train on (auto-detect if None)
        training_manifest_path: path to training manifest
        checkpoint_dir: Directory to save checkpoints
        log_dir: Directory for tensorboard logs
        resume_from: Path to checkpoint to resume from (optional)
        root_path: Path to data directory
        incidents: List of incident names to use (None for all)
        split_method: How to split data ('incident' or 'date')
        num_workers: Number of data loading workers
        random_crop: Whether to use random cropping
        crop_size: Size to crop to if random_crop is True
        enable_tiling: Whether to enable tiling
        tile_size: Size of tiles in pixels
        sample_size: Original geoTIFF size (default: 1024)
        use_cache: Enable storage backend caching
        cache_size: Maximum number of files to cache
    """
    # If config is provided, extract parameters from it
    if config is not None:
        num_epochs = config.training.num_epochs
        batch_size = config.data.batch_size
        learning_rate = config.training.learning_rate
        pos_weight = config.training.pos_weight
        accumulation_steps = config.training.accumulation_steps
        polygon_loss_weight = config.training.polygon_loss_weight
        pm25_loss_weight = config.training.pm25_loss_weight
        clip_and_normalize = config.data.clip_and_normalize
        training_manifest_path = config.training.training_manifest
        device = config.training.device
        checkpoint_dir = config.training.checkpoint_dir
        log_dir = config.training.log_dir
        resume_from = config.training.resume_from
        root_path = config.data.root_path
        incidents = config.data.incidents
        split_method = config.data.split_method
        num_workers = config.data.num_workers
        augment = config.data.augment
        random_crop = config.data.random_crop
        crop_size = config.data.crop_size
        random_state = config.data.random_state
        val_size = config.data.val_size
        test_size = config.data.test_size
        categorical_embedding_dim = config.model.categorical_embedding_dim
        dropout_rate = config.model.dropout_rate
        out_channels = config.model.out_channels

        # Tiling parameters
        enable_tiling = config.data.enable_tiling
        tile_size = config.data.tile_size
        sample_size = config.data.sample_size

        # Cache parameters
        use_cache = config.data.use_cache
        cache_size = config.data.cache_size

        assert out_channels == 1, (
            f"Incorrect model setup: The number of `out_channels` must be 1, "
            f"got {out_channels}."
        )

    # Validate split_method (Note: This is a train guard to avoid unintentional
    # training on *all* samples. If one really wants to train on all samples, we
    # should implement a separate split_method for inference only.)
    if split_method.lower() == "none":
        raise ValueError(
            "Trying to run model training without sample splits would result "
            "in zero samples being withheld for later inference on unseen "
            "data. This is likely a user error. For training, `split_method` "
            "should be either of `date` or `incident`. Aborting."
        )

    # Setup device
    use_tpu = device is not None and device.lower() == "tpu"

    if use_tpu:
        # TPU-specific imports and setup
        import torch_xla.core.xla_model as xm
        import torch_xla.runtime as xr
        import torch_xla.distributed.parallel_loader as pl

        # Get TPU device and distributed training state
        device = xm.xla_device()
        ordinal = xr.global_ordinal()
        world_size = xr.global_runtime_device_count()
        is_master = xm.is_master_ordinal()

        # Only master prints device info
        if is_master:
            print(f"Using TPU with {world_size} cores")
            print(f"TPU Device: {device}")
    else:
        # Non-TPU device setup (CPU/CUDA/MPS)
        if device is None:
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif (torch.backends.mps.is_available()
                  and torch.backends.mps.is_built()):
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        else:
            device = torch.device(device)

        # Single process training
        ordinal = 0
        world_size = 1
        is_master = True

        print(f"Using device {device}")

    # Create directories
    if is_master:
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

    # Synchronize all processes after directory creation
    if use_tpu:
        xm.rendezvous("init_directories")

    # Setup tensorboard
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"run_{timestamp}"
    if is_master:
        writer = SummaryWriter(os.path.join(log_dir, run_name))
    else:
        writer = None

    # Create dataloaders
    if is_master:
        print("Loading datasets...")
    train_loader, eval_loader, test_loader = create_dataloaders(
        root_path=root_path,
        training_manifest_path=training_manifest_path,
        batch_size=batch_size,
        split_method=split_method,
        val_size=val_size,
        test_size=test_size,
        num_workers=num_workers,
        augment=augment,
        random_crop=random_crop,
        crop_size=crop_size,
        center_crop=False,
        clip_and_normalize=clip_and_normalize,
        normalize_values=NORMALIZATION_VALUES,
        random_state=random_state,
        incidents=incidents,
        enable_tiling=enable_tiling,
        tile_size=tile_size,
        sample_size=sample_size,
        use_tpu=use_tpu,
        use_cache=use_cache,
        cache_size=cache_size,
    )

    # Wrap dataloaders for TPU if needed
    if use_tpu:
        if is_master:
            print("Wrapping dataloaders with MpDeviceLoader for TPU...")
        train_loader = pl.MpDeviceLoader(train_loader, device)
        eval_loader = pl.MpDeviceLoader(eval_loader, device)
        test_loader = pl.MpDeviceLoader(test_loader, device)

    # Get feature dimensions and categorical info from dataloader
    feature_dims = get_feature_dimensions(train_loader)
    dataset = get_dataset_from_loader(train_loader)
    categorical_info = get_categorical_info(dataset)

    if is_master:
        print(f"\nDataset feature dimensions:")
        print(f"  Continuous channels: "
              f"{feature_dims['num_continuous_channels']}")
        print(f"  Categorical channels: "
              f"{feature_dims['num_categorical_channels']}")
        print(f"  Spatial size: {feature_dims['spatial_size']}")

        if categorical_info:
            print(f"\nCategorical features:")
            for feat_name, info in categorical_info.items():
                print(f"  {feat_name}: {info['num_classes']} classes")

    # Create categorical configs for model
    # Default embedding dimension: 16 (@TODO: modify if neccessary)
    categorical_configs = {}
    if categorical_info:
        for feat_name, info in categorical_info.items():
            categorical_configs[feat_name] = {
                "num_classes": info["num_classes"],
                "embedding_dim": categorical_embedding_dim,
            }

    # Get denormalization stats for PM2.5
    denorm_stats = NORMALIZATION_VALUES["hrrr_MASSDEN"]

    # Create model
    if is_master:
        print("Creating model...")
    #model = CNNAutoencoder(in_channels=19, out_channels=1)
    model = create_model(
        num_continuous_channels=feature_dims["num_continuous_channels"],
        categorical_configs=(categorical_configs
                             if categorical_configs else None),
        out_channels=out_channels,
        dropout_rate=dropout_rate,
    )
    model = model.to(device)

    # Print model info
    if is_master:
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters: {total_params:,}")

    # Handle pos_weight: compute if "auto", otherwise use provided value
    if isinstance(pos_weight, str) and pos_weight.lower() == "auto":
        if is_master:
            print("\nComputing pos_weight from training data...")
        computed_pos_weight = tile_utils.compute_pos_weight_from_data(
            train_loader, device
        )
        pos_weight_value = computed_pos_weight
        if is_master:
            print(f"Using computed pos_weight: {pos_weight_value:.4f}")
    else:
        pos_weight_value = float(pos_weight)
        if is_master:
            print(f"Using manual pos_weight: {pos_weight_value:.4f}")

    # Create loss functions for multi-task learning and optimizer
    # Polygon task: Binary cross-entropy with logits loss
    # pos_weight applies weight to positive class (fire pixels)
    # Explicit device placement for compatibility with MPS/Apple GPUs.
    criterion_bce = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_value], device=device)
    )

    # PM2.5 task: MaskedMSE loss
    criterion_mse = MaskedMSELoss()

    # Loss weights
    loss_weights = {
        "polygon": polygon_loss_weight,
        "pm25": pm25_loss_weight,
    }

    # Create optimizer
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate,
                           weight_decay=1e-4)

    # Resume from checkpoint if specified
    start_epoch = 1
    # Combined loss
    best_eval_loss = float("inf")
    best_polygon_epoch = 0
    best_pm25_epoch = 0
    best_combined_epoch = 0
    # best_auc_pr = 0

    if resume_from:
        if is_master:
            print(f"\nResuming from checkpoint: {resume_from}")

        # On TPU, load to CPU first, then move to XLA devices
        if use_tpu:
            checkpoint = torch.load(resume_from, map_location="cpu",
                                    weights_only=False)

            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        else:
            checkpoint = torch.load(resume_from, map_location=device,
                                    weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        start_epoch = checkpoint["epoch"] + 1
        best_auc_pr = checkpoint.get("polygon_auc_pr", 0)
        best_eval_loss = checkpoint.get("eval_loss_total", float("inf"))

        if is_master:
            print(f"  Resumed from epoch {checkpoint['epoch']}")
            print(f"  Best AUC-PR so far: {best_auc_pr:.4f}")
            print(f"  Continuing training from epoch {start_epoch}")

        # Update hyperparameters if they changed
        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate
        if is_master:
            print(f"  Learning rate set to: {learning_rate}")

        if use_tpu:
            xm.rendezvous("checkpoint_loaded")

    # Training loop
    if is_master:
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Run name: {run_name}")
        print(f"Batch size per core: {batch_size}")
        if world_size > 1:
            print(f"Number of cores: {world_size}")
            print(f"Global batch size: {batch_size * world_size}")
        print(f"Effective batch size: "
              f"{batch_size * accumulation_steps * world_size}")
        print(f"Pos weight: {pos_weight_value:.4f}")
        print(f"Loss weights - Polygon: {loss_weights['polygon']}, PM2.5: "
              f"{loss_weights['pm25']}")
        if enable_tiling:
            print(f"Tiling enabled: {tile_size}x{tile_size} tiles")
        print(f"Checkpoints will be saved to: {checkpoint_dir}/")

    for epoch in range(start_epoch, num_epochs + 1):
        # Train
        train_losses = train_epoch(
            model=model,
            dataloader=train_loader,
            criterion_bce=criterion_bce,
            criterion_mse=criterion_mse,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            loss_weights=loss_weights,
            accumulation_steps=accumulation_steps,
            use_tpu=use_tpu,
            is_master=is_master,
        )

        # Evaluate on validation set
        eval_metrics = evaluate(
            model=model,
            dataloader=eval_loader,
            criterion_bce=criterion_bce,
            criterion_mse=criterion_mse,
            device=device,
            loss_weights=loss_weights,
            denorm_stats=denorm_stats,
            split="eval",
            use_tpu=use_tpu,
            is_master=is_master,
        )

        # Log metrics to TensorBoard
        if is_master and writer is not None:
            # Train losses
            writer.add_scalar("Loss/train_total", train_losses["total"], epoch)
            writer.add_scalar("Loss/train_polygon", train_losses["polygon"],
                              epoch)
            writer.add_scalar("Loss/train_pm25", train_losses["pm25"], epoch)

            # Eval losses
            writer.add_scalar("Loss/eval_total", eval_metrics["loss_total"],
                              epoch)
            writer.add_scalar("Loss/eval_polygon", eval_metrics["loss_polygon"],
                              epoch)
            writer.add_scalar("Loss/eval_pm25", eval_metrics["loss_pm25"],
                              epoch)

            # Polygon metrics
            writer.add_scalar("Metrics/Polygon/AUC_PR",
                              eval_metrics["polygon"]["auc_pr"], epoch)
            writer.add_scalar("Metrics/Polygon/Precision",
                              eval_metrics["polygon"]["precision"], epoch)
            writer.add_scalar("Metrics/Polygon/Recall",
                              eval_metrics["polygon"]["recall"], epoch)
            writer.add_scalar("Metrics/Polygon/F1",
                              eval_metrics["polygon"].get("f1", float("nan")),
                              epoch)
            writer.add_scalar("Metrics/Polygon/IoU",
                              eval_metrics["polygon"].get("iou", float("nan")),
                              epoch)
            if not np.isnan(eval_metrics["polygon"]["spread_auc_pr"]):
                writer.add_scalar(
                    "Metrics/Spread_AUC_PR",
                    eval_metrics["polygon"]["spread_auc_pr"],
                    epoch
                )
                writer.add_scalar(
                    "Metrics/Spread_Precision",
                    eval_metrics["polygon"]["spread_precision"],
                    epoch
                )
                writer.add_scalar(
                    "Metrics/Spread_Recall",
                    eval_metrics["polygon"]["spread_recall"],
                    epoch
                )


            # PM2.5 metrics
            writer.add_scalar(
                "Metrics/PM25/RMSE",
                eval_metrics["pm25"]["rmse"],
                epoch
            )
            writer.add_scalar(
                "Metrics/PM25/RMSE_LOG",
                eval_metrics["pm25"]["rmse_log"],
                epoch
            )
            writer.add_scalar(
                "Metrics/PM25/MAE",
                eval_metrics["pm25"]["mae"],
                epoch
            )
            writer.add_scalar(
                "Metrics/PM25/MEDAE",
                eval_metrics["pm25"]["medae"],
                epoch
            )
            writer.add_scalar(
                "Metrics/PM25/R2_LOG",
                eval_metrics["pm25"]["r2_log"],
                epoch
            )

        # Print metrics to console
        if is_master:
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"  Train Loss (total): {train_losses['total']:.4f} "
                  f"[polygon: {train_losses['polygon']:.4f}, "
                  f"PM2.5: {train_losses['pm25']:.4f}]")
            print(f"  Eval Loss (total):  {eval_metrics['loss_total']:.4f} "
                  f"[polygon: {eval_metrics['loss_polygon']:.4f} "
                  f"PM2.5: {eval_metrics['loss_pm25']:.4f}]")
            print(f"  Polygon - AUC-PR:     "
                  f"{eval_metrics['polygon']['auc_pr']:.4f}")
            print(f"  Polygon - Precision:  "
                  f"{eval_metrics['polygon']['precision']:.4f}")
            print(f"  Polygon - Recall:     "
                  f"{eval_metrics['polygon']['recall']:.4f}")
            print(f"  Polygon - F1:         "
                  f"{eval_metrics['polygon'].get('f1', float('nan')):.4f}")
            print(f"  Polygon - IOU:        "
                  f"{eval_metrics['polygon'].get('iou', float('nan')):.4f}")
            print(f"  PM2.5 - RMSE:         "
                  f"{eval_metrics['pm25']['rmse']:.4f} mu g / m^3")
            print(f"  PM2.5 - MAE:          "
                  f"{eval_metrics['pm25']['mae']:.4f} mu g / m^3")
            print(f"  PM2.5 - MEDAE:        "
                  f"{eval_metrics['pm25']['medae']:.4f} mu g / m^3")
            print(f"  PM2.5 - RMSE-LOG:     "
                  f"{eval_metrics['pm25']['rmse_log']:.4f} log(mu g / m^3)")
            print(f"  PM2.5 - R2-LOG:     "
                  f"{eval_metrics['pm25']['r2_log']:.4f}")
            spread_auc = eval_metrics["polygon"]["spread_auc_pr"]
            if not np.isnan(spread_auc):
                print(f"  Spread AUC-PR:    "
                      f"{eval_metrics['polygon']['spread_auc_pr']:.4f}")
                print(f"  Spread Precision: "
                      f"{eval_metrics['polygon']['spread_precision']:.4f}")
                print(f"  Spread Recall:    "
                      f"{eval_metrics['polygon']['spread_recall']:.4f}")
            else:
                print(f"  Spread metrics:   N/A (single class in subset)")

        # Visualize predictions every 10 epochs (best-effort: requires the
        # optional [viz] extra and is skipped if unavailable/incompatible).
        if (not use_tpu) and (epoch % 10 == 0):
            try:
                from wildfire_spread.viz.visualizer import (
                    visualize_multi_task_predictions,
                )
                visualize_multi_task_predictions(
                    model, eval_loader, device, checkpoint_dir, epoch,
                    num_samples=4, denorm_stats=denorm_stats,
                )
            except Exception as viz_err:  # noqa: BLE001
                logger.debug(f"Skipping periodic visualization: {viz_err}")

        # Prepare checkpoint metadata
        checkpoint_metadata = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),

            # Training losses
            "train_loss_total": train_losses["total"],
            "train_loss_polygon": train_losses["polygon"],
            "train_loss_pm25": train_losses["pm25"],

            # Evaluation losses
            "eval_loss_total": eval_metrics["loss_total"],
            "eval_loss_polygon": eval_metrics["loss_polygon"],
            "eval_loss_pm25": eval_metrics["loss_pm25"],

            # Polygon metrics
            "polygon_auc_pr": eval_metrics["polygon"]["auc_pr"],
            "polygon_precision": eval_metrics["polygon"]["precision"],
            "polygon_recall": eval_metrics["polygon"]["recall"],
            "spread_auc_pr": eval_metrics["polygon"]["spread_auc_pr"],
            "spread_precision": eval_metrics["polygon"]["spread_precision"],
            "spread_recall": eval_metrics["polygon"]["spread_recall"],

            # PM2.5 metric
            "pm25_rmse": eval_metrics["pm25"]["rmse"],
            "pm25_rmse_log": eval_metrics["pm25"]["rmse_log"],
            "pm25_mae": eval_metrics["pm25"]["mae"],
            "pm25_medae": eval_metrics["pm25"]["medae"],
            "pm25_r2_log": eval_metrics["pm25"]["r2_log"],

            # Hyperparameters
            "hyperparameters": {
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "pos_weight": pos_weight_value,
                "polygon_loss_weight": loss_weights["polygon"],
                "pm25_loss_weight": loss_weights["pm25"],
                "enable_tiling": enable_tiling,
                "tile_size": tile_size if enable_tiling else None,
            },
            "timestamp": timestamp,
            "run_name": run_name,
        }

        # Synchronize before checkpointing
        if use_tpu:
            xm.rendezvous("pre_checkpoint")

        # Save checkpoint every epoch
        if is_master:
            checkpoint_path = os.path.join(checkpoint_dir,
                                           f"epoch_{epoch:04d}.pt")
            if use_tpu:
                xm.save(checkpoint_metadata, checkpoint_path)
            else:
                torch.save(checkpoint_metadata, checkpoint_path)

            # Track best performance for each task
            if eval_metrics["polygon"]["auc_pr"] > (
                0 if best_polygon_epoch == 0 
                else checkpoint_metadata.get("polygon_auc_pr", 0)
            ):
                best_polygon_epoch = epoch

            if eval_metrics["pm25"]["rmse_log"] < (
                float("inf") if best_pm25_epoch == 0
                else checkpoint_metadata.get("pm25_rmse_log", float("inf"))
            ):
                best_pm25_epoch = epoch

            # Save best model based on combined loss
            if eval_metrics["loss_total"] < best_eval_loss:
                best_eval_loss = eval_metrics["loss_total"]
                best_combined_epoch = epoch

                best_model_path = os.path.join(checkpoint_dir, "best_model.pt")
                if use_tpu:
                    xm.save(checkpoint_metadata, best_model_path)
                else:
                    torch.save(checkpoint_metadata, best_model_path)

                print(f"  ✓ New best model! "
                      f"(Combined loss: {best_eval_loss:.4f})")
                print(f"    Polygon AUC-PR: "
                      f"{eval_metrics['polygon']['auc_pr']:.4f}, "
                      f"PM2.5 RMSE: {eval_metrics['pm25']['rmse']:.2f} "
                      f"mu g / m^3, PM2.5 MEDAE: "
                      f"{eval_metrics['pm25']['medae']:.2f} mu g / m^3, "
                      f"PM2.5 R2_LOG: {eval_metrics['pm25']['r2_log']:.2f} "
                      f"log(mu g / m^3)"
                )

            # Also save latest model
            latest_path = os.path.join(checkpoint_dir, "latest.pt")
            if use_tpu:
                xm.save(checkpoint_metadata, latest_path)
            else:
                torch.save(checkpoint_metadata, latest_path)

        # Synchronize after checkpointing
        if use_tpu:
            xm.rendezvous("post_checkpoint")

    if is_master and writer is not None:
        writer.close()

    if is_master:
        print("\n✓ Training complete!")
        print(f"\nBest performance summary:")
        print(f"  Best combined loss: {best_eval_loss:.4f} (epoch "
              f"{best_combined_epoch})")
        print(f"  Best polygon AUC-PR epoch: {best_polygon_epoch}")
        print(f"  Best PM2.5 RMSE epoch: {best_pm25_epoch}")
        print(f"  Best combined loss: {best_eval_loss:.4f}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Train wildfire spread prediction model"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config_template.yaml",
        help="Path to YAML config file"
    )

    args = parser.parse_args()

    # Load configuration from YAML
    config = ExperimentConfig.from_yaml(args.config)

    print("=" * 60)
    print(f"Training Configuration (from {args.config})")
    print("=" * 60)
    print(f"Experiment: {config.experiment_name}")
    if config.description:
        print(f"Description: {config.description}")
    print("\nData Configuration:")
    print(f"  Root path: {config.data.root_path}")
    print(f"  Incidents: {config.data.incidents or 'all'}")
    print(f"  Split method: {config.data.split_method}")
    print(f"  Random state: {config.data.random_state}")
    print(f"  Batch size: {config.data.batch_size}")
    print(f"  Clip & normalize: {config.data.clip_and_normalize}")
    print(f"  Random crop with crop size: {config.data.crop_size}"
          if config.data.random_crop else f"  No random crop")
    print("  {} data augmentation".format(
        "With" if config.data.augment else "Without"))

    if config.data.enable_tiling:
        print(f"  Tiling: ENABLED")
        print(f"    Tile size: {config.data.tile_size}x{config.data.tile_size}")
        print(f"    Original size: {config.data.sample_size}x"
              f"{config.data.sample_size}")
        tiles_per_image = (
            config.data.sample_size // config.data.tile_size) ** 2
        print(f"    Tiles per image: {tiles_per_image}")
    else:
        print(f"  Tiling: DISABLED (using full {config.data.sample_size}x"
              f"{config.data.sample_size} images)")


    print("\nTraining Configuration:")
    print(f"  Epochs: {config.training.num_epochs}")
    print(f"  Learning rate: {config.training.learning_rate}")
    print(f"  Accumulation steps: {config.training.accumulation_steps}")
    print(f"  Effective batch size: "
          f"{config.data.batch_size * config.training.accumulation_steps}")

    # Pint pos_weight info
    if (isinstance(config.training.pos_weight, str)
        and config.training.pos_weight.lower() == "auto"):
        print("  Pos weight: AUTO (will be computed from training data")
    else:
        print(f" Pos weight: {config.training.pos_weight}")

    print("=" * 60)
    print()

    train(config=config)


if __name__ == "__main__":
    main()
