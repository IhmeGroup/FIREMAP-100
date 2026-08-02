"""Utility functions for tiling and computing optimal pos_weight"""

import logging
from typing import Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def validate_tiling_config(
    sample_size: int,
    tile_size: Optional[int],
    use_tpu: bool = False
) -> None:
    """
    Validate that tile_size perfectly divides sample_size.
    
    Args:
        sample_size: Original image size in pixels (e.g., 1024)
        tile_size: Requested tile size in pixels (e.g., 256)
        use_tpu: Whether process is executed on TPU

    Raises:
        ValueError: If tile_size doesn't perfectly divide sample_size
    """
    if use_tpu:
        # TPU-specific imports and setup
        import torch_xla.core.xla_model as xm

        is_master = xm.is_master_ordinal()
    else:
        # Single process training
        ordinal = 0
        world_size = 1
        is_master = True

    if tile_size is None:
        return
    
    if sample_size % tile_size != 0:
        valid_sizes = (
            sample_size // i
            for i in range(1, sample_size + 1)
            if sample_size % i == 0
        )
        raise ValueError(
            f"tile_size ({tile_size} pixels) must perfectly divide sample_size "
            f"({sample_size} pixels). Valid tile sizes for {sample_size}: "
            f"{[valid_sizes]}"
        )

    if is_master:
        logger.info(
            f"Tiling enabled: {sample_size}x{sample_size} images will be "
            f"split into {(sample_size // tile_size) ** 2} tiles of "
            f"{tile_size}x{tile_size} pixels each"
        )


def expand_samples_with_tiles(
    samples: list[dict[str, str]],
    sample_size: int,
    tile_size: int,
    use_tpu: bool = False,
) -> list[dict[str, str]]:
    """
    Expand sample list to include tile coordinates.
    
    Args:
        samples: Original list of samples with 'incident' and 'date'
        sample_size: Original image size (e.g., 1024)
        tile_size: Size of each tile (e.g., 256)
        use_tpu: Whether process is executed on TPU
 
    Returns:
        Expanded list where each original sample becomes multiple tile samples
    """
    if use_tpu:
        # TPU-specific imports and setup
        import torch_xla.core.xla_model as xm

        is_master = xm.is_master_ordinal()
    else:
        # Single process training
        ordinal = 0
        world_size = 1
        is_master = True

    n_tiles_per_dim = sample_size // tile_size
    expanded_samples = []
    
    for sample in samples:
        for tile_row in range(n_tiles_per_dim):
            for tile_col in range(n_tiles_per_dim):
                tile_sample = sample.copy()
                tile_sample['tile_row'] = tile_row
                tile_sample['tile_col'] = tile_col
                tile_sample['tile_size'] = tile_size
                expanded_samples.append(tile_sample)

    if is_master:
        logger.info(
            f"Expanded {len(samples)} samples into {len(expanded_samples)} "
            f"tiles ({n_tiles_per_dim}x{n_tiles_per_dim} tiles per sample)"
        )
    
    return expanded_samples


def compute_pos_weight_from_data(
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """
    Compute optimal pos_weight from training data statistics.
    
    Iterates through the entire dataloader once to calculate the ratio of
    negative to positive pixels across all samples.
    
    Args:
        dataloader: Training dataloader
        device: Device to use for computation
        
    Returns:
        Computed pos_weight value (num_negative / num_positive)
    """
    logger.info("Computing pos_weight from training data...")
    
    total_positive = 0
    total_negative = 0
    
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(tqdm(
            dataloader, desc="Computing pos_weight"
        )):
            # Unpack
            if len(batch_data) == 3:
                # Metadata is available
                features, labels_dict, metadata = batch_data
                has_metadata = True
            else:
                # No metadata found
                features, labels_dict = batch_data
                has_metadata = False
                metadata = None

            # Use polygon labels (binary fire/no-fire)
            targets = labels_dict["polygon"]
            
            # Count positives and negatives
            positive_pixels = (targets == 1).sum().item()
            negative_pixels = (targets == 0).sum().item()
            
            total_positive += positive_pixels
            total_negative += negative_pixels
    
    if total_positive == 0:
        logger.warning("No positive pixels found in training data! "
                       "Setting pos_weight to 1.0")
        return 1.0
    
    pos_weight = total_negative / total_positive
    
    logger.info(f"Computed pos_weight: {pos_weight:.4f}")
    logger.info(f"  Positive pixels: {total_positive:,}")
    logger.info(f"  Negative pixels: {total_negative:,}")
    logger.info(f"  Ratio (neg/pos): {pos_weight:.4f}")
    
    return pos_weight
