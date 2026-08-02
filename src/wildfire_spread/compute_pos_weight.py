"""
Utility script to precompute pos_weight for different tiling configurations.

This script computes the optimal pos_weight from training data and saves it
for later use. Useful for:
1. Understanding class balance across different tile sizes
2. Precomputing values to avoid recomputation during training
3. Comparing pos_weight values across different configurations

Usage:
    python scripts/compute_pos_weight.py --config config.yaml
    python scripts/compute_pos_weight.py --config config.yaml --save results/pos_weights.yaml
"""

import argparse
import os

import torch
import yaml

from wildfire_spread.config import ExperimentConfig
from wildfire_spread import dataloader
from wildfire_spread.feature_manifest import NORMALIZATION_VALUES
from wildfire_spread.tile_utils import compute_pos_weight_from_data

def compute_and_display_pos_weight(config: ExperimentConfig, save_path=None):
    """
    Compute pos_weight for a given configuration and optionally save results.
    
    Args:
        config: ExperimentConfig object
        save_path: Optional path to save results as YAML
    """
    print("=" * 70)
    print("Computing pos_weight from Training Data")
    print("=" * 70)
    
    # Display configuration
    print(f"\nConfiguration:")
    print(f"  Root path: {config.data.root_path}")
    print(f"  Incidents: {config.data.incidents or 'all'}")
    print(f"  Split method: {config.data.split_method}")
    print(f"  Batch size: {config.data.batch_size}")
    
    if config.data.enable_tiling:
        print(f"  Tiling: ENABLED")
        print(f"    Tile size: {config.data.tile_size}x{config.data.tile_size}")
        print(f"    Original size: {config.data.sample_size}x"
              f"{config.data.sample_size}")
        tiles_per_image = (
            config.data.sample_size // config.data.tile_size) ** 2
        print(f"    Tiles per image: {tiles_per_image}")
    else:
        print(f"  Tiling: DISABLED")
        print(f"    Image size: {config.data.sample_size}x"
              f"{config.data.sample_size}")
    
    # Setup device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available() and torch.backends.mps.is_built():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"  Device: {device}")
    
    # Create dataloaders
    print("\n" + "-" * 70)
    print("Creating dataloaders...")
    print("-" * 70)
    
    train_loader, val_loader, test_loader = dataloader.create_dataloaders(
        root_path=config.data.root_path,
        batch_size=config.data.batch_size,
        split_method=config.data.split_method,
        num_workers=config.data.num_workers,
        augment=False,  # No augmentation for statistics
        random_crop=False,
        center_crop=False,
        clip_and_normalize=config.data.clip_and_normalize,
        normalize_values=NORMALIZATION_VALUES,
        random_state=config.data.random_state,
        incidents=config.data.incidents,
        enable_tiling=config.data.enable_tiling,
        tile_size=config.data.tile_size,
        sample_size=config.data.sample_size,
    )
    
    print(f"\nDataset sizes:")
    print(f"  Training samples: {len(train_loader.dataset)}")
    print(f"  Validation samples: {len(val_loader.dataset)}")
    print(f"  Test samples: {len(test_loader.dataset)}")
    
    # Compute pos_weight
    print("\n" + "-" * 70)
    print("Computing pos_weight from training data...")
    print("-" * 70)
    
    pos_weight = compute_pos_weight_from_data(train_loader, device)
    
    # Display results
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"\nComputed pos_weight: {pos_weight:.6f}")
    print(f"\nRecommendation:")
    print(f"  Add the following to your config YAML:")
    print(f"\n  training:")
    print(f"    pos_weight: {pos_weight:.4f}")
    print(f"\n  Or use `auto` to compute automatically during training:")
    print(f"\n  training:")
    print(f"    pos_weight: auto")
    
    # Save results if requested
    if save_path:
        results = {
            "pos_weight": float(pos_weight),
            "configuration": {
                "enable_tiling": config.data.enable_tiling,
                "tile_size": (
                    config.data.tile_size if config.data.enable_tiling else None
                ),
                "sample_size": config.data.sample_size,
                "incidents": config.data.incidents,
                "split_method": config.data.split_method,
                "num_training_samples": len(train_loader.dataset),
            }
        }
        
        # Create directory if needed
        os.makedirs(
            os.path.dirname(save_path) if os.path.dirname(save_path) else ".", 
            exist_ok=True
        )
        
        with open(save_path, "w") as f:
            yaml.dump(results, f, default_flow_style=False)
        
        print(f"\nResults saved to: {save_path}")
    
    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Compute optimal pos_weight from training data"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file"
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optional path to save results as YAML"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = ExperimentConfig.from_yaml(args.config)
    
    # Compute and display
    compute_and_display_pos_weight(config, args.save)


if __name__ == "__main__":
    main()
