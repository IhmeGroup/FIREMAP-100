"""Utility functions to load dataloaders and models from configuration files.

This module helps reproduce the exact data splits and model setup used during
training, which is essential for running inference on the correct test set.
"""

import torch
from torch.utils.data import DataLoader

from wildfire_spread.config import ExperimentConfig
from wildfire_spread import dataloader


def create_dataloaders_from_config(
    config: ExperimentConfig,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create dataloaders using the exact configuration from a training run.

    This ensures that the train/val/test splits are identical to those used
    during training, which is critical for proper evaluation.

    Args:
        config: ExperimentConfig loaded from YAML file

    Returns:
        train_loader, val_loader, test_loader
    """
    train_loader, val_loader, test_loader = dataloader.create_dataloaders(
        root_path=config.data.root_path,
        batch_size=config.data.batch_size,
        split_method=config.data.split_method,
        val_size=config.data.val_size,
        test_size=config.data.test_size,
        num_workers=config.data.num_workers,
        normalize_values=dataloader.NORMALIZATION_VALUES,
        clip_and_normalize=config.data.clip_and_normalize,
        random_crop=False,  # Never use random crop for inference
        center_crop=config.data.center_crop,
        crop_size=config.data.crop_size,
        random_state=config.data.random_state,
        incidents=config.data.incidents,
        use_cache=config.data.use_cache,
        cache_size=config.data.cache_size,
    )

    return train_loader, val_loader, test_loader


def load_model_from_checkpoint(
    checkpoint_path: str,
    config: ExperimentConfig,
    device: str = "cpu",
):
    """Load a trained model from a checkpoint file.

    Args:
        checkpoint_path: Path to the checkpoint .pt file
        config: ExperimentConfig with model architecture settings
        device: Device to load model onto

    Returns:
        Loaded model ready for inference
    """
    from wildfire_spread.model import create_model

    # First, we need to get feature dimensions from data
    # Load just one batch to determine dimensions
    train_loader, _, _ = create_dataloaders_from_config(config)
    feature_dims = dataloader.get_feature_dimensions(train_loader)
    categorical_info = dataloader.get_categorical_info(train_loader.dataset)

    # Create categorical configs for model
    categorical_configs = {}
    if categorical_info:
        for feat_name, info in categorical_info.items():
            categorical_configs[feat_name] = {
                "num_classes": info["num_classes"],
                "embedding_dim": config.model.categorical_embedding_dim,
            }

    # Create model with same architecture
    model = create_model(
        num_continuous_channels=feature_dims["num_continuous_channels"],
        categorical_configs=(categorical_configs
                             if categorical_configs else None),
        out_channels=config.model.out_channels,
        dropout_rate=config.model.dropout_rate,
    )

    # Load trained weights
    checkpoint = torch.load(checkpoint_path, map_location=device,
                            weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    return model


if __name__ == "__main__":
    """Example usage for running inference."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Load model and data from config for inference"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the config YAML file used for training"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the model checkpoint (.pt file)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device to run inference on"
    )

    args = parser.parse_args()

    # Load configuration
    print(f"Loading configuration from: {args.config}")
    config = ExperimentConfig.from_yaml(args.config)

    # Create dataloaders with exact same splits as training
    print("Creating dataloaders with same configuration as training...")
    train_loader, val_loader, test_loader = create_dataloaders_from_config(
        config
    )

    print(f"  Train samples: {len(train_loader.dataset)}")
    print(f"  Val samples: {len(val_loader.dataset)}")
    print(f"  Test samples: {len(test_loader.dataset)}")

    # Load model
    print(f"\nLoading model from checkpoint: {args.checkpoint}")
    model = load_model_from_checkpoint(args.checkpoint, config,
                                       device=args.device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {total_params:,}")
    print("\nModel and data loaded successfully!")
    print("You can now run inference on the test set.")
