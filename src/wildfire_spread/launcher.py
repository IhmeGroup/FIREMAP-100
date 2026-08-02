"""
Launcher script for wildfire spread prediction model training.

Supports both regular devices (CPU/GPU/MPS) and TPU training.
For TPU training, automatically handles multi-core spawning via
torch_xla.launch.
"""

import argparse
import logging
import os
from pathlib import Path
import sys

from wildfire_spread import git_util
from wildfire_spread.config import ExperimentConfig


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def print_config_summary(config: ExperimentConfig):
    """Print training configuration summary."""
    print("=" * 60)
    print(f"Training Configuration: {config.experiment_name}")
    print("=" * 60)

    if config.description:
        print(f"Description: {config.description}")

    print("\nData Configuration:")
    print(f"  Root path: {config.data.root_path}")
    print(f"  Incidents: {config.data.incidents or 'all'}")
    print(f"  Split method: {config.data.split_method}")
    print(f"  Random state: {config.data.random_state}")
    print(f"  Batch size: {config.data.batch_size}")
    print(f"  Clip & normalize: {config.data.clip_and_normalize}")

    if config.data.random_crop:
        print(f"  Random crop with crop size: {config.data.crop_size}")
    else:
        print(f"  No random crop")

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

    # Print pos_weight info
    if (isinstance(config.training.pos_weight, str)
        and config.training.pos_weight.lower() == "auto"):
        print("  Pos weight: AUTO (will be computed from training data)")
    else:
        print(f"  Pos weight: {config.training.pos_weight}")

    # Print device info
    device = config.training.device
    if device and device.lower() == "tpu":
        print(f"  Device: TPU (multi-core training)")
    else:
        print(f"  Device: {device or 'auto-detect'}")

    print("=" * 60)
    print()


def train_wrapper(index: int, config: ExperimentConfig):
    """
    Wrapper function for training that handles per-process setup.

    This function is called by torch_xla.launch for each TPU core.
    For non-TPU training, it's called once directly.

    Args:
        index: Process index (used by TPU multi-core training)
        config: Experiment configuration
    """
    # Import training function here to avoid importing torch_xla
    # in the main process before spawning
    from wildfire_spread.training_loop import train

    # Check if we're running on TPU
    use_tpu = (config.training.device and 
               config.training.device.lower() == "tpu")

    if use_tpu:
        # TPU-specific imports
        import torch_xla.core.xla_model as xm
        import torch_xla.runtime as xr

        # Print which ordinal this process is
        ordinal = xr.global_ordinal()
        world_size = xr.global_runtime_device_count()

        if xm.is_master_ordinal():
            print(f"\nStarting training on {world_size} cores")
            print("Runtime: PJRT")

        logging.info(f"[TPU Core {ordinal}/{world_size}] Process started")

        # For TPU, the device will be set inside train() via xm.xla_device()
        # So we don't override config.training.device here
    else:
        # Non-TPU training
        if index == 0:
            print("\n[CPU/GPU/MPS] Starting training")

    # Run training
    train(config=config)

    if use_tpu:
        import torch_xla.core.xla_model as xm
        if xm.is_master_ordinal():
            logging.info("\nTraining complete!")
    else:
        if index == 0:
            logging.info("\nTraining complete!")


def main():
    """Main entry point for training launcher."""
    parser = argparse.ArgumentParser(
        description="Train wildfire spread prediction model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config_template.yaml",
        help="Path to YAML config file"
    )
    parser.add_argument(
        "--tpu",
        action="store_true",
        help="Force TPU training (overrides config file device setting)"
    )
    parser.add_argument(
        "--tpu-cores",
        type=int,
        default=None,
        help="Number of TPU cores to use (None = all available)"
    )

    args = parser.parse_args()

    # Validate config file exists
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    # Load configuration
    config = ExperimentConfig.from_yaml(args.config)

    # Override device setting if --tpu flag is provided
    if args.tpu:
        config.training.device = "tpu"

    # Determine if we're using TPU
    use_tpu = (config.training.device and 
               config.training.device.lower() == "tpu")

    # Print configuration (only in main process before spawning)
    print_config_summary(config)

    if use_tpu:
        # TPU training path
        try:
            import torch_xla
        except ImportError:
            print("Error: torch_xla not found but TPU was requested.")
            sys.exit(1)

        # Set PJRT environment variable for TPU v4
        os.environ.setdefault("PJRT_DEVICE", "TPU")

        print(f"\nLaunching TPU training...")
        print(f"  Using all available cores")

        # Launch training on TPU
        # The train_wrapper function will be called once per TPU core
        torch_xla.launch(
            train_wrapper,
            args=(config,),
        )

    else:
        # Regular CPU/GPU/MPS training path
        print(f"\nStarting training on {config.training.device or 'auto-detected device'}...")

        # Call train_wrapper directly with index=0
        # (index parameter is only used for TPU multi-core)
        train_wrapper(index=0, config=config)


if __name__ == "__main__":
    main()
