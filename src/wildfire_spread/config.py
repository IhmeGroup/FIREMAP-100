"""Training configuration management for wildfire prediction model.

This module provides a centralized configuration system for training runs,
enabling reproducibility and easy parameter tracking.
"""

from datetime import datetime
from dataclasses import dataclass, field, asdict
import os
from typing import Any, Literal, Optional, Union
import yaml

from wildfire_spread import cnn_types

import torch


SplitMethod = cnn_types.SplitMethod


@dataclass
class DataConfig:
    """Data loading and preprocessing configuration."""

    # "kaggle" (default) uses the published Kaggle dataset as the source of
    # truth: the /kaggle/input mount when on Kaggle, otherwise a one-time bulk
    # download (cached) read from local disk. May also be a local directory or a
    # gs:// bucket. See wildfire_spread.data_source.
    root_path: str = "kaggle"
    incidents: Optional[list[str]] = None
    # Note: split_method should be "date", "incident", or "none" (for inference
    # on new dataset)
    split_method: SplitMethod = "date"
    val_size: float = 0.15
    test_size: float = 0.15
    random_state: int = 42
    batch_size: int = 32
    num_workers: int = 4

    # Preprocessing
    clip_and_normalize: bool = False
    random_crop: bool = False
    center_crop: bool = False
    crop_size: Optional[int] = None
    augment: bool = False

    # Tiling
    enable_tiling: bool = False
    tile_size: Optional[int] = None
    # Original GeoTIFF size
    sample_size: int = 1024

    # Storage
    use_cache: bool = True
    cache_size: int = 2000

@dataclass
class ModelConfig:
    """Model architecture configuration."""

    # Model will auto-detect these from data, but can override
    num_continuous_channels: Optional[int] = None
    num_categorical_channels: Optional[int] = None
    out_channels: int = 1
    dropout_rate: float = 0.1

    # Categorical embedding configs (auto-generated if None)
    categorical_embedding_dim: int = 16


@dataclass
class TrainingConfig:
    """Training hyperparameters configuration."""

    num_epochs: int = 100
    learning_rate: float = 0.0001
    pos_weight: Union[float, str] = 3.0
    accumulation_steps: int = 1

    # Multi-task loss weights
    polygon_loss_weight: float = 0.5
    pm25_loss_weight: float = 0.5

    # Paths. None (default) derives the manifest from the resolved data root
    # (e.g. <kaggle root>/catalog/training_manifest.csv). Set an explicit local
    # path to override.
    training_manifest: Optional[str] = None
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    resume_from: Optional[str] = None

    # Device (None = auto-detect)
    device: Optional[str | torch.device] = None

    def __post_init__(self):
        """Validate training configuration after creation."""
        # Validate loss weights are non-negative
        if self.polygon_loss_weight < 0:
            raise ValueError(
                f"polygon_loss_weight must be non-negative, got "
                f"{self.polygon_loss_weight}"
            )
        if self.pm25_loss_weight < 0:
            raise ValueError(
                f"pm25_loss_weight must be non-negative, got "
                f"{self.pm25_loss_weight}"
            )

        # Warn if weights don't sum to 1 (allow small floating point error)
        total_weight = self.polygon_loss_weight + self.pm25_loss_weight
        if abs(total_weight - 1.0) > 0.01:
            import warnings
            warnings.warn(
                f"Loss weights sum to {total_weight:.3f}, not 1.0. "
                f"This is allowed but may affect learning rate tuning."
            )


@dataclass
class TestingConfig:
    """Testing parameter configuration."""

    # Paths
    checkpoint: str = "checkpoints/best_model.pt"
    output_dir: str = "inference_results"

    num_vis_samples: int = 8
    no_save_predictions: bool = False

    features_to_visualize: Optional[list[str]] = None

    smoky_threshold: int = 35 

@dataclass
class ExperimentConfig:
    """Complete experiment configuration combining all sub-configs."""

    # Sub-configurations
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    testing: TestingConfig = field(default_factory=TestingConfig)

    # Metadata
    experiment_name: Optional[str] = None
    description: Optional[str] = None
    created_at: Optional[str] = None

    def __post_init__(self):
        """Initialize metadata after creation."""
        if self.created_at is None:
            self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "ExperimentConfig":
        """Load configuration from YAML file.

        Args:
            yaml_path: Path to YAML configuration file

        Returns:
            ExperimentConfig instance
        """
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)

        return cls.from_dict(config_dict)

    @classmethod
    def from_dict(cls, config_dict: dict) -> "ExperimentConfig":
        """Create configuration from dictionary.

        Args:
            config_dict: Dictionary with configuration parameters

        Returns:
            ExperimentConfig instance
        """
        # Extract sub-configs
        data_dict = config_dict.get('data', {})
        model_dict = config_dict.get('model', {})
        training_dict = config_dict.get('training', {})
        testing_dict = config_dict.get('testing', {})

        # Create sub-config instances
        data_config = DataConfig(**data_dict)
        model_config = ModelConfig(**model_dict)
        training_config = TrainingConfig(**training_dict)
        testing_config = TestingConfig(**testing_dict)

        # Create main config
        experiment_config = cls(
            data=data_config,
            model=model_config,
            training=training_config,
            testing=testing_config,
            experiment_name=config_dict.get('experiment_name'),
            description=config_dict.get('description'),
            created_at=config_dict.get('created_at'),
        )

        return experiment_config

    def to_dict(self) -> dict:
        """Convert configuration to dictionary.

        Returns:
            Dictionary representation of configuration
        """
        return {
            'experiment_name': self.experiment_name,
            'description': self.description,
            'created_at': self.created_at,
            'data': asdict(self.data),
            'model': asdict(self.model),
            'training': asdict(self.training),
            'testing': asdict(self.testing),
        }

    def to_yaml(self, yaml_path: str):
        """Save configuration to YAML file.

        Args:
            yaml_path: Path where to save YAML file
        """
        config_dict = self.to_dict()

        # Create directory if needed
        dir_path = os.path.dirname(yaml_path)
        if dir_path:  # Only create if there's a directory component
            os.makedirs(dir_path, exist_ok=True)

        with open(yaml_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)



def create_default_config_template(output_path: str = "config_template.yaml"):
    """Create a default configuration template file.

    Args:
        output_path: Where to save the template
    """
    default_config = ExperimentConfig(
        experiment_name="wildfire_prediction_experiment",
        description="Training configuration for wildfire spread prediction model",
    )

    default_config.to_yaml(output_path)
    print(f"Created default configuration template at: {output_path}")


if __name__ == "__main__":
    # Generate a default config template
    create_default_config_template("config_template.yaml")

    # Demonstrate loading and modifying
    config = ExperimentConfig.from_yaml("config_template.yaml")
    print("\nLoaded configuration:")
    print(f"  Experiment: {config.experiment_name}")
    print(f"  Batch size: {config.data.batch_size}")
    print(f"  Learning rate: {config.training.learning_rate}")
    print(f"  Split method: {config.data.split_method}")

    # Test multi-task parameters
    print(f"\nMulti-task configuration:")
    print(f"  Polygon loss weight: {config.training.polygon_loss_weight}")
    print(f"  PM2.5 loss weight: {config.training.pm25_loss_weight}")
    total_weight = (config.training.polygon_loss_weight +
                    config.training.pm25_loss_weight)
    print(f"  Total weight: {total_weight}")
