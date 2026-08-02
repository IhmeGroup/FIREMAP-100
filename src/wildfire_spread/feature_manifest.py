"""
Feature manifest for wildfire dataset.

Defines all features to be loaded from GeoTIFF files.

Adding new features:
1. Add filename to appropriate category in FEATURE_CATEGORIES
2. Add normalization parameters to NORMALIZATION_VALUES (if continuous)
3. Add to CATEGORICAL_FEATURES if categorical
"""

import logging
import os
from pathlib import Path
from typing import Literal

import numpy as np


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


CATEGORY_ORDER = [
    'landfire',
    'population',
    'hrrr',
    'gridmet_cropped',
    'data/perimeters/linestrings',
    'data/perimeters/polygons',
    'data/perimeters/intense_heat',
]


# Feature categories
FEATURE_CATEGORIES = {
    "landfire": [
        "slope.tif",
        "aspect.tif",
        "fuel.tif",
        "elevation.tif",
        "vegetation.tif",
    ],
    "population": ["population.tif"],
    "hrrr": {
        "required": [
            "feature_MASSDEN.tif",
            "feature_RH.tif",
            "feature_TMP.tif",
            "feature_UGRD.tif",
            "feature_VGRD.tif",
            "feature_CAPE.tif",
            "feature_CIN.tif",
            "feature_APCP_acc_fcst.tif",
            "feature_CNWAT.tif",
            "feature_DPT.tif",
            "feature_HPBL.tif",
            "feature_SPFH.tif",
            "feature_UGRD80.tif",
            "feature_VGRD80.tif",
        ],
        "optional": [
        ],
    },
    "gridmet_cropped": {
        "required": [
            "feature_bi.tif",
            "feature_erc.tif",
            "feature_fm1.tif",
            "feature_fm10.tif",
            "feature_fm100.tif",
            "feature_fm1000.tif",
            "feature_vpd.tif",
        ],
        "optional": [],
    },
    "data/perimeters/linestrings": ["feature.tif"],
    "data/perimeters/polygons": ["feature.tif"],
#    "data/perimeters/intense_heat": {
#        "required": [],
#        "optional": ["intense_heat.tif"],
#    },
    "data/perimeters/intense_heat": ["feature.tif"],
}

LABEL_CATEGORIES = {
    "hrrr": ["label_MASSDEN.tif"],
    "data/perimeters/linestrings": ["label.tif"],  # Categorical
    "data/perimeters/polygons": ["label.tif"],  # Binary: burned vs not burned
}

# Define categorical features
CATEGORICAL_FEATURES = {
    "landfire_fuel": {
        "num_classes": 46, # 45 fuels + 1 null value
        "valid_values": [
            91, 92, 93, 98, 99, 101, 102, 103, 104, 105, 106, 107, 
            108, 109, 121, 122, 123, 124, 141, 142, 143, 144, 145, 
            146, 147, 148, 149, 161, 162, 163, 164, 165, 181, 182, 
            183, 184, 185, 186, 187, 188, 189, 201, 202, 203, 204
        ],
        "null_value": -9999,
    },
    "landfire_vegetation": {
        "num_classes": 293, # 292 vegetation classes + 1 null value
        "valid_values": lambda: read_lf_table(
            str(Path(__file__).resolve().parent / "tables" / "LF2024_EVC.csv")
        ),
        "null_value": -9999,
    },
    "data/perimeters/linestrings_feature": {
        "num_classes": 4,
        "valid_values": [1, 2, 3],
        "null_value": 0,
    },
    "data/perimeters/polygons_feature": {
        "num_classes": 3,
        "valid_values": [0, 1],
        "null_value": 0,
    },
    "data/perimeters/intense_heat_feature": {
        "num_classes": 3,
        "valid_values": [0, 1],
        "null_value": 0,
    },
}


# Normalization values
NORMALIZATION_VALUES = {
    "landfire_slope": {"clip_min": 0, "clip_max": 90, "mean": 12.76, "std": 8.99},
    "landfire_aspect": {"clip_min": 0, "clip_max": 360, "mean": 154.6, "std": 94.5},
    #"landfire_fuel": {"clip_min": 91, "clip_max": 202, "mean": 155, "std": 28},
    "landfire_elevation": {"clip_min": 0, "clip_max": 3153, "mean": 1531.2, "std": 400.4},
    #"landfire_vegetation": {"clip_min": 11, "clip_max": 399, "mean": 167, "std": 75},
    "population_population": {"clip_min": 1142, "clip_max": 9280, "mean": 3011.7, "std": 1371.4},
    "hrrr_MASSDEN": {"clip_min": 0, "clip_max": 3797, "mean": 193.7, "std": 295.6}, # MASSDEN
    "hrrr_RH": {"clip_min": 0, "clip_max": 52.3, "mean": 25.7, "std": 7.3}, # RH
    "hrrr_TMP": {"clip_min": 283, "clip_max": 305, "mean": 293.7, "std": 9.6}, # TMP
    "hrrr_UGRD": {"clip_min": -7.3, "clip_max": 5.8, "mean": 0.3, "std": 1.85}, # UGRD
    "hrrr_VGRD": {"clip_min": -7.2, "clip_max": 4.6, "mean": -0.5, "std": 1.5}, # VGRD
    "hrrr_CAPE": {"clip_min": 0, "clip_max": 1300.0, "mean": 12.86, "std": 45.01}, # CAPE
    "hrrr_CIN": {"clip_min": -472.1547, "clip_max": 0.2832, "mean": -9.72, "std": 28.80}, # CIN
    "hrrr_APCP_acc_fcst": {"clip_min": 0.0, "clip_max": 1.90, "mean": 0.0061, "std": 0.0581}, # APCP_acc_fcst
    "hrrr_CNWAT": {"clip_min": 0.0, "clip_max": 0.3085, "mean": 0.001, "std": 0.0139}, # CNWAT
    "hrrr_DPT": {"clip_min": 0.0, "clip_max": 287.0970, "mean": 271.7808, "std": 9.8047}, # DPT
    "hrrr_HPBL": {"clip_min": 0.0, "clip_max": 1914.4718, "mean": 626.4201, "std": 215.7875}, # HPBL
    "hrrr_SPFH": {"clip_min": 0.0, "clip_max": 0.0131, "mean": 0.0051, "std": 0.0017}, # SPFH
    "hrrr_UGRD80": {"clip_min": -10.7021, "clip_max": 11.9514, "mean": 0.7719, "std": 1.7334}, # UGRD80
    "hrrr_VGRD80": {"clip_min": -9.0357, "clip_max": 12.6260, "mean": 1.0239, "std": 2.0813}, # UGRD80
    "gridmet_cropped_bi": {"clip_min": 0.0, "clip_max": 119.0, "mean": 81.0, "std": 18.2}, # bi
    "gridmet_cropped_erc": {"clip_min": 0.0, "clip_max": 109.0, "mean": 83.4974, "std": 13.5770}, # erc
    "gridmet_cropped_fm1": {"clip_min": 0, "clip_max": 54, "mean": 32.9, "std": 8.0}, # fm1
    "gridmet_cropped_fm10": {"clip_min": 0, "clip_max": 350, "mean": 45.8, "std": 67.1}, # fm10
    "gridmet_cropped_fm100": {"clip_min": 0, "clip_max": 135, "mean": 51.1, "std": 15.1}, # fm100
    "gridmet_cropped_fm1000": {"clip_min": 0, "clip_max": 85, "mean": 53.5, "std": 7.36}, # fm1000
    "gridmet_cropped_vpd": {"clip_min": 0, "clip_max": 191.8, "mean": 191.8, "std": 66.2}, # vpd
    # TODO: Add more
}


# Helper function
def read_lf_table(fname: str) -> list[int]:
    """
    Read LANDFIRE class IDs from reference tables (CSV files) for fuel types,
    vegetation types, etc.

    Args:
        fname: Path to CSV file with LANDFIRE class IDs

    Returns:
        List of valid class IDs
    """
    return np.genfromtxt(
        fname,
        delimiter=',',
        skip_header=2,
        usecols=0,
        dtype=int
    ).tolist()


# Validation
def get_all_required_features() -> dict[str, list[str]]:
    """
    Extract all required features from FEATURE_CATEGORIES.

    Returns:
        Dictionary mapping category to list of required feature filenames
    """
    required_features = {}

    for category, features in FEATURE_CATEGORIES.items():
        if isinstance(features, dict):
            # Category has required/optional structure
            required_features[category] = features['required']
        else:
            # All features are required
            required_features[category] = features

    return required_features


def get_all_optional_features() -> dict[str, list[str]]:
    """
    Extract all optional features from FEATURE_CATEGORIES.

    Returns:
        Dictionary mapping category to list of optional feature filenames
    """
    optional_features = {}

    for category, features in FEATURE_CATEGORIES.items():
        if isinstance(features, dict):
            # Category has required/optional structure
            optional = features.get('optional', [])
            if optional:
                optional_features[category] = optional

    return optional_features


def get_feature_name(category: str, filename: str) -> str:
    """
    Construct feature name from category and filename.

    This is the key that maps to normalization values and categorical
      definitions.

    Args:
        category: Feature category (e.g., 'hrrr', 'landfire')
        filename: Feature filename (e.g., 'feature_MASSDEN.tif', 'slope.tif')

    Returns:
        Feature name for lookups (e.g., 'hrrr_MASSDEN', 'landfire_slope')
    """
    # Remove .tif extension
    base_name = filename.replace('.tif', '')

    # Remove 'feature_' prefix if present (for HRRR/gridMET)
    if base_name.startswith('feature_'):
        base_name = base_name.replace('feature_', '')

    # Construct feature name
    return f"{category}_{base_name}"


def validate_normalization_coverage():
    """
    Validate that all continuous features have normalization values defined.

    Raises warnings for missing normalization parameters.
    """
    required_features = get_all_required_features()

    missing_norm = []

    for category, filenames in required_features.items():
        for filename in filenames:
            feature_name = get_feature_name(category, filename)

            # Skip if categorical
            if feature_name in CATEGORICAL_FEATURES:
                continue

            # Check if normalization exists
            if feature_name not in NORMALIZATION_VALUES:
                missing_norm.append(feature_name)

    if missing_norm:
        logger.warning(
            f"Missing normalization values for features: {missing_norm}. "
            f"These features will not be normalized."
        )


def get_feature_order() -> tuple[list[str], list[str]]:
    """
    Get feature names in the order they will be loaded.

    This determines the channel index mapping for continuous and categorical
    features in the loaded tensors.

    Returns:
        Tuple of (continuous_feature_names, categorical_feature_names)
        - continuous_feature_names: List of continuous feature names in loading
          order
        - categorical_feature_names: List of categorical feature names in
          loading order
    """
    continuous_names = []
    categorical_names = []

    # Iterate through categories in the same order as __getitem__() in 
    # dataloader
    for category in CATEGORY_ORDER:
        if category not in FEATURE_CATEGORIES:
            logger.warning(f"Category '{category}' in CATEGORY_ORDER not "
                           f"found in FEATURE_CATEGORIES")
            continue

        features = FEATURE_CATEGORIES[category]

        # Handle dict format (required/optional)
        if isinstance(features, dict):
            filenames = features["required"] + features.get("optional", [])
        else:
            # Simple list format
            filenames = features

        # Process each feature file
        for filename in filenames:
            feature_name = get_feature_name(category, filename)

            # Separate by continuous vs categorical
            if feature_name in CATEGORICAL_FEATURES:
                categorical_names.append(feature_name)
            else:
                continuous_names.append(feature_name)

    return continuous_names, categorical_names


def get_feature_channel_mapping(
    feature_names: list[str],
    continuous_feature_names: list[str],
    categorical_feature_names: list[str],
    on_missing: Literal["raise", "warn"] = "raise",
) -> dict[str, dict[str, any]]:
    """
    Get channel type and index for multiple features.

    Maps feature names to their type (continuous/categorical) and channel index
    within their respective feature tensors.

    Args:
        feature_names: List of feature names to look up
        continuous_feature_names: Ordered list of continuous feature names
        categorical_feature_names: Ordered list of categorical feature names
        on_missing: How to handle missing features (`raise` by default, or
          `warn`)

    Returns:
        Dictionary mapping feature_name to feature info, which contains `type`
          and `channel`

    Raises:
        ValueError: If on_missing="raise" and any features are not found
    """
    # Build the mapping
    mapping = {}
    invalid_features = []

    for feat_name in feature_names:
        if feat_name in continuous_feature_names:
            mapping[feat_name] = {
                "type": "continuous",
                "channel": continuous_feature_names.index(feat_name),
            }
        elif feat_name in categorical_feature_names:
            mapping[feat_name] = {
                "type": "categorical",
                "channel": categorical_feature_names.index(feat_name),
            }
        else:
            # Feature not found
            invalid_features.append(feat_name)

    # Handle invalid features based on on_missing parameter
    if invalid_features:
        if on_missing == "raise":
            all_available = continuous_feature_names + categorical_feature_names
            raise ValueError(
                f"Feature mapping failed: {len(invalid_features)} feature(s) "
                f"not found: {invalid_features}\n"
                f"\nAvailable continuous features "
                f"({len(continuous_feature_names)}):\n"
                f"  {continuous_feature_names}\n"
                f"\nAvailable categorical features "
                f"({len(categorical_feature_names)}):\n"
                f"  {categorical_feature_names}\n"
                f"\nRequested features: {feature_names}"
            )
        elif on_missing == "warn":
            logger.warning(
                f"Feature mapping: {len(invalid_features)} feature(s) not "
                f"found: {invalid_features}\n"
                f"  Available continuous features: {continuous_feature_names}"
                f"  Available categorical features: {categorical_feature_names}"
                f"\n  Proceeding with {len(mapping)} valid feature(s): "
                f"{list(mapping.keys())}"
            )

    return mapping


def filename_to_featurename(path: str) -> str:
    """Builds feature name from relative filename"""
    # Ensure consistent separators
    path = path.strip()

    # Sort categories by length (longest first) to match the most specific prefix
    for category in sorted(CATEGORY_ORDER, key=len, reverse=True):
        if path.startswith(category + "/"):
            # Extract filename without extension
            filename = os.path.splitext(os.path.basename(path))[0]
            return f"{category}_{filename}"

    raise ValueError(f"No matching category found for path: {path}")


# Run validation on import
validate_normalization_coverage()


if __name__ == "__main__":
    print("Feature Manifest Summary\n")

    # Feature counts
    print("\nFeature Categories:")
    for category, features in FEATURE_CATEGORIES.items():
        if isinstance(features, dict):
            n_required = len(features['required'])
            n_optional = len(features.get('optional', []))
            print(f"  {category}:")
            print(f"    Required: {n_required}")
            print(f"    Optional: {n_optional}")
        else:
            print(f"  {category}: {len(features)} features")

    # Normalization coverage
    print(f"\nNormalization values defined: {len(NORMALIZATION_VALUES)}")

    # Categorical features
    print(f"\nCategorical features:")
    for feat_name, info in CATEGORICAL_FEATURES.items():
        print(f"  {feat_name}: {info['num_classes']} classes")

    # Feature name construction
    continuous_names, categorical_names = get_feature_order()

    print(f"\nContinuous features ({len(continuous_names)} total):")
    for i, name in enumerate(continuous_names):
        print(f"  Channel {i:2d}: {name}")

    print(f"\nCategorical features ({len(categorical_names)} total):")
    for i, name in enumerate(categorical_names):
        print(f"  Channel {i:2d}: {name}")

    # Test filename to feature name mapping and get null_value for categorical
    # features
    example_paths = [
        "landfire/Dixie/2021-08-26/slope.tif",
        "data/perimeters/intense_heat/August_Complex/2020-10-13/intense_heat.tif"
    ]

    print("\nNull values for categorical features:")
    for feat in example_paths:
        feat_name = filename_to_featurename(feat)
        if feat_name in CATEGORICAL_FEATURES.keys():
            null_value = CATEGORICAL_FEATURES[feat_name]["null_value"]
            print(f" {feat_name}: null value: {null_value}")
