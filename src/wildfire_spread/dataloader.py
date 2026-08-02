"""
Torch dataloader reading preprocessed geoTIFFs from either local disk or a
GCS bucket.
"""

import logging
import os
from pathlib import Path
import random
from typing import Optional

try:  # python-dotenv is only needed for the optional GCS backend
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from wildfire_spread.manifest import Manifest
from wildfire_spread import cnn_types
from wildfire_spread import data_source
from wildfire_spread import git_util
from wildfire_spread import dataloader_util as utils
from wildfire_spread import feature_manifest
from wildfire_spread import tile_utils

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.TIF")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "3")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("CPL_VSIL_CURL_USE_HEAD", "NO")
os.environ.setdefault("VSI_CACHE", "TRUE")

os.environ["GDAL_HTTP_MAX_RETRY"] = "5"  # More retries
os.environ["GDAL_HTTP_RETRY_DELAY"] = "5"  # Longer delays
os.environ["CPL_VSIL_CURL_CHUNK_SIZE"] = "10485760"  # 10MB chunks
os.environ["GDAL_HTTP_CONNECTTIMEOUT"] = "60"  # Longer timeout
os.environ["VSI_CACHE_SIZE"] = "4000000000"  # 4GB cache
os.environ["GDAL_HTTP_MAX_CONN"] = "5"  # Limit total connections
os.environ["CPL_VSIL_CURL_MAX_REGIONS"] = "1000"  # Smaller regions

import numpy as np
import rasterio
import rasterio.windows
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
import torchvision.transforms as transforms


SplitMethod = cnn_types.SplitMethod


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# Band to be read from geoTIFF
_BAND = 1


class WildfireDataset(Dataset):
    """PyTorch Dataset for wildfire spread prediction from GeoTIFF files."""

    def __init__(
        self,
        samples: list[dict[str, str]],
        root_path: str,
        storage_backend: utils.StorageBackend,
        sample_size: int = 1024,
        clip_and_normalize: bool = False,
        clip_and_rescale: bool = False,
        normalize_values: Optional[dict] = None,
        rescale_values: Optional[dict] = None,
        categorical_features: Optional[dict] = None,
        augment: bool = False,
        random_crop: bool = False,
        center_crop: bool = False,
        crop_size: Optional[int] = None,
        enable_tiling: bool = False,
        tile_size: Optional[int] = None,
        nan_mode: Literal['impute', 'preserve'] = 'impute',
        apply_unit_harmonization: bool = True,
        use_tpu: bool = False,
    ):
        """
        Args:
            samples: list of dicts with 'incident_path' and 'date' keys
            root_path: Root folder containing the linestrings, polygons, hrrr,
              etc. subfolders
            storage_backend: Storage backend instance (local or GCS bucket)
            sample_size: Size of the image (assumes square)
            clip_and_normalize: Whether to clip and normalize features
            clip_and_rescale: Whether to clip and rescale features
            normalize_values: dict with normalization parameters per feature
            rescale_values: dict with rescaling parameters per feature
            categorical_features: Dict defining categorical features (uses class
              default if None)
            augment: Whether to apply data augmentation (flips, rotations)
            random_crop: Whether to apply random cropping
            center_crop: Whether to apply center cropping
            crop_size: Size of crop (if cropping is enabled)
            enable_tiling: Whether samples include tile information
            tile_size: Size of tiles (for validation)
            nan_mode: How to handle NaN values in GeoTIFFs
            apply_unit_harmonization: Whether to apply correction factor to
              post-December 21, 2021 MASSDEN values (convert kg/m^3 to µg/m^3)
            use_tpu: Whether process is executed on TPU
        """
        if use_tpu:
            # TPU-specific imports and setup
            import torch_xla.core.xla_model as xm

            self.is_master = xm.is_master_ordinal()
        else:
            # Single process training
            self.ordinal = 0
            self.world_size = 1
            self.is_master = True

        if random_crop and center_crop:
            raise ValueError('Cannot have both random_crop and center_crop be '
                             'True')
        if clip_and_normalize and clip_and_rescale:
            raise ValueError('Cannot have both normalize and rescale.')

        # Validate tiling configuration
        if enable_tiling:
            if tile_size is None:
                raise ValueError("tile_size must be specified when "
                                 "`enable_tiling=True`")
            tile_utils.validate_tiling_config(sample_size, tile_size)
            
            # Verify samples have tile information
            if samples and 'tile_row' not in samples[0]:
                raise ValueError(
                    "enable_tiling=True but samples don't contain tile "
                    "coordinates. Use expand_samples_with_tiles() first."
                )

        self.samples = samples
        self.root_path = root_path
        self.storage = storage_backend
        self.sample_size = sample_size
        self.clip_and_normalize = clip_and_normalize
        self.clip_and_rescale = clip_and_rescale
        self.normalize_values = (
            normalize_values
            if normalize_values is not None
            else feature_manifest.NORMALIZATION_VALUES)
        self.rescale_values = rescale_values or {}
        self.log_transform_features = feature_manifest.LOG_TRANSFORM_FEATURES

        # Resolve categorical features
        categorical_features = (
            categorical_features
            if categorical_features is not None
            else feature_manifest.CATEGORICAL_FEATURES)
        self.categorical_features = self._resolve_categorical_features(
            categorical_features
        )

        self.augment = augment
        self.random_crop = random_crop
        self.center_crop = center_crop
        self.crop_size = crop_size

        # Tiling parameters
        self.enable_tiling = enable_tiling
        self.tile_size = tile_size

        # How to handle missing data/pixels
        if nan_mode not in ('impute', 'preserve'):
            raise ValueError('nan_mode must be `impute` or `preserve`')
        self.nan_mode = nan_mode
        self.apply_unit_harmonization = apply_unit_harmonization

        # Build lookup tables for all categorical features
        self._category_lookups = {}
        for feature_name in self.categorical_features.keys():
            self._category_lookups[feature_name] = self._build_category_mapping(
                feature_name)

        self.continuous_feature_names, self.categorical_feature_names = \
            feature_manifest.get_feature_order()

        if self.is_master:
            print(f"   Features loaded:")
            print(f"     Continuous: {len(self.continuous_feature_names)} "
                  f"channels")
            print(f"     Categorical: {len(self.categorical_feature_names)} "
                  f"channels")
            if "landfire_aspect_sin" in self.continuous_feature_names:
                print("     (landfire_aspect encoded as sin/cos -> 2 channels)")

            print(f"   Clip & Normalize: {self.clip_and_normalize}")
            print(f"   Clip & Rescale: {self.clip_and_rescale}")
            if self.enable_tiling:
                print(f"   Tile size: {self.tile_size}")

    def _resolve_categorical_features(
        self,
        categorical_features: dict[str, dict[str, int]]
    ) -> dict[str, dict[str, int]]:
        """
        Resolve categorical feature definitions.

        Can handle Callables and Lists.

        Args:
            categorical_feature: Categorical feature definitions

        Returns:
            Resolved categorical features with actual value lists
        """
        resolved = {}

        for feature_name, config in categorical_features.items():
            resolved_config = config.copy()
            valid_values = config.get('valid_values')

            if callable(valid_values):
                logger.debug(f"Loading {feature_name} categories from callable")
                resolved_config["valid_values"] = valid_values()
            elif isinstance(valid_values, list):
                pass
            else:
                raise ValueError(
                    f"Invalid `valid_values` for {feature_name}. "
                    f"Expected list or callable, got {type(valid_values)}"
                )

            # Calculate num_classes if not provided
            if "num_classes" not in resolved_config:
                # num_classes = number of valid values + 1 for null value
                resolved_config["num_classes"] = (
                    len(resolved_config["valid_values"]) + 1
                )
                logger.warning(f"`num_classes` was not provided! Assuming "
                               f"{resolved_config['num_classes']} classes.")

            if self.is_master:
                print(
                    f"  {feature_name}: {len(resolved_config['valid_values'])} "
                    f"categories, {resolved_config['num_classes']} total classes "
                    f"(including null)"
                )

            resolved[feature_name] = resolved_config

        return resolved

    def __len__(self) -> int:
        return len(self.samples)

    def get_tiling_info(self) -> dict[str, int]:
        """
        Get tiling configuration for this dataset.

        Returns:
            Dictionary with tiling information
        """
        return {
            "enable_tiling": self.enable_tiling,
            "tile_size": self.tile_size,
            "sample_size": self.sample_size,
        }

    def _read_geotiff(
        self,
        filepath: str,
        window: Optional[tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        """Read a GeoTIFF file and return as numpy array.

        Args:
            filepath: Path to geoTIFF file
            window: Optional (row_start, col_start, height, width) for windowed
              read

        Returns:
            Numpy array with the raster data
        """
        return self.storage.read_geotiff(filepath, window)

    def _read_multiple_geotiffs(
        self,
        category_path: str,
        filenames: list[str],
        window: Optional[tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        """Read multiple GeoTIFF files matching pattern and stack them.

        Args:
            category_path: Path to category/incident/date folder
            filenames: List of feature filenames to read
            window: Optional (row_start, col_start, height, width) for windowed
              read

        Returns:
            Stacked array of shape (num_files, H, W)
        """
        # Sort to make sure we always load the files in the same order
        if not filenames:
            raise ValueError(f"No filenames provided for {category_path}")

        bands = [self.storage.read_geotiff(
            f"{category_path}/{f}", window=window) for f in filenames]

        # Shape: (num_files, H, W)
        return np.stack(bands, axis=0)

    def _get_feature_files(
        self, category: str
    ) -> tuple[list[str], list[str]]:
        """
        Get lists of required and optional feature filenames for a category.

        Handles both simple list format and dict format with required/optional.

        Args:
            category: Feature category (e.g., 'hrrr', 'landfire')

        Returns:
            Tuple of (required_filenames, optional_filenames)
        """
        features = feature_manifest.FEATURE_CATEGORIES[category]

        if isinstance(features, dict):
            return features['required'], features.get('optional', [])
        else:
            return features, []

    def _is_categorical(self, feature_name: str) -> bool:
        """Check if a feature is categorical."""
        return feature_name in self.categorical_features

    def _build_category_mapping(
        self,
        feature_name: str,
    ) -> tuple[np.ndarray, int]:
        """
        Build a lookup table for category mapping.

        Args:
            feature_name: Name of the categorical feature

        Returns:
            Tuple of (lookup_table, offset) where:
                - lookup_table: Array mapping actual values to zero-indexed
                  classes
                - offset: Minimum value in the range (to shift input data)
        """
        cat_info = self.categorical_features[feature_name]
        valid_values = cat_info["valid_values"]
        null_value = cat_info.get("null_value", -9999)

        # Determine range needed for lookup table
        all_values = valid_values + [null_value]
        min_val = min(all_values)
        max_val = max(all_values)

        # Create lookup table
        offset = min_val
        table_size = max_val - min_val + 1

        # Initialize with null_index (for any invalid values)
        null_index = len(valid_values)
        lookup_table = np.full(table_size, null_index, dtype=np.int32)

        # Fill in valid mappings
        for idx, val in enumerate(valid_values):
            lookup_table[val - offset] = idx

        # Map null value
        lookup_table[null_value - offset] = null_index

        logger.debug(f"{feature_name} mappings/stats:")
        logger.debug(f"  Offset: {offset}, min val: {min_val}, max val: "
                     f"{max_val}")
        logger.debug(f"  table size: {table_size}, null index: {null_index}")
        logger.debug(lookup_table)

        return lookup_table, offset

    def _process_categorical(
        self,
        data: np.ndarray,
        feature_name: str
    ) -> np.ndarray:
        """
        Process categorical feature using pre-built lookup table (per feature).
        Handles non-contiguous categories.

        Args:
            data: Input array with actual category values
            feature_name: Name of the categorical feature

        Returns:
            Array with zero-indexed class labels [0, num_classes-1]
        """
        if feature_name not in self._category_lookups:
            raise ValueError(f"No lookup table found for categorical feature: "
                             f"{feature_name}")

        # Sanity check: Categorical features are not normalized by default.
        # However, one might (accidentally) add categorical features to the
        # NORMALIZATION_VALUES-dict and possibly expect them to be normalized as
        # well. This is incorrect, but does not raise an explicit error since we
        # only pass continuous features to the normalization functions.
        # Therefore, we raise an error here to avoid any ambiguity in the
        # normalization procedure.
        if ((feature_name in self.normalize_values) and
            (feature_name in self.categorical_features)):
            raise ValueError(
                f"Categorical features are handled through embeddings and "
                f"must not be normalized! Remove {feature_name} from "
                f"`NORMALIZATION_VALUES`-dictionary!"
            )

        lookup_table, offset = self._category_lookups[feature_name]

        # Get valid range for this lookup table
        min_val = offset
        max_val = offset + len(lookup_table) - 1

        # Clip data to valid range for lookup table
        # Values outside the range will map to edges (which should be
        # null_index)
        data_clipped = np.clip(data, min_val, max_val)

        # Shift to zero-based indexing for lookup
        data_indexed = data_clipped - offset

        # Use lookup table to map actual values to class indices
        output = lookup_table[data_indexed]

        return output.astype(np.int32)

    def _normalize(
        self,
        data: np.ndarray,
        feature_name: str
    ) -> np.ndarray:
        """Normalize data using predefined values."""
        if feature_name not in self.normalize_values:
            logger.debug("    No normalization for %s", feature_name)
            return data
        p = self.normalize_values[feature_name]
        return (data - p.get("mean", data.mean())) / p.get("std", data.std())

    def _rescale(
        self,
        data: np.ndarray,
        feature_name: str
    ) -> np.ndarray:
        """Rescale data to [0, 1] using predefined values."""
        if feature_name not in self.rescale_values:
            logger.debug("    No rescaling for %s", feature_name)
            return data
        p = self.rescale_values[feature_name]
        lo, hi = p.get("clip_min", data.min()), p.get("clip_max", data.max())
        return (data - lo) / (hi - lo)

    def _apply_spatial_transforms(
        self,
        continuous: np.ndarray,
        categorical: np.ndarray,
        perimeter_label: np.ndarray,
        polygon_label: np.ndarray,
        pm25_label: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor]:
        """
        Apply spatial transforms (crop, flip, rotate) to all inputs
        consistently.
    
        Args:
            continuous: Continuous features (C, H, W)
            categorical: Categorical features (C_cat, H, W) or empty
            perimeter_label: Perimeter label (H, W)
            polygon_label: Polygon label (H, W)
            pm25_label: PM2.5 concentration label (H, W)
    
        Returns:
            Tuple of transformed tensors (all as torch.Tensor)
        """
        # Convert to torch tensors
        continuous_tensor = torch.from_numpy(continuous).float()
        categorical_tensor = (torch.from_numpy(categorical).long()
                              if categorical.size > 0 else torch.empty(0))
        perimeter_tensor = torch.from_numpy(perimeter_label).long()
        polygon_tensor = torch.from_numpy(polygon_label).long()
        pm25_tensor = torch.from_numpy(pm25_label).float()

        # Get image dimensions
        _, h, w = continuous_tensor.shape
    
        # Random crop
        if self.random_crop and self.crop_size:
            i, j, h_crop, w_crop = transforms.RandomCrop.get_params(
                continuous_tensor, output_size=(self.crop_size, self.crop_size)
            )
            continuous_tensor = TF.crop(continuous_tensor, i, j, h_crop, w_crop)
            if categorical_tensor.numel() > 0:
                categorical_tensor = TF.crop(categorical_tensor, i, j, h_crop,
                                             w_crop)
            perimeter_tensor = TF.crop(perimeter_tensor, i, j, h_crop, w_crop)
            polygon_tensor = TF.crop(polygon_tensor, i, j, h_crop, w_crop)
            pm25_tensor = TF.crop(pm25_tensor, i, j, h_crop, w_crop)

        # Center crop
        elif self.center_crop and self.crop_size:
            continuous_tensor = TF.center_crop(
                continuous_tensor,
                [self.crop_size, self.crop_size]
            )
            if categorical_tensor.numel() > 0:
                categorical_tensor = TF.center_crop(
                    categorical_tensor,
                    [self.crop_size, self.crop_size]
                )
            perimeter_tensor = TF.center_crop(
                perimeter_tensor,
                [self.crop_size, self.crop_size]
            )
            polygon_tensor = TF.center_crop(
                polygon_tensor,
                [self.crop_size, self.crop_size]
            )
            pm25_tensor = TF.center_crop(
                pm25_tensor,
                [self.crop_size, self.crop_size],
            )

        # Augmentation
        if self.augment:
            # Random horizontal flip
            if random.random() > 0.5:
                continuous_tensor = TF.hflip(continuous_tensor)
                if categorical_tensor.numel() > 0:
                    categorical_tensor = TF.hflip(categorical_tensor)
                perimeter_tensor = TF.hflip(perimeter_tensor)
                polygon_tensor = TF.hflip(polygon_tensor)
                pm25_tensor = TF.hflip(pm25_tensor)

            # Random vertical flip
            if random.random() > 0.5:
                continuous_tensor = TF.vflip(continuous_tensor)
                if categorical_tensor.numel() > 0:
                    categorical_tensor = TF.vflip(categorical_tensor)
                perimeter_tensor = TF.vflip(perimeter_tensor)
                polygon_tensor = TF.vflip(polygon_tensor)
                pm25_tensor = TF.vflip(pm25_tensor)

            # Random 90-degree rotation
            angle = random.choice([0, 90, 180, 270])
            if angle != 0:
                # Convert angle to k (number of 90-degree rotations)
                k = angle // 90
                continuous_tensor = torch.rot90(continuous_tensor, k, [1, 2])
                if categorical_tensor.numel() > 0:
                    categorical_tensor = torch.rot90(categorical_tensor, k,
                                                     [1, 2])
                perimeter_tensor = torch.rot90(perimeter_tensor, k, [0, 1])
                polygon_tensor = torch.rot90(polygon_tensor, k, [0, 1])
                pm25_tensor = torch.rot90(pm25_tensor, k, [0, 1])

        return (continuous_tensor, categorical_tensor, perimeter_tensor,
                polygon_tensor, pm25_tensor)

    def _process_feature(
        self,
        data: np.ndarray,
        feature_name: str,
        date: str,
        impute_missing: bool = True,
    ) -> np.ndarray:
        """Apply preprocessing to feature data."""
        # Check if categorical first
        if self._is_categorical(feature_name):
            return self._process_categorical(data, feature_name)

        if self.apply_unit_harmonization:
            data = feature_manifest.harmonize_units(data, feature_name, date)

        # Raw inspection path: leave values in physical units (NaN per 
        # nan_mode). For inspection of PHYSICAL data range values!
        if not (self.clip_and_normalize or self.clip_and_rescale):
            return self._handle_continuous_nan(data, feature_name)

        # Normalization path: clip -> log -> impute (final space) -> standardize
        src = (
            self.normalize_values
            if self.clip_and_normalize
            else self.rescale_values
        )
        params = src.get(feature_name, {})
        clip_min, clip_max = params.get("clip_min"), params.get("clip_max")
        if clip_min is not None or clip_max is not None:
            data = np.clip(data, clip_min, clip_max)          # NaN preserved
        if feature_name in self.log_transform_features:
            data = np.log1p(data)                             # NaN preserved

        # Impute to ~0 mean after normalization
        # Skip for continuous target (PM2.5) since we're using a masked loss
        if impute_missing:
            data = self._handle_continuous_nan(data, feature_name)

        if self.clip_and_normalize:
            return self._normalize(data, feature_name)
        return self._rescale(data, feature_name)

    def _handle_continuous_nan(self, data, feature_name):
        """preserve: keep NaN (inspection). impute: fill invalid with the
        per-feature mean in harmonized units (training)."""
        if self.nan_mode == "preserve":
            return data
        invalid = feature_manifest.nodata_mask(data, feature_name)
        if invalid.any():
            params = self.normalize_values.get(feature_name, {})
            fill = params.get("mean")
            if fill is None:
                valid = data[~invalid]
                fill = float(valid.mean()) if valid.size else 0.0
            data = np.where(invalid, fill, data)
        return data

    def _encode_aspect(self, data, date):
        """Circular (sin, cos) encoding for aspect.
        Flat/missing pixels -> (0,0), a neutral 'no direction' distinct from any
        real bearing."""
        if self.apply_unit_harmonization:
            data = feature_manifest.harmonize_units(data, "landfire_aspect",
                                                    date)

        # Mask values <0 (flat terrain) and NaN
        invalid = feature_manifest.nodata_mask(data, "landfire_aspect")
        # Strip NaN before trig
        rad = np.deg2rad(np.where(invalid, 0.0, data))
        sin_c = np.sin(rad).astype(np.float32)
        cos_c = np.cos(rad).astype(np.float32)
        sin_c[invalid] = 0.0
        cos_c[invalid] = 0.0
        return sin_c, cos_c

    def _get_category_path(
        self,
        category: str,
        incident: str,
        date: str
    ) -> str:
        """
        Get path to a specific category/incident/date folder.

        Structure: category / incident / date
        """
        #return f"{self.root_path}/{category}/{incident}/{date}"
        return f"{category}/{incident}/{date}"

    def __getitem__(
        self,
        idx: int
    ) -> tuple[
            dict[str, torch.Tensor],
            dict[str, torch.Tensor],
            dict[str, any]
    ]:
        """
        Get a single sample, or tile if tiling is enabled.

        Returns:
            input_features: Tensor of shape (C, H, W) with all input features
            labels: dict with 'perimeter' (categorical) and 'polygon' (binary)
              labels
            metadata: Dict with sample information (incident, date, tile info)
        """
        sample_info = self.samples[idx]
        incident = sample_info["incident"]
        date = sample_info["date"]

        # Determine window for reading if tiling is enabled
        window = None
        if self.enable_tiling:
            tile_row = sample_info["tile_row"]
            tile_col = sample_info["tile_col"]
            tile_size = sample_info["tile_size"]

            row_start = tile_row * tile_size
            col_start = tile_col * tile_size

            window = (row_start, col_start, tile_size, tile_size)
            logger.debug(f"Loading tile [{tile_row}, {tile_col}] from "
                        f"{incident}/{date}, window: {window}")

        continuous_channels = []
        categorical_channels = []
        categorical_names = []

        # Load features
        for category in feature_manifest.CATEGORY_ORDER:
            category_path = self._get_category_path(category, incident, date)
            logger.debug(f"{category_path=} for {category} on date {date}")

            # Get list of feature files for this category
            required_files, optional_files = self._get_feature_files(category)
            feature_files = required_files + optional_files
            optional_set = set(optional_files)

            # Check if category has multiple required files (use batch read)
            if len(required_files) > 1 and category in [
                "hrrr", "gridmet_cropped"
            ]:
                # Read multiple files at once and stack
                data_stack = self._read_multiple_geotiffs(
                    category_path,
                    required_files,
                    window=window
                )

                # Process each channel
                for i, filename in enumerate(required_files):
                    # Construct feature name from category and filename
                    feature_name = feature_manifest.get_feature_name(
                        category, filename)
                    data = self._process_feature(data_stack[i], feature_name,
                                                 date)

                    # Separate categorical and continuous
                    if self._is_categorical(feature_name):
                        categorical_channels.append(data)
                        categorical_names.append(feature_name)
                    else:
                        continuous_channels.append(data)

            else:
                # Read files individually
                for filename in feature_files:
                    filepath = f"{category_path}/{filename}"
                    is_optional = filename in optional_set

                    # Construct feature name from category and filename
                    feature_name = feature_manifest.get_feature_name(
                        category, filename)

                    if is_optional:
                        try:
                            data = self._read_geotiff(filepath, window=window)
                        except Exception:
                            size = (self.tile_size if self.enable_tiling
                                    else self.sample_size)
                            if self._is_categorical(feature_name):
                                nv = (
                                    self.categorical_features[feature_name].get(
                                        "null_value",
                                        -9999
                                    )
                                )
                                data = np.full((size, size), nv, dtype=np.int32)
                            else:
                                data = np.full((size, size), np.nan,
                                               dtype=np.float32)
                    else:
                        data = self._read_geotiff(filepath, window=window)

                    # Aspect -> two circular channels (sin, cos)
                    if feature_name == "landfire_aspect":
                        sin_c, cos_c = self._encode_aspect(data, date)
                        continuous_channels.append(sin_c)
                        continuous_channels.append(cos_c)
                        continue

                    data = self._process_feature(data, feature_name, date)

                    # Separate categorical and continuous
                    if self._is_categorical(feature_name):
                        categorical_channels.append(data)
                        categorical_names.append(feature_name)
                    else:
                        continuous_channels.append(data)

        # Stack features
        continuous_features = (np.stack(continuous_channels, axis=0)
                               if continuous_channels else np.array([]))
        categorical_features = (np.stack(categorical_channels, axis=0)
                                if categorical_channels else np.array([]))


        # Load labels
        labels = {}

        # Perimeter labels (categorical)
        linestring_subdir = self._get_category_path(
            "data/perimeters/linestrings", incident, date
        )
        perimeter_label_path = f"{linestring_subdir}/label.tif"
        perimeter_label = self._read_geotiff(perimeter_label_path,
                                             window=window)

        # Polygon labels (binary)
        polygon_subdir = self._get_category_path(
            "data/perimeters/polygons", incident, date
        )
        polygon_label_path = f"{polygon_subdir}/label.tif"
        polygon_label = self._read_geotiff(polygon_label_path, window=window)

        # PM2.5 labels (continuous - MASSDEN from HRRR-Smoke)
        hrrr_subdir = self._get_category_path("hrrr", incident, date)
        pm25_label_path = f"{hrrr_subdir}/label_MASSDEN.tif"
        pm25_label = self._read_geotiff(pm25_label_path, window=window)

        # Process PM2.5 label (normalize using same values as feature, but DON'T
        # impute missing pixels)
        feature_name = "hrrr_MASSDEN"
        pm25_label = self._process_feature(pm25_label, feature_name, date,
                                           impute_missing=False)

        # Apply spatial transforms
        (
            continuous_tensor,
            categorical_tensor,
            perimeter_tensor,
            polygon_tensor,
            pm25_tensor,
        ) = self._apply_spatial_transforms(
            continuous_features,
            categorical_features,
            perimeter_label,
            polygon_label,
            pm25_label,
        )

        # Package outputs
        features = {
            'continuous': continuous_tensor,
            'categorical': categorical_tensor,
        }

        labels = {
            "perimeter": perimeter_tensor,
            "polygon": polygon_tensor,
            "MASSDEN": pm25_tensor,
        }

        # Create metadata dictionary
        metadata = {
            "incident": incident,
            "date": date,
            "tile_row": sample_info.get("tile_row", -1),
            "tile_col": sample_info.get("tile_col", -1),
            "tile_size": sample_info.get("tile_size", -1),
            "is_tiled": self.enable_tiling,
        }

        return features, labels, metadata


def _validate_sample_features(
    root_path: str,
    storage: utils.StorageBackend,
    incident: str,
    date: str,
    manifest: Manifest,
) -> tuple[bool, list[str], list[str]]:
    """
    Validate that all required features exist for a sample.
    
    Args:
        root_path: Root directory path
        storage: Storage backend instance
        incident: Incident name
        date: Date string
        manifest: training manifest
 
    Returns:
        Tuple of (is_valid, missing_required, missing_optional)
        - is_valid: True if all required features exist
        - missing_required: List of missing required features
        - missing_optional: List of missing optional features
    """
    missing_required = []
    missing_optional = []
    
    # Get required and optional features from manifest
    required_features = feature_manifest.get_all_required_features()
    optional_features = feature_manifest.get_all_optional_features()
    
    # Check required features
    for category, filenames in required_features.items():
        category_path = f"{category}/{incident}/{date}"
        
        # First check if category/incident/date path exists
        if not storage.exists(category_path):
            # All features in this category are missing
            for filename in filenames:
                feature_path = f"{category}/{filename}"
                missing_required.append(feature_path)
            continue
        
        # List all feature files in this category/incident/date folder
        available_files = set(storage.list_files(category_path))
        for filename in filenames:
            if filename not in available_files:
                missing_required.append(f"{category}/{filename}")
    
    # Check optional features
    for category, filenames in optional_features.items():
        category_path = f"{category}/{incident}/{date}"
        
        if not storage.exists(category_path):
            for filename in filenames:
                feature_path = f"{category}/{filename}"
                missing_optional.append(feature_path)
            continue
        
        # List all files in this category/incident/date folder
        available_files = set(storage.list_files(category_path))

        # Check which optional files are missing
        for filename in filenames:
            if filename not in available_files:
                missing_optional.append(f"{category}/{filename}")
   
    is_valid = len(missing_required) == 0 and manifest.is_ready(incident, date)
    
    return is_valid, missing_required, missing_optional


def build_sample_list(
    root_path: str,
    storage_backend: utils.StorageBackend,
    incidents: Optional[list[str]] = None,
    manifest: Manifest = None,
    validate_features: bool = True,
    use_tpu: bool = False,
) -> list[dict[str, str]]:
    """
    Build a list of all available samples from the data directory.

    Args:
        root_path: Path to root directory
        storage_backend: Storage backend instance (local or GCS bucket)
        incidents: Optional list of specific incident names to include
        manifest: Training manifest
        validate_features: Whether to validate all required features exist
        use_tpu: Whether process is executed on TPU

    Returns:
        list of dicts with 'incident_path' and 'date' keys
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

    samples = []
    total_samples_found = 0
    samples_with_missing_required = 0
    samples_with_missing_optional = 0
    missing_features_summary = {}

    # Use perimeters folder as reference to find all incidents and dates
    perimeters_path = "data/perimeters/linestrings"
    if not storage_backend.exists(perimeters_path):
        raise ValueError(f"Perimeters folder not found at {perimeters_path}")

    # Get all incident folders in perimeters
    incident_names = storage_backend.list_dirs(perimeters_path)

    # Filter by specified incidents if provided
    if incidents is not None:
        incident_names = [inc for inc in incident_names if inc in incidents]

    if is_master:
        print(f"Found {len(incident_names)} incidents to process")

    # Process each incident
    for incident_name in incident_names:
        incident_path = f"{perimeters_path}/{incident_name}"

        # Get all date folders for this incident
        date_folders = storage_backend.list_dirs(incident_path)
        logger.debug(f"  {incident_name}: {len(date_folders)} dates")

        for date in sorted(date_folders):
            total_samples_found += 1

            if validate_features:
                # Validate all required features exist
                (
                    is_valid,
                    missing_required,
                    missing_optional,
                ) = _validate_sample_features(
                    root_path,
                    storage_backend,
                    incident_name,
                    date,
                    manifest,
                )

                # Track missing features
                if missing_required:
                    samples_with_missing_required += 1
                    for feature in missing_required:
                        missing_features_summary[feature] = \
                            missing_features_summary.get(feature, 0) + 1

                if missing_optional:
                    samples_with_missing_optional += 1

                # Also check for missing labels
                label_files = [
                    f"hrrr/{incident_name}/{date}/label_MASSDEN.tif",
                    f"data/perimeters/polygons/{incident_name}/{date}/label.tif",
                    f"data/perimeters/linestrings/{incident_name}/{date}/label.tif",
                ]

                labels_exist = all(
                    storage_backend.exists(label_file)
                    for label_file in label_files
                )

                if not labels_exist:
                    if is_master:
                        print(
                            f"  Skipping {incident_name}/{date}: missing labels"
                        )
                    continue

                # Only include valid samples
                if is_valid:
                    samples.append({
                        "incident": incident_name,
                        "date": date,
                    })
                else:
                    if is_master:
                        print(f"  Skipping {incident_name}/{date}: "
                                     f"missing required features: "
                                     f"{missing_required}")
            else:
                # No validation - include all samples
                samples.append({
                    "incident": incident_name,
                    "date": date,
                })

    # Report statistics
    if is_master:
        print(f"\nSample validation summary:")
        print(f"  Total samples found: {total_samples_found}")
        print(f"  Valid samples: {len(samples)}")
    
    if validate_features:
        if is_master:
            print(f"  Samples with missing required features: "
                  f"{samples_with_missing_required}")
            print(f"  Samples with missing optional features: "
                  f"{samples_with_missing_optional}")
        
        if missing_features_summary and is_master:
            print(f"\nMissing required features (count across samples):")
            for feature, count in sorted(missing_features_summary.items(), 
                                        key=lambda x: x[1], reverse=True):
                print(f"    {feature}: {count} samples")
    
    if len(samples) == 0:
        err_msg = f"No valid samples found in {root_path}."

        if total_samples_found > 0:
            err_msg += (f" This is because none of the found samples is "
                        f"complete. Either preprocess missing features or "
                        f"remove required features from feature manifest.")
        raise ValueError(err_msg)

    return samples


def split_by_incident(
    samples: list[dict[str, str]],
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Split samples by incident (entire incidents go to train/val/test).

    Args:
        samples: list of sample dicts
        val_size: Fraction of incidents for validation
        test_size: Fraction of incidents for test
        random_state: Random seed for reproducibility

    Returns:
        train_samples, val_samples, test_samples
    """
    # Group samples by incident
    incident_to_samples = {}
    for sample in samples:
        incident = sample['incident']
        if incident not in incident_to_samples:
            incident_to_samples[incident] = []
        incident_to_samples[incident].append(sample)

    incidents = list(incident_to_samples.keys())

    # Split incidents
    train_incidents, temp_incidents = train_test_split(
        incidents, test_size=(val_size + test_size), random_state=random_state
    )

    val_incidents, test_incidents = train_test_split(
        temp_incidents, 
        test_size=test_size / (val_size + test_size),
        random_state=random_state
    )

    # Collect samples for each split
    train_samples = [
        s for inc in train_incidents for s in incident_to_samples[inc]
    ]
    val_samples = [s for inc in val_incidents for s in incident_to_samples[inc]]
    test_samples = [
        s for inc in test_incidents for s in incident_to_samples[inc]
    ]

    return train_samples, val_samples, test_samples


def split_by_date(
    samples: list[dict[str, str]],
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Split samples by date (dates from all incidents are randomly split).

    Args:
        samples: list of sample dicts
        val_size: Fraction of dates for validation
        test_size: Fraction of dates for test
        random_state: Random seed for reproducibility

    Returns:
        train_samples, val_samples, test_samples
    """
    train_samples, temp_samples = train_test_split(
        samples, test_size=(val_size + test_size), random_state=random_state
    )

    val_samples, test_samples = train_test_split(
        temp_samples,
        test_size=test_size / (val_size + test_size),
        random_state=random_state
    )

    return train_samples, val_samples, test_samples


def split_none(samples, **kwargs):
    """For inference on new data - all samples become test samples."""
    return [], [], samples


def create_dataloaders(
    root_path: str,
    training_manifest_path: str,
    batch_size: int = 32,
    split_method: SplitMethod = "incident",
    val_size: float = 0.15,
    test_size: float = 0.15,
    num_workers: int = 4,
    normalize_values: Optional[dict] = None,
    rescale_values: Optional[dict] = None,
    clip_and_normalize: bool = False,
    clip_and_rescale: bool = False,
    augment: bool = False,
    random_crop: bool = False,
    center_crop: bool = False,
    crop_size: Optional[int] = None,
    random_state: int = 42,
    incidents: Optional[list[str]] = None,
    enable_tiling: bool = False,
    tile_size: Optional[int] = None,
    sample_size: int = 1024,
    nan_mode: Literal['impute', 'preserve'] = 'impute',
    apply_unit_harmonization: bool = True,
    use_tpu: bool = False,
    use_cache: bool = True,
    cache_size: int = 2000,
) -> tuple[DataLoader | None, DataLoader | None, DataLoader]:
    """
    Create train, validation, and test dataloaders.

    Args:
        root_path: Path to root directory containing linestrings, polygons,
          hrrr, gridmet, population, etc. folders
        training_manifest_path: Path to training manifest
        batch_size: Batch size for dataloaders
        split_method: How to split data - 'incident', 'date', or 'none'
          Note: If 'none', all samples become test samples and it is assumed
          that none of the samples was seen during trainig/evaluation
        val_size: Fraction for validation set
        test_size: Fraction for test set
        num_workers: Number of worker processes for data loading
        normalize_values: dict with normalization parameters per feature
          (uses NORMALIZATION_VALUES from feature_manifest if None)
        rescale_values: dict with rescaling parameters per feature
        clip_and_normalize: Whether to clip and normalize features
        clip_and_rescale: Whether to clip and rescale features
        augment: Whether to apply data augmentation (train only)
        random_crop: Whether to apply random cropping (train only)
        center_crop: Whether to apply center cropping
        crop_size: Size of crop if cropping is enabled
        random_state: Random seed for reproducibility
        incidents: Optional list of specific incidents to use
        enable_tiling: Whether to tile images into smaller patches
        tile_size: Size of each tile (must divide sample_size evenly)
        sample_size: Original GeoTIFF size (default 1024)
        nan_mode: How to handle NaN values in GeoTIFFs
        apply_unit_harmonization: Whether to apply correction factor to
          post-December 21, 2021 MASSDEN values (convert kg/m^3 to µg/m^3)
        use_tpu: Whether process runs on TPU
        use_cache: Enable storage backend caching
        cache_size: Maximum number of files to cache

    Returns:
        train_loader, val_loader, test_loader if `split_method` is not 'none',
          otherwise both train_loader and val_loader are None for inference on
          unseen samples.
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

    # Validate tiling configuration
    if enable_tiling:
        tile_utils.validate_tiling_config(sample_size, tile_size)

    # Resolve the storage backend + manifest from root_path. This is where the
    # Kaggle source of truth is wired in: root_path="kaggle" (the default) uses
    # the /kaggle/input mount on Kaggle or a one-time bulk download off Kaggle,
    # while an explicit local dir or gs:// path still work. See
    # wildfire_spread.data_source.
    storage, root_path, training_manifest_path = data_source.resolve_backend(
        root_path, training_manifest_path,
        use_cache=use_cache, cache_size=cache_size,
    )

    # Use defaults from feature_manifest if not provided
    if normalize_values is None:
        normalize_values = feature_manifest.NORMALIZATION_VALUES
    if rescale_values is None:
        rescale_values = {}

    # Initialize training manifest for sample validation
    manifest = Manifest(training_manifest_path)

    # Build sample list: validate that every required feature exists and skip
    # fire/dates that are incomplete (e.g. missing HRRR). Missing *optional*
    # files degrade to zeros at read time.
    all_samples = build_sample_list(
        root_path, storage, incidents, manifest,
        validate_features=True,
        use_tpu=use_tpu,
    )

    if len(all_samples) == 0:
        raise ValueError(f"No samples found in {root_path}")

    if is_master:
        print(f"    Using training manifest: {training_manifest_path}")
        print(f"    Found {len(all_samples)} total samples")

    # Split samples before tiling
    if split_method == "incident":
        train_samples, val_samples, test_samples = split_by_incident(
            all_samples, val_size, test_size, random_state
        )
    elif split_method == "date":
        train_samples, val_samples, test_samples = split_by_date(
            all_samples, val_size, test_size, random_state
        )
    elif split_method == "none":
        train_samples, val_samples, test_samples = split_none(all_samples)
    else:
        raise ValueError(f"Unknown split_method: {split_method}")

    if is_master:
        print(f"    Train: {len(train_samples)}, Val: {len(val_samples)}, "
              f"Test: {len(test_samples)} (split method: by {split_method})")

    # Expand samples with tile coordinates if tiling is enabled
    if enable_tiling:
        if is_master:
            print(f"    Expanding samples with tiling ({tile_size=})")
        train_samples = tile_utils.expand_samples_with_tiles(
            train_samples, sample_size, tile_size, use_tpu)
        val_samples = tile_utils.expand_samples_with_tiles(
            val_samples, sample_size, tile_size, use_tpu)
        test_samples = tile_utils.expand_samples_with_tiles(
            test_samples, sample_size, tile_size, use_tpu)

        if is_master:
            print(f"    After tiling - Train: {len(train_samples)}, "
                  f"Val: {len(val_samples)}, Test: {len(test_samples)}")

    # Create datasets
    train_dataset = WildfireDataset(
        samples=train_samples,
        root_path=root_path,
        storage_backend=storage,
        clip_and_normalize=clip_and_normalize,
        clip_and_rescale=clip_and_rescale,
        normalize_values=normalize_values,
        rescale_values=rescale_values,
        augment=augment,
        random_crop=random_crop,
        center_crop=False,
        crop_size=crop_size,
        sample_size=sample_size,
        enable_tiling=enable_tiling,
        tile_size=tile_size,
        nan_mode=nan_mode,
        apply_unit_harmonization=apply_unit_harmonization,
        use_tpu=use_tpu,
    )

    val_dataset = WildfireDataset(
        samples=val_samples,
        root_path=root_path,
        storage_backend=storage,
        clip_and_normalize=clip_and_normalize,
        clip_and_rescale=clip_and_rescale,
        normalize_values=normalize_values,
        rescale_values=rescale_values,
        augment=False,  # No augmentation for validation
        random_crop=False,
        center_crop=center_crop,
        crop_size=crop_size,
        sample_size=sample_size,
        enable_tiling=enable_tiling,
        tile_size=tile_size,
        nan_mode=nan_mode,
        apply_unit_harmonization=apply_unit_harmonization,
        use_tpu=use_tpu,
    )

    test_dataset = WildfireDataset(
        samples=test_samples,
        root_path=root_path,
        storage_backend=storage,
        clip_and_normalize=clip_and_normalize,
        clip_and_rescale=clip_and_rescale,
        normalize_values=normalize_values,
        rescale_values=rescale_values,
        augment=False,  # No augmentation for test
        random_crop=False,
        center_crop=center_crop,
        crop_size=crop_size,
        sample_size=sample_size,
        enable_tiling=enable_tiling,
        tile_size=tile_size,
        nan_mode=nan_mode,
        apply_unit_harmonization=apply_unit_harmonization,
        use_tpu=use_tpu,
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=True if num_workers > 0 else False,
    ) if split_method.lower() != "none" else None

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=True if num_workers > 0 else False,
    ) if split_method.lower() != "none" else None

    # Always create test_loader regardless of split_method
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=True if num_workers > 0 else False,
    )

    return train_loader, val_loader, test_loader


# Helper functions

def get_sample_from_dataloader(
    dataloader: DataLoader
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, any]]:
    """Get a single batch from dataloader for inspection."""
    return next(iter(dataloader))


def get_dataset_from_loader(dataloader) -> WildfireDataset:
    """
    Extract the WildfireDataset from a dataloader.

    Handles both regular DataLoader and MpDeviceLoader (TPU).

    Args:
        dataloader: DataLoader or MpDeviceLoader instance

    Returns:
        The underlying WildfireDataset
    """
    if hasattr(dataloader, '_loader'):
        # MpDeviceLoader - access underlying loader's dataset
        return dataloader._loader.dataset
    else:
        # Regular DataLoader - direct access
        return dataloader.dataset


def print_dataset_info(dataloader: DataLoader, name: str = "Dataset"):
    """Print information about a dataloader."""
    # Handle MpDeviceLoader
    if hasattr(dataloader, '_loader'):
        actual_loader = dataloader._loader
    else:
        actual_loader = dataloader

    inputs, labels, metadata = get_sample_from_dataloader(actual_loader)

    continuous = inputs["continuous"]
    categorical = inputs["categorical"]

    print(f"\n{name} Info:")
    batch_size = (continuous.shape[0]
                  if continuous.numel() > 0 else categorical.shape[0])
    print(f"  Batch size: {batch_size}")

    # Continuous features info
    if continuous.numel() > 0:
        print(f"  Continuous features shape: {continuous.shape} (B, C, H, W)")
        print(f"  Number of continuous channels: {continuous.shape[1]}")
        print(f"  Continuous features - min: {continuous.min().item():.3f}, "
              f"max: {continuous.max().item():.3f}")
    else:
        print(f"  No continuous features")

    # Categorical features info
    if categorical.numel() > 0:
        print(f"  Categorical features shape: {categorical.shape} (B, "
                     f"C, H, W)")
        print(f"  Number of categorical channels: "
                     f"{categorical.shape[1]}")
        print(f"  Categorical features - min: "
                     f"{categorical.min().item()}, max: "
                     f"{categorical.max().item()}")
        # Show unique values per categorical channel
        for i in range(categorical.shape[1]):
            unique_vals = torch.unique(categorical[:, i, :, :])
            print(
                f"    Channel {i}: {len(unique_vals)} unique values, range "
                f"[{unique_vals.min().item()}, {unique_vals.max().item()}]"
            )
    else:
        print(f"  No categorical features")

    # Label info
    print(f"  Perimeter label shape: {labels['perimeter'].shape}")
    print(f"  Polygon label shape: {labels['polygon'].shape}")
    print(f"  PM2.5 label shape: {labels['MASSDEN'].shape}")
    print(f"  Perimeter unique values: "
          f"{torch.unique(labels['perimeter']).tolist()}")
    print(f"  Polygon unique values: "
          f"{torch.unique(labels['polygon']).tolist()}")

    # Metadata info
    print(f"\n  Metadata (first sample in batch):")
    first_meta = extract_first_metadata(metadata)
    print(f"    Incident: {first_meta.get('incident', 'N/A')}")
    print(f"    Date: {first_meta.get('date', 'N/A')}")
    if first_meta['is_tiled'] == True:
        print(f"    Tiled: Yes")
        print(f"    Tile row: {first_meta.get('tile_row', 'N/A')}")
        print(f"    Tile col: {first_meta.get('tile_col', 'N/A')}")
        print(f"    Tile size: {first_meta.get('tile_size', 'N/A')}")
    else:
        print(f"    Tiled: No")


def get_feature_dimensions(dataloader: DataLoader) -> dict[str, int]:
    """
    Get the number of continuous and categorical channels from a dataloader.
    Works with regular DataLoader and MpDeviceLoader on TPU.

    Returns:
        Dict with 'num_continuous_channels', 'num_categorical_channels',
        and 'spatial_size'
    """
    # Handle MpDeviceLoader (TPU) vs regular DataLoader
    if hasattr(dataloader, '_loader'):
        # MpDeviceLoader - access underlying loader
        actual_loader = dataloader._loader
    else:
        # Regular DataLoader
        actual_loader = dataloader

    features, _, _ = get_sample_from_dataloader(actual_loader)

    num_continuous = (features['continuous'].shape[1]
                      if features['continuous'].numel() > 0 else 0)
    num_categorical = (features['categorical'].shape[1]
                       if features['categorical'].numel() > 0 else 0)

    return {
        'num_continuous_channels': num_continuous,
        'num_categorical_channels': num_categorical,
        'spatial_size': (
            features['continuous'].shape[2]
            if features['continuous'].numel() > 0
            else features['categorical'].shape[2]
        ),
    }


def get_categorical_info(dataset: WildfireDataset) -> dict[str, dict]:
    """
    Get information about categorical features from the dataset.
    Useful for initializing embedding layers in the model.

    Note: Pass the dataset directly, not the dataloader.
    For MpDeviceLoader, use: get_categorical_info(dataloader._loader.dataset)

    Returns:
        Dict mapping feature names to their categorical info (num_classes, etc.)
    """
    return dataset.categorical_features.copy()


def extract_first_metadata(metadata: dict) -> dict:
    """
    Extract first sample's metadata from batched metadata.

    Handles tensors, lists, and scalar values.

    Args:
        metadata: Batched metadata from DataLoader

    Returns:
        Dictionary with first sample's metadata as Python types
    """
    first_meta = {}

    for key, value in metadata.items():
        if isinstance(value, torch.Tensor):
            # Tensor: get first element and convert to Python
            first_meta[key] = (
                value[0].item() if value.numel() > 0 else value.item()
            )
        elif isinstance(value, list):
            # List: get first element
            first_meta[key] = value[0]
        else:
            # Scalar: use as-is
            first_meta[key] = value

    return first_meta


if __name__ == "__main__":
    # Root path containing polygons, linestrings, HRRR, gridMet, population
    #root_path = "../../dataloaders/data/processed"
    root_path = "gs://stanford-deepfire"

    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        root_path=root_path,
        batch_size=8,
        split_method="date",
        val_size=0.15,
        test_size=0.15,
        num_workers=4,
        clip_and_normalize=True,
        augment=False,
        normalize_values=feature_manifest.NORMALIZATION_VALUES,
        random_crop=False,
        center_crop=False,
        random_state=42,
        incidents=["Dixie"],
        enable_tiling=False,
        tile_size=256,
        sample_size=1024,
        use_cache=True,
        cache_size=10,
    )

    # Print info
    print_dataset_info(train_loader, "Training")
    print_dataset_info(val_loader, "Validation")
    print_dataset_info(test_loader, "Test")

    # Get feature dimensions for model initialization
    feature_dims = get_feature_dimensions(train_loader)
    print(f"\nFeature dimensions:")
    print(f"  Continuous channels: {feature_dims['num_continuous_channels']}")
    print(f"  Categorical channels: {feature_dims['num_categorical_channels']}")
    print(f"  Spatial size: {feature_dims['spatial_size']}")

    # Get categorical feature info for model initialization
    cat_info = get_categorical_info(train_loader.dataset)
    print(f"\nCategorical features:")
    for feat_name, info in cat_info.items():
        print(f"  {feat_name}: {info['num_classes']} classes "
              f"(range: {min(info['valid_values'])}-"
              f"{max(info['valid_values'])})")

    # Iterate through dataset
    print("\nIterating through training data:")
    for batch_idx, (features, labels, metadata) in enumerate(train_loader):
        if batch_idx >= 5:
            break

        continuous = features['continuous']
        categorical = features['categorical']

        print(f"Batch {batch_idx}:")
        if continuous.numel() > 0:
            print(f"  Continuous: {continuous.shape}")
        if categorical.numel() > 0:
            print(f"  Categorical: {categorical.shape}")
        print(f"  Perimeter label: {labels['perimeter'].shape}")
        print(f"  Polygon label: {labels['polygon'].shape}")
        print(f"  PM2.5 label: {labels['MASSDEN'].shape}")

        # Check intense_heat channel (last continuous channel)
        ih_channel = continuous[:, -1, :, :]
        ih_nonzero = (ih_channel != 0).sum().item()
        ih_total = ih_channel.numel()
        print(f"  Intense heat: {ih_nonzero}/{ih_total} non-zero pixels "
              f"({'has data' if ih_nonzero > 0 else 'zero-filled'})")

        # Print metadata for first sample in batch
        print(f"  Metadata (first sample):")
        first_meta = extract_first_metadata(metadata)

        print(f"    Incident: {first_meta['incident']}")
        print(f"    Date: {first_meta['date']}")
        print(f"    Is tiled: {first_meta['is_tiled']}")
        if first_meta['is_tiled']:
            print(f"    Tile row: {first_meta['tile_row']}")
            print(f"    Tile col: {first_meta['tile_col']}")
            print(f"    Tile size: {first_meta['tile_size']}")
