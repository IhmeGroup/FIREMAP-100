from abc import ABC, abstractmethod
from typing import Literal, Optional

import numpy as np
import torch

from wildfire_spread.viz import plot_spec
from wildfire_spread.training_loop import compute_metrics

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

class BaseTaskPlotter(ABC):
    """
    Abstract Base Class for a task-specific plotter.
    """

    @property
    @abstractmethod
    def task_name(self) -> str:
        """
        A unique string identifier for the task (e.g., 'polygon', 'pm25').
        This must match the key used in the prediction/target dictionaries.
        """
        raise NotImplementedError("Calling an abstract method")

    @abstractmethod
    def get_error(
        self,
        prediction: np.ndarray,
        target: np.ndarray,
        threshold: float
    ) -> np.ndarray:
        """
        Calculates a 2D visual error map between a prediction and a target.

        Args:
            prediction: A 2D NumPy array of the model's prediction.
            target: A 2D NumPy array of the ground truth.
            threshold: A float threshold, for binary tasks.

        Returns:
            A 2D NumPy array representing the error to be visualized.
        """
        raise NotImplementedError("Calling an abstract method")

    @abstractmethod
    def get_target_title(self, target_data: np.ndarray) -> str:
        """
        Generates a formatted title string for ground truth data.

        Returns:
            A formatted string for the prediction subplot's title.
        """
        raise NotImplementedError("Calling an abstract method")

    @abstractmethod
    def get_prediction_title(self, metrics: dict[str, dict[str, float]]) -> str:
        """
        Generates a formatted title string from precomputed metrics.

        Args:
            metrics: A dict holding metrics for each prediction task.

        Returns:
            A formatted string for the prediction subplot's title.
        """
        raise NotImplementedError("Calling an abstract method")

    @abstractmethod
    def plot(
        self,
        ax: plt.Axes,
        data_type: Literal['ground_truth', 'prediction', 'error'],
        data: np.ndarray
    ) -> None:
        """
        Plots the given data onto the provided axis with task-specific styling.

        This method should handle setting the correct colormap (cmap), value
        normalization (vmin, vmax), and adding a colorbar if appropriate.

        Args:
            ax: The Axes object to draw on.
            data_type: The type of data being plotted, which determines the
              styling.
            data: The 2D NumPy array of the data to plot.
        """
        raise NotImplementedError("Calling an abstract method")


class BaseFeaturePlotter(ABC):
    """
    Abstract Base Class for a feature-specific plotter.

    Subclasses must implement the abstract properties and methods to provide
    the specific plotting logic for their feature type.
    """

    @property
    @abstractmethod
    def feature_name(self) -> str:
        """
        The unique string identifier for the feature.
        """
        raise NotImplementedError("Calling an abstract method")

    @property
    def display_title(self) -> str:
        """
        A title string for the plot.
        """
        # A sensible default that can be overridden by subclasses
        return self.feature_name

    @abstractmethod
    def plot(self, ax: plt.Axes, data: np.ndarray) -> None:
        """
        Plots the given feature data onto the provided axis.

        This method is responsible for all feature-specific styling, including
        the choice of colormap (cmap), value normalization (vmin, vmax),
        interpolation, and adding a colorbar if necessary.

        Args:
            ax: The Axes object to draw on.
            data: The 2D NumPy array of the feature data to plot.
        """
        raise NotImplementedError("Calling an abstract method")


class PolygonPlotter(BaseTaskPlotter):
    """
    A plotter for the binary polygon prediction task.
    """

    @property
    def task_name(self) -> str:
        """The unique string identifier for the polygon task."""
        return 'polygon'

    def get_error(
        self,
        prediction: np.ndarray,
        target: np.ndarray,
        threshold: float
    ) -> np.ndarray:
        """
        Calculates the error map for a binary segmentation task.

        Returns:
            A 2D array where:
            -  1.0 = False Positive (Prediction is 1, Target is 0)
            - -1.0 = False Negative (Prediction is 0, Target is 1)
            -  0.0 = True Positive or True Negative
        """
        prediction_binary = (prediction > threshold).astype(float)
        return prediction_binary - target

    def get_target_title(self, target_data: np.ndarray) -> str:
        """Returns a formatted target data title string"""
        fire_pix = np.sum(target_data == 1)
        return f"Fire pixels: {fire_pix:,} ({np.mean(target_data):.2%})"

    def get_prediction_title(self, metrics: dict[str, dict[str, float]]) -> str:
        """
        Gets relevant polygon metrics for a single tile/image
        and formats it into a title string.
        """
        iou = metrics[self.task_name]["iou"]
        f1 = metrics[self.task_name]["f1"]
        prec = metrics[self.task_name]["precision"]
        rec = metrics[self.task_name]["recall"]
        
        title = (
            f"Binary Prediction\n (IoU: {iou:.3f}, F1: {f1:.3f}\n"
            f"Precision: {prec:.3f}, Recall: {rec:.3f})"
        )

        return title

    def plot(
        self,
        ax: plt.Axes,
        data_type: Literal['ground_truth', 'prediction', 'error'],
        data: np.ndarray
    ) -> None:
        """
        Plots polygon data using 'hot' cmap for masks and 'RdBu_r' for errors.
        """
        # Ensure data is 2D
        if data.ndim == 3 and data.shape[0] == 1:
            data = data[0]

        if data_type == 'error':
            cmap = 'RdBu_r'
            vmin, vmax = -1, 1
            add_colorbar = True
        else:  # 'ground_truth' or 'prediction'
            cmap = 'hot'
            vmin, vmax = 0, 1
            add_colorbar = False

        im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax,
                       interpolation='nearest')
        ax.axis('off')

        if add_colorbar:
            fig = ax.get_figure()
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, ticks=[-1, 0, 1])


class PM25Plotter(BaseTaskPlotter):
    """
    A concrete plotter for the PM2.5 prediction task.

    This plotter visualizes PM2.5 values using sequential colormaps and
    calculates RMSE for titles.
    """
    # Class attributes for consistent styling.
    # These represent the min/max PM2.5 values (denormalized) for visualization.
    PM25_VMIN: float = 0.0
    PM25_VMAX: float = 20.0

    # The max error to visualize.
    ERROR_VMAX: float = 10.0

    @property
    def task_name(self) -> str:
        """The unique string identifier for the PM2.5 task."""
        return 'pm25'

    def get_error(
        self,
        prediction: np.ndarray,
        target: np.ndarray,
        threshold: float  # Unused for pm25, since it is continuous
    ) -> np.ndarray:
        """
        Calculates the absolute error map for a continuous variable prediction
        task.

        Returns:
            A 2D array of the absolute difference between prediction and target.
        """
        return np.abs(prediction - target)

    def get_target_title(self, target_data: np.ndarray) -> str:
        """Returns a formatted target data title string"""
        return ""

    def get_prediction_title(self, metrics: dict[str, dict[str, float]]) -> str:
        """
        Gets the denormalized RMSE for a single tile/image and formats it into a
        title string.
        """
        rmse = metrics[self.task_name]["rmse"]
        title = f"Prediction\n (RMSE: {rmse:.1f})"

        return title

    def plot(
        self,
        ax: plt.Axes,
        data_type: Literal['ground_truth', 'prediction', 'error'],
        data: np.ndarray
    ) -> None:
        """
        Plots PM2.5 data.
        """
        # Ensure data is 2D
        if data.ndim == 3 and data.shape[0] == 1:
            data = data[0]

        if data_type == 'error':
            cmap = 'binary' # 'magma'
            im = ax.imshow(data, cmap=cmap, vmin=0, vmax=self.ERROR_VMAX,
                           interpolation='nearest')
        else:  # 'ground_truth' or 'prediction' (physical ug/m^3, log-scaled)
            from matplotlib.colors import LogNorm
            cmap = 'cividis'
            disp = np.where(
                np.isfinite(data) & (data <= 0),
                self.PM25_VMIN,
                data
            )
            im = ax.imshow(
                disp,
                cmap=cmap,
                norm=LogNorm(vmin=self.PM25_VMIN, vmax=self.PM25_VMAX,
                             clip=True),
                interpolation='nearest',
            )

        ax.axis('off')

        # For a continuous task, a colorbar is always useful.
        fig = ax.get_figure()
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


class DefaultFeaturePlotter(BaseFeaturePlotter):
    """
    A generic plotter for features that have a pre-defined colormap in
    plot_spec.
    """
    def __init__(self, feature_name: str, display_title: str = None):
        self._feature_name = feature_name
        self._display_title = display_title or feature_name.split('/')[-1]

    @property
    def feature_name(self) -> str:
        """The unique string identifier for the feature."""
        return self._feature_name

    @property
    def display_title(self) -> str:
        """A plot title, defaulting to the last part of the feature name."""
        return self._display_title

    def plot(self, ax: plt.Axes, data: np.ndarray) -> None:
        """Plots the data using a colormap from the plot_spec module."""
        # Ensure data is 2D
        if data.ndim == 3 and data.shape[0] == 1:
            data = data[0]

        cmap = plot_spec.get_cmap(self.feature_name)
        im = ax.imshow(data, cmap=cmap, interpolation='nearest')
        ax.axis('off')

        fig = ax.get_figure()
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


class PolygonFeaturePlotter(BaseFeaturePlotter):
    """A specialized plotter for the binary previous-fire-mask feature."""

    @property
    def feature_name(self) -> str:
        return "data/perimeters/polygons_feature"

    @property
    def display_title(self) -> str:
        return "Previous Fire Mask"

    def plot(self, ax: plt.Axes, data: np.ndarray) -> None:
        """Plots the binary mask using 'hot' cmap and no colorbar."""
        if data.ndim == 3 and data.shape[0] == 1:
            data = data[0]

        # This is a simple binary mask, so a colorbar is redundant.
        ax.imshow(data, cmap='hot', vmin=0, vmax=1, interpolation='nearest')
        ax.axis('off')


class LinestringFeaturePlotter(BaseFeaturePlotter):
    """A specialized plotter for the categorical fire-line status feature."""

    @property
    def feature_name(self) -> str:
        return "data/perimeters/linestrings_feature"

    @property
    def display_title(self) -> str:
        return "Fire Line Status"

    def plot(self, ax: plt.Axes, data: np.ndarray) -> None:
        """Plots the categorical data using a custom colormap and norm."""
        if data.ndim == 3 and data.shape[0] == 1:
            data = data[0]

        # Define the discrete colors and boundaries for the categories
        colors = ["white", "blue", "green", "red"]
        cmap = mcolors.ListedColormap(colors)
        bounds = [0, 1, 2, 3, 4]
        norm = mcolors.BoundaryNorm(bounds, cmap.N)

        im = ax.imshow(data, cmap=cmap, norm=norm, interpolation='nearest')
        ax.axis('off')

        # Add a categorical colorbar for clarity
        fig = ax.get_figure()
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                            ticks=[0.5, 1.5, 2.5, 3.5])
        cbar.set_ticklabels(
            ["Background", "Contained", "Suppression", "Uncontained"]
        )


def get_feature_plotters(
    feature_names: list[str],
    feature_titles: Optional[dict[str, str]] = None
) -> list[BaseFeaturePlotter]:
    """
    Factory function to create a list of appropriate feature plotters.

    This function abstracts away the logic of choosing the correct plotter
    for each feature name, making the orchestrator code cleaner.

    Args:
        feature_names: A list of feature keys to create plotters for.
        feature_titles: An optional dictionary mapping feature names to custom
                        display titles.

    Returns:
        A list of instantiated BaseFeaturePlotter objects, ready for use.
    """
    # A registry of specialized plotters.
    SPECIALIZED_PLOTTERS = {
        "data/perimeters/polygons_feature": PolygonFeaturePlotter,
        "data/perimeters/linestrings_feature": LinestringFeaturePlotter,
    }

    plotters = []
    titles = feature_titles or {}

    for name in feature_names:
        if name in SPECIALIZED_PLOTTERS:
            # Instantiate a specialized plotter
            plotter_class = SPECIALIZED_PLOTTERS[name]
            plotters.append(plotter_class())
        else:
            # Instantiate a default plotter
            display_title = titles.get(name, name)
            plotters.append(DefaultFeaturePlotter(feature_name=name,
                                                  display_title=display_title))

    return plotters
