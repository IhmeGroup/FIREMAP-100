from pathlib import Path

import cmocean
import numpy as np
import pandas as pd

from matplotlib.colors import BoundaryNorm
from matplotlib.colors import ListedColormap


DATA_DIR = Path(__file__).resolve().parent

# Value to color mappings for Scott and Burgan 40 fuel model taken from:
# https://www.landfire.gov/sites/default/files/DataDictionary/2024/LF24_F40ADD.pdf
SB40_colormappings_file = "LF2024_FBFM40.csv"
EVC_colormappings_file = "LF2024_EVC.csv"

# Anderson 13 Fuel Model
ANDERSON13_colormappings_file = 'LF2016_FBFM13.csv'


def _get_colormappings(
    filename: str,
    key: str,
) -> tuple[ListedColormap, BoundaryNorm, str, int]:
    """Convert official LANDFIRE CSV color codes to colormaps"""
    filepath = DATA_DIR / filename

    colormappings = pd.read_csv(filepath).sort_values("VALUE")
    colors = colormappings[["RED", "GREEN", "BLUE"]].values
    values = colormappings["VALUE"].values
    ids = colormappings[key]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(
        boundaries=np.append(values, values[-1] + 1),
        ncolors=len(values)
    )

    return cmap, norm, ids, values


def get_plot_params(band: str):
    """Resolve plot params for given band""" 
    spec = PLOT_PARAMS[band].copy()

    if "factory" in spec:
        cmap, norm, ids, vals = spec["factory"]()
        spec["cmap"] = cmap
        spec["norm"] = norm
        spec["ids"] = ids
        spec["vals"] = vals
        del spec["factory"]

    if "cmap_factory" in spec:
        spec["cmap"] = spec["cmap_factory"]()
        del spec["cmap_factory"]

    return spec


PLOT_PARAMS = {
    "fuel": {
        "factory": lambda: _get_colormappings(SB40_colormappings_file,
                                              key="FBFM40"),
        "cmin": None,
        "cmax": None,
        "label": "FBFM40 classification",
    },
    "fuel_anderson13": {
        "factory": lambda: _get_colormappings(ANDERSON13_colormappings_file,
                                              key="FBFM13"),
        "cmin": None,
        "cmax": None,
        "label": "FBFM13 classification",
    },
    "elevation": {
        "cmap_factory": lambda: cmocean.tools.crop_by_percent(
            cmocean.cm.topo, 50, which="min", N=None
        ),
        "norm": None,
        "cmin": 0,
        "cmax": 2100,
        "label": "Elevation",
    },
    "aspect": {
        "cmap": "hsv",
        "norm": None,
        "cmin": 0,
        "cmax": 360,
        "label": "Aspect",
    },
    "slope": {
        "cmap": cmocean.cm.amp,
        "norm": None,
        "cmin": 0,
        "cmax": 90,
        "label": "Slope",
    },
    "vegetation": {
        "factory": lambda: _get_colormappings(EVC_colormappings_file,
                                              key="CLASSNAMES"),
        "cmin": None,
        "cmax": None,
        "label": "Vegetation cover",
    },
}


if __name__ == "__main__":
    for key in PLOT_PARAMS.keys():
        print(f"Fetching params for {key}")
        params = get_plot_params(key)

        cmap = params["cmap"]
        norm = params["norm"]
        cmin = params["cmin"]
        cmax = params["cmax"]
        label = params["label"]
