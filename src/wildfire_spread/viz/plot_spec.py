"""
Convenience module to consolidate colormap specifications for all feature
variables.
"""

from wildfire_spread.viz.variables.hrrr_variables import VAR_DICT
from wildfire_spread.viz.variables.gridmet_variables import DEFAULTS
from wildfire_spread.viz.variables import landfire_variables as lf_vars
from wildfire_spread.feature_manifest import CATEGORY_ORDER


def get_cmap(key: str):
    """Convenience wrapper for colormaps for feature variables"""
    for cat in CATEGORY_ORDER:
        if key.startswith(cat):
            key = key.split(f"{cat}_")[1]

    if key in VAR_DICT:
        return VAR_DICT[key]["cmap"]
    elif key in DEFAULTS:
        return DEFAULTS[key]["cmap"]
    elif key in lf_vars.PLOT_PARAMS:
        return lf_vars.get_plot_params(key)["cmap"]
    elif "intense_heat" in key:
        return "plasma"
    else:
        return "viridis"


if __name__ == "__main__":
    test_keys = [
        "hrrr_TMP",
        "hrrr_MASSDEN",
        "landfire_fuel",
        "landfire_slope",
        "population_population",
        "gridmet_cropped_fm10",
    ]

    for key in test_keys:
        cmap = get_cmap(key)
        print(cmap)
