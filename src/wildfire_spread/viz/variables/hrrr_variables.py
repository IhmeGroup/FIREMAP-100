"""
HRRR Variable Definitions

This module contains specifications for all HRRR variables used in the system.
Each variable includes layer information, mode (analysis/forecast), and other
properties for creating plots.
Variables that are not used as prediction target during training have their
attribute `should_process_label` set to `False` to skip generation of a label-
geoTIFF.

Note: `lim` refers to the value range used for plotting a given variable. If
`None` is provided (for min/max or both), the value range will be determined
from the data range.
"""

# Standard atmospheric variables
WIND_VARS = {
    "UGRD": {
        "short_name": "UGRD",
        "layer": "10m_above_ground",
        "mode": "anl",
        "num_hours": 24,
        "description": "u-component of wind at 10m",
        "should_process_label": False,
        "cmap": "RdBu_r",
        "lim": [-10, 10],
    },
    "VGRD": {
        "short_name": "VGRD",
        "layer": "10m_above_ground",
        "mode": "anl",
        "num_hours": 24,
        "description": "v-component of wind at 10m",
        "should_process_label": False,
        "cmap": "RdBu_r",
        "lim": [-10, 10],
    },
    "UGRD80": {
        "short_name": "UGRD",
        "layer": "80m_above_ground",
        "mode": "anl",
        "num_hours": 24,
        "description": "u-component of wind at 80m",
        "should_process_label": False,
        "cmap": "RdBu_r",
        "lim": [-15, 15],
    },
    "VGRD80": {
        "short_name": "VGRD",
        "layer": "80m_above_ground",
        "mode": "anl",
        "num_hours": 24,
        "description": "v-component of wind at 80m",
        "should_process_label": False,
        "cmap": "RdBu_r",
        "lim": [-15, 15],
    },
    "WIND": {
        "short_name": "WIND",
        "layer": "10m_above_ground",
        "mode": "anl",
        "num_hours": 24,
        "description": "Wind speed",
        "should_process_label": False,
        "cmap": "cmo.speed",
        "lim": [0, 20],
    },
}

TEMPERATURE_VARS = {
    "TMP": {
        "short_name": "TMP",
        "layer": "2m_above_ground",
        "mode": "anl",
        "num_hours": 24,
        "description": "Temperature at 2m",
        "should_process_label": False,
        "cmap": "cmo.thermal",
        "lim": [283, 300],
    },
    "DPT": {
        "short_name": "DPT",
        "layer": "850mb",
        "mode": "anl",
        "num_hours": 24,
        "description": "Dew point at 850 mb",
        "should_process_label": False,
        "cmap": "cmo.thermal",
        "lim": [260, 300],
    },
}

MOISTURE_VARS = {
    "SPFH": {
        "short_name": "SPFH",
        "layer": "2m_above_ground",
        "mode": "anl",
        "num_hours": 24,
        "description": "Specific humidity",
        "should_process_label": False,
        "cmap": "cmo.dense",
        "lim": [0, 0.1],
    },
    "RH": {
        "short_name": "RH",
        "layer": "2m_above_ground",
        "mode": "anl",
        "num_hours": 24,
        "description": "Relative humidity",
        "should_process_label": False,
        "cmap": "cmo.dense",
        "lim": [0, 75],
    },
}

PRECIPITATION_VARS = {
    "APCP_acc_fcst": {
        "short_name": "APCP_acc_fcst",
        "layer": "surface",
        "mode": "fcst",
        "num_hours": 1,
        "description": "Total precipitation (accumulated forecast)",
        "should_process_label": False,
        "cmap": "cmo.rain",
        "lim": [0, 10],
    },
    "PRATE": {
        "short_name": "PRATE",
        "layer": "surface",
        "mode": "anl",
        "num_hours": 24,
        "description": "Precipitation rate",
        "should_process_label": False,
        "cmap": "cmo.rain",
        "lim": [0, 0.1],
    },
    "CNWAT": {
        "short_name": "CNWAT",
        "layer": "surface",
        "mode": "anl",
        "num_hours": 24,
        "description": "Plant canopy surface water",
        "should_process_label": False,
        "cmap": "cmo.rain",
        "lim": [0, 0.01],
    },
}

BOUNDARY_LAYER_VARS = {
    "HPBL": {
        "short_name": "HPBL",
        "layer": "surface",
        "mode": "anl",
        "num_hours": 24,
        "description": "Planetary boundary layer height",
        "should_process_label": False,
        "cmap": "Blues",
        "lim": [0, 1200],
    },
    "FRICV": {
        "short_name": "FRICV",
        "layer": "surface",
        "mode": "anl",
        "num_hours": 24,
        "description": "Friction velocity",
        "should_process_label": False,
        "cmap": "cmo.speed_r",
        "lim": [0, 10],
    },
}

AEROSOL_VARS = {
    "MASSDEN": {
        "short_name": "MASSDEN",
        "layer": "8m_above_ground",
        "mode": "anl",
        "num_hours": 24,
        "description": "PM2.5 surface-layer mass density",
        "should_process_label": True,
        "cmap": "viridis",
        "lim": [0, 1.2],
    },
    "COLMD": {
        "short_name": "COLMD",
        "layer": "entire_atmosphere_single_layer",
        "mode": "anl",
        "num_hours": 24,
        "description": "Column-integrated aerosol mass density",
        "should_process_label": False,
        "cmap": "viridis",
        "lim": [0, None],
    },
    "AOTK": {
        "short_name": "AOTK",
        "layer": "entire_atmosphere_single_layer",
        "mode": "anl",
        "num_hours": 24,
        "description": "Simulated AOT at 550 nm",
        "should_process_label": False,
        "cmap": "viridis",
        "lim": [0, 1.2],
    },
}

FIRE_ATMOSPHERE_VARS = {
    "CAPE": {
        "short_name": "CAPE",
        "layer": "180_0mb_above_ground",
        "mode": "anl",
        "num_hours": 24,
        "description": "Convective Available Potential Energy",
        "should_process_label": False,
        "cmap": "cmo.dense",
        "lim": [0, None],
    },
    "CIN": {
        "short_name": "CIN",
        "layer": "180_0mb_above_ground",
        "mode": "anl",
        "num_hours": 24,
        "description": "Convective Inhibition",
        "should_process_label": False,
        "cmap": "cmo.speed_r",
        "lim": [None, None],
    },
}


# Combine all variable groups
VAR_DICT = {
    **WIND_VARS,
    **TEMPERATURE_VARS,
    **MOISTURE_VARS,
    **PRECIPITATION_VARS,
    **BOUNDARY_LAYER_VARS,
    **AEROSOL_VARS,
    **FIRE_ATMOSPHERE_VARS,
}

# Grouping for convenience
VARIABLE_GROUPS = {
    "wind": list(WIND_VARS.keys()),
    "temperature": list(TEMPERATURE_VARS.keys()),
    "moisture": list(MOISTURE_VARS.keys()),
    "precipitation": list(PRECIPITATION_VARS.keys()),
    "boundary_layer": list(BOUNDARY_LAYER_VARS.keys()),
    "aerosol": list(AEROSOL_VARS.keys()),
    "fire_atmosphere": list(FIRE_ATMOSPHERE_VARS.keys()),
}

# Export
__all__ = ["VAR_DICT", "VARIABLE_GROUPS"]
