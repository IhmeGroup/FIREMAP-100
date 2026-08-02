"""Small, dependency-light helpers for serializing results to JSON.

Kept out of :mod:`wildfire_spread.viz.reassembly` so that basic evaluation
(``wildfire-evaluate``) does not require the optional ``[viz]`` stack.
"""

import numpy as np
import torch


def make_json_serializable(obj):
    """Convert an object (tensors, numpy scalars/arrays, nested containers)
    into a JSON-serializable structure."""
    if isinstance(obj, torch.Tensor):
        if obj.numel() == 1:
            return obj.item()
        return obj.tolist()
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: make_json_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [make_json_serializable(item) for item in obj]
    elif isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    else:
        return str(obj)
