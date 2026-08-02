import os
from typing import Optional

import pandas as pd


class Manifest:
    def __init__(self, training_manifest_path: str):
        if not os.path.exists(training_manifest_path):
            raise FileNotFoundError(f"No training manifest found at "
                                    f"{training_manifest_path}")

        self.manifest = pd.read_csv(training_manifest_path)
        self.status_lookup = self.manifest.set_index(
            ['fire_name', 'date', 'data_type']
        )['status'].to_dict()

    def get_status(
        self,
        incident_name: str,
        date: str,
        data_type: str = "linestring",
    ) -> Optional[str]:
        """Gets the status of a (incident_name, date, data_type) tuple.

        Returns:
            The status string if found, None otherwise.
        """
        return self.status_lookup.get((incident_name, date, data_type))

    def is_ready(
        self,
        incident_name: str,
        date: str,
        data_type: str = "linestring",
    ) -> bool:
        """Checks if an incident-date tuple has 'ready' status"""
        return self.get_status(incident_name, date, data_type) == "ready"
