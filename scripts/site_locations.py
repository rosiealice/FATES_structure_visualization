"""Read site location metadata for canopy figure titles."""

import csv
from pathlib import Path

DEFAULT_LOCATIONS = Path(__file__).resolve().parent.parent / "data" / "canopy_site_locations.csv"


def read_site_locations(path):
    locations = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            site = row["site"].strip()
            country = row["country"].strip()
            lat, lon = float(row["lat"]), float(row["lon"])
            if (not site or not country or site in locations
                    or not -90 <= lat <= 90 or not -180 <= lon <= 180):
                raise ValueError(f"{path}: invalid or duplicate location for {site!r}")
            locations[site] = (country, lat, lon)
    return locations
