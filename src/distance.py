"""
Compute geodesic (haversine) distance from each county's population-weighted
centroid to the nearest narrow-scope VA facility (Section 3.2, 3.3).
"""

import logging

import numpy as np
import pandas as pd

from . import config, ingest

logger = logging.getLogger(__name__)


def haversine_miles(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """
    Vectorized great-circle distance in miles between (lat1, lon1) and every
    point in (lat2, lon2). lat1/lon1 are scalars (or broadcastable); lat2/lon2
    are arrays over the facility set.
    """
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * config.EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def add_nearest_facility_distance(county_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each county, find the minimum geodesic distance to any facility in
    the narrow VA facility scope (Section 3.1: VAMC + Primary Care CBOC +
    Multi-Specialty CBOC only), and record which facility that was.

    Adds three columns: dist_to_nearest_mi, nearest_facility, nearest_facility_class.
    """
    facilities = ingest.load_facilities()
    if facilities.empty:
        raise ValueError("Facilities file is empty -- nothing to compute distance to.")

    flat = facilities["lat"].to_numpy()
    flon = facilities["long"].to_numpy()

    min_dists = np.empty(len(county_df))
    nearest_names = [None] * len(county_df)
    nearest_classes = [None] * len(county_df)

    for i, (_, row) in enumerate(county_df.iterrows()):
        d = haversine_miles(row["lat"], row["lon"], flat, flon)
        j = np.argmin(d)
        min_dists[i] = d[j]
        nearest_names[i] = facilities["name"].iloc[j]
        nearest_classes[i] = facilities["classification"].iloc[j]

    out = county_df.copy()
    out["dist_to_nearest_mi"] = min_dists
    out["nearest_facility"] = nearest_names
    out["nearest_facility_class"] = nearest_classes

    logger.info(
        "Distance computed for %d counties against %d narrow-scope facilities. "
        "Median distance: %.1f mi.",
        len(out), len(facilities), out["dist_to_nearest_mi"].median(),
    )
    return out
