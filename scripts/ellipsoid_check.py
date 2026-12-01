"""
Check of the spherical (haversine) distance used throughout against distance
on the WGS84 ellipsoid (Section 3.4). Requires pyproj.

Recomputes each county centroid's minimum distance to the 948-facility set on
the WGS84 ellipsoid and reports the largest relative and absolute differences
from the haversine distance, and whether any county changes class at the
40-mile threshold.

Run from the repository root after scripts/run_pipeline.py:
    python scripts/ellipsoid_check.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Geod

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config, ingest  # noqa: E402

METERS_PER_MILE = 1609.344


def main() -> None:
    counties = pd.read_csv(config.COUNTY_FULL_DATASET, dtype={"FIPS": str})
    fac = ingest.load_facilities()
    flat, flon = fac["lat"].to_numpy(), fac["long"].to_numpy()
    geod = Geod(ellps="WGS84")

    ell = []
    for lat, lon in zip(counties["lat"], counties["lon"]):
        _, _, meters = geod.inv(np.full(len(flat), lon), np.full(len(flat), lat), flon, flat)
        ell.append(meters.min() / METERS_PER_MILE)
    counties["dist_wgs84_mi"] = ell

    diff = counties["dist_wgs84_mi"] - counties["dist_to_nearest_mi"]
    rel = diff / counties["dist_to_nearest_mi"]
    i_rel, i_abs = rel.abs().idxmax(), diff.abs().idxmax()
    thr = config.ISOLATION_THRESHOLD_MILES
    changed = (counties["dist_wgs84_mi"] > thr) != (counties["dist_to_nearest_mi"] > thr)

    print(f"Counties: {len(counties):,}   Facilities: {len(fac):,}")
    print(f"Largest relative difference: {100 * rel.abs().max():.2f}% "
          f"({counties.at[i_rel, 'COUNAME']}, {counties.at[i_rel, 'STNAME']})")
    print(f"Largest absolute difference: {diff.abs().max():.1f} miles "
          f"({counties.at[i_abs, 'COUNAME']}, {counties.at[i_abs, 'STNAME']})")
    print(f"Counties changing class at {thr:.0f} miles: {int(changed.sum())}")


if __name__ == "__main__":
    main()
