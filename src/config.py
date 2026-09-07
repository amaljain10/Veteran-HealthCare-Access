"""
Shared constants for the Geospatial Veteran Healthcare Access Analysis pipeline.

All thresholds and file paths here are the ones documented in the paper
"A County-Level Prioritization Framework for Veteran Healthcare Access:
VA Facility Distance Intersected with Disability Prevalence" (v14).
Changing a value here changes it everywhere in the pipeline -- do not
hardcode these numbers a second time in any other module.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"

# Raw input files (see data/raw/README.md for exact download instructions/URLs)
VETPOP_CSV = RAW_DIR / "VetPop2023_County_Data.csv"
CENTROIDS_TXT = RAW_DIR / "CenPop2020_Mean_CO.txt"
PLACES_CSV = RAW_DIR / "PLACES_County_Data_GIS_Friendly_2025_release.csv"
FACILITIES_CSV = RAW_DIR / "va_facilities_narrow.csv"

# Processed/intermediate outputs
COUNTY_VETERANS_CENTROIDS = PROCESSED_DIR / "county_veterans_centroids.csv"
COUNTY_FULL_DATASET = PROCESSED_DIR / "county_full_dataset.csv"
COUNTY_ELIGIBLE_CLASSIFICATION = PROCESSED_DIR / "county_eligible_classification.csv"

# ---------------------------------------------------------------------------
# Methodology constants (Sections 3.1-4.4 of the paper)
# ---------------------------------------------------------------------------

# VetPop2023 file spans FY2023-FY2053 projections; only FY2023 is used (Section 3.1)
VETPOP_SNAPSHOT_DATE = "09/30/2023 12:00:00 AM"

# States/territories excluded because of a geography mismatch between the
# veteran-population source (post-2022 CT planning regions; PR reported only
# as a single aggregate) and the county centroid source (Section 3.1, 7.6)
EXCLUDED_STATES = {"Connecticut", "Puerto Rico"}

# Narrow VA facility scope: VAMC + Primary Care CBOC + Multi-Specialty CBOC only
# (Section 3.1, 7.1). Vet Centers and VA Community Care Network providers are
# deliberately excluded.
NARROW_FACILITY_CLASSES = {
    "VA Medical Center (VAMC)",
    "Primary Care CBOC",
    "Multi-Specialty CBOC",
}

# Isolation threshold: 40 geodesic miles from the nearest narrow-scope facility
# (Section 3.3)
ISOLATION_THRESHOLD_MILES = 40.0

# High-need threshold: 75th percentile of adult disability prevalence,
# computed only across counties with a 2025 PLACES disability estimate
# (Section 4.2)
HIGH_NEED_PERCENTILE = 0.75

# Boscoe, Henry & Zdeb (2012) nationwide driving-distance detour index,
# used only as a sensitivity approximation (Section 7.2) -- NOT applied to
# the primary geodesic isolation/priority figures.
BOSCOE_DETOUR_INDEX = 1.417

# Earth radius in miles, for haversine distance (Section 3.3)
EARTH_RADIUS_MILES = 3958.7613
