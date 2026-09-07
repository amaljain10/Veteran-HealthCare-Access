"""
Ingestion of the four raw data sources described in Section 3.1 of the paper.

Each loader does the minimum cleaning needed to make the source joinable on
5-digit FIPS code, and nothing else -- classification logic lives in
classify.py, not here.
"""

import pandas as pd

from . import config


def load_veteran_population() -> pd.DataFrame:
    """
    Load NCVAS VetPop2023 county-level projections and collapse to a single
    FY2023 total-veterans-per-county figure.

    IMPORTANT (Section 3.1): the source file spans FY2023-FY2053 (31 annual
    projections per county, broken out by 4 age groups x 2 sexes = 248 rows
    per county). Summing the whole file per county silently inflates the
    veteran count by ~31x. We filter to the single FY2023 snapshot date
    BEFORE aggregating across age group and sex.
    """
    df = pd.read_csv(config.VETPOP_CSV, dtype={"FIPS": str})
    df["FIPS"] = df["FIPS"].str.zfill(5)

    n_dates = df["Date"].nunique()
    if n_dates > 1:
        df = df[df["Date"] == config.VETPOP_SNAPSHOT_DATE].copy()
    if df.empty:
        raise ValueError(
            f"No rows found for snapshot date {config.VETPOP_SNAPSHOT_DATE!r}. "
            "Check config.VETPOP_SNAPSHOT_DATE against the 'Date' column in "
            "the VetPop file you downloaded."
        )

    agg = (
        df.groupby("FIPS", as_index=False)["Veterans"]
        .sum()
        .rename(columns={"Veterans": "TotalVeterans"})
    )
    return agg


def load_county_centroids() -> pd.DataFrame:
    """
    Load U.S. Census Bureau 2020 population-weighted county centroids
    (CenPop2020_Mean_CO.txt).
    """
    df = pd.read_csv(
        config.CENTROIDS_TXT,
        dtype={"STATEFP": str, "COUNTYFP": str},
    )
    df["FIPS"] = df["STATEFP"].str.zfill(2) + df["COUNTYFP"].str.zfill(3)
    df = df.rename(columns={"LATITUDE": "lat", "LONGITUDE": "lon"})
    keep = ["FIPS", "COUNAME", "STNAME", "POPULATION", "lat", "lon"]
    return df[keep]


def load_disability_prevalence() -> pd.DataFrame:
    """
    Load CDC PLACES County Data (GIS-Friendly Format), 2025 release, and
    extract the "Any Disability" crude prevalence measure (Section 3.1, 4.2).

    Counties with no estimate in this release (Kentucky, Pennsylvania, and
    Loving County TX as of the 2025 release; Section 7.6) come through with
    DisabilityPrev = NaN and are handled downstream in classify.py, not
    dropped here.
    """
    df = pd.read_csv(config.PLACES_CSV, dtype={"CountyFIPS": str})
    df["FIPS"] = df["CountyFIPS"].str.zfill(5)
    df = df.rename(columns={"DISABILITY_CrudePrev": "DisabilityPrev"})
    return df[["FIPS", "DisabilityPrev"]]


def load_facilities() -> pd.DataFrame:
    """
    Load the narrow-scope VA facility file (VAMC + Primary Care CBOC +
    Multi-Specialty CBOC only; Section 3.1, 3.2, 7.1).

    This file is expected to already be filtered to the narrow scope, e.g.
    via scripts/fetch_va_facilities.py, which pages through the VA
    Facilities API (Lighthouse Platform, v1) and keeps only
    config.NARROW_FACILITY_CLASSES.
    """
    df = pd.read_csv(config.FACILITIES_CSV, encoding="cp1252")
    unexpected = set(df["classification"].unique()) - config.NARROW_FACILITY_CLASSES
    if unexpected:
        raise ValueError(
            f"va_facilities file contains classifications outside the narrow "
            f"scope: {unexpected}. Re-run scripts/fetch_va_facilities.py or "
            f"filter the file to {config.NARROW_FACILITY_CLASSES}."
        )
    return df[["id", "name", "classification", "lat", "long", "city", "state"]]
