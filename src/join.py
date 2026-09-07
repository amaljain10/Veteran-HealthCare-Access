"""
Build the analysis set by joining veteran population, county centroids, and
disability prevalence on 5-digit FIPS code (Section 3.1, 7.6).

Connecticut (post-2022 planning regions vs. legacy-county centroids) and
Puerto Rico (reported only as a single aggregate in the veteran-population
source) do not join cleanly and are dropped here -- NOT silently, but with
an explicit, logged accounting of exactly how many rows and which states
were excluded, so this step is auditable rather than a black box.
"""

import logging

import pandas as pd

from . import config, ingest

logger = logging.getLogger(__name__)


def build_county_veterans_centroids() -> pd.DataFrame:
    """
    Inner-join veteran population onto county centroids. This is the join
    that drops Connecticut and Puerto Rico (Section 3.1).

    Returns a DataFrame with one row per analysis-set county, keyed on FIPS.
    """
    veterans = ingest.load_veteran_population()
    centroids = ingest.load_county_centroids()

    merged = centroids.merge(veterans, on="FIPS", how="inner")

    dropped = centroids[~centroids["FIPS"].isin(veterans["FIPS"])]
    n_dropped_states = dropped["STNAME"].value_counts()
    logger.info(
        "County/centroid join: %d of %d centroid counties matched a veteran "
        "population row; %d dropped.",
        len(merged), len(centroids), len(dropped),
    )
    if not n_dropped_states.empty:
        logger.info("Dropped counties by state:\n%s", n_dropped_states.to_string())

    unexpected_drops = set(n_dropped_states.index) - config.EXCLUDED_STATES
    if unexpected_drops:
        raise ValueError(
            f"Join dropped counties from unexpected states: {unexpected_drops}. "
            f"Expected only {config.EXCLUDED_STATES} (Section 3.1, 7.6). This "
            f"usually means a FIPS-formatting mismatch between the veteran "
            f"population file and the centroid file -- check leading zeros."
        )

    return merged


def attach_disability_prevalence(county_df: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join disability prevalence onto the analysis set. Counties with no
    2025 PLACES estimate (Kentucky, Pennsylvania, Loving County TX; Section
    7.6) come through with DisabilityPrev = NaN rather than being dropped --
    classify.py decides what to do with them, not this step.
    """
    disability = ingest.load_disability_prevalence()
    merged = county_df.merge(disability, on="FIPS", how="left")

    missing = merged[merged["DisabilityPrev"].isna()]
    logger.info(
        "%d of %d analysis-set counties have no 2025 PLACES disability "
        "estimate.", len(missing), len(merged),
    )
    if not missing.empty:
        logger.info(
            "Missing-disability counties by state:\n%s",
            missing["STNAME"].value_counts().to_string(),
        )

    return merged


def build_analysis_set() -> pd.DataFrame:
    """
    Full Section 3.1 pipeline: veterans + centroids (inner join, drops
    CT/PR) + disability prevalence (left join, keeps but flags KY/PA/Loving).

    Does NOT compute distance or classification -- see distance.py and
    classify.py.
    """
    county_veterans_centroids = build_county_veterans_centroids()
    return attach_disability_prevalence(county_veterans_centroids)
