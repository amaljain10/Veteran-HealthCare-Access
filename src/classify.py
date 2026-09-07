"""
Classify counties as geographically isolated, high-need, and priority
(Sections 4.1-4.3).

Three flags are added:
    isolated   : dist_to_nearest_mi > ISOLATION_THRESHOLD_MILES
    high_need  : DisabilityPrev >= 75th percentile of DisabilityPrev,
                 computed only across counties with a non-null estimate
                 (NaN for counties without a 2025 PLACES estimate --
                 Kentucky, Pennsylvania, Loving County TX; Section 7.6)
    priority   : isolated AND high_need (NaN, not False, if high_need is NaN)

isolated is defined for every county in the analysis set. high_need and
priority are only defined for the "eligible" subset with a disability
estimate; the eligible subset is exactly what Sections 4.2-4.4 call the
2,947-county evaluable set.
"""

import logging

import numpy as np
import pandas as pd

from . import config

logger = logging.getLogger(__name__)


def classify_isolation(county_df: pd.DataFrame) -> pd.DataFrame:
    out = county_df.copy()
    out["isolated"] = out["dist_to_nearest_mi"] > config.ISOLATION_THRESHOLD_MILES
    n_isolated = int(out["isolated"].sum())
    logger.info(
        "%d of %d counties (%.2f%%) are isolated (>%.0f mi).",
        n_isolated, len(out), 100 * n_isolated / len(out),
        config.ISOLATION_THRESHOLD_MILES,
    )
    return out


def classify_high_need(county_df: pd.DataFrame) -> pd.DataFrame:
    """
    Threshold is computed ONLY on the eligible (non-null DisabilityPrev)
    subset (Section 4.2), so counties missing an estimate never contaminate
    the percentile calculation and are never silently coerced to a boolean.
    """
    out = county_df.copy()
    eligible = out["DisabilityPrev"].notna()
    threshold = out.loc[eligible, "DisabilityPrev"].quantile(config.HIGH_NEED_PERCENTILE)

    out["high_need"] = np.where(
        eligible, out["DisabilityPrev"] >= threshold, np.nan
    )
    # np.where returns float/object; cast the eligible subset back to a clean
    # nullable boolean-like float (0.0/1.0/NaN) rather than True/False strings
    out["high_need"] = out["high_need"].astype(float)

    n_eligible = int(eligible.sum())
    n_high_need = int(out.loc[eligible, "high_need"].sum())
    logger.info(
        "High-need threshold (75th percentile of DisabilityPrev, n=%d "
        "eligible counties): %.2f%%. %d counties classified high-need.",
        n_eligible, threshold, n_high_need,
    )
    return out


def classify_priority(county_df: pd.DataFrame) -> pd.DataFrame:
    """
    priority = isolated AND high_need. NaN (not False) whenever high_need is
    NaN, so a county that was never evaluated for high-need is never
    silently counted as "not priority" -- see Section 7.6 for why this
    distinction matters (it is exactly the "not evaluated" vs. "not
    high-need" confusion the paper is careful to avoid in Figure 1).
    """
    out = county_df.copy()
    out["priority"] = np.where(
        out["high_need"].isna(),
        np.nan,
        (out["isolated"]) & (out["high_need"] == 1.0),
    )
    n_priority = int((out["priority"] == 1.0).sum())
    logger.info("%d counties classified as priority (isolated AND high-need).", n_priority)
    return out


def run_full_classification(county_df: pd.DataFrame) -> pd.DataFrame:
    out = classify_isolation(county_df)
    out = classify_high_need(out)
    out = classify_priority(out)
    return out


def eligible_subset(classified_df: pd.DataFrame) -> pd.DataFrame:
    """The 2,947-county subset with a disability estimate (Sections 4.2-4.4)."""
    return classified_df[classified_df["DisabilityPrev"].notna()].copy()
