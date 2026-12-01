"""
Threshold sensitivity of the county-level association (Section 7.4, Table 6).

Exploratory analysis added during revision. Repeats the Table 1 county-level
2x2 across a grid of distance thresholds and disability-prevalence
percentiles, and summarizes mean disability prevalence by distance band, to
show how the association between the two binary classifications depends on
where the cutoffs are drawn.

Classification rules match src/classify.py exactly:
    distant          : dist_to_nearest_mi >  distance threshold (strict)
    high prevalence  : DisabilityPrev     >= percentile of DisabilityPrev
                       across the eligible (non-missing) counties,
                       pandas default linear interpolation
"""

import logging

import pandas as pd
from scipy.stats import spearmanr

from src.independence import _odds_ratio_ci

logger = logging.getLogger(__name__)

GRID_DISTANCES_MILES = (20.0, 30.0, 40.0, 50.0, 60.0)
GRID_PERCENTILES = (0.70, 0.75, 0.80, 0.90)
DISTANCE_BANDS_MILES = (0, 10, 20, 30, 40, 60, 100, float("inf"))


def threshold_grid(
    eligible_df: pd.DataFrame,
    distances=GRID_DISTANCES_MILES,
    percentiles=GRID_PERCENTILES,
) -> pd.DataFrame:
    """One row per (distance, percentile) pair: 2x2 cells, odds ratio, 95% CI,
    and dual-criteria county / projected-veteran counts."""
    rows = []
    prev = eligible_df["DisabilityPrev"]
    dist = eligible_df["dist_to_nearest_mi"]
    vets = eligible_df["TotalVeterans"]
    for miles in distances:
        distant = dist > miles
        for pct in percentiles:
            cutoff = prev.quantile(pct)
            high = prev >= cutoff
            a = int((distant & high).sum())
            b = int((distant & ~high).sum())
            c = int((~distant & high).sum())
            d = int((~distant & ~high).sum())
            odds_ratio, lo, hi = _odds_ratio_ci(a, b, c, d)
            rows.append({
                "distance_miles": miles,
                "percentile": pct,
                "prevalence_cutoff": cutoff,
                "a": a, "b": b, "c": c, "d": d,
                "odds_ratio": odds_ratio,
                "ci_low": lo,
                "ci_high": hi,
                "dual_criteria_counties": a,
                "dual_criteria_veterans": float(vets[distant & high].sum()),
            })
    return pd.DataFrame(rows)


def prevalence_by_distance_band(eligible_df: pd.DataFrame, bands=DISTANCE_BANDS_MILES) -> pd.DataFrame:
    """Mean and median disability prevalence and county count by distance band."""
    band = pd.cut(eligible_df["dist_to_nearest_mi"], list(bands), right=True, include_lowest=True)
    out = (
        eligible_df.groupby(band, observed=True)["DisabilityPrev"]
        .agg(counties="size", mean_prevalence="mean", median_prevalence="median")
        .reset_index()
        .rename(columns={"dist_to_nearest_mi": "distance_band_miles"})
    )
    out["distance_band_miles"] = out["distance_band_miles"].astype(str)
    return out


def continuous_rank_correlation(eligible_df: pd.DataFrame) -> dict:
    """Spearman rank correlation between continuous distance and prevalence."""
    rho, p = spearmanr(eligible_df["dist_to_nearest_mi"], eligible_df["DisabilityPrev"])
    return {"spearman_rho": float(rho), "p_value": float(p), "n": int(len(eligible_df))}


def age_adjusted_check(eligible_df: pd.DataFrame) -> dict:
    """
    Repeat the high-prevalence and dual-criteria classification using the CDC
    PLACES age-adjusted prevalence (DISABILITY_AdjPrev) in place of the crude
    prevalence (Section 7.3). Exploratory; added in response to peer review.
    """
    from scipy.stats import chi2_contingency

    from src import config

    places = pd.read_csv(config.PLACES_CSV, dtype={"CountyFIPS": str})
    places["FIPS"] = places["CountyFIPS"].str.zfill(5)
    df = eligible_df.copy()
    df["FIPS"] = df["FIPS"].astype(str).str.zfill(5)
    df = df.merge(places[["FIPS", "DISABILITY_AdjPrev"]], on="FIPS", how="left")
    if df["DISABILITY_AdjPrev"].isna().any():
        raise ValueError("Age-adjusted prevalence missing for an eligible county.")

    cutoff = df["DISABILITY_AdjPrev"].quantile(0.75)
    high_adj = df["DISABILITY_AdjPrev"] >= cutoff
    high_crude = df["high_need"].astype(bool)
    distant = df["isolated"].astype(bool)
    a = int((distant & high_adj).sum()); b = int((distant & ~high_adj).sum())
    c = int((~distant & high_adj).sum()); d = int((~distant & ~high_adj).sum())
    odds_ratio, lo, hi = _odds_ratio_ci(a, b, c, d)
    rho, _ = spearmanr(df["DisabilityPrev"], df["DISABILITY_AdjPrev"])
    return {
        "adj_cutoff": float(cutoff),
        "high_adj_counties": int(high_adj.sum()),
        "shared_with_crude": int((high_adj & high_crude).sum()),
        "spearman_crude_vs_adj": float(rho),
        "dual_criteria_counties": a,
        "dual_criteria_veterans": float(df.loc[distant & high_adj, "TotalVeterans"].sum()),
        "odds_ratio": odds_ratio, "ci_low": lo, "ci_high": hi,
        "p_value": float(chi2_contingency([[a, b], [c, d]], correction=False)[1]),
    }
