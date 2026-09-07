"""
Test whether geographic isolation and high-need status are associated
(Section 4.4). Three analyses, each answering a different question -- they
are NOT the same estimand measured three ways, and this module keeps them
in three separate functions on purpose so nothing gets casually conflated:

1. county_level_2x2       -- Table 1. Each county is one observation. Odds
                              ratio + chi-square test of independence.
2. population_weighted_2x2 -- Table 2. Each VETERAN is one observation
                              (every resident inherits their county's
                              isolated/high_need flags). This is an
                              exposure-share ratio, not a second hypothesis
                              test -- no chi-square is computed here because
                              individual veterans within a county are not
                              independent sampling units.
3. quartile_stratified_2x2 -- Table 3. Re-runs analysis (1) within each
                              veteran-population quartile, plus a
                              Breslow-Day test for whether the odds ratio is
                              homogeneous across strata.

Requires scipy and statsmodels (see requirements.txt).
"""

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from statsmodels.stats.contingency_tables import StratifiedTable

logger = logging.getLogger(__name__)


@dataclass
class TwoByTwoResult:
    a: float  # isolated, high-need
    b: float  # isolated, not high-need
    c: float  # not isolated, high-need
    d: float  # not isolated, not high-need
    odds_ratio: float
    ci_low: float
    ci_high: float

    @property
    def table(self):
        return [[self.a, self.b], [self.c, self.d]]

    def __str__(self):
        return (
            f"OR={self.odds_ratio:.3f} (95% CI {self.ci_low:.3f}-{self.ci_high:.3f}) "
            f"| a={self.a} b={self.b} c={self.c} d={self.d}"
        )


def _odds_ratio_ci(a: float, b: float, c: float, d: float) -> tuple[float, float, float]:
    """Standard log-odds-ratio 95% CI. Raises if any cell is exactly zero
    (matches how the paper flags small-cell instability, e.g. Table 3's
    Q4 stratum, rather than silently returning inf)."""
    if min(a, b, c, d) == 0:
        raise ValueError(
            f"Zero cell in 2x2 table (a={a}, b={b}, c={c}, d={d}) -- odds "
            f"ratio and CI are undefined without a continuity correction; "
            f"none is applied automatically here."
        )
    OR = (a * d) / (b * c)
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    log_or = math.log(OR)
    return OR, math.exp(log_or - 1.96 * se), math.exp(log_or + 1.96 * se)


def county_level_2x2(eligible_df: pd.DataFrame) -> dict:
    """
    Table 1: county-level 2x2 (each county counted once), odds ratio, and
    Pearson chi-square test of independence.

    eligible_df must already be restricted to counties with a disability
    estimate (classify.eligible_subset) and must have `isolated` (bool) and
    `high_need` (0.0/1.0) columns.
    """
    a = int(((eligible_df["isolated"]) & (eligible_df["high_need"] == 1.0)).sum())
    b = int(((eligible_df["isolated"]) & (eligible_df["high_need"] == 0.0)).sum())
    c = int(((~eligible_df["isolated"]) & (eligible_df["high_need"] == 1.0)).sum())
    d = int(((~eligible_df["isolated"]) & (eligible_df["high_need"] == 0.0)).sum())

    OR, lo, hi = _odds_ratio_ci(a, b, c, d)
    chi2, p, dof, expected = chi2_contingency([[a, b], [c, d]], correction=False)

    result = TwoByTwoResult(a, b, c, d, OR, lo, hi)
    logger.info("Table 1 (county-level): %s | chi2=%.3f df=%d p=%.4f", result, chi2, dof, p)

    n_total = a + b + c + d
    n_isolated = a + b
    expected_a = n_isolated * (a + c) / n_total

    return {
        "table": result,
        "chi2": chi2,
        "dof": dof,
        "p_value": p,
        "expected_a_under_independence": expected_a,
        "p_high_need_given_isolated": a / n_isolated,
        "p_high_need_given_not_isolated": c / (c + d),
    }


def population_weighted_2x2(eligible_df: pd.DataFrame) -> dict:
    """
    Table 2: same cross-tabulation, but each cell is the SUM of TotalVeterans
    rather than a county count. This answers "what share of veterans, not
    counties, experience each combination" -- a different estimand from
    Table 1, reported descriptively (no chi-square: individual veterans
    within a county are not independent sampling units).
    """
    a = eligible_df.loc[
        (eligible_df["isolated"]) & (eligible_df["high_need"] == 1.0), "TotalVeterans"
    ].sum()
    b = eligible_df.loc[
        (eligible_df["isolated"]) & (eligible_df["high_need"] == 0.0), "TotalVeterans"
    ].sum()
    c = eligible_df.loc[
        (~eligible_df["isolated"]) & (eligible_df["high_need"] == 1.0), "TotalVeterans"
    ].sum()
    d = eligible_df.loc[
        (~eligible_df["isolated"]) & (eligible_df["high_need"] == 0.0), "TotalVeterans"
    ].sum()

    OR, lo, hi = _odds_ratio_ci(a, b, c, d)
    result = TwoByTwoResult(a, b, c, d, OR, lo, hi)
    logger.info("Table 2 (population-weighted, descriptive only): %s", result)

    return {
        "table": result,
        "pct_high_need_given_isolated": 100 * a / (a + b),
        "pct_high_need_given_not_isolated": 100 * c / (c + d),
    }


def quartile_stratified_2x2(eligible_df: pd.DataFrame, n_quartiles: int = 4) -> dict:
    """
    Table 3: re-run the county-level 2x2 within each veteran-population
    quartile, plus a Breslow-Day test of whether the odds ratio is
    homogeneous across strata. This is the diagnostic for whether Table 2's
    population-weighted divergence from Table 1 is a genuine effect or an
    artifact of county-size composition (Section 4.4).
    """
    df = eligible_df.copy()
    df["pop_quartile"] = pd.qcut(
        df["TotalVeterans"], n_quartiles,
        labels=[f"Q{i+1}" for i in range(n_quartiles)],
    )

    per_quartile = {}
    tables_for_bd = []
    for q in df["pop_quartile"].cat.categories:
        sub = df[df["pop_quartile"] == q]
        a = int(((sub["isolated"]) & (sub["high_need"] == 1.0)).sum())
        b = int(((sub["isolated"]) & (sub["high_need"] == 0.0)).sum())
        c = int(((~sub["isolated"]) & (sub["high_need"] == 1.0)).sum())
        d = int(((~sub["isolated"]) & (sub["high_need"] == 0.0)).sum())

        OR, lo, hi = _odds_ratio_ci(a, b, c, d)
        result = TwoByTwoResult(a, b, c, d, OR, lo, hi)
        per_quartile[str(q)] = {
            "veteran_range": (int(sub["TotalVeterans"].min()), int(sub["TotalVeterans"].max())),
            "table": result,
        }
        tables_for_bd.append([[a, b], [c, d]])
        logger.info("Table 3 %s: %s", q, result)

    st = StratifiedTable(tables_for_bd)
    bd = st.test_equal_odds()
    logger.info(
        "Breslow-Day test for homogeneity of odds ratios: chi2=%.3f df=%d p=%.4f",
        bd.statistic, len(tables_for_bd) - 1, bd.pvalue,
    )

    return {
        "per_quartile": per_quartile,
        "breslow_day_chi2": bd.statistic,
        "breslow_day_dof": len(tables_for_bd) - 1,
        "breslow_day_p": bd.pvalue,
        "mantel_haenszel_common_or": st.oddsratio_pooled,
    }
