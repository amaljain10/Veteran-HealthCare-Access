"""
Tests for the analysis pipeline. Two kinds:

1. Unit tests against small in-memory fixtures (fast, always run, no data
   download required) -- these catch logic errors in distance/classify/
   independence math.
2. An end-to-end integration test that reproduces the paper's headline
   numbers exactly, but only runs if the real raw data files are present in
   data/raw/ (see data/raw/README.md). It's automatically skipped otherwise
   -- it is NOT something CI can run without the data, and that's fine.

Run with: pytest tests/
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import classify, config, distance, independence, ingest, join, sensitivity  # noqa: E402


# ---------------------------------------------------------------------------
# Unit tests: distance
# ---------------------------------------------------------------------------

def test_load_facilities_supports_cp1252_names(tmp_path, monkeypatch):
    facilities_path = tmp_path / "va_facilities_narrow.csv"
    facilities_path.write_bytes(
        "id,name,classification,lat,long,city,state\n"
        "vha_test,Leonard G. ‘Bud’ Lomell VA Clinic,"
        "Multi-Specialty CBOC,39.97,-74.18,Toms River,NJ\n"
        .encode("cp1252")
    )
    monkeypatch.setattr(config, "FACILITIES_CSV", facilities_path)

    facilities = ingest.load_facilities()

    assert facilities.loc[0, "name"] == "Leonard G. ‘Bud’ Lomell VA Clinic"


def test_haversine_known_distance():
    # New York City to Los Angeles is approximately 2,451 miles great-circle.
    nyc = (40.7128, -74.0060)
    la = (34.0522, -118.2437)
    d = distance.haversine_miles(nyc[0], nyc[1], np.array([la[0]]), np.array([la[1]]))
    assert d[0] == pytest.approx(2451, rel=0.02)


def test_haversine_zero_distance_to_self():
    d = distance.haversine_miles(40.0, -90.0, np.array([40.0]), np.array([-90.0]))
    assert d[0] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Unit tests: classify
# ---------------------------------------------------------------------------

def _toy_county_df():
    return pd.DataFrame({
        "FIPS": ["00001", "00002", "00003", "00004"],
        "TotalVeterans": [100, 200, 300, 400],
        "dist_to_nearest_mi": [10, 50, 5, 45],
        "DisabilityPrev": [20.0, 30.0, np.nan, 40.0],
    })


def test_classify_isolation_threshold():
    out = classify.classify_isolation(_toy_county_df())
    assert list(out["isolated"]) == [False, True, False, True]


def test_classify_high_need_excludes_nan_from_threshold_and_result():
    out = classify.classify_isolation(_toy_county_df())
    out = classify.classify_high_need(out)
    # threshold = 75th percentile of [20, 30, 40] (the non-null values) = 35.0
    # -> only the 40.0 county (index 3) is high-need
    assert out.loc[0, "high_need"] == 0.0
    assert out.loc[1, "high_need"] == 0.0
    assert math.isnan(out.loc[2, "high_need"])  # never coerced to False
    assert out.loc[3, "high_need"] == 1.0


def test_classify_priority_is_nan_not_false_when_high_need_unknown():
    out = classify.classify_isolation(_toy_county_df())
    out = classify.classify_high_need(out)
    out = classify.classify_priority(out)
    # county index 2 is isolated=False anyway, but high_need is NaN --
    # priority must be NaN, not False, to avoid silently treating
    # "never evaluated" as "evaluated and negative"
    assert math.isnan(out.loc[2, "priority"])


def test_eligible_subset_drops_only_null_disability_rows():
    out = classify.classify_isolation(_toy_county_df())
    out = classify.classify_high_need(out)
    out = classify.classify_priority(out)
    eligible = classify.eligible_subset(out)
    assert len(eligible) == 3
    assert "00003" not in eligible["FIPS"].values


# ---------------------------------------------------------------------------
# Unit tests: independence
# ---------------------------------------------------------------------------

def test_county_level_2x2_matches_paper_table1():
    """Reconstruct the exact 2x2 reported in the paper's Table 1 and check
    the odds ratio / chi-square match what's printed there."""
    n_a, n_b, n_c, n_d = 167, 482, 581, 1717
    rows = (
        [{"isolated": True, "high_need": 1.0, "TotalVeterans": 1}] * n_a
        + [{"isolated": True, "high_need": 0.0, "TotalVeterans": 1}] * n_b
        + [{"isolated": False, "high_need": 1.0, "TotalVeterans": 1}] * n_c
        + [{"isolated": False, "high_need": 0.0, "TotalVeterans": 1}] * n_d
    )
    df = pd.DataFrame(rows)
    result = independence.county_level_2x2(df)
    assert result["table"].odds_ratio == pytest.approx(1.024, abs=0.001)
    assert result["chi2"] == pytest.approx(0.054, abs=0.001)
    assert result["p_value"] == pytest.approx(0.8164, abs=0.001)


def test_odds_ratio_ci_raises_on_zero_cell():
    with pytest.raises(ValueError):
        independence._odds_ratio_ci(5, 0, 3, 4)


# ---------------------------------------------------------------------------
# Integration test: full pipeline against real data (skipped if absent)
# ---------------------------------------------------------------------------

RAW_FILES_PRESENT = all([
    config.VETPOP_CSV.exists(),
    config.CENTROIDS_TXT.exists(),
    config.PLACES_CSV.exists(),
    config.FACILITIES_CSV.exists(),
])


@pytest.mark.skipif(
    not RAW_FILES_PRESENT,
    reason="Raw data files not present in data/raw/ -- see data/raw/README.md",
)
def test_full_pipeline_reproduces_paper_numbers():
    from src import distance as distance_mod

    county_df = join.build_analysis_set()
    assert len(county_df) == 3135

    county_df = distance_mod.add_nearest_facility_distance(county_df)
    county_df = classify.run_full_classification(county_df)
    eligible = classify.eligible_subset(county_df)

    assert int(county_df["isolated"].sum()) == 657
    assert len(eligible) == 2947
    assert int((eligible["high_need"] == 1.0).sum()) == 748
    assert int((eligible["priority"] == 1.0).sum()) == 167

    county_result = independence.county_level_2x2(eligible)
    assert county_result["table"].odds_ratio == pytest.approx(1.024, abs=0.005)

    quartile_result = independence.quartile_stratified_2x2(eligible)
    assert quartile_result["breslow_day_p"] < 0.01


# ---------------------------------------------------------------------------
# Threshold sensitivity (Section 7.4, Table 6)
# ---------------------------------------------------------------------------

def test_threshold_grid_matches_classify_rules():
    df = pd.DataFrame({
        "dist_to_nearest_mi": [5.0, 25.0, 40.0, 40.01, 55.0, 70.0, 10.0, 35.0],
        "DisabilityPrev":     [30.0, 40.0, 41.0, 39.0, 31.0, 42.0, 33.0, 29.0],
        "TotalVeterans":      [100, 200, 300, 400, 500, 600, 700, 800],
    })
    grid = sensitivity.threshold_grid(df, distances=(40.0,), percentiles=(0.5,))
    row = grid.iloc[0]
    cutoff = df["DisabilityPrev"].quantile(0.5)
    distant = df["dist_to_nearest_mi"] > 40.0          # 40.0 itself is NOT distant
    high = df["DisabilityPrev"] >= cutoff
    assert row.a == int((distant & high).sum())
    assert row.a + row.b + row.c + row.d == len(df)
    assert row.dual_criteria_veterans == df.loc[distant & high, "TotalVeterans"].sum()


@pytest.mark.skipif(not config.COUNTY_ELIGIBLE_CLASSIFICATION.exists(),
                    reason="processed data not present")
def test_threshold_grid_40mi_75th_reproduces_table1():
    eligible = pd.read_csv(config.COUNTY_ELIGIBLE_CLASSIFICATION)
    grid = sensitivity.threshold_grid(eligible, distances=(40.0,), percentiles=(0.75,))
    row = grid.iloc[0]
    assert (row.a, row.b, row.c, row.d) == (167, 482, 581, 1717)
    assert round(row.odds_ratio, 2) == 1.02


@pytest.mark.skipif(not config.COUNTY_ELIGIBLE_CLASSIFICATION.exists(),
                    reason="processed data not present")
def test_age_adjusted_check_reproduces_section_7_3():
    eligible = pd.read_csv(config.COUNTY_ELIGIBLE_CLASSIFICATION, dtype={"FIPS": str})
    aa = sensitivity.age_adjusted_check(eligible)
    assert aa["high_adj_counties"] == 749
    assert aa["shared_with_crude"] == 677
    assert aa["dual_criteria_counties"] == 157
    assert round(aa["dual_criteria_veterans"]) == 127898
    assert round(aa["odds_ratio"], 2) == 0.92
