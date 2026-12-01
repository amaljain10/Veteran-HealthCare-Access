# Geospatial Veteran Healthcare Access Analysis

Code accompanying **"A County-Level Screening Framework for Veteran
Healthcare Access: VA Facility Distance Intersected with General Adult
Disability Prevalence"** (Jain, 2025/2026; revised December 2026).

This pipeline reproduces the paper's quantitative results from four public
data sources plus the VA Facilities API:

- the 3,135-county analysis set and the 657 distant / 748
  high-disability-prevalence / 167 dual-criteria county classifications
  (Sections 4.1-4.3)
- the county-level, population-weighted, and quartile-stratified
  cross-tabulations (Section 4.4, Tables 1-3)
- the age-adjusted disability prevalence check (Section 7.3)
- the threshold-sensitivity grid and distance-band summary (Section 7.4,
  Table 6)
- Figure 1

A separate script reproduces the ellipsoid distance check reported in
Section 3.4.

## Quickstart

```bash
python -m venv venv && source venv/bin/activate   # Python 3.13
pip install -r requirements.txt

# 1. Download the four raw data sources -- see data/raw/README.md for exact
#    URLs. The facilities file needs a free VA Lighthouse API key:
export VA_API_KEY=your_key_here
python scripts/fetch_va_facilities.py

# 2. Run the full pipeline
python scripts/run_pipeline.py

# 3. Optional: haversine vs WGS84 ellipsoid distance check (Section 3.4)
python scripts/ellipsoid_check.py

# 4. Run the tests
python -m pytest -q
```

`requirements.txt` pins the exact package versions (Python 3.13.18, pandas
3.0.5, NumPy 2.5.3, SciPy 1.18.1, statsmodels 0.15.0, matplotlib 3.11.2)
with which every reported value was reproduced. `pyproj` is needed only for
the ellipsoid check.

The pipeline writes:
- `data/processed/county_full_dataset.csv` -- all 3,135 counties with
  distance and classification columns
- `data/processed/county_eligible_classification.csv` -- the 2,947-county
  subset with a disability estimate (used for Tables 1-3 and 6)
- `outputs/tables/table6_threshold_grid.csv` -- Table 6: odds ratio, 95% CI,
  2x2 cells, and dual-criteria counts for every distance threshold x
  disability percentile pair
- `outputs/tables/prevalence_by_distance_band.csv` -- mean and median
  disability prevalence by distance band (Section 7.4)
- `outputs/figures/figure1_county_map.png` -- Figure 1
- `outputs/results_summary.txt` -- every headline number, printed against
  the paper's reported value so a discrepancy is immediately visible

## Repository layout

```
src/
  config.py         constants: thresholds, file paths, facility scope
  ingest.py         load + minimally clean each of the 4 raw sources
  join.py           build the 3,135-county analysis set (Sections 3.1, 7.6)
  distance.py       haversine distance to nearest selected facility (Section 3.4)
  classify.py       distant / high-prevalence / dual-criteria flags (Sections 4.1-4.3)
  independence.py   Section 4.4: county-level, population-weighted, and
                     quartile-stratified 2x2 analyses (Tables 1-3)
  sensitivity.py    Section 7.4 threshold grid (Table 6), distance-band
                     summary, Spearman correlation; Section 7.3
                     age-adjusted check
  figures.py        Figure 1 (colorblind-safe map)
scripts/
  fetch_va_facilities.py   pulls + filters the VA Facilities API
  run_pipeline.py          end-to-end run, prints/writes the full summary
  ellipsoid_check.py       Section 3.4: haversine vs WGS84 ellipsoid distance
tests/
  test_pipeline.py  unit tests (always run) + integration tests that only
                     run if the processed data are present
data/
  raw/README.md     exact download instructions and URLs for every source
```

## Terminology: paper vs code

The paper was revised in response to peer review to use terms tied to what
is measured. The code keeps its original column names so earlier outputs
stay comparable:

| Paper term | Code column | Definition |
|---|---|---|
| distant county | `isolated` | population-weighted centroid more than 40 geodesic miles from the nearest selected VA facility |
| high-disability-prevalence county | `high_need` | general adult disability prevalence (CDC PLACES "Any Disability", crude) at or above the 75th percentile of counties with an estimate |
| dual-criteria county | `priority` | meets both definitions |

All three are **county classifications**. Veteran totals are NCVAS FY2023
projections of the veteran population residing in each class of county;
they are not counts of individual veterans who live more than 40 miles from
a facility. The disability measure covers all adults, not veterans
specifically.

## A few things worth knowing

- **The veteran population file is a 31-year projection file, not a single
  snapshot.** `ingest.load_veteran_population` filters to the FY2023 row
  before aggregating across age group and sex. Removing that filter will
  silently inflate every county's veteran count by roughly 31x -- the kind
  of bug this pipeline is written to make loud, not silent (see the raised
  `ValueError` in that function).
- **Connecticut and Puerto Rico are excluded on purpose**: the
  veteran-population source reports Connecticut using post-2022 Census
  planning regions while the centroid source uses legacy counties, and
  Puerto Rico only as a single aggregate. `join.build_county_veterans_centroids`
  raises if the join ever drops a county from any *other* state, so a
  future change to either source file that breaks in a new way will fail
  loudly.
- **Kentucky, Pennsylvania, and Loving County, TX have no disability
  estimate** in the 2025 PLACES release. These counties are kept in the
  distance classification but excluded from every analysis involving
  disability prevalence -- `classify.py` represents this as `NaN`, never as
  `False`, so "never evaluated" can't be silently miscounted as "evaluated
  and negative." `figures.py` overlays them with their own marker rather
  than folding them into another category, for the same reason.
- **Tables 1-3 are three different estimands, not the same number measured
  three ways.** `independence.county_level_2x2` (Table 1) treats each county
  as one observation; `independence.population_weighted_2x2` (Table 2) is a
  ratio of population shares in which every veteran inherits their county's
  classification, and deliberately does not run a chi-square test
  (individual veterans within a county are not independent sampling units);
  `independence.quartile_stratified_2x2` (Table 3) is an exploratory check
  of whether the association differs by county size.
- **The near-null county-level association (OR 1.02) is specific to the
  40-mile cutoff.** `sensitivity.threshold_grid` repeats Table 1 across
  distance thresholds of 20-60 miles and disability percentiles of
  70th-90th. The odds ratio falls from about 2.3 at 20 miles to about 0.7 at
  60 miles, largely regardless of the percentile, because mean disability
  prevalence rises with distance to about 40 miles and then levels off. The
  module's name notwithstanding, `independence.py` does not show that
  distance and disability are independent; see Sections 4.4 and 7.4.
- **Distance is spherical (haversine), not ellipsoidal.** Throughout the
  paper, "geodesic" means great-circle distance on a sphere of radius
  3,958.7613 miles. `scripts/ellipsoid_check.py` shows the WGS84 ellipsoid
  distance differs by at most 0.39% (Yukon-Koyukuk, AK) and 2.2 miles
  (Aleutians West, AK), and no county changes class. A county is distant
  only if its distance is strictly greater than 40 miles.
- **Tables 1-3, the threshold grid (Table 6), and the age-adjusted check
  are exploratory.** The study was not preregistered; P values are descriptive
  and uncorrected for multiple comparisons. Counties within a state are not
  independent observations, so the confidence intervals are probably
  narrower than a spatially aware analysis would give.
