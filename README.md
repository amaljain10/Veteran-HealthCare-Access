# Geospatial Veteran Healthcare Access Analysis

Code accompanying **"A County-Level Prioritization Framework for Veteran
Healthcare Access: VA Facility Distance Intersected with Disability
Prevalence"** (Jain, 2025/2026).

This pipeline reproduces every number in the paper -- the 3,135-county
analysis set, the 657 isolated / 167 priority county classifications, and
the Section 4.4 independence analysis (county-level, population-weighted,
and veteran-population-quartile-stratified) -- from four public data
sources plus the VA Facilities API.

## Quickstart

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 1. Download the four raw data sources -- see data/raw/README.md for exact
#    URLs. The facilities file needs a free VA Lighthouse API key:
export VA_API_KEY=your_key_here
python scripts/fetch_va_facilities.py

# 2. Run the full pipeline
python scripts/run_pipeline.py
```

This writes:
- `data/processed/county_full_dataset.csv` -- all 3,135 counties with
  distance, isolation, high-need, and priority columns
- `data/processed/county_eligible_classification.csv` -- the 2,947-county
  subset with a disability estimate (used for Section 4.4)
- `outputs/figures/figure1_county_map.png` -- Figure 1
- `outputs/results_summary.txt` -- every headline number, printed against
  the paper's reported value so a discrepancy is immediately visible

## Repository layout

```
src/
  config.py        constants: thresholds, file paths, facility scope
  ingest.py         load + minimally clean each of the 4 raw sources
  join.py           build the 3,135-county analysis set (Section 3.1, 7.6)
  distance.py       haversine distance to nearest narrow-scope facility
  classify.py       isolation / high-need / priority flags (Section 4.1-4.3)
  independence.py   Section 4.4: county-level, weighted, and
                     quartile-stratified 2x2 analysis
  figures.py        Figure 1 (colorblind-safe map)
scripts/
  fetch_va_facilities.py   pulls + filters the VA Facilities API
  run_pipeline.py          end-to-end run, prints/writes the full summary
tests/
  test_pipeline.py  unit tests (always run) + a full-pipeline integration
                     test that only runs if you have the raw data downloaded
data/
  raw/README.md     exact download instructions and URLs for every source
```

## A few things worth knowing before you modify this

- **The veteran population file is a 31-year projection file, not a single
  snapshot.** `ingest.load_veteran_population` filters to the FY2023 row
  before aggregating across age group and sex. Removing that filter will
  silently inflate every county's veteran count by roughly 31x -- this
  happened once while writing the paper and is exactly the kind of bug this
  pipeline is written to make loud, not silent (see the raised `ValueError`
  in that function).
- **Connecticut and Puerto Rico are excluded on purpose**, not a bug: the
  veteran-population source reports Connecticut using post-2022 Census
  planning regions while the centroid source uses legacy counties, and
  Puerto Rico only as a single aggregate. `join.build_county_veterans_centroids`
  raises if the join ever drops a county from any *other* state, so a future
  change to either source file that breaks in a new way will fail loudly.
- **Kentucky, Pennsylvania, and Loving County, TX have no disability
  estimate** in the 2025 PLACES release. These counties are kept in the
  isolation analysis but excluded from high-need/priority classification --
  `classify.py` represents this as `NaN`, never as `False`, specifically so
  "never evaluated" can't be silently miscounted as "evaluated and
  negative." `figures.py` gives this its own marker (purple X) rather than
  folding it into the "isolated" category, for the same reason.
- **The Section 4.4 analyses are three different estimands, not the same
  number measured three ways.** `independence.county_level_2x2` (Table 1)
  treats each county as one observation; `independence.population_weighted_2x2`
  (Table 2) is an exposure-share ratio where every veteran inherits their
  county's classification, and deliberately does not run a chi-square test
  (individual veterans within a county are not independent sampling units);
  `independence.quartile_stratified_2x2` (Table 3) is the diagnostic that
  distinguishes a genuine effect from a county-size composition artifact.
  If you extend this analysis, keep these in separate functions -- don't
  merge them into one "the odds ratio" result.

## Interactive map

A rendered, browsable version of Figure 1 is at:
https://amaljain10.github.io/Geospatial-Veteran-Healthcare-Access-Analysis/map.html
