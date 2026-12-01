"""
End-to-end pipeline reproducing every headline number in the paper
"A County-Level Prioritization Framework for Veteran Healthcare Access:
VA Facility Distance Intersected with Disability Prevalence" (v15).

Usage:
    python scripts/run_pipeline.py

Expects raw source files in data/raw/ -- see data/raw/README.md for exact
download URLs and instructions. Writes processed CSVs to data/processed/,
Figure 1 to outputs/figures/, and a plain-text results summary to
outputs/results_summary.txt (the same summary is also printed to stdout).
"""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import classify, config, distance, figures, independence, join, sensitivity  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_pipeline")


def fmt_2x2(result) -> str:
    return (
        f"{'':14}{'High-Need':>16}{'Not High-Need':>16}{'Total':>16}\n"
        f"{'Isolated':14}{result.a:>16,.0f}{result.b:>16,.0f}{result.a+result.b:>16,.0f}\n"
        f"{'Not Isolated':14}{result.c:>16,.0f}{result.d:>16,.0f}{result.c+result.d:>16,.0f}\n"
        f"{'Total':14}{result.a+result.c:>16,.0f}{result.b+result.d:>16,.0f}"
        f"{result.a+result.b+result.c+result.d:>16,.0f}"
    )


def main():
    lines = []

    def emit(msg=""):
        print(msg)
        lines.append(msg)

    # ---- Section 3.1: build analysis set ----
    logger.info("Building analysis set (join veterans + centroids + disability)...")
    county_df = join.build_analysis_set()

    # ---- Section 3.2/3.3: distance to nearest facility ----
    logger.info("Computing distance to nearest narrow-scope VA facility...")
    county_df = distance.add_nearest_facility_distance(county_df)

    # ---- Sections 4.1-4.3: classification ----
    logger.info("Classifying isolation / high-need / priority status...")
    county_df = classify.run_full_classification(county_df)
    eligible = classify.eligible_subset(county_df)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    county_df.to_csv(config.COUNTY_FULL_DATASET, index=False)
    eligible.to_csv(config.COUNTY_ELIGIBLE_CLASSIFICATION, index=False)

    # ---- Headline numbers (Abstract, Section 4) ----
    n_counties = len(county_df)
    total_veterans = county_df["TotalVeterans"].sum()
    n_isolated = int(county_df["isolated"].sum())
    isolated_veterans = county_df.loc[county_df["isolated"], "TotalVeterans"].sum()
    n_eligible = len(eligible)
    n_high_need = int((eligible["high_need"] == 1.0).sum())
    n_priority = int((eligible["priority"] == 1.0).sum())
    priority_veterans = eligible.loc[eligible["priority"] == 1.0, "TotalVeterans"].sum()

    emit("=" * 78)
    emit("HEADLINE NUMBERS (compare against paper Abstract / Sections 4.1-4.3)")
    emit("=" * 78)
    emit(f"Analysis-set counties:        {n_counties:,}  (paper: 3,135)")
    emit(f"Analysis-set veterans:        {total_veterans:,.0f}  (paper: 17,938,780)")
    emit(f"Isolated counties (>40 mi):   {n_isolated:,} ({100*n_isolated/n_counties:.2f}%)  "
         f"(paper: 657, 20.96%)")
    emit(f"Isolated-county veterans:     {isolated_veterans:,.0f} "
         f"({100*isolated_veterans/total_veterans:.2f}%)  (paper: 558,161, 3.11%)")
    emit(f"Eligible counties (disability data): {n_eligible:,}  (paper: 2,947)")
    emit(f"High-need counties:           {n_high_need:,}  (paper: 748)")
    emit(f"Priority counties:            {n_priority:,}  (paper: 167)")
    emit(f"Priority-county veterans:     {priority_veterans:,.0f} "
         f"({100*priority_veterans/total_veterans:.2f}%)  (paper: 125,259, 0.70%)")
    emit()

    # ---- Section 4.4: independence analysis ----
    emit("=" * 78)
    emit("SECTION 4.4: INDEPENDENCE BETWEEN ISOLATION AND HIGH-NEED STATUS")
    emit("=" * 78)

    county_result = independence.county_level_2x2(eligible)
    emit("\nTable 1. County-level 2x2 (each county counted once):")
    emit(fmt_2x2(county_result["table"]))
    emit(f"\n{county_result['table']}")
    emit(f"chi2={county_result['chi2']:.3f}  df={county_result['dof']}  "
         f"p={county_result['p_value']:.4f}")
    emit(f"Expected count under independence: {county_result['expected_a_under_independence']:.1f} "
         f"(observed: {county_result['table'].a})")
    emit(f"P(high-need|isolated)={100*county_result['p_high_need_given_isolated']:.2f}%  "
         f"P(high-need|not isolated)={100*county_result['p_high_need_given_not_isolated']:.2f}%")

    weighted_result = independence.population_weighted_2x2(eligible)
    emit("\nTable 2. Population-weighted 2x2 (veterans, not counties):")
    emit(fmt_2x2(weighted_result["table"]))
    emit(f"\n{weighted_result['table']}")
    emit(f"%veterans high-need | isolated: {weighted_result['pct_high_need_given_isolated']:.2f}%")
    emit(f"%veterans high-need | not isolated: {weighted_result['pct_high_need_given_not_isolated']:.2f}%")

    quartile_result = independence.quartile_stratified_2x2(eligible)
    emit("\nTable 3. Quartile-stratified 2x2 (veteran-population quartiles):")
    for q, info in quartile_result["per_quartile"].items():
        vr = info["veteran_range"]
        emit(f"  {q} (veterans {vr[0]}-{vr[1]}): {info['table']}")
    emit(f"\nBreslow-Day test: chi2={quartile_result['breslow_day_chi2']:.3f}  "
         f"df={quartile_result['breslow_day_dof']}  p={quartile_result['breslow_day_p']:.4f}")
    emit(f"Mantel-Haenszel common OR: {quartile_result['mantel_haenszel_common_or']:.3f}")
    emit()

    # ---- Section 7.4: threshold sensitivity (Table 6, exploratory) ----
    emit("=" * 78)
    emit("SECTION 7.4: THRESHOLD SENSITIVITY OF THE COUNTY-LEVEL ASSOCIATION")
    emit("=" * 78)
    grid = sensitivity.threshold_grid(eligible)
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    grid.to_csv(config.TABLES_DIR / "table6_threshold_grid.csv", index=False)
    emit("\nTable 6. County-level odds ratio (95% CI) by distance threshold and percentile:")
    emit(f"{'Distance':>10}" + "".join(f"{int(p*100):>22}th" for p in sensitivity.GRID_PERCENTILES))
    for miles, g in grid.groupby("distance_miles", sort=True):
        cells = "".join(
            f"{r.odds_ratio:>9.2f} ({r.ci_low:.2f}-{r.ci_high:.2f})"[:24].rjust(24)
            for r in g.itertuples()
        )
        emit(f"{miles:>7.0f} mi{cells}")
    bands = sensitivity.prevalence_by_distance_band(eligible)
    bands.to_csv(config.TABLES_DIR / "prevalence_by_distance_band.csv", index=False)
    emit("\nMean disability prevalence by distance band:")
    for r in bands.itertuples():
        emit(f"  {r.distance_band_miles:>14}: {r.mean_prevalence:5.1f}%  (n={r.counties})")
    rc = sensitivity.continuous_rank_correlation(eligible)
    emit(f"\nSpearman rho (distance vs prevalence, n={rc['n']}): "
         f"{rc['spearman_rho']:.3f}  p={rc['p_value']:.2e}")
    emit()

    # ---- Section 7.3: age-adjusted prevalence check (exploratory) ----
    emit("=" * 78)
    emit("SECTION 7.3: AGE-ADJUSTED DISABILITY PREVALENCE CHECK")
    emit("=" * 78)
    aa = sensitivity.age_adjusted_check(eligible)
    emit(f"Age-adjusted 75th percentile: {aa['adj_cutoff']:.1f}%")
    emit(f"High-prevalence counties (age-adjusted): {aa['high_adj_counties']:,} "
         f"(shared with crude: {aa['shared_with_crude']:,}; "
         f"Spearman crude vs adjusted: {aa['spearman_crude_vs_adj']:.2f})")
    emit(f"Dual-criteria counties (age-adjusted): {aa['dual_criteria_counties']:,} "
         f"with {aa['dual_criteria_veterans']:,.0f} projected veterans")
    emit(f"OR={aa['odds_ratio']:.2f} (95% CI {aa['ci_low']:.2f}-{aa['ci_high']:.2f})  "
         f"p={aa['p_value']:.2f}")
    emit()

    # ---- Figure 1 ----
    logger.info("Rendering Figure 1...")
    fig_path = figures.plot_figure1(county_df, config.FIGURES_DIR / "figure1_county_map.png")
    emit(f"Figure 1 written to {Path(fig_path).relative_to(config.ROOT_DIR)}")

    summary_path = config.OUTPUTS_DIR / "results_summary.txt"
    summary_path.write_text("\n".join(lines))
    logger.info("Full results summary written to %s", summary_path)


if __name__ == "__main__":
    main()
