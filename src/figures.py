"""
Generate Figure 1: county-level VA facility isolation and priority
classification map (population-weighted centroids, contiguous U.S.).

Uses an Okabe-Ito-style colorblind-safe palette and distinguishes categories
by BOTH color and marker shape (not color alone), per the accessibility fix
in the paper: "not evaluated" counties (Kentucky, Pennsylvania, Loving
County TX) are purple X marks -- a distinct category from "isolated", not a
sub-category of it.
"""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

logger = logging.getLogger(__name__)

STATE_BOUNDARIES_URL = (
    "https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/"
    "data/geojson/us-states.json"
)

STATUS_ORDER = [
    "Not isolated",
    "Not evaluated (no 2025 PLACES disability estimate)",
    "Isolated (evaluated, not high-need)",
    "Priority (isolated + high-need)",
]
COLORS = {
    "Not isolated": "#bdbdbd",
    "Not evaluated (no 2025 PLACES disability estimate)": "#7570b3",
    "Isolated (evaluated, not high-need)": "#0072B2",  # Okabe-Ito blue
    "Priority (isolated + high-need)": "#D55E00",       # Okabe-Ito vermillion
}
MARKERS = {
    "Not isolated": "o",
    "Not evaluated (no 2025 PLACES disability estimate)": "x",
    "Isolated (evaluated, not high-need)": "^",
    "Priority (isolated + high-need)": "*",
}


def _assign_status(classified_df: pd.DataFrame) -> pd.Series:
    status = pd.Series("Not isolated", index=classified_df.index)
    status[classified_df["isolated"]] = "Isolated (evaluated, not high-need)"
    status[classified_df["DisabilityPrev"].isna()] = (
        "Not evaluated (no 2025 PLACES disability estimate)"
    )
    priority_mask = classified_df["priority"] == 1.0
    status[priority_mask] = "Priority (isolated + high-need)"
    return status


def _load_state_boundaries(cache_path: Path) -> dict:
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    import urllib.request

    logger.info("Downloading state boundary GeoJSON from %s", STATE_BOUNDARIES_URL)
    with urllib.request.urlopen(STATE_BOUNDARIES_URL) as resp:
        data = json.load(resp)
    cache_path.write_text(json.dumps(data))
    return data


def plot_figure1(classified_df: pd.DataFrame, output_path: Path) -> Path:
    """
    Render Figure 1 and save to output_path. classified_df must have run
    through classify.run_full_classification and include lat/lon,
    TotalVeterans, STNAME, isolated, high_need, priority, DisabilityPrev.
    """
    df = classified_df.copy()
    df["status"] = _assign_status(df)
    conus = df[~df["STNAME"].isin(["Alaska", "Hawaii"])]

    fig, ax = plt.subplots(figsize=(14, 8.5))

    boundaries_cache = config.RAW_DIR / "us_states.geojson"
    states = _load_state_boundaries(boundaries_cache)
    for feat in states["features"]:
        geom = feat["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            for ring in poly[:1]:
                xs = [p[0] for p in ring]
                ys = [p[1] for p in ring]
                ax.plot(xs, ys, color="#888888", linewidth=0.5, zorder=1)

    def sizes_for(sub, base, scale):
        return base + scale * np.sqrt(sub["TotalVeterans"].clip(lower=0))

    zorders = {
        "Not isolated": 2,
        "Not evaluated (no 2025 PLACES disability estimate)": 4,
        "Isolated (evaluated, not high-need)": 2.5,
        "Priority (isolated + high-need)": 5,
    }
    for status in STATUS_ORDER:
        sub = conus[conus["status"] == status]
        if status == "Not isolated":
            s = 3
        elif status == "Not evaluated (no 2025 PLACES disability estimate)":
            s = 14
        elif status == "Isolated (evaluated, not high-need)":
            s = sizes_for(sub, 6, 0.10)
        else:
            s = sizes_for(sub, 18, 0.22)
        ax.scatter(
            sub["lon"], sub["lat"], s=s, c=COLORS[status], label=status,
            marker=MARKERS[status],
            zorder=zorders[status], alpha=0.9,
        )

    ax.set_xlim(-125, -66)
    ax.set_ylim(24, 50)
    ax.set_aspect(1.3)
    ax.axis("off")
    ax.set_title(
        "Figure 1. County-Level VA Facility Isolation and Priority Classification\n"
        "(Population-weighted county centroids; contiguous U.S.; "
        "dot size scales with county veteran population)",
        fontsize=12.5, fontweight="bold", pad=12,
    )
    ax.legend(
        loc="lower right", fontsize=8.5, frameon=True,
        title="County classification", title_fontsize=9, markerscale=1.4,
    )
    fig.text(
        0.5, 0.015,
        f"Isolated: >{config.ISOLATION_THRESHOLD_MILES:.0f} geodesic miles from nearest "
        "narrow-scope VA facility. Priority: isolated AND \u2265"
        f"{int(config.HIGH_NEED_PERCENTILE*100)}th percentile adult disability prevalence.\n"
        "Not evaluated (purple X): no 2025 PLACES disability estimate; excluded from "
        "High-Need/Priority classification only, not from isolation status.\n"
        "Connecticut, Puerto Rico, and territories excluded (geographic/data scope); "
        "Alaska and Hawaii omitted from this panel for cartographic clarity.",
        ha="center", fontsize=6.7, style="italic", color="#333333",
    )

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Figure 1 saved to %s", output_path)
    return output_path
