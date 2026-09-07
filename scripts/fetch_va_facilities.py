"""
Fetch VA facility locations from the VA Facilities API (Lighthouse Platform,
v1)
Requires a Lighthouse API key (free, sandbox tier is sufficient):
https://developer.va.gov/explore/api/va-facilities

Usage:
    export VA_API_KEY=your_new_key_here      # Mac/Linux
    $env:VA_API_KEY="your_new_key_here"      # Windows PowerShell
    python scripts/fetch_va_facilities.py
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

API_BASE = "https://sandbox-api.va.gov/services/va_facilities/v1/facilities"
PAGE_SIZE = 100

# Classification strings as returned by the API's "facility_type" /
# "classification" fields for health facilities. Confirm these match the
# current API response before relying on them -- VA has renamed facility
# classification labels before.
NARROW_CLASSIFICATIONS = {
    "VA Medical Center (VAMC)",
    "Primary Care CBOC",
    "Multi-Specialty CBOC",
}


def fetch_all_facilities(api_key: str) -> list[dict]:
    facilities = []
    page = 1
    while True:
        resp = requests.get(
            API_BASE,
            headers={"apikey": api_key},
            params={"type": "health", "page": page, "per_page": PAGE_SIZE},
            timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("data", [])
        if not batch:
            break
        facilities.extend(batch)
        print(f"  fetched page {page}: {len(batch)} facilities "
              f"(running total: {len(facilities)})")
        page += 1
        # be polite to the sandbox API
        time.sleep(0.2)
        if page > 50:  # sanity guard against an infinite loop on a bad response
            raise RuntimeError("Exceeded 50 pages; aborting -- check API response shape.")
    return facilities


def to_rows(facilities: list[dict]) -> list[dict]:
    rows = []
    for f in facilities:
        attrs = f.get("attributes", {})
        classification = attrs.get("classification")
        lat = attrs.get("lat")
        lon = attrs.get("long")
        address = attrs.get("address", {}).get("physical", {}) or {}
        rows.append({
            "id": f.get("id"),
            "name": attrs.get("name"),
            "classification": classification,
            "lat": lat,
            "long": lon,
            "city": address.get("city"),
            "state": address.get("state"),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--api-key", default=os.environ.get("VA_API_KEY"),
        help="VA Lighthouse API key (or set VA_API_KEY env var)",
    )
    parser.add_argument(
        "--output", default=str(config.FACILITIES_CSV),
        help="Where to write the filtered narrow-scope facilities CSV",
    )
    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit(
            "No API key provided. Set VA_API_KEY or pass --api-key. "
            "Get one free at https://developer.va.gov/explore/api/va-facilities"
        )

    print("Fetching all facilities from VA Facilities API...")
    all_facilities = fetch_all_facilities(args.api_key)
    print(f"Total facilities returned by API: {len(all_facilities)}")

    rows = to_rows(all_facilities)
    narrow = [r for r in rows if r["classification"] in NARROW_CLASSIFICATIONS]
    print(f"Narrow-scope facilities (VAMC + Primary Care CBOC + Multi-Specialty "
          f"CBOC): {len(narrow)}")

    counts = {}
    for r in narrow:
        counts[r["classification"]] = counts.get(r["classification"], 0) + 1
    for cls, n in sorted(counts.items()):
        print(f"  {cls}: {n}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "name", "classification", "lat", "long", "city", "state"])
        writer.writeheader()
        writer.writerows(narrow)
    print(f"Written to {output_path}")


if __name__ == "__main__":
    main()
