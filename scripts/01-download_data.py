"""
Purpose: Downloads one FDA drug label for each drug in data/drug_list.csv
    from the openFDA API, and saves them as the raw data for the benchmark.
Author: Shrey Sati
Date: 29 November 2026
Contact: shrey.sati@mail.utoronto.ca
License: MIT
Pre-requisites: Internet connection. An openFDA API key is optional (it
    raises the rate limit). To use one, set OPENFDA_API_KEY in your .env file.
Outputs: data/01-raw_data/labels/<set_id>.json (one file per label, exactly
    as openFDA returned it) and data/01-raw_data/manifest.csv
Notes: Labels change over time, so this is meant to be run once. The saved
    files are the benchmark's dataset. To download again, delete
    data/01-raw_data/labels/ and data/01-raw_data/manifest.csv first.
"""

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests

#### Setup ####
REPO = Path(__file__).resolve().parents[1]
DRUG_LIST = REPO / "data" / "drug_list.csv"
RAW_DIR = REPO / "data" / "01-raw_data"
LABEL_DIR = RAW_DIR / "labels"
MANIFEST = RAW_DIR / "manifest.csv"

API_URL = "https://api.fda.gov/drug/label.json"
RX_ONLY = 'openfda.product_type:"HUMAN PRESCRIPTION DRUG"'

# Companies that repackage other companies' drugs and publish a copy of the
# label. openFDA doesn't reliably flag these, so they're listed by hand.
# Matched case-insensitively against the start of the manufacturer name.
REPACKAGERS = [
    "a-s medication solutions",
    "american health packaging",
    "aphena pharma",
    "asclemed",
    "atlantic biologicals",
    "bryant ranch",
    "cardinal health",
    "coupler",
    "direct rx",
    "direct_rx",
    "golden state medical supply",
    "henry schein",
    "lake erie medical",
    "major pharmaceuticals",
    "medsource",
    "northwind",
    "nucare",
    "pd-rx",
    "preferred pharmaceuticals",
    "proficient rx",
    "qpharma",
    "quality care",
    "redpharm",
    "remedyrepack",
    "rpk pharmaceuticals",
    "st. mary's medical park",
    "unit dose services",
]


def search_labels(generic_name):
    """Return all prescription labels openFDA has for this drug (max 1,000)."""
    params = {
        "search": f'openfda.generic_name:"{generic_name}" AND {RX_ONLY}',
        "limit": 1000,
    }
    if os.environ.get("OPENFDA_API_KEY"):
        params["api_key"] = os.environ["OPENFDA_API_KEY"]

    # Try a few times in case we hit the rate limit or a server error
    for attempt in range(5):
        response = requests.get(API_URL, params=params, timeout=60)
        if response.status_code == 404:  # openFDA's way of saying "no results"
            return []
        if response.status_code in (429, 500, 502, 503):
            time.sleep(2**attempt)
            continue
        response.raise_for_status()
        return response.json()["results"]
    raise RuntimeError(f"openFDA kept failing for {generic_name}")


def is_usable(label):
    info = label.get("openfda", {})
    # We need these fields later to write and check the level 1 questions
    has_fields = bool(
        info.get("generic_name") and info.get("route") and info.get("manufacturer_name")
    )
    # Skip combination products, e.g. "AMLODIPINE AND OLMESARTAN" when we
    # asked for amlodipine
    single_drug = not any(
        " AND " in name.upper() for name in info.get("generic_name", [])
    )
    # Must have the main sections. Some labels in openFDA are just the
    # packaging text (e.g. one riluzole label is only 638 characters).
    has_text = "indications_and_usage" in label and "dosage_and_administration" in label
    return has_fields and single_drug and has_text


def is_repackager(label):
    name = label["openfda"]["manufacturer_name"][0].lower()
    return name.startswith(tuple(REPACKAGERS))


def pick_label(candidates):
    """Pick one label for a drug, in this order of preference:

    1. Not from a repackager
    2. Brand-name (NDA or BLA application) over generic (ANDA)
    3. For brand-name labels, the lowest application number. Numbers are given
       out in order, so this is the originally approved product (e.g. Norvasc)
       rather than a newer reformulation of the same drug.
    4. The most recently updated label
    """

    def app_number(label):
        # e.g. "NDA019787" -> 19787. Some labels list several, so use the lowest.
        apps = label["openfda"].get("application_number", [])
        numbers = [int("".join(c for c in a if c.isdigit()) or 0) for a in apps]
        return min(numbers) if numbers else 0

    def is_brand(label):
        apps = label["openfda"].get("application_number", [""])
        return apps[0].startswith(("NDA", "BLA"))

    def preference(label):
        return (
            not is_repackager(label),
            is_brand(label),
            -app_number(label) if is_brand(label) else 0,
            label.get("effective_time", ""),
        )

    return max(candidates, key=preference)


#### Download ####
if MANIFEST.exists():
    raise SystemExit(
        "Labels already downloaded. Delete data/01-raw_data/labels/ and "
        "data/01-raw_data/manifest.csv first if you really want to download again."
    )

LABEL_DIR.mkdir(parents=True, exist_ok=True)
drugs = pd.read_csv(DRUG_LIST)
manifest_rows = []

for drug in drugs.itertuples():
    candidates = [lab for lab in search_labels(drug.generic_name) if is_usable(lab)]
    if not candidates:
        print(f"  no usable label found for {drug.generic_name}, skipping")
        continue

    # Several companies can have a label for the same drug, so pick one
    label = pick_label(candidates)

    with open(LABEL_DIR / f"{label['set_id']}.json", "w", encoding="utf-8") as f:
        json.dump(label, f, ensure_ascii=False, indent=1)

    info = label["openfda"]
    manifest_rows.append(
        {
            "generic_name": drug.generic_name,
            "tier": drug.tier,
            "set_id": label["set_id"],
            "spl_id": label.get("id"),
            "version": label.get("version"),
            "effective_time": label.get("effective_time"),
            "brand_name": "; ".join(info.get("brand_name", [])),
            "manufacturer": "; ".join(info.get("manufacturer_name", [])),
            "application_number": "; ".join(info.get("application_number", [])),
            "has_boxed_warning": "boxed_warning" in label,
            "is_repackager": is_repackager(label),
            "n_candidates": len(candidates),
            "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )
    print(f"  {drug.generic_name}: picked 1 of {len(candidates)} labels")
    time.sleep(0.5)  # be polite to the API

#### Save ####
manifest = pd.DataFrame(manifest_rows)
manifest.to_csv(MANIFEST, index=False)
print(f"Saved {len(manifest)} of {len(drugs)} drugs to {LABEL_DIR}")
