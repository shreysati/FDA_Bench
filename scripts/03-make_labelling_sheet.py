"""
Purpose: Sets up the hand-labelling for levels 2 and 3. Picks which labels
    to label, saves a readable text copy of each one, and makes a blank
    spreadsheet with one row per question for me to fill in.
Author: Shrey Sati
Date: 29 November 2026
Contact: shrey.sati@mail.utoronto.ca
License: MIT
Pre-requisites: Run 01-download_data.py first
Outputs: data/01-raw_data/hand_labels.csv (the sheet to fill in) and
    data/02-analysis_data/label_text/<drug>.txt (the label text the model
    will see, to read while labelling)
Notes: This won't overwrite hand_labels.csv once it exists, so filled-in
    answers can't be lost by running it again.
"""

from pathlib import Path

import pandas as pd

from fda_bench.labels import load_label, render_label

#### Setup ####
SEED = 853
N_PER_TIER = 10  # labels per tier (common / uncommon), so 20 in total

REPO = Path(__file__).resolve().parents[1]
RAW_DIR = REPO / "data" / "01-raw_data"
SHEET = RAW_DIR / "hand_labels.csv"
TEXT_DIR = REPO / "data" / "02-analysis_data" / "label_text"

# The questions to write for every label, with a hint for each
QUESTIONS = [
    (
        "2_read",
        "max_daily_dose",
        "Maximum recommended daily dose for adults, for the main use",
    ),
    (
        "2_read",
        "renal",
        (
            "A specific fact about patients with kidney problems "
            "(e.g. the dose, or the kidney function level where the dose changes)"
        ),
    ),
    (
        "2_read",
        "storage",
        "How the product should be stored (e.g. the temperature range)",
    ),
    (
        "3_reason",
        "combine_sections",
        (
            "A patient scenario that needs two parts of the label "
            "(e.g. the dose for an adult with a given kidney function)"
        ),
    ),
    (
        "3_reason",
        "table_value",
        (
            "A number you can only get from a table in the label "
            "(e.g. a dose in a dosing table, or how often a side effect happened)"
        ),
    ),
    (
        "3_reason",
        "not_stated",
        "A sensible question the label does NOT answer. Answer: NOT STATED",
    ),
]

#### Pick labels ####
if SHEET.exists():
    raise SystemExit(
        f"{SHEET.name} already exists, so nothing was changed. Delete it first "
        "if you really want to start the labelling again."
    )

manifest = pd.read_csv(RAW_DIR / "manifest.csv")
chosen = manifest.groupby("tier").sample(n=N_PER_TIER, random_state=SEED)
chosen = chosen.sort_values(["tier", "generic_name"])

#### Save readable label text ####
TEXT_DIR.mkdir(parents=True, exist_ok=True)
for drug in chosen.itertuples():
    label = load_label(RAW_DIR / "labels" / f"{drug.set_id}.json")
    filename = drug.generic_name.replace(" ", "_") + ".txt"
    (TEXT_DIR / filename).write_text(render_label(label), encoding="utf-8")

#### Make the sheet ####
rows = []
for drug in chosen.itertuples():
    for level, qtype, hint in QUESTIONS:
        rows.append(
            {
                "item_id": f"L{level[0]}-{drug.generic_name.replace(' ', '_')}-{qtype}",
                "generic_name": drug.generic_name,
                "tier": drug.tier,
                "level": level,
                "qtype": qtype,
                "what_to_ask": hint,
                # Everything below is for me to fill in
                "question": "",
                "answer": "",
                "wrong_1": "",
                "wrong_2": "",
                "wrong_3": "",
                "wrong_4": "",  # only needed for not_stated questions
                "section": "",
                "evidence": "",
                "skip_reason": "",
                "set_id": drug.set_id,
                "dailymed_link": (
                    "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid="
                    + drug.set_id
                ),
            }
        )

sheet = pd.DataFrame(rows)
# utf-8-sig so Excel shows symbols like ° and µ properly
sheet.to_csv(SHEET, index=False, encoding="utf-8-sig")

print(f"Picked {len(chosen)} labels:")
for tier, group in chosen.groupby("tier"):
    print(f"  {tier}: {', '.join(group.generic_name)}")
print(f"\nMade {SHEET.name} with {len(sheet)} rows to fill in")
print(f"Saved label text files to {TEXT_DIR.relative_to(REPO)}")
