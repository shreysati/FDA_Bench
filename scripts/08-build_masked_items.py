"""
Purpose: Builds a "hidden drug" control: the closed-book questions again,
    but with every drug and brand name replaced by "Drug X". A model can't
    know which label the question is about, so whatever it scores comes from
    the question and the options alone (e.g. picking a value in the middle,
    or a rate close to the placebo rate). Taking this away from the
    closed-book score gives a cleaner measure of what the model remembers.
Author: Shrey Sati
Date: 4 December 2026
Contact: shrey.sati@mail.utoronto.ca
License: MIT
Pre-requisites: Run 04-build_level2_3_items.py
Outputs: data/02-analysis_data/masked_items.parquet and a list of the masked
    questions to check by eye (data/02-analysis_data/masked_questions.csv)
Notes: The options are exactly the same as the closed-book version, in the
    same order, so the two can be compared question by question. The
    script stops if any drug or brand name is left in a masked prompt.
"""

import re
from pathlib import Path

import pandas as pd

#### Setup ####
REPO = Path(__file__).resolve().parents[1]
ITEMS = REPO / "data" / "02-analysis_data" / "level2_3_items.parquet"
MANIFEST = REPO / "data" / "01-raw_data" / "manifest.csv"
OUT_FILE = REPO / "data" / "02-analysis_data" / "masked_items.parquet"
CHECK_FILE = REPO / "data" / "02-analysis_data" / "masked_questions.csv"

MASK = "Drug X"

MASKED = """The following question is about a US FDA drug label. The name of \
the drug has been replaced with "{mask}", and you have not been given the \
label. Answer as best you can.

Question: {question}
{options}
Respond with only the letter of the correct option (A, B, C, D or E). \
Do not include any other text."""

# Salt and form words that can follow a generic name, e.g. "albuterol sulfate"
SALTS = r"(?:\s+(?:sulfate|sodium|hydrochloride|HCl|magnesium|mesylate|potassium))?"

LETTERS = ["A", "B", "C", "D", "E"]


def names_for(generic_name, brand_name):
    """Every name that could identify the drug: the generic name, each brand
    name, and each word of a brand name (e.g. "Lantus" from "Lantus
    Solostar"). Longest first, so the full name is replaced before parts."""
    names = {generic_name}
    for brand in str(brand_name).split(";"):
        brand = brand.strip()
        if brand and brand.lower() != "nan":
            names.add(brand)
            names.update(w for w in brand.split() if len(w) > 3)
    return sorted(names, key=len, reverse=True)


def mask(text, names):
    for name in names:
        text = re.sub(rf"\b{re.escape(name)}{SALTS}\b", MASK, text, flags=re.IGNORECASE)
    return text


#### Load ####
items = pd.read_parquet(ITEMS)
closed = items[items.condition == "closed_book"].copy()
manifest = pd.read_csv(MANIFEST).set_index("generic_name")

#### Build ####
rows = []
problems = []
for item in closed.itertuples():
    brand = manifest.loc[item.generic_name, "brand_name"]
    names = names_for(item.generic_name, brand)
    question = mask(item.question, names)
    options = [mask(o, names) for o in item.options]
    option_text = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, options, strict=True))
    prompt = MASKED.format(mask=MASK, question=question, options=option_text)

    # Nothing that names the drug may be left
    for name in names:
        if re.search(rf"\b{re.escape(name)}\b", prompt, flags=re.IGNORECASE):
            problems.append(f"{item.item_id}: {name!r} is still in the prompt")

    rows.append(
        {
            "item_id": item.item_id.removesuffix("-closed") + "-masked",
            "set_id": item.set_id,
            "generic_name": item.generic_name,
            "level": item.level,
            "condition": "masked",
            "qtype": item.qtype,
            "answer_format": item.answer_format,
            "question": question,
            "options": options,
            "answer": item.answer,
            "answer_text": item.answer_text,
            "chance": item.chance,
            "context_chars": 0,
            "prompt": prompt,
        }
    )

if problems:
    print("Names left after masking:")
    for p in problems:
        print("  " + p)
    raise SystemExit(1)

masked = pd.DataFrame(rows)

#### Save ####
masked.to_parquet(OUT_FILE, index=False)
check = masked[["item_id", "question"]].assign(options=masked.options.map(" | ".join))
check.to_csv(CHECK_FILE, index=False, encoding="utf-8-sig")

print(f"Saved {len(masked)} masked questions to {OUT_FILE.name}")
print(f"Check them by eye in {CHECK_FILE.name}")
print(masked.groupby(["level", "qtype"]).size().to_string())
