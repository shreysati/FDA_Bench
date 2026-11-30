"""
Purpose: Builds the level 1 ("find") questions from the downloaded labels.
    The answers come from the FDA's structured data for each label, not from
    me or a model.
Author: Shrey Sati
Date: 29 November 2026
Contact: shrey.sati@mail.utoronto.ca
License: MIT
Pre-requisites: Run 01-download_data.py first
Outputs: data/02-analysis_data/level1_items.parquet
Notes: A question is only kept if its answer actually appears in the label
    text the model sees. For multiple choice, wrong options are taken from
    other labels and must not appear in this label's text, so only one
    option can be supported by the label.
"""

import random
from pathlib import Path

import pandas as pd

from fda_bench.labels import load_label, render_label

#### Setup ####
SEED = 853
REPO = Path(__file__).resolve().parents[1]
RAW_DIR = REPO / "data" / "01-raw_data"
OUT_FILE = REPO / "data" / "02-analysis_data" / "level1_items.parquet"

LETTERS = ["A", "B", "C", "D"]
ROUTES = [
    "ORAL",
    "INTRAVENOUS",
    "SUBCUTANEOUS",
    "INTRAMUSCULAR",
    "TOPICAL",
    "RESPIRATORY (INHALATION)",
    "TRANSDERMAL",
    "OPHTHALMIC",
]

# The instructions every model gets. The label comes first so that providers
# can cache it when several questions are asked about the same label.
PROMPT = """Below is the text of a US FDA drug label, followed by a question about it.
Answer using only the information in the label.

<label>
{label}
</label>

Question: {question}
{options}
{instruction}"""

MC_INSTRUCTION = (
    "Respond with only the letter of the correct option (A, B, C or D). "
    "Do not include any other text."
)
YN_INSTRUCTION = "Respond with only YES or NO. Do not include any other text."


def in_text(phrase, text):
    return phrase.lower() in text


def route_in_text(route, text):
    # "RESPIRATORY (INHALATION)" counts if "respiratory" or "inhalation" is there
    words = route.replace("(", " ").replace(")", " ").split()
    return any(word.lower() in text for word in words)


def add(drug, text, qtype, question, answer_text, wrong_pool=None):
    """Add one question. Yes/no if wrong_pool is None, else multiple choice."""
    rows.append(
        {
            "set_id": drug.set_id,
            "generic_name": drug.generic_name,
            "qtype": qtype,
            "question": question,
            "answer_text": answer_text,
            "wrong_pool": wrong_pool,
            "label_text": text,
        }
    )


#### Load labels ####
manifest = pd.read_csv(RAW_DIR / "manifest.csv")
labels = {
    row.set_id: load_label(RAW_DIR / "labels" / f"{row.set_id}.json")
    for row in manifest.itertuples()
}

# Every manufacturer and NDC code across all labels, to use as wrong options
all_manufacturers = {lab["openfda"]["manufacturer_name"][0] for lab in labels.values()}
all_ndcs = {ndc for lab in labels.values() for ndc in lab["openfda"]["product_ndc"]}

#### Build questions ####
rows = []
skipped = []

for drug in manifest.itertuples():
    label = labels[drug.set_id]
    info = label["openfda"]
    text = render_label(label)
    low = text.lower()

    # Yes/no questions: these can always be asked
    add(
        drug,
        text,
        "boxed_warning",
        "Does this label include a boxed warning?",
        "YES" if "boxed_warning" in label else "NO",
    )
    add(
        drug,
        text,
        "medication_guide",
        "Does this label include a Medication Guide?",
        "YES" if "spl_medguide" in label else "NO",
    )

    # Route: only if the label has a single route and it's named in the text
    routes = info["route"]
    if len(routes) == 1 and route_in_text(routes[0], low):
        add(
            drug,
            text,
            "route",
            "By what route is this product given?",
            routes[0],
            [r for r in ROUTES if r != routes[0]],
        )
    else:
        skipped.append((drug.generic_name, "route"))

    # Manufacturer: only if the name is written in the label exactly
    manufacturer = info["manufacturer_name"][0]
    if in_text(manufacturer, low):
        add(
            drug,
            text,
            "manufacturer",
            "Which company is named on this label as the manufacturer or labeler?",
            manufacturer,
            [m for m in all_manufacturers if not in_text(m, low)],
        )
    else:
        skipped.append((drug.generic_name, "manufacturer"))

    # NDC code: pick one of this product's codes that is written in the label
    ndcs = [ndc for ndc in info["product_ndc"] if in_text(ndc, low)]
    if ndcs:
        add(
            drug,
            text,
            "ndc",
            "Which of these product NDC codes is listed on this label?",
            ndcs[0],
            [n for n in all_ndcs if not in_text(n, low)],
        )
    else:
        skipped.append((drug.generic_name, "ndc"))

items = pd.DataFrame(rows)

#### Options and answers ####
rng = random.Random(SEED)
is_mc = items.wrong_pool.notna()

# Spread the correct letter evenly over A-D, so a model that always picks the
# same letter gains nothing
letters = [LETTERS[i % 4] for i in range(is_mc.sum())]
rng.shuffle(letters)
letter_iter = iter(letters)

options_col, answer_col, prompt_col = [], [], []
for item in items.itertuples():
    if item.wrong_pool is None:
        options = ["YES", "NO"]
        answer = item.answer_text
        option_text = ""
        instruction = YN_INSTRUCTION
    else:
        answer = next(letter_iter)
        options = rng.sample(sorted(item.wrong_pool), 3)
        options.insert(LETTERS.index(answer), item.answer_text)
        option_text = (
            "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, options, strict=False))
            + "\n"
        )
        instruction = MC_INSTRUCTION
    options_col.append(options)
    answer_col.append(answer)
    prompt_col.append(
        PROMPT.format(
            label=item.label_text,
            question=item.question,
            options=option_text,
            instruction=instruction,
        )
    )

items["options"] = options_col
items["answer"] = answer_col
items["prompt"] = prompt_col
items["answer_format"] = items.wrong_pool.map(
    lambda w: "yes_no" if w is None else "mc4"
)
items["chance"] = items.answer_format.map({"yes_no": 1 / 2, "mc4": 1 / 4})
items["level"] = "1_find"
items["condition"] = "with_label"
items["context_chars"] = items.label_text.str.len()
items["item_id"] = "L1-" + items.generic_name.str.replace(" ", "_") + "-" + items.qtype

items = items[
    [
        "item_id",
        "set_id",
        "generic_name",
        "level",
        "condition",
        "qtype",
        "answer_format",
        "question",
        "options",
        "answer",
        "answer_text",
        "chance",
        "context_chars",
        "prompt",
    ]
]

#### Save ####
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
items.to_parquet(OUT_FILE, index=False)

print(f"Saved {len(items)} level 1 questions to {OUT_FILE.name}")
print(items.qtype.value_counts().to_string())
print("\nCorrect answers:", items.answer.value_counts().to_dict())
print(f"\nSkipped {len(skipped)} questions (answer not in the label text):")
for name, qtype in skipped:
    print(f"  {name}: {qtype}")
