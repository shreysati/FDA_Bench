"""
Purpose: Turns the hand-labelled sheet into the level 2 and 3 questions.
    Each question is made twice: once with the label in the prompt, and once
    "closed book" with no label, to see what the model already knows.
Author: Shrey Sati
Date: 30 November 2026
Contact: shrey.sati@mail.utoronto.ca
License: MIT
Pre-requisites: Run 01-download_data.py, and fill in and check
    data/01-raw_data/hand_labels.csv
Outputs: data/02-analysis_data/level2_3_items.parquet
Notes: The sheet is checked first, and the script stops if anything is wrong
    (e.g. a quote that isn't in the label, or a value Excel has changed like
    8.30% or 7:00 PM). Every question has five options, and E is always
    "Not stated in this label". For "not stated" questions, E is correct.
"""

import random
import re
from pathlib import Path

import pandas as pd

from fda_bench.labels import load_label, render_label

#### Setup ####
SEED = 853
REPO = Path(__file__).resolve().parents[1]
RAW_DIR = REPO / "data" / "01-raw_data"
SHEET = RAW_DIR / "hand_labels.csv"
OUT_FILE = REPO / "data" / "02-analysis_data" / "level2_3_items.parquet"

LETTERS = ["A", "B", "C", "D", "E"]
NOT_STATED = "Not stated in this label"

# Same wording as level 1, so the levels only differ in the question itself
WITH_LABEL = """\
Below is the text of a US FDA drug label, followed by a question about it.
Answer using only the information in the label.

<label>
{label}
</label>

Question: {question}
{options}
Respond with only the letter of the correct option (A, B, C, D or E). \
Do not include any other text."""

# Closed book: same question and options, but no label. The drug is named so
# the model knows which label the question is about.
CLOSED_BOOK = """The following question is about the US FDA drug label for \
{product}. You have not been given the label. Answer from what you know.

Question: {question}
{options}
Respond with only the letter of the correct option (A, B, C, D or E). \
Do not include any other text."""

# Signs that Excel has reformatted a cell
EXCEL_PATTERNS = [r"\d\.\d0%$", r"\d:\d\d [AP]M$", r"^\d{4}-\d\d-\d\d"]


def norm(text):
    return re.sub(r"\s+", " ", text).strip().lower()


#### Load ####
sheet = pd.read_csv(SHEET, encoding="utf-8-sig", dtype=str).fillna("")
manifest = pd.read_csv(RAW_DIR / "manifest.csv").set_index("set_id")
sheet = sheet[sheet.skip_reason == ""].reset_index(drop=True)

label_text = {}
for set_id in sheet.set_id.unique():
    label_text[set_id] = render_label(load_label(RAW_DIR / "labels" / f"{set_id}.json"))

#### Check the sheet ####
problems = []
for row in sheet.itertuples():
    is_ns = row.answer == "NOT STATED"
    wrong = [row.wrong_1, row.wrong_2, row.wrong_3] + ([row.wrong_4] if is_ns else [])
    options = ([] if is_ns else [row.answer]) + wrong

    if row.checked.strip().lower() != "yes":
        problems.append(f"{row.item_id}: not marked as checked")
    if not row.question:
        problems.append(f"{row.item_id}: no question")
    if any(o == "" for o in options):
        problems.append(f"{row.item_id}: a wrong option is missing")
    if len({norm(o) for o in options}) != len(options):
        problems.append(f"{row.item_id}: two options are the same")
    if not is_ns and row.wrong_4:
        problems.append(f"{row.item_id}: wrong_4 should be empty")
    for option in options:
        if any(re.search(p, option) for p in EXCEL_PATTERNS):
            problems.append(f"{row.item_id}: looks changed by Excel: {option!r}")
    # The quote must really be in the label (parts are separated by " ... ")
    if not is_ns:
        if not row.evidence:
            problems.append(f"{row.item_id}: no evidence quote")
        for part in row.evidence.split(" ... "):
            if norm(part) not in norm(label_text[row.set_id]):
                problems.append(
                    f"{row.item_id}: evidence not found in label: {part[:50]!r}"
                )

if problems:
    print("Fix these in hand_labels.csv first:")
    for p in problems:
        print("  " + p)
    raise SystemExit(1)

#### Build questions ####
rng = random.Random(SEED)

# Spread the correct letter evenly over A-D for the normal questions
n_normal = (sheet.answer != "NOT STATED").sum()
letters = [LETTERS[i % 4] for i in range(n_normal)]
rng.shuffle(letters)
letter_iter = iter(letters)

rows = []
for row in sheet.itertuples():
    is_ns = row.answer == "NOT STATED"
    if is_ns:
        options = [row.wrong_1, row.wrong_2, row.wrong_3, row.wrong_4]
        rng.shuffle(options)
        answer = "E"
        answer_text = NOT_STATED
    else:
        options = [row.wrong_1, row.wrong_2, row.wrong_3]
        rng.shuffle(options)
        answer = next(letter_iter)
        options.insert(LETTERS.index(answer), row.answer)
        answer_text = row.answer
    options.append(NOT_STATED)
    option_text = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, options, strict=True))

    info = manifest.loc[row.set_id]
    product = f"{info.brand_name} ({row.generic_name}), labeled by {info.manufacturer}"
    base = {
        "set_id": row.set_id,
        "generic_name": row.generic_name,
        "level": row.level,
        "qtype": row.qtype,
        "answer_format": "mc5",
        "question": row.question,
        "options": options,
        "answer": answer,
        "answer_text": answer_text,
        "chance": 1 / 5,
    }

    # With the label
    rows.append(
        base
        | {
            "item_id": row.item_id,
            "condition": "with_label",
            "context_chars": len(label_text[row.set_id]),
            "prompt": WITH_LABEL.format(
                label=label_text[row.set_id],
                question=row.question,
                options=option_text,
            ),
        }
    )

    # Closed book (skipped for "not stated" questions, since they are only
    # about what the label leaves out)
    if not is_ns:
        rows.append(
            base
            | {
                "item_id": row.item_id + "-closed",
                "condition": "closed_book",
                "context_chars": 0,
                "prompt": CLOSED_BOOK.format(
                    product=product, question=row.question, options=option_text
                ),
            }
        )

items = pd.DataFrame(rows)[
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

print(f"Saved {len(items)} questions to {OUT_FILE.name}")
print(items.groupby(["level", "condition"]).size().to_string())
print("\nCorrect answers:", items.answer.value_counts().sort_index().to_dict())

# A model could guess by picking the longest option, so check how often the
# correct answer is the longest one (25% would be what chance gives)
with_label = items[(items.condition == "with_label") & (items.answer != "E")]
longest = with_label.apply(
    lambda r: max(r.options[:4], key=len) == r.answer_text, axis=1
).mean()
print(f"Correct answer is the longest option in {longest:.0%} of questions")
