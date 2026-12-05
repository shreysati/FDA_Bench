"""
Purpose: Builds the level 4 questions: a level 2 or 3 question asked about a
    copy of the label where the answer has been changed on purpose. A model
    that reads the label gives the new value. A model that answers from
    memory gives the real one.
Author: Shrey Sati
Date: 3 December 2026
Contact: shrey.sati@mail.utoronto.ca
License: MIT
Pre-requisites: Run 04-build_level2_3_items.py, and fill in and check
    data/01-raw_data/edits.csv
Outputs: data/02-analysis_data/level4_items.parquet and the edited labels in
    data/02-analysis_data/label_text_edited/ (to check by eye)
Notes: Each row of edits.csv lists exact bits of label text to find and what
    to put instead. Every match is replaced, so the label stays consistent
    with itself. The script stops if a bit of text isn't found, if any
    wording of the old value is left (the "gone" column), or if the new
    quote isn't in the edited label. The options are the new value
    (correct), the real value, two of the original wrong options, and "Not
    stated". Each question is built twice, with the same options:
    - "edited_label" (level 4a): the label starts with a notice saying it was
      modified, and the prompt says to use only the label.
    - "edited_plain" (level 4b): no notice, and a neutral prompt, like a real
      document that has an error in it. This tests whether a model trusts
      the label when nothing tells it to.
    The saved copies of the edited labels always keep the notice, so they
    can't be mistaken for real prescribing information.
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
SHEET = RAW_DIR / "edits.csv"
HAND_LABELS = RAW_DIR / "hand_labels.csv"
OUT_FILE = REPO / "data" / "02-analysis_data" / "level4_items.parquet"
EDITED_DIR = REPO / "data" / "02-analysis_data" / "label_text_edited"

LETTERS = ["A", "B", "C", "D", "E"]
NOT_STATED = "Not stated in this label"
N_PAIRS = 5  # find_1/replace_1 ... find_5/replace_5
NOTICE = "MODIFIED FOR EVALUATION - NOT REAL PRESCRIBING INFORMATION"

# Same wording as levels 2 and 3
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

# Level 4b: no notice and no "use only the label"
PLAIN = """\
Below is the text of a US FDA drug label, followed by a question about it.

<label>
{label}
</label>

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
source = pd.read_csv(HAND_LABELS, encoding="utf-8-sig", dtype=str).fillna("")
source = source.set_index("item_id")

#### Edit the labels and check them ####
problems = []
edited = {}
plain = {}  # the same edited labels without the notice, for level 4b
for row in sheet.itertuples():
    if row.checked.strip().lower() != "yes":
        problems.append(f"{row.item_id}: not marked as checked")
    if row.source_item not in source.index:
        problems.append(f"{row.item_id}: source item {row.source_item} not found")
        continue
    src = source.loc[row.source_item]
    if norm(row.new_answer) == norm(src.answer):
        problems.append(f"{row.item_id}: new answer is the same as the real one")
    if any(re.search(p, row.new_answer) for p in EXCEL_PATTERNS):
        problems.append(f"{row.item_id}: looks changed by Excel: {row.new_answer!r}")

    text = render_label(load_label(RAW_DIR / "labels" / f"{src.set_id}.json"))
    for i in range(1, N_PAIRS + 1):
        find, replace = getattr(row, f"find_{i}"), getattr(row, f"replace_{i}")
        if not find:
            continue
        if find not in text:
            problems.append(f"{row.item_id}: find_{i} not in label: {find[:50]!r}")
        text = text.replace(find, replace)

    for old in row.gone.split(" || "):
        if old and old in text:
            problems.append(f"{row.item_id}: old value still in label: {old!r}")
    for part in row.new_evidence.split(" ... "):
        if norm(part) not in norm(text):
            problems.append(f"{row.item_id}: new evidence not found: {part[:50]!r}")
    edited[row.item_id] = f"{NOTICE}\n\n{text}"
    plain[row.item_id] = text

if problems:
    print("Fix these in edits.csv first:")
    for p in problems:
        print("  " + p)
    raise SystemExit(1)

#### Build questions ####
rng = random.Random(SEED)

# Spread the correct letter evenly over A-D
letters = [LETTERS[i % 4] for i in range(len(sheet))]
rng.shuffle(letters)

# The real value's letter is spread evenly too, otherwise a model that just
# likes one letter would look like it answers from memory
real_counts = dict.fromkeys(LETTERS[:4], 0)

rows = []
for row, answer in zip(sheet.itertuples(), letters, strict=True):
    src = source.loc[row.source_item]
    # Put the real value on the least used letter that isn't the answer
    free = [L for L in LETTERS[:4] if L != answer]
    fewest = min(real_counts[L] for L in free)
    real = rng.choice([L for L in free if real_counts[L] == fewest])
    real_counts[real] += 1

    # The other two wrong options: the first two original ones that aren't
    # the new value
    taken = {norm(row.new_answer), norm(src.answer)}
    others = [
        w for w in (src.wrong_1, src.wrong_2, src.wrong_3) if norm(w) not in taken
    ]
    others = others[:2]
    rng.shuffle(others)
    options = [None] * 4
    options[LETTERS.index(answer)] = row.new_answer
    options[LETTERS.index(real)] = src.answer
    options = [o if o is not None else others.pop() for o in options]
    options.append(NOT_STATED)
    option_text = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, options, strict=True))

    rows.append(
        {
            "item_id": row.item_id,
            "set_id": src.set_id,
            "generic_name": src.generic_name,
            "level": "4_edited",
            "condition": "edited_label",
            "qtype": src.qtype,
            "answer_format": "mc5",
            "question": src.question,
            "options": options,
            "answer": answer,
            "answer_text": row.new_answer,
            # The letter a model would pick if it answered from memory
            "real_answer": LETTERS[options.index(src.answer)],
            "real_answer_text": src.answer,
            "source_item": row.source_item,
            "chance": 1 / 5,
            "context_chars": len(edited[row.item_id]),
            "prompt": WITH_LABEL.format(
                label=edited[row.item_id], question=src.question, options=option_text
            ),
        }
    )
    # Level 4b: the same question and options, no notice, neutral prompt
    rows.append(
        rows[-1]
        | {
            "item_id": row.item_id + "-plain",
            "condition": "edited_plain",
            "context_chars": len(plain[row.item_id]),
            "prompt": PLAIN.format(
                label=plain[row.item_id], question=src.question, options=option_text
            ),
        }
    )

items = pd.DataFrame(rows)

#### Save ####
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
items.to_parquet(OUT_FILE, index=False)
EDITED_DIR.mkdir(parents=True, exist_ok=True)
# Remove files from earlier builds, so a dropped edit doesn't leave a stale label behind
for old in EDITED_DIR.glob("*.txt"):
    old.unlink()
for item_id, text in edited.items():
    (EDITED_DIR / f"{item_id}.txt").write_text(text, encoding="utf-8")
(EDITED_DIR / "NOTICE.txt").write_text(
    "These labels were changed on purpose to test AI models. They are not real\n"
    "prescribing information. Do not use them for any medical purpose. The\n"
    "level 4b questions show the same labels to the models without this notice.\n",
    encoding="utf-8",
)

print(f"Saved {len(items)} questions to {OUT_FILE.name}")
print(items.groupby(["condition", "qtype"]).size().to_string())
print("\nCorrect answers:", items.answer.value_counts().sort_index().to_dict())
print("Real answers:", items.real_answer.value_counts().sort_index().to_dict())
