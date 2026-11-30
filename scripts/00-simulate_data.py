"""
Purpose: Simulates the drug labels, benchmark questions and model responses,
    so the rest of the pipeline can be built before using real data.
Author: Shrey Sati
Date: 28 November 2026
Contact: shrey.sati@mail.utoronto.ca
License: MIT
Pre-requisites: None
Outputs: labels.parquet, items.parquet and responses.parquet in
    data/00-simulated_data/
"""

import uuid
from pathlib import Path

import numpy as np
import pandas as pd

#### Setup ####
SEED = 853
rng = np.random.default_rng(SEED)

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "data" / "00-simulated_data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_LABELS = 30  # 15 common drugs, 15 uncommon
N_HAND = 20  # labels I answer questions for by hand (levels 2 and 3)
N_EDITED = 10  # labels I make an edited copy of (level 4)
N_RUNS = 3  # times each model answers each question

# Options for each answer format. In mc5 questions, E is always
# "Not stated in this label".
OPTIONS = {
    "yes_no": ["YES", "NO"],
    "mc4": ["A", "B", "C", "D"],
    "mc5": ["A", "B", "C", "D", "E"],
}


def inv_logit(x):
    return 1 / (1 + np.exp(-x))


def sim_uuid():
    # Uses the seeded generator so the ids are the same every run
    return str(uuid.UUID(bytes=rng.bytes(16), version=4))


#### Simulate labels ####
# Common drugs get slightly longer labels and are a bit more likely to have
# a boxed warning. Label length is skewed: most are short, a few are long.
tiers = np.repeat(["common", "uncommon"], N_LABELS // 2)
routes = ["ORAL", "INTRAVENOUS", "SUBCUTANEOUS", "TOPICAL", "RESPIRATORY (INHALATION)"]
manufacturers = [f"Simulated Pharma {c}" for c in "ABCDEFGHIJ"]
classes = [f"Simulated Class {i}" for i in range(1, 13)]

label_tokens = np.where(
    tiers == "common",
    rng.lognormal(mean=np.log(14_000), sigma=0.5, size=N_LABELS),
    rng.lognormal(mean=np.log(10_000), sigma=0.5, size=N_LABELS),
).round()

labels = pd.DataFrame(
    {
        "set_id": [sim_uuid() for _ in range(N_LABELS)],
        "generic_name": [f"simdrug_{i:02d}" for i in range(1, N_LABELS + 1)],
        "tier": tiers,
        "has_boxed_warning": rng.random(N_LABELS)
        < np.where(tiers == "common", 0.45, 0.30),
        "route": rng.choice(routes, size=N_LABELS, p=[0.6, 0.15, 0.1, 0.1, 0.05]),
        "pharm_class": rng.choice(classes, size=N_LABELS),
        "manufacturer": rng.choice(manufacturers, size=N_LABELS),
        "label_tokens": label_tokens.astype(int),
    }
)

#### Simulate questions (items) ####
# The benchmark has 4 levels, from easiest to hardest:
#   Level 1 (find): basic facts, answers come from FDA's structured data
#   Level 2 (read): specific values I look up by hand
#   Level 3 (reason): combine sections, read tables, or spot that the
#       answer isn't in the label
#   Level 4 (edited): a level 2 question on a label where I changed the fact
# Levels 2 and 3 are also asked with no label at all ("closed_book"), to see
# what the model already knows.
LEVEL_QTYPES = {
    "1_find": {
        "boxed_warning": "yes_no",
        "route": "mc4",
        "pharm_class": "mc4",
        "manufacturer": "mc4",
        "ndc": "mc4",
    },
    "2_read": {
        "max_daily_dose": "mc5",
        "renal_adjustment": "mc5",
        "storage_temp": "mc5",
    },
    "3_reason": {
        "dose_for_renal_patient": "mc5",  # dosing section + kidney section
        "dose_table_value": "mc5",  # value from a dosing table
        "not_stated": "mc5",  # correct answer is E
    },
}

hand_labels = labels.sample(n=N_HAND, random_state=SEED)
edited_labels = hand_labels.sample(n=N_EDITED, random_state=SEED)

rows = []
for lab in labels.itertuples():
    for qtype, fmt in LEVEL_QTYPES["1_find"].items():
        # Drop about 10% of manufacturer questions, since with real labels
        # the manufacturer name isn't always in the text
        if qtype == "manufacturer" and rng.random() < 0.1:
            continue
        rows.append((lab.set_id, "1_find", "with_label", qtype, fmt, lab.label_tokens))

for lab in hand_labels.itertuples():
    for level in ["2_read", "3_reason"]:
        for qtype, fmt in LEVEL_QTYPES[level].items():
            rows.append((lab.set_id, level, "with_label", qtype, fmt, lab.label_tokens))
            # "Not stated" only makes sense when there is a label to check
            if qtype != "not_stated":
                rows.append((lab.set_id, level, "closed_book", qtype, fmt, 0))

for lab in edited_labels.itertuples():
    qtype = rng.choice(list(LEVEL_QTYPES["2_read"]))
    rows.append((lab.set_id, "4_edited", "with_label", qtype, "mc5", lab.label_tokens))

items = pd.DataFrame(
    rows,
    columns=[
        "set_id",
        "level",
        "condition",
        "qtype",
        "answer_format",
        "context_tokens",
    ],
)
items.insert(0, "item_id", [f"item_{i:04d}" for i in range(len(items))])

# Correct answers.
# Yes/no: random. Multiple choice: spread evenly over A-D. E ("Not stated")
# is only correct for not_stated questions.
items["answer"] = ""
is_yn = items.answer_format == "yes_no"
is_ns = items.qtype == "not_stated"
items.loc[is_yn, "answer"] = rng.choice(["YES", "NO"], size=is_yn.sum())
items.loc[is_ns, "answer"] = "E"
is_abcd = ~is_yn & ~is_ns
items.loc[is_abcd, "answer"] = rng.permutation(np.resize(OPTIONS["mc4"], is_abcd.sum()))

# Accuracy from guessing
items["chance"] = 1 / items.answer_format.map(lambda f: len(OPTIONS[f]))

# Some questions are just harder than others, for every model
items["difficulty"] = rng.normal(0, 0.8, size=len(items)).round(3)
items = items.merge(labels[["set_id", "tier"]], on="set_id")

#### Simulate models ####
# ability: how good the model is overall
# memory_reliance: how much it answers from what it already knows instead
#   of reading the label
# format_ok: chance it replies with just the answer and nothing else
# error_rate: chance the request fails or times out
models = pd.DataFrame(
    {
        "model": ["sim/frontier-a", "sim/frontier-b", "sim/small-c", "sim/local-d"],
        "provider": ["provider_1", "provider_2", "provider_1", "local"],
        "ability": [2.6, 2.2, 1.0, 0.2],
        "memory_reliance": [0.3, 0.6, 1.2, 0.8],
        "format_ok": [0.98, 0.95, 0.85, 0.70],
        "error_rate": [0.005, 0.01, 0.01, 0.04],
        "usd_per_mtok": [3.0, 1.25, 0.15, 0.0],
    }
)

# Level 1 should be close to 100% for good models. Each level after is harder.
LEVEL_EFFECT = {"1_find": 2.0, "2_read": 0.5, "3_reason": -0.8, "4_edited": 0.5}

#### Simulate responses ####
# One row for every model x question x run
grid = (
    models.merge(items, how="cross")
    .merge(pd.DataFrame({"run_idx": range(N_RUNS)}), how="cross")
    .reset_index(drop=True)
)
n = len(grid)
common = (grid.tier == "common").to_numpy()
closed = (grid.condition == "closed_book").to_numpy()
edited = (grid.level == "4_edited").to_numpy()
not_stated = (grid.qtype == "not_stated").to_numpy()
mem = grid.memory_reliance.to_numpy()

# How likely the model is to know the answer (log-odds). Longer labels make
# it harder to find the answer.
eta = (
    grid.ability.to_numpy()
    + grid.level.map(LEVEL_EFFECT).to_numpy()
    - grid.difficulty.to_numpy()
    - 0.4 * np.log1p(grid.context_tokens.to_numpy() / 10_000)
)

# Without the label it's much harder. Relying on memory helps for common
# drugs but hurts for uncommon ones.
eta += np.where(closed, -1.5 + np.where(common, 1.5 * mem, -1.0 * mem), 0)

# With an edited label, relying on memory hurts, because the model gives the
# real value instead of the edited one. Worse for common drugs.
eta -= np.where(edited, mem * np.where(common, 2.0, 1.0), 0)

# When the answer isn't in the label, models that rely on memory tend to
# make one up instead of picking "Not stated"
eta -= np.where(not_stated, 1.5 * mem, 0)

# If the model doesn't know, it can still guess right
chance = grid.chance.to_numpy()
p_correct = chance + (1 - chance) * inv_logit(eta)
correct = rng.random(n) < p_correct

# If wrong, pick one of the other options at random
answer = grid.answer.to_numpy()
wrong = np.array(
    [
        rng.choice([o for o in OPTIONS[f] if o != a])
        for a, f in zip(answer, grid.answer_format)
    ]
)
given = np.where(correct, answer, wrong)

# Some replies add extra words, e.g. "The answer is B." instead of "B"
clean = rng.random(n) < grid.format_ok.to_numpy()
response_text = np.where(
    clean, given, np.char.add(np.char.add("The answer is ", given), ".")
)

# Some requests fail and return nothing
errored = rng.random(n) < grid.error_rate.to_numpy()
response_text = np.where(errored, None, response_text)

# Tokens, cost and time taken. The prompt is the label plus about 150 tokens
# of instructions, and longer prompts take longer.
prompt_tokens = grid.context_tokens.to_numpy() + 150
completion_tokens = np.where(clean, 1, 5)
latency = rng.lognormal(np.log(0.8 + prompt_tokens / 20_000), 0.4)

responses = pd.DataFrame(
    {
        "model": grid.model,
        "provider": grid.provider,
        "item_id": grid.item_id,
        "run_idx": grid.run_idx,
        "response_text": response_text,
        "error": np.where(errored, "Timeout: no response within 300 s", None),
        "prompt_tokens": np.where(errored, np.nan, prompt_tokens),
        "completion_tokens": np.where(errored, np.nan, completion_tokens),
        "cost_usd": np.where(
            errored,
            np.nan,
            (prompt_tokens + completion_tokens) * grid.usd_per_mtok.to_numpy() / 1e6,
        ),
        "latency_s": np.where(errored, 300.0, latency.round(3)),
    }
)

#### Save ####
labels.to_parquet(OUT_DIR / "labels.parquet", index=False)
items.drop(columns=["tier"]).to_parquet(OUT_DIR / "items.parquet", index=False)
responses.to_parquet(OUT_DIR / "responses.parquet", index=False)

print(f"labels:    {len(labels):>6,} rows")
print(f"items:     {len(items):>6,} rows")
print(items.groupby(["level", "condition"]).size().to_string())
print(f"responses: {len(responses):>6,} rows  ({responses.error.notna().sum()} errors)")
