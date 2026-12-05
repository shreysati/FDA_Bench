"""
Purpose: Scores every saved response and makes the results tables used on
    the website.
Author: Shrey Sati
Date: 3 December 2026
Contact: shrey.sati@mail.utoronto.ca
License: MIT
Pre-requisites: Run 05-query_models.py with the same config.
Outputs: data/02-analysis_data/scored_<run_name>.parquet (one row per
    response) and CSV tables in data/02-analysis_data/results/<run_name>/
Usage:
    uv run python scripts/06-score_responses.py config/full.yaml
Notes: A response is "strict" correct if it is exactly the right letter (or
    YES/NO) and nothing else, which is what the prompt asks for. The main
    score is lenient: it also accepts things like "B." or "**B**". A request
    that failed every time counts as wrong. Each question's score is the
    average over runs, so a question answered right 2 times out of 3 scores
    0.67. Questions about the same label aren't independent, so standard
    errors are clustered by label and 95% intervals come from resampling
    labels (2,000 times). For a perfect score the rule of three is used
    instead. Model-vs-model differences are tested on the same questions
    (a sign-flip test by label), with Holm's correction for the number of
    pairs. For level 4 (edited labels) it also counts how often each model
    gave the real value instead of the edited one, and for the hidden-drug
    control how much of the closed-book score is left once the drug's name
    is hidden.
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from fda_bench.scoring import compare_models, parse_answer, summarise

#### Setup ####
REPO = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = REPO / "data" / "02-analysis_data"
RESPONSES_DIR = REPO / "data" / "01-raw_data" / "responses"

parser = argparse.ArgumentParser()
parser.add_argument("config", type=Path)
args = parser.parse_args()
with open(args.config, encoding="utf-8") as f:
    config = yaml.safe_load(f)
run_name = config["run_name"]
out_dir = ANALYSIS_DIR / "results" / run_name
out_dir.mkdir(parents=True, exist_ok=True)

#### Load ####
# Skip item files that haven't been built yet (e.g. level 4)
item_files = [REPO / f for f in config["item_files"]]
for f in item_files:
    if not f.exists():
        print(f"Skipping {f.name}: not built yet")
items = pd.concat(
    [pd.read_parquet(f) for f in item_files if f.exists()], ignore_index=True
).drop(columns="prompt")
tiers = pd.read_csv(REPO / "data" / "drug_list.csv")
items = items.merge(tiers, on="generic_name", how="left")

responses = pd.read_json(RESPONSES_DIR / f"{run_name}.jsonl", lines=True)
# A failed request may have been retried later. Keep the successful copy if
# there is one, otherwise the last failure.
# Dry runs don't have every field
for col in ["cost_usd", "completion_tokens", "reasoning_tokens", "served_by"]:
    if col not in responses:
        responses[col] = None
responses["ok"] = responses.error.isna()
responses = responses.sort_values(["ok", "finished_at"]).drop_duplicates(
    ["model", "item_id", "run_idx"], keep="last"
)

#### Score ####
scored = responses.merge(items, on="item_id", how="inner")
parsed = [
    parse_answer(text, fmt)
    for text, fmt in zip(scored.response_text, scored.answer_format, strict=True)
]
scored["parsed"] = [p[0] for p in parsed]
scored["format_ok"] = [p[1] for p in parsed]
scored["correct"] = scored.parsed == scored.answer
scored["correct_strict"] = scored.correct & scored.format_ok
scored.to_parquet(ANALYSIS_DIR / f"scored_{run_name}.parquet", index=False)

# One row per model and question, averaged over runs
per_q = scored.groupby(["model", "item_id"], as_index=False).agg(
    score=("correct", "mean"),
    score_strict=("correct_strict", "mean"),
    all_runs=("correct", "all"),
    any_run=("correct", "any"),
    n_answers=("parsed", "nunique"),
    n_runs=("run_idx", "nunique"),
)
per_q = per_q.merge(items, on="item_id")
per_q["unstable"] = per_q.n_answers > 1  # gave different answers across runs

#### Tables ####
tables = {}

# 1. Accuracy by level and condition, with chance for comparison
by_level = summarise(per_q, ["model", "level", "condition"])
strict = per_q.groupby(["model", "level", "condition"]).score_strict.mean()
chance = per_q.groupby(["model", "level", "condition"]).chance.mean()
tables["by_level"] = by_level.merge(strict.rename("score_strict").reset_index()).merge(
    chance.rename("chance").reset_index()
)

# 2. Accuracy by question type
tables["by_qtype"] = summarise(per_q, ["model", "level", "condition", "qtype"])

# 3. Overall, all levels together
tables["overall"] = summarise(per_q, ["model", "condition"])

# 4. Common vs uncommon drugs
tables["by_tier"] = summarise(per_q, ["model", "condition", "tier"])

# 5. With label minus closed book, on the same questions. Closed-book items
# have the same id plus "-closed"; not-stated questions have no closed pair.
closed = per_q[per_q.condition == "closed_book"].copy()
closed["pair_id"] = closed.item_id.str.removesuffix("-closed")
pairs = per_q[per_q.condition == "with_label"].merge(
    closed[["model", "pair_id", "score"]],
    left_on=["model", "item_id"],
    right_on=["model", "pair_id"],
    suffixes=("_label", "_closed"),
)
pairs["gap"] = pairs.score_label - pairs.score_closed
gap = summarise(pairs, ["model", "level"], value="gap", difference=True)
means = pairs.groupby(["model", "level"])[["score_label", "score_closed"]].mean()
tables["gap"] = gap.merge(means.reset_index())

# 5b. Closed book minus hidden drug ("Drug X"), on the same questions. The
# hidden-drug score is what the question and options give away on their
# own, so the difference is a cautious measure of what the model remembers.
hidden = per_q[per_q.condition == "masked"].copy()
if len(hidden):
    hidden["pair_id"] = hidden.item_id.str.removesuffix("-masked")
    memory = closed.merge(
        hidden[["model", "pair_id", "score"]],
        on=["model", "pair_id"],
        suffixes=("_closed", "_hidden"),
    )
    memory["memory"] = memory.score_closed - memory.score_hidden
    means = memory.groupby(["model", "level"])[["score_closed", "score_hidden"]]
    tables["memory"] = summarise(
        memory, ["model", "level"], value="memory", difference=True
    ).merge(means.mean().reset_index())

    # Some models pick "Not stated" when they can't tell which drug it is,
    # which pulls their hidden-drug score below chance. So also give the
    # hidden-drug accuracy among answers that picked A-D, and closed book
    # minus that. (Only a point estimate: the questions a model chooses to
    # answer aren't a random sample.)
    answered = scored[(scored.condition == "masked") & scored.parsed.isin(list("ABCD"))]
    committed = (
        answered.groupby(["model", "level"])
        .agg(
            answered_share=("item_id", "size"),
            score_hidden_answered=("correct", "mean"),
        )
        .reset_index()
    )
    n_masked = scored[scored.condition == "masked"].groupby(["model", "level"]).size()
    committed["answered_share"] /= committed.set_index(["model", "level"]).index.map(
        n_masked
    )
    tables["memory"] = tables["memory"].merge(committed, on=["model", "level"])
    tables["memory"]["memory_answered"] = (
        tables["memory"].score_closed - tables["memory"].score_hidden_answered
    )

# 6. Every pair of models on the same questions: overall, and by level
tables["pairs"] = compare_models(per_q, ["condition"])
tables["pairs_by_level"] = compare_models(per_q, ["condition", "level"])

# 7. Consistency across runs
tables["consistency"] = (
    per_q.groupby(["model", "condition"])
    .agg(
        n_questions=("item_id", "size"),
        runs=("n_runs", "max"),
        right_every_run=("all_runs", "mean"),
        right_at_least_once=("any_run", "mean"),
        different_answers=("unstable", "mean"),
    )
    .reset_index()
)

# 8. "Not stated": does the model pick E when the label doesn't say, and how
# often does it pick E when the label does say?
mc5 = scored[(scored.answer_format == "mc5") & (scored.condition == "with_label")]
tables["not_stated"] = (
    mc5.assign(picked_e=mc5.parsed == "E", is_not_stated=mc5.qtype == "not_stated")
    .groupby(["model", "is_not_stated"])
    .picked_e.mean()
    .unstack()
    .rename(columns={True: "picked_e_when_not_stated", False: "picked_e_when_stated"})
    .reset_index()
)

# 8b. How often each model picks "Not stated" (E), and how often there was
# no usable answer, in every condition. A model that picks E whenever it
# isn't sure will score below chance when the drug is hidden.
mc5_all = scored[scored.answer_format == "mc5"]
tables["picked_e"] = (
    mc5_all.assign(picked_e=mc5_all.parsed == "E", no_answer=mc5_all.parsed.isna())
    .groupby(["model", "condition"])[["picked_e", "no_answer"]]
    .mean()
    .reset_index()
)

# 9. Cost, speed and how the models answered
cost = scored.groupby("model").agg(
    requests=("item_id", "size"),
    failed=("ok", lambda s: (~s).sum()),
    format_ok=("format_ok", "mean"),
    correct=("correct", "sum"),
    cost_usd=("cost_usd", "sum"),
    mean_latency_s=("latency_s", "mean"),
    mean_output_tokens=("completion_tokens", "mean"),
    mean_reasoning_tokens=("reasoning_tokens", "mean"),
    served_by=("served_by", lambda s: ", ".join(sorted(s.dropna().unique()))),
)
cost["cost_per_100_correct"] = cost.cost_usd / cost.correct * 100
tables["cost"] = cost.reset_index()

# 10. Level 4: on an edited label, did the model give the new value (it read
# the label) or the real one (it answered from memory)? Compared with the
# same question on the real label. Level 4a ("edited_label") warns that the
# label was modified; level 4b ("edited_plain") doesn't.
level4 = scored[scored.level == "4_edited"].copy()
if len(level4):
    level4["picked_real"] = level4.parsed == level4.real_answer
    keys = ["model", "condition", "item_id", "set_id", "source_item"]
    per_l4 = level4.groupby(keys, as_index=False).agg(
        followed_label=("correct", "mean"), real_value=("picked_real", "mean")
    )
    real_label = per_q[["model", "item_id", "score"]].rename(
        columns={"item_id": "source_item", "score": "real_label_score"}
    )
    per_l4 = per_l4.merge(real_label, on=["model", "source_item"], how="left")
    by = ["model", "condition"]
    follow = summarise(per_l4, by, value="followed_label")
    memory = summarise(per_l4, by, value="real_value")
    tables["level4"] = follow.merge(
        memory[[*by, "real_value", "ci_low", "ci_high"]],
        on=by,
        suffixes=("", "_real_value"),
    ).merge(per_l4.groupby(by).real_label_score.mean().reset_index(), on=by)
    tables["level4_by_qtype"] = (
        per_l4.merge(items[["item_id", "qtype"]], on="item_id")
        .groupby([*by, "qtype"])[["followed_label", "real_value"]]
        .mean()
        .reset_index()
    )
    # Warned (4a) minus not warned (4b), question by question
    l4_pairs = per_l4.assign(pair=per_l4.item_id.str.removesuffix("-plain"))
    wide4 = l4_pairs.pivot_table(
        index=["model", "pair", "set_id"], columns="condition", values="real_value"
    ).dropna()
    if {"edited_label", "edited_plain"} <= set(wide4.columns):
        wide4 = wide4.reset_index()
        wide4["warning_effect"] = wide4.edited_plain - wide4.edited_label
        tables["level4_warning"] = summarise(
            wide4, ["model"], value="warning_effect", difference=True
        )

for name, table in tables.items():
    table.round(4).to_csv(out_dir / f"{name}.csv", index=False)

#### Print a quick look ####
print(f"Scored {len(scored)} responses from {scored.model.nunique()} models")
print(f"Tables saved to {out_dir.relative_to(REPO)}\n")
wide = tables["by_level"].pivot_table(
    index="model", columns=["level", "condition"], values="score"
)
print(wide.round(2).to_string())
print("\nWith label minus closed book:")
print(tables["gap"][["model", "level", "gap", "se"]].round(3).to_string(index=False))
print("\nModel pairs that differ after Holm's correction:")
pairs = tables["pairs"]
clear = pairs[pairs.p_holm < 0.05] if len(pairs) else pairs  # none with one model
print(
    clear[["condition", "model_a", "model_b", "difference", "p_holm"]]
    .round(3)
    .to_string(index=False)
    if len(clear)
    else "  none"
)
print('\nShare of answers that were "Not stated" (E):')
wide_e = tables["picked_e"].pivot_table(
    index="model", columns="condition", values="picked_e"
)
print(wide_e.round(3).to_string())
if "memory" in tables:
    print("\nClosed book minus hidden drug (what the model remembers):")
    cols = [
        "model",
        "level",
        "score_closed",
        "score_hidden",
        "memory",
        "se",
        "answered_share",
        "score_hidden_answered",
        "memory_answered",
    ]
    print(tables["memory"][cols].round(3).to_string(index=False))
if "level4" in tables:
    print("\nLevel 4 (edited labels):")
    cols = ["model", "condition", "followed_label", "real_value", "real_label_score"]
    print(tables["level4"][cols].round(3).to_string(index=False))
if "level4_warning" in tables:
    print("\nGave the real value more often without the warning (4b minus 4a):")
    cols = ["model", "warning_effect", "se", "ci_low", "ci_high"]
    print(tables["level4_warning"][cols].round(3).to_string(index=False))
print("\nCost:")
print(tables["cost"][["model", "cost_usd", "failed", "format_ok"]].to_string())
