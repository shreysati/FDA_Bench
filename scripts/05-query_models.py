"""
Purpose: Sends the benchmark questions to each model through OpenRouter and
    saves every response exactly as it came back, along with tokens, cost
    and time taken.
Author: Shrey Sati
Date: 3 December 2026
Contact: shrey.sati@mail.utoronto.ca
License: MIT
Pre-requisites: Run the item scripts (02 and 04) first. Put your OpenRouter
    key in a .env file in the repo folder: OPENROUTER_API_KEY=sk-or-...
Outputs: data/01-raw_data/responses/<run_name>.jsonl (one line per request)
Usage:
    uv run python scripts/05-query_models.py config/pilot.yaml
    uv run python scripts/05-query_models.py config/pilot.yaml --dry-run
Notes: Responses are saved as they arrive, so if the script stops it can be
    run again and it will only send what's missing (failed requests are
    retried). --dry-run makes up answers instead of calling the API, to test
    everything without spending money. No temperature or other settings are
    changed, so each model uses its provider's defaults.
"""

import argparse
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv
from openai import OpenAI

#### Setup ####
SEED = 853
REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "data" / "01-raw_data" / "responses"


def now():
    return datetime.now(UTC).isoformat(timespec="milliseconds")


def load_items(config, quiet=False):
    # Skip item files that haven't been built yet (e.g. level 4 before it's
    # been checked), so the other levels can still run
    files = [REPO / f for f in config["item_files"]]
    for f in files:
        if not f.exists() and not quiet:
            print(f"Skipping {f.name}: not built yet")
    items = pd.concat(
        [pd.read_parquet(f) for f in files if f.exists()], ignore_index=True
    )
    labels = config.get("labels")
    if labels:
        # Only the questions about these drugs (used for the cache check)
        items = items[items.generic_name.isin(labels)]
    n = config.get("sample_per_group")
    if n:
        # Same sample every time, spread across every level and condition
        items = items.groupby(["level", "condition"]).sample(n=n, random_state=SEED)
    # Keep questions about the same label next to each other. The label comes
    # first in each prompt, so providers that cache prompts only charge full
    # price for it the first time.
    items = items.sort_values(["set_id", "condition", "item_id"])
    return items.reset_index(drop=True)


def ask(client, model, item, run_idx, dry_run):
    """Send one question and return a record of what happened."""
    record = {
        "model": model["id"],
        "item_id": item["item_id"],
        "run_idx": run_idx,
        "started_at": now(),
    }
    start = time.perf_counter()
    try:
        if dry_run:
            fake = random.Random(f"{model['id']}{item['item_id']}{run_idx}")
            answer = fake.choice(list(item["options_letters"]))
            record |= {
                "response_text": answer,
                "finish_reason": "stop",
                "prompt_tokens": len(item["prompt"]) // 4,
                "completion_tokens": 1,
                "cost_usd": len(item["prompt"]) / 4 * 0.5e-6,
            }
        else:
            # Ask OpenRouter to include the cost in the response
            extra = {"usage": {"include": True}}
            if model.get("provider"):
                # Only use this one host for the model
                extra["provider"] = {
                    "order": [model["provider"]],
                    "allow_fallbacks": False,
                }
            content = item["prompt"]
            if model.get("cache") and "</label>\n" in content:
                # Same text, split in two so the label part can be cached.
                # OpenAI and Anthropic only cache a part that is marked.
                label_part, question_part = content.split("</label>\n", 1)
                content = [
                    {
                        "type": "text",
                        "text": label_part + "</label>\n",
                        "cache_control": {"type": "ephemeral"},
                    },
                    {"type": "text", "text": question_part},
                ]
                # Send questions about the same label to the same server
                extra["prompt_cache_key"] = item["set_id"]
            response = client.chat.completions.create(
                model=model["id"],
                messages=[{"role": "user", "content": content}],
                extra_body=extra,
            )
            usage = response.usage
            details = getattr(usage, "completion_tokens_details", None)
            cached = getattr(usage, "prompt_tokens_details", None)
            record |= {
                "response_text": response.choices[0].message.content,
                "finish_reason": response.choices[0].finish_reason,
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "reasoning_tokens": getattr(details, "reasoning_tokens", None),
                "cached_tokens": getattr(cached, "cached_tokens", None),
                "cache_write_tokens": getattr(cached, "cache_write_tokens", None),
                "cost_usd": getattr(usage, "cost", None),
                "served_by": getattr(response, "provider", None),
                "response_model": response.model,
                "response_id": response.id,
            }
        record["error"] = None
    except Exception as e:  # noqa: BLE001  any failure is saved and retried next time
        record |= {"response_text": None, "error": f"{type(e).__name__}: {e}"}
    record["latency_s"] = round(time.perf_counter() - start, 3)
    record["finished_at"] = now()
    return record


#### Run ####
parser = argparse.ArgumentParser()
parser.add_argument("config", type=Path)
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

with open(args.config, encoding="utf-8") as f:
    config = yaml.safe_load(f)
items = load_items(config)
items["options_letters"] = items.answer_format.map(
    {"yes_no": ("YES", "NO"), "mc4": tuple("ABCD"), "mc5": tuple("ABCDE")}
)

run_name = config["run_name"] + ("-dry" if args.dry_run else "")
OUT_DIR.mkdir(parents=True, exist_ok=True)
out_file = OUT_DIR / f"{run_name}.jsonl"

# Skip anything already answered successfully in an earlier attempt
done = set()
if out_file.exists():
    with open(out_file, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["error"] is None:
                done.add((r["model"], r["item_id"], r["run_idx"]))
# A model can have its own n_runs in the config (to save money on an
# expensive model). Each model finishes run 0 before starting run 1, so a
# stopped run still leaves complete runs to score.
tasks = [
    (model, item, run_idx)
    for model in config["models"]
    for run_idx in range(model.get("n_runs", config["n_runs"]))
    for item in items.to_dict("records")
    if (model["id"], item["item_id"], run_idx) not in done
]
print(f"{len(items)} questions x {len(config['models'])} models")
print(f"{len(tasks)} requests to send ({len(done)} already done) -> {out_file.name}")

client = None
if not args.dry_run:
    load_dotenv(REPO / ".env")
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("No OPENROUTER_API_KEY found. Add it to the .env file.")
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
        timeout=config["timeout_s"],
        max_retries=2,
    )

lock = threading.Lock()
progress = {"done": 0, "errors": 0}


def run_model(model, model_tasks, f):
    """Send one model's questions one at a time, in label order.

    Each model has its own queue and the five queues run at the same time.
    Going one at a time means the second question about a label only goes
    out after the first has finished, so the label is already cached.
    """
    for _, item, run_idx in model_tasks:
        record = ask(client, model, item, run_idx, args.dry_run)
        with lock:
            f.write(json.dumps(record) + "\n")
            f.flush()
            progress["done"] += 1
            if record["error"]:
                progress["errors"] += 1
                where = f"{record['model']} {record['item_id']}"
                print(f"  error: {where}: {record['error'][:120]}")
            if progress["done"] % 25 == 0 or progress["done"] == len(tasks):
                print(
                    f"  {progress['done']}/{len(tasks)} done, "
                    f"{progress['errors']} errors"
                )


with (
    open(out_file, "a", encoding="utf-8") as f,
    ThreadPoolExecutor(len(config["models"])) as pool,
):
    futures = [
        pool.submit(run_model, m, [t for t in tasks if t[0]["id"] == m["id"]], f)
        for m in config["models"]
    ]
    for future in as_completed(futures):
        future.result()  # shows the error if a queue crashed

#### Summary ####
responses = pd.read_json(out_file, lines=True)
ok = responses[responses.error.isna()].merge(
    items[["item_id", "condition"]], on="item_id"
)
summary = ok.groupby("model").agg(
    answered=("item_id", "size"),
    cost_usd=("cost_usd", "sum"),
    mean_latency_s=("latency_s", "mean"),
    mean_output_tokens=("completion_tokens", "mean"),
)
# Share of input tokens that came from the cache (0 means no caching)
if "cached_tokens" in ok:
    tokens = ok.groupby("model")[["cached_tokens", "prompt_tokens"]].sum()
    summary["cached_share"] = tokens.cached_tokens / tokens.prompt_tokens
if "cache_write_tokens" in ok:
    writes = ok.groupby("model")[["cache_write_tokens", "prompt_tokens"]].sum()
    summary["written_share"] = writes.cache_write_tokens / writes.prompt_tokens
print("\n" + summary.round(4).to_string())

# Estimate the cost of answering every question 3 times, from the average
# cost of a question with and without the label
all_items = load_items(config | {"sample_per_group": None, "labels": None}, quiet=True)
n_full = all_items.condition.value_counts()
per_question = ok.groupby(["model", "condition"]).cost_usd.mean().unstack()
estimate = (per_question * n_full).sum(axis=1) * 3
print("\nEstimated cost of the full run (all questions, 3 runs):")
print(estimate.round(2).to_string())
print(f"Total: ${estimate.sum():.2f}")

print("\nA few raw answers (should be a single letter or YES/NO):")
for model, group in ok.groupby("model"):
    print(f"  {model}: {list(group.response_text.head(4))}")
