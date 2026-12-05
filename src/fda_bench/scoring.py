"""Helpers for scoring model answers: reading the answer out of a response,
uncertainty that allows for questions sharing a label, and comparing models."""

import re
from itertools import combinations

import numpy as np
import pandas as pd

VALID = {
    "yes_no": ("YES", "NO"),
    "mc4": ("A", "B", "C", "D"),
    "mc5": ("A", "B", "C", "D", "E"),
}


def parse_answer(text, answer_format):
    """Read the answer out of a response.

    Returns (answer, strict). strict is True when the response is exactly the
    answer and nothing else, as the prompt asked. answer is None if no single
    answer can be found.
    """
    if not isinstance(text, str):
        return None, False
    valid = VALID[answer_format]
    if text.strip() in valid:
        return text.strip(), True

    # Lenient: strip markdown and punctuation, e.g. "**B**", "B.", "(B)"
    cleaned = re.sub(r"[*_`#()\[\].:,!\"']", " ", text).strip().upper()
    if cleaned in valid:
        return cleaned, False
    # e.g. "The answer is B" or "Answer: B"
    said = re.search(r"\bANSWER(?: IS)?\s+(YES|NO|[A-E])\b", cleaned)
    if said and said.group(1) in valid:
        return said.group(1), False
    # Otherwise only accept it if exactly one valid answer appears
    if answer_format == "yes_no":
        found = set(re.findall(r"\b(YES|NO)\b", cleaned))
    else:
        found = set(re.findall(r"\b([A-E])\b", text.upper())) & set(valid)
    if len(found) == 1:
        return found.pop(), False
    return None, False


def clustered_se(y, clusters):
    """Standard error of the mean of y, allowing for questions about the same
    label being related (cluster-robust, by label)."""
    y = np.asarray(y, dtype=float)
    clusters = np.asarray(clusters)
    n = len(y)
    groups = pd.unique(clusters)
    if n < 2 or len(groups) < 2:
        return np.nan
    resid = pd.Series(y - y.mean()).groupby(clusters).sum()
    c = len(groups)
    return float(np.sqrt(c / (c - 1) * (resid**2).sum()) / n)


def bootstrap_ci(y, clusters, seed=853, n_boot=2000):
    """95% interval for the mean of y, resampling whole labels with
    replacement (so questions about the same label stay together)."""
    y = pd.Series(np.asarray(y, dtype=float))
    by_label = y.groupby(np.asarray(clusters)).agg(["sum", "size"])
    if len(by_label) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(by_label), size=(n_boot, len(by_label)))
    sums = by_label["sum"].to_numpy()[picks].sum(axis=1)
    sizes = by_label["size"].to_numpy()[picks].sum(axis=1)
    low, high = np.percentile(sums / sizes, [2.5, 97.5])
    return float(low), float(high)


def summarise(df, by, value="score", seed=853, difference=False):
    """Mean of value for each group in by, with a clustered standard error
    and a 95% interval. df has one row per question (runs averaged).

    The interval comes from resampling labels. When every question was
    right (or every one wrong) that interval is just 100% to 100%, which
    overstates how sure we are, so the rule of three is used instead: with
    n questions and no misses, the true rate is above 1 - 3/n (95%). Set
    difference=True when value is a difference between two scores (the rule
    of three doesn't apply then).
    """
    columns = [*by, "n_questions", "n_labels", value, "se", "ci_low", "ci_high"]
    rows = []
    for keys, g in df.groupby(by):
        keys = keys if isinstance(keys, tuple) else (keys,)
        n = len(g)
        mean = g[value].mean()
        se = clustered_se(g[value], g["set_id"])
        low, high = bootstrap_ci(g[value], g["set_id"], seed=seed)
        if not difference and mean == 1:
            low, high = 1 - 3 / n, 1.0
        elif not difference and mean == 0:
            low, high = 0.0, 3 / n
        rows.append(
            dict(zip(by, keys, strict=True))
            | {
                "n_questions": n,
                "n_labels": g["set_id"].nunique(),
                value: mean,
                "se": se,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def holm(pvalues):
    """Holm's correction for running several tests at once. Returns adjusted
    p-values in the same order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def sign_flip_p(d, clusters, seed=853, n_flips=10000):
    """Two-sided p-value for "the average difference is zero".

    If two models were equally good, which one did better on each label
    would be a coin flip, so the sign of each label's total difference is
    flipped at random many times and compared with what was seen.
    """
    totals = pd.Series(np.asarray(d, dtype=float)).groupby(np.asarray(clusters)).sum()
    totals = totals.to_numpy()
    observed = abs(totals.sum())
    if observed == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1, 1], size=(n_flips, len(totals)))
    flipped = np.abs(signs @ totals)
    return float((1 + (flipped >= observed - 1e-12).sum()) / (n_flips + 1))


def compare_models(per_q, family, seed=853):
    """Every pair of models on the same questions.

    For each pair, the difference in score is worked out question by
    question, then given a clustered standard error, a label-resampled 95%
    interval and a sign-flip p-value. p-values are Holm-corrected within
    each family (e.g. within each condition).
    """
    rows = []
    for keys, g in per_q.groupby(family):
        keys = keys if isinstance(keys, tuple) else (keys,)
        wide = g.pivot_table(
            index=["item_id", "set_id"], columns="model", values="score"
        )
        wide = wide.dropna().reset_index()
        models = [c for c in wide.columns if c not in ("item_id", "set_id")]
        family_rows = []
        for a, b in combinations(sorted(models), 2):
            d = wide[a] - wide[b]
            low, high = bootstrap_ci(d, wide.set_id, seed=seed)
            family_rows.append(
                dict(zip(family, keys, strict=True))
                | {
                    "model_a": a,
                    "model_b": b,
                    "n_questions": len(d),
                    "difference": d.mean(),
                    "se": clustered_se(d, wide.set_id),
                    "ci_low": low,
                    "ci_high": high,
                    "p": sign_flip_p(d, wide.set_id, seed=seed),
                }
            )
        adjusted = holm([r["p"] for r in family_rows])
        for r, adj in zip(family_rows, adjusted, strict=True):
            r["p_holm"] = adj
        rows += family_rows
    return pd.DataFrame(rows)
