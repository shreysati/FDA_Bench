"""Tests for the scoring helpers."""

import numpy as np
import pandas as pd
import pytest

from fda_bench.scoring import (
    bootstrap_ci,
    clustered_se,
    holm,
    parse_answer,
    sign_flip_p,
    summarise,
)


@pytest.mark.parametrize(
    "text, fmt, expected",
    [
        ("B", "mc5", ("B", True)),
        (" E\n", "mc5", ("E", True)),
        ("YES", "yes_no", ("YES", True)),
        ("B.", "mc5", ("B", False)),
        ("**C**", "mc4", ("C", False)),
        ("The answer is D", "mc5", ("D", False)),
        ("Answer: A", "mc4", ("A", False)),
        ("yes", "yes_no", ("YES", False)),
        ("No, it does not.", "yes_no", ("NO", False)),
    ],
)
def test_parse_answer_reads_the_answer(text, fmt, expected):
    assert parse_answer(text, fmt) == expected


@pytest.mark.parametrize(
    "text, fmt",
    [
        (None, "mc5"),
        ("", "mc5"),
        ("A or B", "mc5"),  # two answers, can't tell which
        ("E", "mc4"),  # E isn't an option for four-option questions
        ("Maybe", "yes_no"),
    ],
)
def test_parse_answer_gives_none_when_unclear(text, fmt):
    assert parse_answer(text, fmt) == (None, False)


def test_clustered_se_matches_plain_se_when_each_label_has_one_question():
    y = np.array([1, 0, 1, 1, 0, 1, 0, 1], dtype=float)
    plain = y.std(ddof=1) / np.sqrt(len(y))
    assert clustered_se(y, np.arange(len(y))) == pytest.approx(plain)


def test_clustered_se_is_bigger_when_answers_go_together_by_label():
    # Within each label all answers are the same, so there's less information
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0], dtype=float)
    labels = np.repeat(np.arange(4), 4)
    plain = clustered_se(y, np.arange(len(y)))
    assert clustered_se(y, labels) > plain


def test_clustered_se_needs_two_labels():
    assert np.isnan(clustered_se([1, 0, 1], ["a", "a", "a"]))


def test_bootstrap_ci_contains_the_mean():
    y = np.array([1, 0, 1, 1, 0, 1, 1, 1, 0, 1], dtype=float)
    low, high = bootstrap_ci(y, np.arange(len(y)))
    assert low <= y.mean() <= high


def test_summarise_uses_rule_of_three_for_a_perfect_score():
    df = pd.DataFrame({"set_id": list("aabbccddee"), "score": 1.0, "group": "x"})
    row = summarise(df, ["group"]).iloc[0]
    assert row.score == 1
    assert row.ci_low == pytest.approx(1 - 3 / 10)
    assert row.ci_high == 1


def test_holm_matches_a_worked_example():
    # Sorted p-values 0.01, 0.03, 0.04 are multiplied by 3, 2 and 1,
    # and each adjusted value can't be smaller than the one before it
    adjusted = holm([0.04, 0.01, 0.03])
    assert adjusted == pytest.approx([0.06, 0.03, 0.06])


def test_sign_flip_p_is_one_when_models_tie():
    assert sign_flip_p([0, 0, 0, 0], ["a", "b", "c", "d"]) == 1


def test_sign_flip_p_cannot_be_small_with_two_labels():
    # One model better on both labels still happens 1 time in 2 by chance
    assert sign_flip_p([1, 1, 1, 1], ["a", "a", "b", "b"]) >= 0.45


def test_sign_flip_p_is_small_when_one_model_wins_on_many_labels():
    labels = np.repeat(np.arange(20), 3)
    assert sign_flip_p(np.ones(60), labels) < 0.01
