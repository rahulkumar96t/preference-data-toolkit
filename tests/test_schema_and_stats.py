from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from helpers import make_set

from prefkit.schema import Choice, Item, Judgment, PreferenceSet
from prefkit.stats import logistic_regression, proportion


def test_judgment_validation_and_signed_scale() -> None:
    assert Judgment("x", Choice.A, strength=3).signed == 3
    assert Judgment("x", Choice.B, strength=2).signed == -2
    assert Judgment("x", Choice.TIE, strength=0).signed == 0
    assert Judgment("x", Choice.B).signed == -1  # direction only
    with pytest.raises(ValueError):
        Judgment("x", Choice.A, strength=0)
    with pytest.raises(ValueError):
        Judgment("x", Choice.TIE, strength=1)
    with pytest.raises(ValueError):
        Judgment("x", Choice.A, strength=-1)
    with pytest.raises(ValueError):
        Judgment("x", Choice.A, shown_first=Choice.TIE)


def test_set_rejects_unknown_items() -> None:
    with pytest.raises(ValueError, match="unknown items"):
        PreferenceSet("bad", {}, [Judgment("missing", Choice.A)])


def test_label_counts_and_long_labels() -> None:
    pset = make_set([("i1", "r1", "a", None), ("i1", "r2", "b", None), ("i2", "r1", "tie", None)])
    item_ids, counts = pset.label_counts()
    assert item_ids == ["i1", "i2"]
    np.testing.assert_array_equal(counts, [[1, 0, 1], [0, 1, 0]])
    long = pset.long_labels()
    assert long.rater_ids == ["r1", "r2"]
    np.testing.assert_array_equal(long.item, [0, 0, 1])
    np.testing.assert_array_equal(long.label, [0, 2, 1])


def test_long_labels_need_rater_ids() -> None:
    item = Item("i", "p", "a", "b")
    pset = PreferenceSet("anon", {"i": item}, [Judgment("i", Choice.A)])
    assert not pset.has_rater_ids
    with pytest.raises(ValueError, match="rater ids"):
        pset.long_labels()


def test_jsonl_round_trip(tmp_path: Path) -> None:
    item = Item("i1", "p", "ra", "rb", source_a="m1", source_b="m2", split="train")
    pset = PreferenceSet(
        "x",
        {"i1": item},
        [
            Judgment("i1", Choice.A, "r1", strength=2, shown_first=Choice.B),
            Judgment("i1", Choice.TIE, "r2", strength=0),
        ],
    )
    path = tmp_path / "set.jsonl"
    pset.to_jsonl(path)
    back = PreferenceSet.from_jsonl(path)
    assert back.items == pset.items
    assert back.judgments == pset.judgments
    assert back.max_strength == 2


def test_from_rows_rejects_conflicting_item_text() -> None:
    row = {"item_id": "i", "prompt": "p", "response_a": "a", "response_b": "b", "choice": "a"}
    with pytest.raises(ValueError, match="different content"):
        PreferenceSet.from_rows([row, {**row, "response_b": "other"}], name="x")


def test_logistic_regression_recovers_coefficients() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=20_000)
    y = rng.random(20_000) < 1 / (1 + np.exp(-(0.3 + 1.2 * x)))
    fit = logistic_regression(np.column_stack([np.ones_like(x), x]), y)
    np.testing.assert_allclose(fit.coef, [0.3, 1.2], atol=0.06)
    assert fit.p_value[1] < 1e-100
    assert fit.se[1] == pytest.approx(0.02, abs=0.01)


def test_proportion_interval_and_test() -> None:
    p = proportion(7, 50, null=0.1)
    assert p.rate == pytest.approx(0.14)
    assert p.ci_low < 0.14 < p.ci_high
    assert proportion(50, 100).p_value == pytest.approx(1.0)
    assert np.isnan(proportion(0, 0).rate)
