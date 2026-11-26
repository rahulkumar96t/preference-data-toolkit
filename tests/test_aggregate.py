from __future__ import annotations

import numpy as np
import pytest
from helpers import make_set

from prefkit.aggregate import accuracy, agreement_between, dawid_skene, majority_vote
from prefkit.schema import LABEL_INDEX, Choice
from prefkit.synthetic import SynthData


def test_majority_vote_plurality_and_contested_items() -> None:
    pset = make_set(
        [
            ("i1", "r1", "a", None),
            ("i1", "r2", "a", None),
            ("i1", "r3", "b", None),
            ("i2", "r1", "a", None),
            ("i2", "r2", "b", None),
            ("i3", "r1", "tie", None),
            ("i3", "r2", "tie", None),
            ("i3", "r3", "b", None),
        ]
    )
    votes = majority_vote(pset)
    assert votes.labels == {"i1": Choice.A, "i2": Choice.TIE, "i3": Choice.TIE}
    assert votes.agreement["i1"] == pytest.approx(2 / 3)
    assert votes.agreement["i2"] == 0.0  # nobody said tie on the contested item
    assert votes.n_raters == {"i1": 3, "i2": 2, "i3": 3}


def test_dawid_skene_beats_majority_on_planted_noise(synth: SynthData) -> None:
    mv = accuracy(majority_vote(synth.pset).labels, synth.truth)
    result = dawid_skene(synth.pset)
    ds = accuracy(result.labels(), synth.truth)
    assert result.converged
    assert ds > mv + 0.05
    np.testing.assert_allclose(result.posteriors.sum(axis=1), 1.0)


def test_dawid_skene_learns_flipped_raters(synth: SynthData) -> None:
    result = dawid_skene(synth.pset)
    a, b = LABEL_INDEX[Choice.A], LABEL_INDEX[Choice.B]
    acc = result.rater_accuracy()
    for i, rater in enumerate(result.rater_ids):
        kind = synth.rater_kind[rater]
        if kind == "flipper":
            # Says B when the truth is A far more often than A.
            assert result.confusion[i, a, b] > result.confusion[i, a, a]
        if kind == "careful":
            assert acc[rater] > 0.7
        if kind == "spammer":
            assert acc[rater] < 0.5


def test_dawid_skene_agrees_with_unanimous_raters() -> None:
    rows = [(f"i{i}", r, "ab"[i % 2], None) for i in range(20) for r in ("r1", "r2", "r3")]
    pset = make_set(rows)
    result = dawid_skene(pset)
    assert result.labels() == majority_vote(pset).labels
    assert agreement_between(result.labels(), majority_vote(pset).labels)["same_label"] == 1.0


def test_dawid_skene_aggregate_reports_raw_agreement(synth: SynthData) -> None:
    agg = dawid_skene(synth.pset).as_aggregate(synth.pset)
    assert set(agg.labels) == set(synth.pset.items)
    assert all(0.0 <= v <= 1.0 for v in agg.agreement.values())
    assert set(agg.n_raters.values()) == {3}
