from __future__ import annotations

import numpy as np
import pytest

from prefkit.ranking import ELO_SCALE, Matches, bradley_terry, elo, matches_from, rank, to_elo
from prefkit.schema import Choice, Item, Judgment, PreferenceSet
from prefkit.stats import logistic_regression, rank_correlations
from prefkit.synthetic import SynthData


def test_bradley_terry_recovers_strengths_from_expected_wins() -> None:
    true = np.array([0.8, 0.1, -0.2, -0.7])
    p = 1 / (1 + np.exp(-(true[:, None] - true[None, :])))
    wins = 100 * p * (1 - np.eye(4))  # 100 games per pair, outcomes at their expectation
    fitted = bradley_terry(wins, prior=0.0)
    np.testing.assert_allclose(fitted, true - true.mean(), atol=1e-6)


def test_bradley_terry_matches_logistic_regression_mle() -> None:
    rng = np.random.default_rng(1)
    true = np.array([0.5, 0.0, -0.4])
    left = rng.integers(0, 3, 3000)
    right = (left + rng.integers(1, 3, 3000)) % 3
    won = rng.random(3000) < 1 / (1 + np.exp(-(true[left] - true[right])))
    wins = np.zeros((3, 3))
    np.add.at(wins, (left, right), won)
    np.add.at(wins, (right, left), ~won)
    mm = bradley_terry(wins, prior=0.0)
    # Same model as a logistic regression on +1/-1 indicators, source 2 as the reference.
    design = np.zeros((3000, 2))
    for col in range(2):
        design[:, col] = (left == col).astype(float) - (right == col)
    coef = logistic_regression(design, won).coef
    np.testing.assert_allclose(mm - mm[2], [coef[0], coef[1], 0.0], atol=1e-6)


def test_prior_keeps_unbeaten_source_finite() -> None:
    wins = np.array([[0.0, 10.0], [0.0, 0.0]])
    fitted = bradley_terry(wins, prior=0.5)
    assert np.all(np.isfinite(fitted))
    assert fitted[0] > fitted[1]


def test_elo_conserves_points_and_rewards_winners() -> None:
    matches = Matches(
        sources=["x", "y"],
        left=np.zeros(50, dtype=int),
        right=np.ones(50, dtype=int),
        score=np.ones(50),
        group=np.arange(50),
    )
    ratings = elo(matches, k=8)
    assert ratings.mean() == pytest.approx(1000.0)
    assert ratings[0] > ratings[1]
    assert to_elo(np.array([1.0, -1.0]))[0] - 1000 == pytest.approx(ELO_SCALE)


def test_matches_from_items_and_labels() -> None:
    items = {
        "i1": Item("i1", "p1", "a", "b", source_a="m1", source_b="m2"),
        "i2": Item("i2", "p1", "c", "d", source_a="m2", source_b="m3"),
    }
    judgments = [
        Judgment("i1", Choice.A, "r1"),
        Judgment("i1", Choice.TIE, "r2"),
        Judgment("i2", Choice.B, "r1"),
    ]
    pset = PreferenceSet("s", items, judgments)
    m = matches_from(pset)
    assert m.sources == ["m1", "m2", "m3"]
    np.testing.assert_array_equal(m.score, [1.0, 0.5, 0.0])
    np.testing.assert_array_equal(m.group, [0, 0, 0])  # same prompt = one bootstrap cluster
    wins = m.wins()
    assert wins[0, 1] == 1.5 and wins[1, 0] == 0.5 and wins[2, 1] == 1.0
    assert len(matches_from(pset, {"i1": Choice.B, "i2": Choice.A}).score) == 2
    no_sources = PreferenceSet("n", {"i": Item("i", "p", "a", "b")}, [Judgment("i", Choice.A)])
    with pytest.raises(ValueError, match="source"):
        matches_from(no_sources)


def test_rank_on_synthetic_orders_sources_and_brackets_estimates(synth: SynthData) -> None:
    ranking = rank(matches_from(synth.pset), n_boot=60, elo_boot=20, seed=0)
    true = np.array([synth.strengths[s] for s in ranking.sources])
    assert rank_correlations(ranking.bt, true)["spearman"] > 0.85
    assert np.all(ranking.bt_ci[:, 0] <= ranking.bt) and np.all(ranking.bt <= ranking.bt_ci[:, 1])
    assert rank_correlations(ranking.bt, ranking.elo)["spearman"] > 0.9
    table = ranking.table()
    assert [row["rank"] for row in table] == list(range(1, len(table) + 1))
    again = rank(matches_from(synth.pset), n_boot=60, elo_boot=20, seed=0)
    np.testing.assert_array_equal(again.bt_ci, ranking.bt_ci)
