from __future__ import annotations

import pytest
from helpers import make_set

from prefkit.bias import length_bias, position_bias, rater_outliers, rater_summary
from prefkit.schema import Choice, Item, Judgment, PreferenceSet
from prefkit.synthetic import SynthConfig, generate


def _length_set(longer_wins_share: float, n: int = 400) -> PreferenceSet:
    """A is longer on even items; the longer side wins on the first ``share`` of items."""
    items, judgments = {}, []
    for i in range(n):
        short, long = "x" * (20 + i % 7), "y" * (60 + i % 11)
        a, b = (long, short) if i % 2 == 0 else (short, long)
        items[f"i{i}"] = Item(f"i{i}", "p", a, b)
        longer = Choice.A if i % 2 == 0 else Choice.B
        shorter = Choice.B if longer is Choice.A else Choice.A
        judgments.append(Judgment(f"i{i}", longer if i < longer_wins_share * n else shorter))
    return PreferenceSet("len", items, judgments)


def test_length_bias_detects_longer_wins() -> None:
    biased = length_bias(_length_set(0.8))
    assert biased["longer_wins"]["rate"] == pytest.approx(0.8)
    assert biased["logit_slope_per_doubling"] > 0.5
    assert biased["slope_p_value"] < 1e-6
    neutral = length_bias(_length_set(0.5))
    assert neutral["longer_wins"]["rate"] == pytest.approx(0.5)
    assert abs(neutral["logit_slope_per_doubling"]) < 0.2


def test_length_bias_skips_ties_and_empty_responses() -> None:
    items = {"e": Item("e", "p", "", "b"), "t": Item("t", "p", "aa", "b")}
    pset = PreferenceSet("x", items, [Judgment("e", Choice.A), Judgment("t", Choice.TIE)])
    assert length_bias(pset) == {"judgments": 0}


def test_position_bias_counts_first_shown_wins() -> None:
    rows = [(f"i{i}", "r", "a", "a") for i in range(30)]  # A shown first and wins
    rows += [(f"j{i}", "r", "b", "a") for i in range(10)]  # A shown first, B wins
    rows += [(f"k{i}", "r", "tie", "b") for i in range(5)]
    out = position_bias(make_set(rows))
    assert out["first_shown_wins"]["rate"] == pytest.approx(0.75)
    assert out["judgments_with_known_order"] == 40
    assert out["tie_rate"] == pytest.approx(5 / 45, abs=1e-4)
    assert out["first_shown_wins"]["p_value_vs_half"] < 0.01


def test_rater_outliers_find_planted_raters() -> None:
    data = generate(SynthConfig(seed=3))  # 2,000 items, about 200 judgments per rater
    stats = rater_outliers(data.pset)
    flagged = {kind: [] for kind in set(data.rater_kind.values())}
    for s in stats:
        flagged[data.rater_kind[s.rater_id]].append(set(s.flags))
    assert sum("low_agreement" in f for f in flagged["spammer"] + flagged["flipper"]) >= 5
    assert all("position" in f for f in flagged["position"])
    assert all("length" in f for f in flagged["length"])
    assert not any(flagged["careful"])  # no false alarms on careful raters
    assert rater_summary(stats)["flagged"] >= 9


def test_rater_outliers_need_ids_and_respect_min_judgments() -> None:
    anon = PreferenceSet("a", {"i": Item("i", "p", "a", "b")}, [Judgment("i", Choice.A)])
    assert rater_outliers(anon) == []
    rows = [(f"i{i}", r, "a", "a") for i in range(5) for r in ("r1", "r2")]
    assert all(s.flags == () for s in rater_outliers(make_set(rows), min_judgments=20))
