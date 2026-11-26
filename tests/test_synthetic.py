from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from prefkit.schema import Choice
from prefkit.synthetic import SynthConfig, generate


def test_generator_is_deterministic_per_seed() -> None:
    a = generate(SynthConfig(seed=5, n_items=200))
    b = generate(SynthConfig(seed=5, n_items=200))
    c = generate(SynthConfig(seed=6, n_items=200))
    assert a.pset.judgments == b.pset.judgments
    assert a.truth == b.truth
    assert a.pset.judgments != c.pset.judgments


def test_generator_shape_and_planted_parameters() -> None:
    cfg = SynthConfig(seed=1, n_items=3000, raters_per_item=3)
    data = generate(cfg)
    assert len(data.pset.items) == 3000
    assert len(data.pset.judgments) == 9000
    assert Counter(data.rater_kind.values()) == Counter(cfg.rater_counts)
    assert sum(data.strengths.values()) == pytest.approx(0.0, abs=1e-9)
    per_item = Counter(j.item_id for j in data.pset.judgments)
    assert set(per_item.values()) == {3}
    assert {j.shown_first for j in data.pset.judgments} == {Choice.A, Choice.B}
    # Careful raters report the planted label at about the configured rate.
    careful = [
        j.choice is data.truth[j.item_id]
        for j in data.pset.judgments
        if data.rater_kind[j.rater_id] == "careful"  # type: ignore[index]
    ]
    assert np.mean(careful) == pytest.approx(cfg.careful_accuracy, abs=0.03)
    ties = np.mean([t is Choice.TIE for t in data.truth.values()])
    assert 0.05 < ties < 0.3


def test_generator_rejects_bad_config() -> None:
    with pytest.raises(ValueError, match="unknown rater kinds"):
        generate(SynthConfig(rater_counts={"oracle": 3}))
    with pytest.raises(ValueError, match="larger than the rater pool"):
        generate(SynthConfig(rater_counts={"careful": 2}, raters_per_item=3))
