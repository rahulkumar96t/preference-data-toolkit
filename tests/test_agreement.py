from __future__ import annotations

import math

import numpy as np
import pytest
from helpers import make_set

from prefkit.agreement import (
    cohen_kappa,
    fleiss_kappa,
    krippendorff_alpha,
    pair_agreement,
    pairwise_cohen,
    summarize,
)
from prefkit.stats import entropy_bits

# Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability", example C:
# four observers, twelve units, values 1-5, None = missing.
KRIPPENDORFF_EXAMPLE = [
    [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
    [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
    [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
    [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],
]

# Fleiss (1971) style example used on Wikipedia: 10 subjects, 14 raters, 5 categories.
FLEISS_EXAMPLE = np.array(
    [
        [0, 0, 0, 0, 14],
        [0, 2, 6, 4, 2],
        [0, 0, 3, 5, 6],
        [0, 3, 9, 2, 0],
        [2, 2, 8, 1, 1],
        [7, 7, 0, 0, 0],
        [3, 2, 6, 3, 0],
        [2, 5, 3, 2, 2],
        [6, 5, 2, 1, 0],
        [0, 2, 2, 3, 7],
    ]
)


def _units(matrix: list[list[int | None]]) -> list[list[int]]:
    return [[row[u] for row in matrix if row[u] is not None] for u in range(len(matrix[0]))]


@pytest.mark.parametrize(
    ("level", "expected"), [("nominal", 0.743), ("ordinal", 0.815), ("interval", 0.849)]
)
def test_krippendorff_textbook_values(level: str, expected: float) -> None:
    assert krippendorff_alpha(_units(KRIPPENDORFF_EXAMPLE), level) == pytest.approx(
        expected, abs=5e-4
    )


def test_krippendorff_edge_cases() -> None:
    assert krippendorff_alpha([[1, 1], [2, 2], [1, 1, 1]], "nominal") == 1.0
    assert krippendorff_alpha([[1, 1], [1, 1]], "nominal") == 1.0  # one value: no variation
    assert math.isnan(krippendorff_alpha([[1], [2]], "nominal"))  # nothing pairable
    # Systematic disagreement is worse than chance.
    assert krippendorff_alpha([[0, 1], [1, 0], [0, 1], [1, 0]], "nominal") < 0
    with pytest.raises(ValueError):
        krippendorff_alpha([[1, 2]], "ratio")  # type: ignore[arg-type]


def test_ordinal_alpha_rewards_near_misses() -> None:
    near = [[3, 2], [-3, -2], [2, 1], [-1, -2], [1, 2], [-3, -3]]
    far = [[3, -3], [-3, 2], [2, 1], [-1, -2], [1, 2], [-3, -3]]
    assert krippendorff_alpha(near, "ordinal") > krippendorff_alpha(far, "ordinal")
    assert krippendorff_alpha(near, "ordinal") > krippendorff_alpha(near, "nominal")


def test_fleiss_textbook_value() -> None:
    assert fleiss_kappa(FLEISS_EXAMPLE) == pytest.approx(0.210, abs=5e-4)


def test_fleiss_with_varying_numbers_of_raters() -> None:
    # Item 1: 2 raters agree (P = 1). Item 2: 3 raters split 1/2 (P = 2/6). Mean P = 2/3.
    # Pooled shares 3/5 and 2/5 -> Pe = 0.52 -> kappa = (2/3 - 0.52) / 0.48.
    counts = np.array([[2, 0], [1, 2]])
    expected = (2 / 3 - 0.52) / 0.48
    assert fleiss_kappa(counts) == pytest.approx(expected)
    # A single-rating item is not pairable and changes nothing.
    assert fleiss_kappa(np.vstack([counts, [[0, 1]]])) == pytest.approx(expected)
    assert fleiss_kappa(np.array([[2, 0], [0, 2], [2, 0]])) == pytest.approx(1.0)
    assert math.isnan(fleiss_kappa(np.array([[1, 0], [0, 1]])))


def test_cohen_textbook_value() -> None:
    # 50 units: yes/yes 20, yes/no 5, no/yes 10, no/no 15 -> po = 0.7, pe = 0.5, kappa = 0.4
    a = [1] * 25 + [0] * 25
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert cohen_kappa([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)
    assert cohen_kappa([1, 1, 1], [1, 1, 1]) == 1.0
    with pytest.raises(ValueError):
        cohen_kappa([0, 1], [0])


def test_pair_agreement_hand_computed() -> None:
    # Item 1: A,A,B -> pairs AA agree, AB, AB -> 1/3. Item 2: A,T -> 0/1 (no decisive pair).
    counts = np.array([[2, 0, 1], [1, 1, 0]])
    out = pair_agreement(counts)
    assert out["pairs"] == 4
    assert out["all"] == pytest.approx(0.25)
    assert out["decisive_pairs"] == 3
    assert out["decisive"] == pytest.approx(1 / 3, abs=1e-4)


def test_entropy_bits() -> None:
    counts = np.array([[3, 0, 0], [1, 0, 1], [1, 1, 1]])
    np.testing.assert_allclose(entropy_bits(counts), [0.0, 1.0, np.log2(3)])


def test_pairwise_cohen_and_summary() -> None:
    rows = []
    for i in range(12):
        label = "a" if i % 3 else "b"
        rows += [(f"i{i}", "r1", label, None), (f"i{i}", "r2", label, None)]
        rows.append((f"i{i}", "r3", "tie" if i % 4 == 0 else label, None))
    pset = make_set(rows)
    pairs = {(p.rater_1, p.rater_2): p for p in pairwise_cohen(pset, min_shared=10)}
    assert pairs[("r1", "r2")].kappa == pytest.approx(1.0)
    assert pairs[("r1", "r3")].observed_agreement == pytest.approx(9 / 12)
    summary = summarize(pset, min_shared=10)
    assert summary["items_with_2plus_judgments"] == 12
    assert summary["cohen_kappa_pairs"]["pairs"] == 3
    assert summary["raters_per_item"] == {"3": 12}
    assert 0 < summary["fleiss_kappa_3class"] < 1
