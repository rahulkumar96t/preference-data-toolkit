"""Inter-rater agreement: Cohen's kappa, Fleiss' kappa, Krippendorff's alpha, item entropy.

All functions work on plain arrays so they can be checked against textbook examples; the
``summarize`` function at the bottom applies them to a ``PreferenceSet``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Literal

import numpy as np

from .schema import LABEL_INDEX, Choice, PreferenceSet
from .stats import entropy_bits

Level = Literal["nominal", "ordinal", "interval"]


def cohen_kappa(a: Sequence[int], b: Sequence[int], n_categories: int | None = None) -> float:
    """Cohen's kappa for two raters who labelled the same units (labels are 0..k-1)."""
    x = np.asarray(a, dtype=np.int64)
    y = np.asarray(b, dtype=np.int64)
    if x.shape != y.shape or x.size == 0:
        raise ValueError("need two non-empty label arrays of equal length")
    k = n_categories or int(max(x.max(), y.max())) + 1
    table = np.zeros((k, k))
    np.add.at(table, (x, y), 1)
    table /= table.sum()
    observed = float(np.trace(table))
    expected = float(table.sum(axis=1) @ table.sum(axis=0))
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else float("nan")
    return (observed - expected) / (1.0 - expected)


def fleiss_kappa(counts: np.ndarray) -> float:
    """Fleiss' kappa from an ``items x categories`` count matrix.

    Items may have different numbers of ratings (the usual generalisation: per-item agreement is
    averaged over items with at least two ratings, category shares are pooled over all ratings).
    With a constant number of raters this is exactly Fleiss (1971).
    """
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=1)
    counts, n = counts[n >= 2], n[n >= 2]
    if len(counts) == 0:
        return float("nan")
    per_item = ((counts**2).sum(axis=1) - n) / (n * (n - 1))
    shares = counts.sum(axis=0) / n.sum()
    p_bar, p_e = per_item.mean(), float((shares**2).sum())
    if p_e >= 1.0:
        return float("nan")
    return float((p_bar - p_e) / (1.0 - p_e))


def krippendorff_alpha(units: Sequence[Sequence[float]], level: Level = "nominal") -> float:
    """Krippendorff's alpha from the values each unit received (missing values simply absent).

    Uses the coincidence-matrix formulation (Krippendorff 2011, "Computing Krippendorff's
    Alpha-Reliability"). Units with fewer than two values are not pairable and are ignored.
    """
    pairable = [np.asarray(u, dtype=float) for u in units if len(u) >= 2]
    if not pairable:
        return float("nan")
    values = np.unique(np.concatenate(pairable))
    if len(values) < 2:
        return 1.0
    index = {v: i for i, v in enumerate(values)}
    unit_counts = np.zeros((len(pairable), len(values)))
    for row, unit in enumerate(pairable):
        for v in unit:
            unit_counts[row, index[v]] += 1
    m = unit_counts.sum(axis=1)
    weighted = unit_counts / (m - 1)[:, None]
    coincidence = unit_counts.T @ weighted - np.diag(weighted.sum(axis=0))
    n_c = coincidence.sum(axis=1)
    n = n_c.sum()
    delta = _delta_squared(values, n_c, level)
    d_observed = (coincidence * delta).sum() / n
    d_expected = (np.outer(n_c, n_c) * delta).sum() / (n * (n - 1))
    return float(1.0 - d_observed / d_expected)


def _delta_squared(values: np.ndarray, n_c: np.ndarray, level: Level) -> np.ndarray:
    k = len(values)
    if level == "nominal":
        return 1.0 - np.eye(k)
    if level == "interval":
        return np.subtract.outer(values, values) ** 2
    if level == "ordinal":
        cum = np.concatenate([[0.0], np.cumsum(n_c)])
        delta = np.zeros((k, k))
        for c in range(k):
            for e in range(c + 1, k):
                d = cum[e + 1] - cum[c] - (n_c[c] + n_c[e]) / 2
                delta[c, e] = delta[e, c] = d * d
        return delta
    raise ValueError(f"unknown level {level!r}")


@dataclass(frozen=True)
class RaterPair:
    rater_1: str
    rater_2: str
    shared_items: int
    observed_agreement: float
    kappa: float


def pairwise_cohen(pset: PreferenceSet, min_shared: int = 20) -> list[RaterPair]:
    """Cohen's kappa for every pair of raters with at least ``min_shared`` items in common."""
    if not pset.has_rater_ids:
        return []
    labels: dict[str, dict[str, int]] = {}
    for j in pset.judgments:
        labels.setdefault(j.rater_id, {})[j.item_id] = LABEL_INDEX[j.choice]  # type: ignore[index]
    pairs: list[RaterPair] = []
    for r1, r2 in combinations(sorted(labels), 2):
        shared = labels[r1].keys() & labels[r2].keys()
        if len(shared) < min_shared:
            continue
        a = [labels[r1][i] for i in sorted(shared)]
        b = [labels[r2][i] for i in sorted(shared)]
        agree = float(np.mean(np.equal(a, b)))
        pairs.append(RaterPair(r1, r2, len(shared), agree, cohen_kappa(a, b, n_categories=3)))
    return pairs


def summarize(pset: PreferenceSet, min_shared: int = 20) -> dict[str, Any]:
    """Agreement metrics for a preference set, on items with at least two judgments."""
    by_item = pset.by_item()
    multi = {k: v for k, v in by_item.items() if len(v) >= 2}
    _, counts = pset.filter_items(lambda it: it.item_id in multi).label_counts()
    directions = [[j.signed > 0 for j in js if j.signed != 0] for js in multi.values()]
    signed = [[j.signed for j in js] for js in multi.values()]
    entropy = entropy_bits(counts)
    majority_share = counts.max(axis=1) / counts.sum(axis=1)
    raters_per_item = np.array([len(v) for v in by_item.values()])
    out: dict[str, Any] = {
        "items": len(by_item),
        "judgments": len(pset.judgments),
        "items_with_2plus_judgments": len(multi),
        "raters_per_item": {
            str(k): int(v)
            for k, v in zip(*np.unique(raters_per_item, return_counts=True), strict=True)
        },
        "label_shares": {
            label: round(float(share), 4)
            for label, share in zip(
                ("a", "tie", "b"), counts.sum(axis=0) / counts.sum(), strict=True
            )
        },
        "fleiss_kappa_3class": round(fleiss_kappa(counts), 4),
        "krippendorff_alpha": {
            "nominal_3class": round(_alpha_from_counts(counts), 4),
            "nominal_direction": round(krippendorff_alpha(directions, "nominal"), 4),
            "ordinal_signed": round(krippendorff_alpha(signed, "ordinal"), 4),
            "interval_signed": round(krippendorff_alpha(signed, "interval"), 4),
        },
        "item_entropy_bits": {
            "mean": round(float(entropy.mean()), 4),
            "unanimous_share": round(float(np.mean(entropy == 0)), 4),
            "share_at_least_1_bit": round(float(np.mean(entropy >= 1.0 - 1e-9)), 4),
        },
        "majority_share_mean": round(float(majority_share.mean()), 4),
        "pair_agreement": pair_agreement(counts),
    }
    pairs = pairwise_cohen(pset, min_shared=min_shared)
    if pairs:
        kappas = np.array([p.kappa for p in pairs])
        agree = np.array([p.observed_agreement for p in pairs])
        weights = np.array([p.shared_items for p in pairs])
        out["cohen_kappa_pairs"] = {
            "min_shared_items": min_shared,
            "pairs": len(pairs),
            "kappa_median": round(float(np.median(kappas)), 4),
            "kappa_range": [round(float(kappas.min()), 4), round(float(kappas.max()), 4)],
            "observed_agreement_weighted": round(float(np.average(agree, weights=weights)), 4),
        }
    return out


def pair_agreement(counts: np.ndarray) -> dict[str, float | int]:
    """Share of same-item judgment pairs that agree, pooled over items.

    ``all`` counts every pair; ``decisive`` only pairs where neither judgment is a tie.
    """
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=1)
    same_all = (counts * (counts - 1) / 2).sum()
    pairs_all = (n * (n - 1) / 2).sum()
    decisive = counts[:, [LABEL_INDEX[Choice.A], LABEL_INDEX[Choice.B]]]
    nd = decisive.sum(axis=1)
    same_dec = (decisive * (decisive - 1) / 2).sum()
    pairs_dec = (nd * (nd - 1) / 2).sum()
    return {
        "pairs": int(pairs_all),
        "all": round(float(same_all / pairs_all), 4) if pairs_all else float("nan"),
        "decisive_pairs": int(pairs_dec),
        "decisive": round(float(same_dec / pairs_dec), 4) if pairs_dec else float("nan"),
    }


def _alpha_from_counts(counts: np.ndarray) -> float:
    units = [np.repeat(np.arange(counts.shape[1]), row) for row in counts.astype(np.int64)]
    return krippendorff_alpha(units, "nominal")
