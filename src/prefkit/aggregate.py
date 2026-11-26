"""Label aggregation: majority vote and Dawid-Skene (EM over per-rater confusion matrices)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .schema import LABELS, Choice, LongLabels, PreferenceSet


@dataclass(frozen=True)
class Aggregate:
    """One label per item plus how many raters agreed with it."""

    labels: dict[str, Choice]
    agreement: dict[str, float]
    n_raters: dict[str, int]


def majority_vote(pset: PreferenceSet) -> Aggregate:
    """Plurality label per item. When two labels share the top count, the item becomes a tie.

    A contested item (for example one A and one B vote) carries no usable preference, so it is
    labelled TIE rather than broken at random; the export step can then drop it.
    """
    item_ids, counts = pset.label_counts()
    labels: dict[str, Choice] = {}
    agreement: dict[str, float] = {}
    n_raters: dict[str, int] = {}
    for item_id, row in zip(item_ids, counts, strict=True):
        top = np.flatnonzero(row == row.max())
        label = LABELS[int(top[0])] if len(top) == 1 else Choice.TIE
        total = int(row.sum())
        labels[item_id] = label
        agreement[item_id] = float(row[LABELS.index(label)] / total)
        n_raters[item_id] = total
    return Aggregate(labels, agreement, n_raters)


@dataclass(frozen=True)
class DawidSkeneResult:
    item_ids: list[str]
    rater_ids: list[str]
    posteriors: np.ndarray  # items x classes
    confusion: np.ndarray  # raters x true class x observed label
    priors: np.ndarray
    log_likelihood: float
    n_iter: int
    converged: bool

    def labels(self) -> dict[str, Choice]:
        best = self.posteriors.argmax(axis=1)
        return {i: LABELS[int(k)] for i, k in zip(self.item_ids, best, strict=True)}

    def rater_accuracy(self) -> dict[str, float]:
        """Estimated probability that each rater reports the true label (prior-weighted)."""
        diag = np.diagonal(self.confusion, axis1=1, axis2=2)
        return {r: float(diag[i] @ self.priors) for i, r in enumerate(self.rater_ids)}

    def as_aggregate(self, pset: PreferenceSet) -> Aggregate:
        """Dawid-Skene labels with the raw share of raters that agree with them."""
        item_ids, counts = pset.label_counts()
        labels = self.labels()
        row_of = {i: r for r, i in enumerate(item_ids)}
        agreement, n_raters = {}, {}
        for item_id, label in labels.items():
            row = counts[row_of[item_id]]
            agreement[item_id] = float(row[LABELS.index(label)] / row.sum())
            n_raters[item_id] = int(row.sum())
        return Aggregate(labels, agreement, n_raters)


def dawid_skene(
    data: PreferenceSet | LongLabels,
    *,
    max_iter: int = 200,
    tol: float = 1e-7,
    smoothing: float = 1.0,
) -> DawidSkeneResult:
    """Dawid & Skene (1979) EM estimate of true labels and per-rater confusion matrices.

    Each rater ``r`` has a confusion matrix ``pi[r, k, l] = P(rater says l | true label k)``. EM
    alternates between item posteriors (E-step) and priors plus confusion matrices (M-step).
    It starts from the soft majority vote, which fixes the label permutation as long as raters
    are better than chance on average. ``smoothing`` is a symmetric Dirichlet pseudo-count added
    to every confusion-matrix cell, so raters with few judgments do not get 0/1 estimates.
    """
    long = data.long_labels() if isinstance(data, PreferenceSet) else data
    k = len(LABELS)
    n_items, n_raters = long.n_items, long.n_raters

    counts = np.zeros((n_items, k))
    np.add.at(counts, (long.item, long.label), 1.0)
    posteriors = (counts + 0.01) / (counts + 0.01).sum(axis=1, keepdims=True)

    log_likelihood = -np.inf
    converged = False
    n_iter = 0
    while n_iter < max_iter:
        n_iter += 1
        # M-step: class priors and confusion matrices from the current posteriors.
        priors = (posteriors.sum(axis=0) + smoothing) / (n_items + k * smoothing)
        confusion = np.full((n_raters, k, k), smoothing)
        for label in range(k):
            mask = long.label == label
            np.add.at(confusion[:, :, label], long.rater[mask], posteriors[long.item[mask]])
        confusion /= confusion.sum(axis=2, keepdims=True)

        # E-step: posterior over the true label of each item.
        log_post = np.tile(np.log(priors), (n_items, 1))
        np.add.at(log_post, long.item, np.log(confusion[long.rater, :, long.label]))
        norm = logsumexp(log_post, axis=1)
        posteriors = np.exp(log_post - norm[:, None])

        new_ll = float(norm.sum())
        if abs(new_ll - log_likelihood) <= tol * abs(new_ll):
            log_likelihood = new_ll
            converged = True
            break
        log_likelihood = new_ll

    return DawidSkeneResult(
        item_ids=long.item_ids,
        rater_ids=long.rater_ids,
        posteriors=posteriors,
        confusion=confusion,
        priors=priors,
        log_likelihood=log_likelihood,
        n_iter=n_iter,
        converged=converged,
    )


def agreement_between(a: dict[str, Choice], b: dict[str, Choice]) -> dict[str, float | int]:
    """How often two labelings of the same items agree."""
    shared = sorted(a.keys() & b.keys())
    same = sum(a[i] == b[i] for i in shared)
    return {"items": len(shared), "same_label": round(same / len(shared), 4) if shared else 0.0}


def accuracy(labels: dict[str, Choice], truth: dict[str, Choice]) -> float:
    shared = labels.keys() & truth.keys()
    return float(np.mean([labels[i] == truth[i] for i in shared])) if shared else float("nan")
