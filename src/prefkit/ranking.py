"""Rank sources (models, systems) from pairwise outcomes: Bradley-Terry and Elo.

Both are reported on the Elo scale (400 points = 10x odds) so they can be compared directly.
Uncertainty comes from a cluster bootstrap that resamples prompts, because judgments on the
same prompt are not independent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .schema import Choice, PreferenceSet

ELO_SCALE = 400.0 / np.log(10.0)
ELO_BASE = 1000.0


@dataclass(frozen=True)
class Matches:
    """Pairwise outcomes as arrays: source indices and the score of ``left`` (1, 0.5 or 0)."""

    sources: list[str]
    left: np.ndarray
    right: np.ndarray
    score: np.ndarray
    group: np.ndarray  # cluster id per match (prompt), used by the bootstrap

    def wins(self, weights: np.ndarray | None = None) -> np.ndarray:
        """``wins[i, j]``: (weighted) times i beat j, a tie counting half for each side."""
        w = np.ones(len(self.score)) if weights is None else weights
        s = len(self.sources)
        wins = np.zeros((s, s))
        np.add.at(wins, (self.left, self.right), w * self.score)
        np.add.at(wins, (self.right, self.left), w * (1.0 - self.score))
        return wins


def matches_from(pset: PreferenceSet, labels: dict[str, Choice] | None = None) -> Matches:
    """One match per judgment, or per item when aggregated ``labels`` are given."""
    if not pset.has_sources:
        raise ValueError(f"{pset.name}: items have no source (model) fields")
    sources = sorted({s for it in pset.items.values() for s in (it.source_a, it.source_b)})
    index = {s: i for i, s in enumerate(sources)}
    prompts: dict[str, int] = {}
    pairs = (
        [(j.item_id, j.choice) for j in pset.judgments]
        if labels is None
        else sorted(labels.items())
    )
    left, right, score, group = [], [], [], []
    for item_id, choice in pairs:
        item = pset.items[item_id]
        left.append(index[item.source_a])
        right.append(index[item.source_b])
        score.append({Choice.A: 1.0, Choice.TIE: 0.5, Choice.B: 0.0}[choice])
        group.append(prompts.setdefault(item.prompt, len(prompts)))
    return Matches(sources, np.array(left), np.array(right), np.array(score), np.array(group))


def bradley_terry(
    wins: np.ndarray, *, prior: float = 0.5, max_iter: int = 10_000, tol: float = 1e-10
) -> np.ndarray:
    """Bradley-Terry log-strengths (mean zero) by the MM algorithm of Hunter (2004).

    ``prior`` adds that many virtual wins to every ordered pair, i.e. a virtual drawn game of
    ``2 * prior`` between each two sources, which keeps the estimate finite when a source never
    wins or never loses. With hundreds of games per pair its effect is negligible.
    """
    w = np.asarray(wins, dtype=float) + prior * (1.0 - np.eye(len(wins)))
    games = w + w.T
    total_wins = w.sum(axis=1)
    p = np.ones(len(w))
    for _ in range(max_iter):
        denom = (games / (p[:, None] + p[None, :])).sum(axis=1)
        new = total_wins / denom
        new /= np.exp(np.mean(np.log(new)))
        if np.max(np.abs(np.log(new) - np.log(p))) < tol:
            p = new
            break
        p = new
    return np.log(p)


def elo(
    matches: Matches,
    *,
    k: float = 4.0,
    order: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Online Elo ratings (mean ``ELO_BASE``) after one pass over the matches in ``order``.

    Elo depends on the match order; a small ``k`` and averaging over shuffles (see ``rank``)
    make it close to Bradley-Terry, which is order-free.
    """
    ratings = np.full(len(matches.sources), ELO_BASE)
    idx = np.arange(len(matches.score)) if order is None else order
    w = np.ones(len(matches.score)) if weights is None else weights
    for m in idx:
        i, j = matches.left[m], matches.right[m]
        expected = 1.0 / (1.0 + 10.0 ** ((ratings[j] - ratings[i]) / 400.0))
        delta = k * w[m] * (matches.score[m] - expected)
        ratings[i] += delta
        ratings[j] -= delta
    return ratings - ratings.mean() + ELO_BASE


def to_elo(log_strength: np.ndarray) -> np.ndarray:
    return ELO_BASE + ELO_SCALE * (log_strength - log_strength.mean())


@dataclass(frozen=True)
class Ranking:
    sources: list[str]
    bt: np.ndarray  # Elo-scale Bradley-Terry ratings
    bt_ci: np.ndarray  # sources x 2 (2.5 %, 97.5 %)
    elo: np.ndarray
    elo_ci: np.ndarray
    n_matches: int
    n_groups: int
    n_boot: int

    def table(self) -> list[dict[str, Any]]:
        order = np.argsort(-self.bt)
        return [
            {
                "rank": r + 1,
                "source": self.sources[i],
                "bt": round(float(self.bt[i]), 1),
                "bt_ci95": [round(float(v), 1) for v in self.bt_ci[i]],
                "elo": round(float(self.elo[i]), 1),
                "elo_ci95": [round(float(v), 1) for v in self.elo_ci[i]],
            }
            for r, i in enumerate(order)
        ]


def rank(
    matches: Matches,
    *,
    n_boot: int = 1000,
    elo_boot: int = 200,
    elo_k: float = 4.0,
    seed: int = 0,
) -> Ranking:
    """Bradley-Terry and Elo ratings with percentile intervals from a prompt-level bootstrap.

    Each bootstrap replicate draws prompts with replacement and weights their matches by how
    often the prompt was drawn. The Elo point estimate is the mean over 100 random match orders.
    """
    rng = np.random.default_rng(seed)
    n_groups = int(matches.group.max()) + 1
    bt = to_elo(bradley_terry(matches.wins()))
    elo_point = np.mean(
        [elo(matches, k=elo_k, order=rng.permutation(len(matches.score))) for _ in range(100)],
        axis=0,
    )
    bt_boot, elo_boot_runs = [], []
    for b in range(n_boot):
        draw = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
        weights = draw[matches.group].astype(float)
        bt_boot.append(to_elo(bradley_terry(matches.wins(weights))))
        if b < elo_boot:
            order = rng.permutation(len(matches.score))
            elo_boot_runs.append(elo(matches, k=elo_k, order=order, weights=weights))
    return Ranking(
        sources=matches.sources,
        bt=bt,
        bt_ci=_interval(bt_boot, len(bt)),
        elo=elo_point,
        elo_ci=_interval(elo_boot_runs, len(bt)),
        n_matches=len(matches.score),
        n_groups=n_groups,
        n_boot=n_boot,
    )


def _interval(runs: list[np.ndarray], n: int) -> np.ndarray:
    if not runs:
        return np.full((n, 2), np.nan)
    return np.percentile(runs, [2.5, 97.5], axis=0).T
