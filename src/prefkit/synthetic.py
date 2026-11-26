"""Seeded synthetic preference data with known truth and planted rater problems.

What is planted:

* **True labels** come from a Davidson model (Bradley-Terry with ties): sources have
  log-strengths ``s``; for sources a, b with ``pa = exp(s_a)``, ``pb = exp(s_b)``,
  P(A) = pa / D, P(B) = pb / D, P(tie) = nu * sqrt(pa * pb) / D, D = pa + pb + nu * sqrt(pa pb).
  Decisive outcomes therefore follow Bradley-Terry exactly.
* **Response lengths** are log-normal and independent of the true label, so any length effect
  in the judgments comes from raters, not from quality.
* **Presentation order** is random per judgment.
* **Rater kinds** (counts set in ``SynthConfig``):
  ``careful`` report the true label with probability ``careful_accuracy``, errors split evenly;
  ``noisy`` the same with ``noisy_accuracy``; ``spammer`` pick A, tie or B uniformly;
  ``flipper`` swap A and B with probability ``flip_rate`` (a systematic confusion that
  Dawid-Skene can learn and majority vote cannot); ``position`` pick the first-shown response
  with probability ``bias_rate``, else behave as careful; ``length`` pick the longer response
  with probability ``bias_rate``, else behave as careful.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .schema import Choice, Item, Judgment, PreferenceSet

RATER_KINDS = ("careful", "noisy", "spammer", "flipper", "position", "length")


@dataclass(frozen=True)
class SynthConfig:
    seed: int = 0
    n_items: int = 2000
    n_sources: int = 8
    strength_sd: float = 1.0
    tie_nu: float = 0.4
    raters_per_item: int = 3
    rater_counts: dict[str, int] = field(
        default_factory=lambda: {
            "careful": 15,
            "noisy": 5,
            "spammer": 3,
            "flipper": 3,
            "position": 2,
            "length": 2,
        }
    )
    careful_accuracy: float = 0.85
    noisy_accuracy: float = 0.6
    flip_rate: float = 0.8
    bias_rate: float = 0.6
    mean_words: float = 150.0
    length_sigma: float = 0.6

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SynthData:
    pset: PreferenceSet
    truth: dict[str, Choice]
    strengths: dict[str, float]
    rater_kind: dict[str, str]


def generate(config: SynthConfig | None = None) -> SynthData:
    cfg = config or SynthConfig()
    unknown = set(cfg.rater_counts) - set(RATER_KINDS)
    if unknown:
        raise ValueError(f"unknown rater kinds: {sorted(unknown)}")
    rng = np.random.default_rng(cfg.seed)
    sources = [f"system-{i + 1}" for i in range(cfg.n_sources)]
    strength = rng.normal(0.0, cfg.strength_sd, cfg.n_sources)
    strength -= strength.mean()

    rater_kind: dict[str, str] = {}
    for kind in RATER_KINDS:
        for _ in range(cfg.rater_counts.get(kind, 0)):
            rater_kind[f"r{len(rater_kind) + 1:03d}"] = kind
    raters = list(rater_kind)
    if cfg.raters_per_item > len(raters):
        raise ValueError("raters_per_item is larger than the rater pool")

    items: dict[str, Item] = {}
    truth: dict[str, Choice] = {}
    judgments: list[Judgment] = []
    for n in range(cfg.n_items):
        a, b = rng.choice(cfg.n_sources, size=2, replace=False)
        pa, pb = np.exp(strength[a]), np.exp(strength[b])
        tie = cfg.tie_nu * np.sqrt(pa * pb)
        probs = np.array([pa, tie, pb]) / (pa + pb + tie)
        true = (Choice.A, Choice.TIE, Choice.B)[rng.choice(3, p=probs)]
        words = np.maximum(5, rng.lognormal(np.log(cfg.mean_words), cfg.length_sigma, 2)).astype(
            int
        )
        item = Item(
            item_id=f"syn-{n:05d}",
            prompt=f"Synthetic prompt {n}",
            response_a=_filler(f"Answer A to prompt {n}:", int(words[0])),
            response_b=_filler(f"Answer B to prompt {n}:", int(words[1])),
            source_a=sources[a],
            source_b=sources[b],
            split="synthetic",
        )
        items[item.item_id] = item
        truth[item.item_id] = true
        longer = Choice.A if words[0] >= words[1] else Choice.B
        for r in rng.choice(len(raters), size=cfg.raters_per_item, replace=False):
            rater = raters[int(r)]
            shown_first = Choice.A if rng.random() < 0.5 else Choice.B
            choice = _rate(rater_kind[rater], true, shown_first, longer, cfg, rng)
            judgments.append(Judgment(item.item_id, choice, rater, shown_first=shown_first))

    pset = PreferenceSet(
        name=f"synthetic(seed={cfg.seed})",
        items=items,
        judgments=judgments,
        meta={"config": cfg.as_dict()},
    )
    return SynthData(
        pset=pset,
        truth=truth,
        strengths={s: float(v) for s, v in zip(sources, strength, strict=True)},
        rater_kind=rater_kind,
    )


def _rate(
    kind: str,
    true: Choice,
    shown_first: Choice,
    longer: Choice,
    cfg: SynthConfig,
    rng: np.random.Generator,
) -> Choice:
    if kind == "spammer":
        return (Choice.A, Choice.TIE, Choice.B)[rng.integers(3)]
    if kind == "flipper":
        if true is not Choice.TIE and rng.random() < cfg.flip_rate:
            return Choice.B if true is Choice.A else Choice.A
        return true
    if kind == "position" and rng.random() < cfg.bias_rate:
        return shown_first
    if kind == "length" and rng.random() < cfg.bias_rate:
        return longer
    accuracy = cfg.noisy_accuracy if kind == "noisy" else cfg.careful_accuracy
    if rng.random() < accuracy:
        return true
    others = [c for c in (Choice.A, Choice.TIE, Choice.B) if c is not true]
    return others[rng.integers(2)]


def _filler(prefix: str, words: int) -> str:
    return " ".join([prefix, *["lorem"] * words])
