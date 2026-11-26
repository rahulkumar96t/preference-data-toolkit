"""Typed schema for pairwise preference judgments.

A preference set has two tables: *items* (a prompt with two candidate responses, A and B) and
*judgments* (one rater's verdict on one item). Keeping them apart avoids copying long texts once
per rater and makes per-item and per-rater grouping cheap.

Labels have a fixed order, ``LABELS = (A, TIE, B)``. The order is also an ordinal scale
("how much A is preferred"), which the ordinal agreement metrics rely on.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np


class Choice(StrEnum):
    A = "a"
    TIE = "tie"
    B = "b"


LABELS: tuple[Choice, ...] = (Choice.A, Choice.TIE, Choice.B)
LABEL_INDEX: dict[Choice, int] = {c: i for i, c in enumerate(LABELS)}


@dataclass(frozen=True, slots=True)
class Item:
    """A prompt and the two responses that raters compared."""

    item_id: str
    prompt: str
    response_a: str
    response_b: str
    source_a: str | None = None
    source_b: str | None = None
    split: str | None = None
    # False when each response continues its own earlier turn (the prompt is not one string
    # that both responses answer). Such pairs are fine for agreement and ranking but not for DPO.
    shared_context: bool = True

    def response(self, side: Choice) -> str:
        if side is Choice.A:
            return self.response_a
        if side is Choice.B:
            return self.response_b
        raise ValueError("a tie has no response")


@dataclass(frozen=True, slots=True)
class Judgment:
    """One rater's verdict on one item.

    ``strength`` is the magnitude of the preference on the dataset's scale (0 for a tie, 1..max
    otherwise), or None when the dataset only records the direction. ``shown_first`` says which
    response was presented first (left / top), or None when the order is unknown.
    """

    item_id: str
    choice: Choice
    rater_id: str | None = None
    strength: int | None = None
    shown_first: Choice | None = None

    def __post_init__(self) -> None:
        if self.strength is not None:
            if self.strength < 0:
                raise ValueError("strength is a magnitude and cannot be negative")
            if (self.choice is Choice.TIE) != (self.strength == 0):
                raise ValueError("strength must be 0 exactly when the choice is a tie")
        if self.shown_first is Choice.TIE:
            raise ValueError("shown_first must be A, B or None")

    @property
    def signed(self) -> int:
        """Preference for A on a signed scale: +strength for A, -strength for B, 0 for a tie."""
        magnitude = 1 if self.strength is None else self.strength
        if self.choice is Choice.A:
            return magnitude
        if self.choice is Choice.B:
            return -magnitude
        return 0


@dataclass(frozen=True)
class LongLabels:
    """Judgments as parallel integer arrays (one row per judgment) for vectorised code."""

    item_ids: list[str]
    rater_ids: list[str]
    item: np.ndarray
    rater: np.ndarray
    label: np.ndarray

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    @property
    def n_raters(self) -> int:
        return len(self.rater_ids)


@dataclass
class PreferenceSet:
    """Items plus the judgments made on them."""

    name: str
    items: dict[str, Item]
    judgments: list[Judgment]
    max_strength: int | None = None
    # A label published with the dataset (for example the provider's own aggregate), if any.
    reference: dict[str, Choice] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = {j.item_id for j in self.judgments} - self.items.keys()
        if missing:
            raise ValueError(
                f"{len(missing)} judgments refer to unknown items, e.g. {min(missing)}"
            )

    def __len__(self) -> int:
        return len(self.judgments)

    @property
    def has_rater_ids(self) -> bool:
        return bool(self.judgments) and all(j.rater_id is not None for j in self.judgments)

    @property
    def has_sources(self) -> bool:
        return bool(self.items) and all(
            it.source_a is not None and it.source_b is not None for it in self.items.values()
        )

    def by_item(self) -> dict[str, list[Judgment]]:
        grouped: dict[str, list[Judgment]] = defaultdict(list)
        for j in self.judgments:
            grouped[j.item_id].append(j)
        return dict(grouped)

    def raters(self) -> list[str]:
        return sorted({j.rater_id for j in self.judgments if j.rater_id is not None})

    def filter_items(self, keep: Callable[[Item], bool], name: str | None = None) -> PreferenceSet:
        items = {k: v for k, v in self.items.items() if keep(v)}
        return PreferenceSet(
            name=name or self.name,
            items=items,
            judgments=[j for j in self.judgments if j.item_id in items],
            max_strength=self.max_strength,
            reference={k: v for k, v in self.reference.items() if k in items},
            meta=dict(self.meta),
        )

    def label_counts(self) -> tuple[list[str], np.ndarray]:
        """Item ids (in first-seen order) and an ``n_items x 3`` count matrix over ``LABELS``."""
        order: dict[str, int] = {}
        for j in self.judgments:
            order.setdefault(j.item_id, len(order))
        counts = np.zeros((len(order), len(LABELS)), dtype=np.int64)
        for j in self.judgments:
            counts[order[j.item_id], LABEL_INDEX[j.choice]] += 1
        return list(order), counts

    def long_labels(self) -> LongLabels:
        """Judgments as integer arrays. Requires rater ids."""
        if not self.has_rater_ids:
            raise ValueError(f"{self.name}: judgments have no rater ids")
        item_ids, _ = self.label_counts()
        item_pos = {k: i for i, k in enumerate(item_ids)}
        rater_ids = self.raters()
        rater_pos = {k: i for i, k in enumerate(rater_ids)}
        return LongLabels(
            item_ids=item_ids,
            rater_ids=rater_ids,
            item=np.array([item_pos[j.item_id] for j in self.judgments], dtype=np.int64),
            rater=np.array([rater_pos[j.rater_id] for j in self.judgments], dtype=np.int64),
            label=np.array([LABEL_INDEX[j.choice] for j in self.judgments], dtype=np.int64),
        )

    # Flat JSON-lines interchange format: one judgment per line with its item's fields.

    def to_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            for j in self.judgments:
                fh.write(json.dumps(_flat_row(self.items[j.item_id], j), ensure_ascii=False))
                fh.write("\n")

    @classmethod
    def from_jsonl(cls, path: Path, name: str | None = None) -> PreferenceSet:
        with path.open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        return cls.from_rows(rows, name=name or path.stem)

    @classmethod
    def from_rows(cls, rows: Iterable[dict[str, Any]], name: str) -> PreferenceSet:
        items: dict[str, Item] = {}
        judgments: list[Judgment] = []
        max_strength = 0
        for row in rows:
            item = Item(
                item_id=str(row["item_id"]),
                prompt=row["prompt"],
                response_a=row["response_a"],
                response_b=row["response_b"],
                source_a=row.get("source_a"),
                source_b=row.get("source_b"),
                split=row.get("split"),
                shared_context=row.get("shared_context", True),
            )
            known = items.setdefault(item.item_id, item)
            if known != item:
                raise ValueError(f"item {item.item_id} appears with different content")
            shown = row.get("shown_first")
            strength = row.get("strength")
            judgments.append(
                Judgment(
                    item_id=item.item_id,
                    choice=Choice(row["choice"]),
                    rater_id=row.get("rater_id"),
                    strength=strength,
                    shown_first=Choice(shown) if shown else None,
                )
            )
            max_strength = max(max_strength, strength or 0)
        return cls(name=name, items=items, judgments=judgments, max_strength=max_strength or None)


def _flat_row(item: Item, j: Judgment) -> dict[str, Any]:
    return {
        "item_id": item.item_id,
        "prompt": item.prompt,
        "response_a": item.response_a,
        "response_b": item.response_b,
        "source_a": item.source_a,
        "source_b": item.source_b,
        "split": item.split,
        "shared_context": item.shared_context,
        "rater_id": j.rater_id,
        "choice": j.choice.value,
        "strength": j.strength,
        "shown_first": j.shown_first.value if j.shown_first else None,
    }
