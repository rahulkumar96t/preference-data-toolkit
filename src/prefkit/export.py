"""Filtered export to DPO (prompt / chosen / rejected) and reward-model pair JSON lines.

Filters run in a fixed order and each one records how many items it removed, so the summary
shows where the data went.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from .aggregate import Aggregate, dawid_skene, majority_vote
from .schema import Choice, PreferenceSet

Aggregator = Literal["majority", "dawid-skene", "reference"]


@dataclass(frozen=True)
class ExportConfig:
    aggregator: Aggregator = "majority"
    min_agreement: float = 0.0  # share of raters who agree with the aggregated label
    min_raters: int = 1
    max_chars: int | None = None  # prompt + longer response, in characters
    dedup: bool = True


@dataclass(frozen=True)
class PairRecord:
    item_id: str
    prompt: str
    chosen: str
    rejected: str
    agreement: float
    n_raters: int
    margin: float  # mean signed preference for the chosen side, in strength units


@dataclass(frozen=True)
class FilterStep:
    name: str
    removed: int
    remaining: int


@dataclass(frozen=True)
class ExportResult:
    records: list[PairRecord]
    steps: list[FilterStep]
    aggregator: str
    items_in: int

    def summary(self) -> dict[str, Any]:
        return {
            "aggregator": self.aggregator,
            "items_in": self.items_in,
            "steps": [asdict(s) for s in self.steps],
            "pairs_out": len(self.records),
        }


def aggregate(pset: PreferenceSet, aggregator: Aggregator) -> Aggregate:
    if aggregator == "majority":
        return majority_vote(pset)
    if aggregator == "dawid-skene":
        return dawid_skene(pset).as_aggregate(pset)
    if aggregator == "reference":
        if not pset.reference:
            raise ValueError(f"{pset.name} has no reference labels")
        votes = majority_vote(pset)
        by_item = pset.by_item()
        agreement = {
            i: sum(j.choice is label for j in by_item[i]) / len(by_item[i])
            for i, label in pset.reference.items()
        }
        return Aggregate(dict(pset.reference), agreement, votes.n_raters)
    raise ValueError(f"unknown aggregator {aggregator!r}")


def build_pairs(pset: PreferenceSet, config: ExportConfig | None = None) -> ExportResult:
    cfg = config or ExportConfig()
    agg = aggregate(pset, cfg.aggregator)
    by_item = pset.by_item()
    remaining = [i for i in pset.items if i in agg.labels]
    steps: list[FilterStep] = []

    def apply(name: str, keep: Callable[[str], bool]) -> None:
        nonlocal remaining
        kept = [i for i in remaining if keep(i)]
        steps.append(FilterStep(name, len(remaining) - len(kept), len(kept)))
        remaining = kept

    items = pset.items
    apply("context differs between responses", lambda i: items[i].shared_context)
    apply(
        "identical or empty responses",
        lambda i: (
            bool(items[i].response_a.strip())
            and bool(items[i].response_b.strip())
            and items[i].response_a.strip() != items[i].response_b.strip()
        ),
    )
    # Always on: a tie has no chosen and rejected side.
    apply("aggregated label is a tie", lambda i: agg.labels[i] is not Choice.TIE)
    if cfg.min_raters > 1:
        apply(f"fewer than {cfg.min_raters} raters", lambda i: agg.n_raters[i] >= cfg.min_raters)
    if cfg.min_agreement > 0:
        apply(
            f"agreement below {cfg.min_agreement:g}",
            lambda i: agg.agreement[i] >= cfg.min_agreement - 1e-9,
        )
    if cfg.max_chars is not None:
        limit = cfg.max_chars
        apply(
            f"longer than {limit} characters",
            lambda i: (
                len(items[i].prompt) + max(len(items[i].response_a), len(items[i].response_b))
                <= limit
            ),
        )
    if cfg.dedup:
        keep = _dedup(pset, remaining, agg.labels)
        apply("duplicate pair (same prompt and responses)", lambda i: i in keep)

    records = []
    for item_id in remaining:
        item, label = items[item_id], agg.labels[item_id]
        loser = Choice.B if label is Choice.A else Choice.A
        signed = [j.signed if label is Choice.A else -j.signed for j in by_item[item_id]]
        records.append(
            PairRecord(
                item_id=item_id,
                prompt=item.prompt,
                chosen=item.response(label),
                rejected=item.response(loser),
                agreement=round(agg.agreement[item_id], 4),
                n_raters=agg.n_raters[item_id],
                margin=round(sum(signed) / len(signed), 4),
            )
        )
    return ExportResult(records, steps, cfg.aggregator, items_in=len(pset.items))


def _dedup(pset: PreferenceSet, item_ids: list[str], labels: dict[str, Choice]) -> set[str]:
    """Keep the first item of each (prompt, {response, response}) group.

    If duplicates disagree on which response wins, the whole group is dropped.
    """
    groups: dict[tuple[str, frozenset[str]], list[str]] = {}
    for i in item_ids:
        item = pset.items[i]
        key = (item.prompt, frozenset((item.response_a, item.response_b)))
        groups.setdefault(key, []).append(i)
    keep: set[str] = set()
    for members in groups.values():
        winners = {pset.items[i].response(labels[i]) for i in members}
        if len(winners) == 1:
            keep.add(members[0])
    return keep


def write_jsonl(records: list[PairRecord], path: Path, fmt: Literal["dpo", "rm"]) -> None:
    """``dpo``: prompt / chosen / rejected only. ``rm``: plus id, agreement, raters, margin."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            row: dict[str, Any] = {"prompt": r.prompt, "chosen": r.chosen, "rejected": r.rejected}
            if fmt == "rm":
                row = {
                    "id": r.item_id,
                    **row,
                    "agreement": r.agreement,
                    "n_raters": r.n_raters,
                    "margin": r.margin,
                }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
