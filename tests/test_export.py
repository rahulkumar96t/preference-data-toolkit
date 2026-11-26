from __future__ import annotations

import json
from pathlib import Path

import pytest

from prefkit.export import ExportConfig, build_pairs, write_jsonl
from prefkit.schema import Choice, Item, Judgment, PreferenceSet


def _set() -> PreferenceSet:
    items = {
        "keep": Item("keep", "p1", "good", "bad"),
        "weak": Item("weak", "p2", "x", "y"),
        "tie": Item("tie", "p3", "u", "v"),
        "same": Item("same", "p4", "identical", "identical "),
        "long": Item("long", "p5", "z" * 500, "w"),
        "dup": Item("dup", "p1", "bad", "good"),  # same pair as "keep", order swapped
        "turn2": Item("turn2", "p6", "c", "d", shared_context=False),
    }
    j = [
        *(Judgment("keep", Choice.A, r, strength=3) for r in ("r1", "r2", "r3")),
        Judgment("weak", Choice.B, "r1", strength=1),
        Judgment("weak", Choice.B, "r2", strength=1),
        Judgment("weak", Choice.A, "r3", strength=2),
        Judgment("tie", Choice.A, "r1", strength=1),
        Judgment("tie", Choice.B, "r2", strength=1),
        *(Judgment("same", Choice.A, r, strength=1) for r in ("r1", "r2", "r3")),
        *(Judgment("long", Choice.A, r, strength=2) for r in ("r1", "r2", "r3")),
        *(Judgment("dup", Choice.B, r, strength=2) for r in ("r1", "r2", "r3")),
        *(Judgment("turn2", Choice.A, r, strength=1) for r in ("r1", "r2", "r3")),
    ]
    return PreferenceSet("export-test", items, j, max_strength=3)


def test_filters_run_in_order_and_are_counted() -> None:
    result = build_pairs(_set(), ExportConfig(min_agreement=0.75, max_chars=100))
    steps = {s.name: s.removed for s in result.steps}
    assert steps == {
        "context differs between responses": 1,
        "identical or empty responses": 1,
        "aggregated label is a tie": 1,
        "agreement below 0.75": 1,
        "longer than 100 characters": 1,
        "duplicate pair (same prompt and responses)": 1,
    }
    assert [r.item_id for r in result.records] == ["keep"]
    record = result.records[0]
    assert (record.chosen, record.rejected) == ("good", "bad")
    assert record.margin == pytest.approx(3.0)
    assert result.summary()["pairs_out"] == 1


def test_conflicting_duplicates_are_dropped_together() -> None:
    pset = _set()
    flipped = [
        Judgment("dup", Choice.A, j.rater_id, strength=2) if j.item_id == "dup" else j
        for j in pset.judgments
    ]
    conflict = PreferenceSet("c", pset.items, flipped)
    ids = [r.item_id for r in build_pairs(conflict).records]
    assert "keep" not in ids and "dup" not in ids
    assert "weak" in ids  # 2 of 3 agree; no agreement filter by default


def test_margin_counts_dissenting_raters() -> None:
    weak = next(r for r in build_pairs(_set()).records if r.item_id == "weak")
    assert weak.chosen == "y"
    assert weak.margin == pytest.approx((1 + 1 - 2) / 3)
    assert weak.agreement == pytest.approx(0.6667, abs=1e-4)


def test_reference_and_dawid_skene_aggregators() -> None:
    pset = _set()
    pset.reference = {i: Choice.B for i in pset.items}
    ref = build_pairs(pset, ExportConfig(aggregator="reference"))
    weak = next(r for r in ref.records if r.item_id == "weak")
    assert weak.chosen == "y" and weak.agreement == pytest.approx(0.6667, abs=1e-4)
    # With B everywhere, "keep" and "dup" now disagree on the winner and are both dropped.
    assert not {"keep", "dup"} & {r.item_id for r in ref.records}
    ds = build_pairs(_set(), ExportConfig(aggregator="dawid-skene"))
    assert ds.aggregator == "dawid-skene" and ds.records
    with pytest.raises(ValueError, match="no reference"):
        build_pairs(_set(), ExportConfig(aggregator="reference"))


def test_write_dpo_and_rm_formats(tmp_path: Path) -> None:
    records = build_pairs(_set()).records
    write_jsonl(records, tmp_path / "dpo.jsonl", "dpo")
    write_jsonl(records, tmp_path / "rm.jsonl", "rm")
    dpo = [json.loads(line) for line in (tmp_path / "dpo.jsonl").read_text().splitlines()]
    rm = [json.loads(line) for line in (tmp_path / "rm.jsonl").read_text().splitlines()]
    assert set(dpo[0]) == {"prompt", "chosen", "rejected"}
    assert set(rm[0]) == {"id", "prompt", "chosen", "rejected", "agreement", "n_raters", "margin"}
    assert len(dpo) == len(rm) == len(records)
