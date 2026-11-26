from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from helpers import HELPSTEER2_SAMPLE, MTBENCH_SAMPLE

from prefkit import datasets
from prefkit.datasets import ChecksumError, download, load_dataset, load_helpsteer2, load_mtbench
from prefkit.schema import Choice


def test_helpsteer2_adapter_maps_every_individual_preference() -> None:
    pset = load_helpsteer2(HELPSTEER2_SAMPLE)
    with gzip.open(HELPSTEER2_SAMPLE, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    assert len(pset.items) == len(rows)
    assert len(pset.judgments) == sum(len(r["all_preferences_unprocessed"]) for r in rows)
    assert pset.max_strength == 3
    assert not pset.has_rater_ids
    first = pset.by_item()["hs2-00000"]
    for judgment, pref in zip(first, rows[0]["all_preferences_unprocessed"], strict=True):
        assert judgment.signed == -pref["strength"]  # negative strength = response 1 (A) better
        assert judgment.shown_first is Choice.A
    zero = [r for r in rows if r["preference_strength"] == 0]
    assert sum(c is Choice.TIE for c in pset.reference.values()) == len(zero)
    val = load_helpsteer2(HELPSTEER2_SAMPLE, splits=("val",))
    assert val.name == "helpsteer2:val"
    assert {it.split for it in val.items.values()} == {"val"}


def test_mtbench_adapter_canonical_items_and_order() -> None:
    pset = load_mtbench(MTBENCH_SAMPLE)
    assert pset.has_rater_ids and pset.has_sources
    sources = {s for it in pset.items.values() for s in (it.source_a, it.source_b)}
    assert sources == set(pset.meta["source_names"])
    assert all(s.startswith("model-") for s in sources)
    for item in pset.items.values():
        assert item.source_a < item.source_b  # type: ignore[operator]
        assert item.shared_context is (item.split == "turn1")
    # Both display orders occur, and the slot is recorded per judgment.
    assert {j.shown_first for j in pset.judgments} == {Choice.A, Choice.B}
    assert {j.choice for j in pset.judgments} == {Choice.A, Choice.B, Choice.TIE}
    named = load_mtbench(MTBENCH_SAMPLE, anonymise_sources=False)
    assert "source_names" not in named.meta
    assert [j.choice for j in named.judgments] == [j.choice for j in pset.judgments]


def test_download_verifies_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = MTBENCH_SAMPLE.read_bytes()
    spec = replace(
        datasets.REMOTE_FILES["mtbench"],
        url=MTBENCH_SAMPLE.resolve().as_uri(),
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
    )
    monkeypatch.setitem(datasets.REMOTE_FILES, "mtbench", spec)
    path = download("mtbench", tmp_path)
    assert path.read_bytes() == payload
    assert download("mtbench", tmp_path) == path  # verified copy is reused

    bad = replace(spec, filename="other.parquet", sha256="0" * 64)
    monkeypatch.setitem(datasets.REMOTE_FILES, "mtbench", bad)
    with pytest.raises(ChecksumError):
        download("mtbench", tmp_path)
    assert not (tmp_path / "raw" / "other.parquet").exists()
    assert not list((tmp_path / "raw").glob("*.part"))


def test_load_dataset_dispatch(data_dir: Path, tmp_path: Path) -> None:
    assert load_dataset("helpsteer2", data_dir).name == "helpsteer2"
    assert load_dataset("mtbench", data_dir).name == "mtbench"
    assert load_dataset("synthetic:4", data_dir).name == "synthetic(seed=4)"
    path = tmp_path / "own.jsonl"
    load_dataset("mtbench", data_dir).to_jsonl(path)
    assert len(load_dataset(str(path), data_dir)) == len(load_dataset("mtbench", data_dir))
    with pytest.raises(FileNotFoundError, match="prefkit download"):
        load_dataset("mtbench", tmp_path / "empty")
    with pytest.raises(ValueError, match="unknown dataset"):
        load_dataset("nope", data_dir)
