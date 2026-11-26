from __future__ import annotations

import json
from pathlib import Path

import pytest

from prefkit.cli import main


def _run(capsys: pytest.CaptureFixture[str], *args: str) -> dict:
    assert main(list(args)) == 0
    return json.loads(capsys.readouterr().out)


def test_report_end_to_end(data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    out = tmp_path / "reports"
    _run(
        capsys,
        "--data-dir",
        str(data_dir),
        "report",
        "--out",
        str(out),
        "--bootstrap",
        "30",
        "--seeds",
        "2",
    )
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics["datasets"]) == {"helpsteer2", "mtbench"}
    mtbench = metrics["datasets"]["mtbench"]
    assert mtbench["n_raters"] > 10 and mtbench["rater_outliers"]["raters"] == mtbench["n_raters"]
    assert "ranking" in mtbench and "dawid_skene" in mtbench["aggregation"]
    assert "majority_vs_reference" in metrics["datasets"]["helpsteer2"]["aggregation"]
    synthetic = metrics["synthetic"]["aggregation"]["planted_bad_raters"]
    assert synthetic["dawid_skene_accuracy"]["mean"] > synthetic["majority_accuracy"]["mean"]
    summary = (out / "summary.md").read_text()
    assert "| mtbench |" in summary and "Synthetic benchmark (2 seeds)" in summary
    png = out / "summary.png"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert png.stat().st_size < 300_000


def test_analysis_commands(data_dir: Path, capsys: pytest.CaptureFixture) -> None:
    base = ("--data-dir", str(data_dir))
    agreement = _run(capsys, *base, "agreement", "mtbench", "--min-shared", "3")
    assert agreement["items"] > 0 and "cohen_kappa_pairs" in agreement
    bias = _run(capsys, *base, "bias", "helpsteer2")
    assert "raters" not in bias and bias["position"]["judgments_with_known_order"] > 0
    aggregate = _run(capsys, *base, "aggregate", "mtbench")
    assert aggregate["dawid_skene"]["converged"]
    ranked = _run(capsys, *base, "rank", "mtbench", "--bootstrap", "20", "--show-names")
    assert all("name" in row for row in ranked["table"])


def test_export_and_synth_commands(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    out = tmp_path / "exports" / "hs2_dpo.jsonl"
    summary = _run(
        capsys,
        "--data-dir",
        str(data_dir),
        "export",
        "helpsteer2",
        "--out",
        str(out),
        "--min-agreement",
        "0.75",
        "--max-chars",
        "3000",
    )
    lines = out.read_text().splitlines()
    assert len(lines) == summary["pairs_out"] > 0
    assert json.loads(out.with_suffix(".summary.json").read_text())["pairs_out"] == len(lines)

    synth = tmp_path / "synthetic.jsonl"
    made = _run(capsys, "synth", "--out", str(synth), "--items", "50", "--seed", "2")
    assert made["judgments"] == 150
    rm = tmp_path / "synthetic_rm.jsonl"
    _run(
        capsys,
        "export",
        str(synth),
        "--format",
        "rm",
        "--aggregator",
        "dawid-skene",
        "--out",
        str(rm),
    )
    assert "margin" in json.loads(rm.read_text().splitlines()[0])


def test_cli_reports_missing_data(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["--data-dir", str(tmp_path), "agreement", "mtbench"]) == 2
    assert "prefkit download" in capsys.readouterr().err
