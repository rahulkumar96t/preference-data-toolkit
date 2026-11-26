"""``prefkit`` command line: download, synth, agreement, bias, aggregate, rank, export, report."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from . import agreement, bias
from .aggregate import agreement_between, dawid_skene, majority_vote
from .datasets import REMOTE_FILES, download, load_dataset
from .export import ExportConfig, build_pairs, write_jsonl
from .ranking import matches_from, rank
from .report import run_report
from .synthetic import SynthConfig, generate

DATASET_HELP = "helpsteer2[:train|:val], mtbench, synthetic[:seed] or a .jsonl file"


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if result is not None:
        print(json.dumps(result, indent=2, default=_json_default))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prefkit", description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="fetch pinned datasets into DATA_DIR/raw (sha256 checked)")
    p.add_argument("--dataset", choices=[*REMOTE_FILES, "all"], default="all")
    p.add_argument("--url", help="mirror URL for a single dataset; the checksum still applies")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("synth", help="write a seeded synthetic set as flat JSON lines")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--items", type=int, default=SynthConfig.n_items)
    p.add_argument("--raters-per-item", type=int, default=SynthConfig.raters_per_item)
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("agreement", help="Cohen / Fleiss / Krippendorff and item entropy")
    p.add_argument("dataset", help=DATASET_HELP)
    p.add_argument("--min-shared", type=int, default=10, help="min shared items for Cohen pairs")
    p.set_defaults(func=cmd_agreement)

    p = sub.add_parser("bias", help="length bias, position bias, rater outliers")
    p.add_argument("dataset", help=DATASET_HELP)
    p.add_argument("--min-judgments", type=int, default=20)
    p.set_defaults(func=cmd_bias)

    p = sub.add_parser("aggregate", help="majority vote vs Dawid-Skene")
    p.add_argument("dataset", help=DATASET_HELP)
    p.set_defaults(func=cmd_aggregate)

    p = sub.add_parser("rank", help="Bradley-Terry and Elo ratings with bootstrap intervals")
    p.add_argument("dataset", help=DATASET_HELP)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--show-names", action="store_true", help="print original source names")
    p.set_defaults(func=cmd_rank)

    p = sub.add_parser("export", help="filtered DPO or reward-model pairs as JSON lines")
    p.add_argument("dataset", help=DATASET_HELP)
    p.add_argument("--format", choices=["dpo", "rm"], default="dpo")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--aggregator", choices=["majority", "dawid-skene", "reference"], default="majority"
    )
    p.add_argument("--min-agreement", type=float, default=0.0)
    p.add_argument("--min-raters", type=int, default=1)
    p.add_argument("--max-chars", type=int, default=None)
    p.add_argument("--no-dedup", action="store_true")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("report", help="all checks: metrics.json, summary.md, summary.png")
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--datasets", default="helpsteer2,mtbench", help="comma-separated")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seeds", type=int, default=20, help="synthetic benchmark seeds (0 = skip)")
    p.set_defaults(func=cmd_report)
    return parser


def cmd_download(args: argparse.Namespace) -> dict[str, Any]:
    keys = list(REMOTE_FILES) if args.dataset == "all" else [args.dataset]
    if args.url and len(keys) != 1:
        raise ValueError("--url needs a single --dataset")
    out = {}
    for key in keys:
        start = time.perf_counter()
        path = download(key, args.data_dir, url=args.url)
        out[key] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": REMOTE_FILES[key].sha256,
            "licence": REMOTE_FILES[key].licence,
            "seconds": round(time.perf_counter() - start, 2),
        }
    return out


def cmd_synth(args: argparse.Namespace) -> dict[str, Any]:
    cfg = SynthConfig(seed=args.seed, n_items=args.items, raters_per_item=args.raters_per_item)
    data = generate(cfg)
    data.pset.to_jsonl(args.out)
    return {"path": str(args.out), "items": len(data.pset.items), "judgments": len(data.pset)}


def cmd_agreement(args: argparse.Namespace) -> dict[str, Any]:
    pset = load_dataset(args.dataset, args.data_dir)
    return agreement.summarize(pset, min_shared=args.min_shared)


def cmd_bias(args: argparse.Namespace) -> dict[str, Any]:
    pset = load_dataset(args.dataset, args.data_dir)
    out: dict[str, Any] = {
        "length": bias.length_bias(pset),
        "position": bias.position_bias(pset),
    }
    if pset.has_rater_ids:
        out["raters"] = bias.rater_summary(
            bias.rater_outliers(pset, min_judgments=args.min_judgments)
        )
    return out


def cmd_aggregate(args: argparse.Namespace) -> dict[str, Any]:
    pset = load_dataset(args.dataset, args.data_dir)
    votes = majority_vote(pset)
    out: dict[str, Any] = {"items": len(votes.labels)}
    if pset.reference:
        out["majority_vs_reference"] = agreement_between(votes.labels, pset.reference)
    if pset.has_rater_ids:
        ds = dawid_skene(pset)
        accuracy = ds.rater_accuracy()
        order = sorted(accuracy, key=accuracy.get)  # type: ignore[arg-type]
        out["dawid_skene"] = {
            "iterations": ds.n_iter,
            "converged": ds.converged,
            "same_label_as_majority": agreement_between(votes.labels, ds.labels()),
            "lowest_rater_accuracy": {r: round(accuracy[r], 3) for r in order[:5]},
            "highest_rater_accuracy": {r: round(accuracy[r], 3) for r in order[-5:]},
        }
    return out


def cmd_rank(args: argparse.Namespace) -> dict[str, Any]:
    pset = load_dataset(args.dataset, args.data_dir)
    ranking = rank(matches_from(pset), n_boot=args.bootstrap, seed=args.seed)
    table = ranking.table()
    names = pset.meta.get("source_names", {})
    if args.show_names and names:
        for row in table:
            row["name"] = names[row["source"]]
    return {"matches": ranking.n_matches, "prompts": ranking.n_groups, "table": table}


def cmd_export(args: argparse.Namespace) -> dict[str, Any]:
    pset = load_dataset(args.dataset, args.data_dir)
    cfg = ExportConfig(
        aggregator=args.aggregator,
        min_agreement=args.min_agreement,
        min_raters=args.min_raters,
        max_chars=args.max_chars,
        dedup=not args.no_dedup,
    )
    result = build_pairs(pset, cfg)
    write_jsonl(result.records, args.out, args.format)
    summary = {"dataset": pset.name, "format": args.format, "config": asdict(cfg)}
    summary |= result.summary()
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary | {"path": str(args.out)}


def cmd_report(args: argparse.Namespace) -> dict[str, Any]:
    datasets = tuple(d for d in args.datasets.split(",") if d)
    metrics = run_report(args.out, args.data_dir, datasets, n_boot=args.bootstrap, seeds=args.seeds)
    return {"out": str(args.out), "total_seconds": metrics["total_seconds"]}


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


if __name__ == "__main__":
    raise SystemExit(main())
