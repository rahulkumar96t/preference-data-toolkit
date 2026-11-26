"""End-to-end quality report: real datasets plus the seeded synthetic benchmark.

Writes ``metrics.json`` (every number), ``summary.md`` (the headline tables) and
``summary.png`` (three small panels) into the output folder.
"""

from __future__ import annotations

import json
import platform
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from . import __version__, agreement, bias
from .aggregate import accuracy, agreement_between, dawid_skene, majority_vote
from .datasets import REMOTE_FILES, load_dataset
from .export import ExportConfig, build_pairs
from .ranking import bradley_terry, matches_from, rank
from .schema import Choice, PreferenceSet
from .stats import rank_correlations
from .synthetic import SynthConfig, generate

EXPORT_CONFIGS: dict[str, ExportConfig] = {
    "default": ExportConfig(aggregator="majority", max_chars=6000),
    "strict": ExportConfig(aggregator="majority", min_agreement=0.75, min_raters=3, max_chars=6000),
}


@contextmanager
def _timed(times: dict[str, float], name: str) -> Iterator[None]:
    start = time.perf_counter()
    yield
    times[name] = round(time.perf_counter() - start, 3)


def analyse(pset: PreferenceSet, *, n_boot: int = 1000, seed: int = 0) -> dict[str, Any]:
    """All checks that apply to one preference set (some need rater ids or sources)."""
    times: dict[str, float] = {}
    out: dict[str, Any] = {
        "name": pset.name,
        "items": len(pset.items),
        "judgments": len(pset.judgments),
        "n_raters": len(pset.raters()) if pset.has_rater_ids else None,
        "splits": _count(it.split for it in pset.items.values()),
        "notes": {k: v for k, v in pset.meta.items() if k != "source_names"},
    }
    with _timed(times, "agreement"):
        out["agreement"] = agreement.summarize(pset, min_shared=10)
    with _timed(times, "bias"):
        out["length_bias"] = bias.length_bias(pset)
        out["position_bias"] = bias.position_bias(pset)
        if pset.has_rater_ids:
            out["rater_outliers"] = bias.rater_summary(bias.rater_outliers(pset))
    with _timed(times, "aggregation"):
        votes = majority_vote(pset)
        agg: dict[str, Any] = {
            "majority_ties": sum(v is Choice.TIE for v in votes.labels.values()),
        }
        if pset.reference:
            decisive = {k: v for k, v in pset.reference.items() if v is not Choice.TIE}
            agg["reference_ties"] = len(pset.reference) - len(decisive)
            agg["majority_vs_reference"] = agreement_between(votes.labels, pset.reference)
            agg["majority_vs_decisive_reference"] = agreement_between(votes.labels, decisive)
        if pset.has_rater_ids:
            ds = dawid_skene(pset)
            acc = np.array(list(ds.rater_accuracy().values()))
            agg["dawid_skene"] = {
                "iterations": ds.n_iter,
                "converged": ds.converged,
                "class_priors": dict(
                    zip(("a", "tie", "b"), np.round(ds.priors, 4).tolist(), strict=True)
                ),
                "same_label_as_majority": agreement_between(votes.labels, ds.labels()),
                "rater_accuracy": {
                    "median": round(float(np.median(acc)), 4),
                    "min": round(float(acc.min()), 4),
                    "max": round(float(acc.max()), 4),
                },
            }
        out["aggregation"] = agg
    if pset.has_sources:
        with _timed(times, "ranking"):
            ranking = rank(matches_from(pset), n_boot=n_boot, seed=seed)
            out["ranking"] = {
                "matches": ranking.n_matches,
                "prompts": ranking.n_groups,
                "bootstrap_replicates": ranking.n_boot,
                "table": ranking.table(),
                "bt_vs_elo": rank_correlations(ranking.bt, ranking.elo),
            }
    with _timed(times, "export"):
        out["export"] = {
            name: {"config": asdict(cfg), **build_pairs(pset, cfg).summary()}
            for name, cfg in EXPORT_CONFIGS.items()
        }
    out["seconds"] = times
    return out


def synthetic_benchmark(seeds: int = 20) -> dict[str, Any]:
    """Planted-truth checks repeated over ``seeds`` seeds of the generator."""
    base = SynthConfig()
    scenarios = {
        "planted_bad_raters": base,
        "careful_and_noisy_only": replace(base, rater_counts={"careful": 20, "noisy": 10}),
    }
    out: dict[str, Any] = {"seeds": seeds, "config": base.as_dict(), "aggregation": {}}
    for name, cfg in scenarios.items():
        mv_acc, ds_acc = [], []
        for seed in range(seeds):
            data = generate(replace(cfg, seed=seed))
            mv_acc.append(accuracy(majority_vote(data.pset).labels, data.truth))
            ds_acc.append(accuracy(dawid_skene(data.pset).labels(), data.truth))
        diff = np.array(ds_acc) - np.array(mv_acc)
        out["aggregation"][name] = {
            "rater_counts": cfg.rater_counts,
            "majority_accuracy": _mean_sd(mv_acc),
            "dawid_skene_accuracy": _mean_sd(ds_acc),
            "difference": {**_mean_sd(diff), "min": round(float(diff.min()), 4)},
            "seeds_where_dawid_skene_better": int((diff > 0).sum()),
            "per_seed": {"majority": _r(mv_acc), "dawid_skene": _r(ds_acc)},
        }
    out["rater_recovery"] = _rater_recovery(base, seeds)
    out["ranking"] = {
        "default_8_sources_sd_1.0": _ranking_recovery(base, seeds),
        "close_12_sources_sd_0.3": _ranking_recovery(
            replace(base, n_sources=12, strength_sd=0.3), seeds
        ),
    }
    seed0 = generate(base).pset
    length = bias.length_bias(seed0)
    out["planted_bias_seed0"] = {
        "position": bias.position_bias(seed0)["first_shown_wins"],
        "longer_wins": length["longer_wins"],
        "length_slope_per_doubling": length["logit_slope_per_doubling"],
        "length_slope_p_value": length["slope_p_value"],
    }
    return out


def _rater_recovery(cfg: SynthConfig, seeds: int) -> dict[str, Any]:
    """How well Dawid-Skene accuracies and outlier flags find the planted rater kinds."""
    spearman = []
    flags: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    totals: dict[str, int] = defaultdict(int)
    for seed in range(seeds):
        data = generate(replace(cfg, seed=seed))
        ds = dawid_skene(data.pset)
        estimated = ds.rater_accuracy()
        actual: dict[str, list[bool]] = defaultdict(list)
        for j in data.pset.judgments:
            actual[j.rater_id].append(j.choice is data.truth[j.item_id])  # type: ignore[index]
        raters = sorted(actual)
        spearman.append(
            rank_correlations(
                np.array([estimated[r] for r in raters]),
                np.array([np.mean(actual[r]) for r in raters]),
            )["spearman"]
        )
        for s in bias.rater_outliers(data.pset):
            kind = data.rater_kind[s.rater_id]
            totals[kind] += 1
            for f in s.flags or ("none",):
                flags[kind][f] += 1
    return {
        "dawid_skene_vs_actual_accuracy_spearman": _mean_sd(spearman),
        "flag_rate_by_kind": {
            kind: {f: round(n / totals[kind], 3) for f, n in sorted(flags[kind].items())}
            for kind in sorted(totals)
        },
        "rater_instances": dict(totals),
    }


def _ranking_recovery(cfg: SynthConfig, seeds: int) -> dict[str, Any]:
    """Kendall tau between fitted Bradley-Terry strengths and the planted ones."""
    taus: dict[str, list[float]] = defaultdict(list)
    for seed in range(seeds):
        data = generate(replace(cfg, seed=seed))
        sources = sorted(data.strengths)
        true = np.array([data.strengths[s] for s in sources])
        labelings = {
            "raw_judgments": None,
            "majority_labels": majority_vote(data.pset).labels,
            "dawid_skene_labels": dawid_skene(data.pset).labels(),
            "true_labels": data.truth,
        }
        for name, labels in labelings.items():
            fitted = bradley_terry(matches_from(data.pset, labels).wins())
            taus[name].append(rank_correlations(fitted, true)["kendall_tau"])
    return {
        "n_sources": cfg.n_sources,
        "strength_sd": cfg.strength_sd,
        "kendall_tau": {k: _mean_sd(v) for k, v in taus.items()},
    }


def run_report(
    out_dir: Path,
    data_dir: Path = Path("data"),
    datasets: tuple[str, ...] = ("helpsteer2", "mtbench"),
    *,
    n_boot: int = 1000,
    seeds: int = 20,
) -> dict[str, Any]:
    from .plots import summary_figure

    started = time.perf_counter()
    metrics: dict[str, Any] = {"environment": environment(), "datasets": {}}
    for spec in datasets:
        load_start = time.perf_counter()
        pset = load_dataset(spec, data_dir)
        load_seconds = round(time.perf_counter() - load_start, 3)
        result = analyse(pset, n_boot=n_boot)
        result["seconds"] = {"load": load_seconds, **result["seconds"]}
        key = spec.partition(":")[0]
        if key in REMOTE_FILES:
            remote = REMOTE_FILES[key]
            result["source"] = {
                "url": remote.url,
                "sha256": remote.sha256,
                "licence": remote.licence,
            }
        metrics["datasets"][pset.name] = result
    if seeds > 0:
        synth_start = time.perf_counter()
        metrics["synthetic"] = synthetic_benchmark(seeds)
        metrics["synthetic"]["seconds"] = round(time.perf_counter() - synth_start, 3)
    metrics["total_seconds"] = round(time.perf_counter() - started, 3)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(summary_markdown(metrics), encoding="utf-8")
    summary_figure(metrics, out_dir / "summary.png")
    return metrics


def environment() -> dict[str, str]:
    return {
        "prefkit": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "machine": f"{platform.system()} {platform.machine()}",
        "processor": platform.processor() or "unknown",
    }


def summary_markdown(metrics: dict[str, Any]) -> str:
    lines = ["# Preference data quality summary", ""]
    lines += [
        "Output of `prefkit report`; every number is in `metrics.json`.",
        "",
        "## Agreement",
        "",
        "| dataset | items (2+ judgments) | judgments | Fleiss kappa | alpha nominal | "
        "alpha ordinal | pair agreement (all / decisive) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, d in metrics["datasets"].items():
        a = d["agreement"]
        k = a["krippendorff_alpha"]
        pa = a["pair_agreement"]
        lines.append(
            f"| {name} | {a['items_with_2plus_judgments']} | {a['judgments']} | "
            f"{a['fleiss_kappa_3class']:.3f} | {k['nominal_3class']:.3f} | "
            f"{k['ordinal_signed']:.3f} | {pa['all']:.3f} / {pa['decisive']:.3f} |"
        )
    lines += [
        "",
        "## Bias",
        "",
        "| dataset | longer response wins | logit slope per doubling (p) | first-shown wins (p) |",
        "|---|---:|---:|---:|",
    ]
    for name, d in metrics["datasets"].items():
        lw = d["length_bias"]["longer_wins"]
        fw = d["position_bias"]["first_shown_wins"]
        lines.append(
            f"| {name} | {lw['rate']:.3f} ({lw['n']}) | "
            f"{d['length_bias']['logit_slope_per_doubling']:.3f} "
            f"({d['length_bias']['slope_p_value']:.2g}) | "
            f"{fw['rate']:.3f} ({fw['p_value_vs_half']:.2g}) |"
        )
    for name, d in metrics["datasets"].items():
        if "ranking" not in d:
            continue
        lines += [
            "",
            f"## Ranking ({name}, {d['ranking']['bootstrap_replicates']} prompt-level bootstraps)",
            "",
            "| rank | source | Bradley-Terry | 95 % CI | Elo | 95 % CI |",
            "|---:|---|---:|---|---:|---|",
        ]
        for row in d["ranking"]["table"]:
            lines.append(
                f"| {row['rank']} | {row['source']} | {row['bt']:.0f} | "
                f"{row['bt_ci95'][0]:.0f}-{row['bt_ci95'][1]:.0f} | {row['elo']:.0f} | "
                f"{row['elo_ci95'][0]:.0f}-{row['elo_ci95'][1]:.0f} |"
            )
    lines += ["", "## Export (pairs written / items in)", ""]
    for name, d in metrics["datasets"].items():
        for cfg_name, e in d["export"].items():
            removed = ", ".join(f"{s['name']}: {s['removed']}" for s in e["steps"] if s["removed"])
            lines.append(f"- {name} `{cfg_name}`: {e['pairs_out']} / {e['items_in']} ({removed})")
    syn = metrics.get("synthetic")
    if syn:
        lines += [
            "",
            f"## Synthetic benchmark ({syn['seeds']} seeds)",
            "",
            "| scenario | majority vote | Dawid-Skene | difference | seeds DS better |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, s in syn["aggregation"].items():
            lines.append(
                f"| {name} | {s['majority_accuracy']['mean']:.3f} | "
                f"{s['dawid_skene_accuracy']['mean']:.3f} | "
                f"{s['difference']['mean']:+.3f} ± {s['difference']['sd']:.3f} | "
                f"{s['seeds_where_dawid_skene_better']}/{syn['seeds']} |"
            )
        lines += ["", "| ranking setting | " + " | ".join(_TAU_COLUMNS) + " |"]
        lines.append("|---|" + "---:|" * len(_TAU_COLUMNS))
        for name, r in syn["ranking"].items():
            taus = r["kendall_tau"]
            lines.append(
                f"| {name} | " + " | ".join(f"{taus[c]['mean']:.3f}" for c in _TAU_COLUMNS) + " |"
            )
    lines.append("")
    return "\n".join(lines)


_TAU_COLUMNS = ("raw_judgments", "majority_labels", "dawid_skene_labels", "true_labels")


def _count(values: Any) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for v in values:
        counts[str(v)] += 1
    return dict(sorted(counts.items()))


def _mean_sd(values: Any) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": round(float(arr.mean()), 4), "sd": round(sd, 4)}


def _r(values: list[float]) -> list[float]:
    return [round(float(v), 4) for v in values]
