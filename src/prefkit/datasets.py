"""Download pinned public preference datasets and adapt them to the internal schema.

Files come from a fixed Hugging Face commit (``resolve/<sha>/``, never ``main``) and are
checked against a SHA-256 before use. They land in the gitignored ``data/raw`` folder.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .schema import Choice, Item, Judgment, PreferenceSet


@dataclass(frozen=True)
class RemoteFile:
    key: str
    filename: str
    url: str
    sha256: str
    size: int
    licence: str
    homepage: str


HF = "https://huggingface.co/datasets"
HELPSTEER2_REVISION = "990b2711a36180dd19d9c94b8627844866f8982a"
MTBENCH_REVISION = "f7d2896d2cc5d80f8b55c2bbc722613555233c25"

REMOTE_FILES: dict[str, RemoteFile] = {
    "helpsteer2": RemoteFile(
        key="helpsteer2",
        filename="helpsteer2_preference.jsonl.gz",
        url=f"{HF}/nvidia/HelpSteer2/resolve/{HELPSTEER2_REVISION}/preference/preference.jsonl.gz",
        sha256="a5cd48600fb7a330cf0ccc8f59051e24e8f236907c379f42eff1ba18da55204b",
        size=15_339_272,
        licence="CC-BY-4.0",
        homepage=f"{HF}/nvidia/HelpSteer2",
    ),
    "mtbench": RemoteFile(
        key="mtbench",
        filename="mtbench_human_judgments.parquet",
        url=(
            f"{HF}/lmsys/mt_bench_human_judgments/resolve/{MTBENCH_REVISION}"
            "/data/human-00000-of-00001-25f4910818759289.parquet"
        ),
        sha256="4877bc46a40929f4082c3c79593700fb897b1d6c7f4c473032694a01322f5769",
        size=738_612,
        licence="CC-BY-4.0",
        homepage=f"{HF}/lmsys/mt_bench_human_judgments",
    ),
}


class ChecksumError(RuntimeError):
    """A downloaded file does not have the pinned SHA-256."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raw_path(key: str, data_dir: Path) -> Path:
    return data_dir / "raw" / REMOTE_FILES[key].filename


def download(key: str, data_dir: Path, url: str | None = None) -> Path:
    """Fetch one pinned file into ``data_dir/raw`` unless a verified copy is already there."""
    spec = REMOTE_FILES[key]
    target = raw_path(key, data_dir)
    if target.exists() and sha256_of(target) == spec.sha256:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url or spec.url, headers={"User-Agent": "prefkit"})
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != spec.sha256:
            raise ChecksumError(
                f"{spec.filename}: expected sha256 {spec.sha256}, got {digest.hexdigest()}"
            )
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target


# --- HelpSteer2 preference subset -------------------------------------------------------------


def load_helpsteer2(path: Path, splits: Iterable[str] = ("train", "val")) -> PreferenceSet:
    """HelpSteer2 preference pairs with every individual preference as a judgment.

    Each rater gave a strength from -3 (response 1 much better) to +3 (response 2 much
    better). Response 1 becomes A. Rater identities are not published, so ``rater_id`` is None.
    The published ``preference_strength`` (aggregated by the dataset authors) is kept as the
    reference label. The raters saw the responses labelled "Response 1" and "Response 2"; the
    adapter assumes response 1 was shown first.
    """
    wanted = set(splits)
    items: dict[str, Item] = {}
    judgments: list[Judgment] = []
    reference: dict[str, Choice] = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for row_no, line in enumerate(fh):
            row = json.loads(line)
            if row["split"] not in wanted:
                continue
            item_id = f"hs2-{row_no:05d}"
            items[item_id] = Item(
                item_id=item_id,
                prompt=row["prompt"],
                response_a=row["response_1"],
                response_b=row["response_2"],
                split=row["split"],
            )
            reference[item_id] = _sign_to_choice(row["preference_strength"])
            for pref in row["all_preferences_unprocessed"]:
                value = int(pref["strength"])
                judgments.append(
                    Judgment(
                        item_id=item_id,
                        choice=_sign_to_choice(value),
                        strength=abs(value),
                        shown_first=Choice.A,
                    )
                )
    name = "helpsteer2" if wanted == {"train", "val"} else f"helpsteer2:{'+'.join(sorted(wanted))}"
    return PreferenceSet(
        name=name, items=items, judgments=judgments, max_strength=3, reference=reference
    )


def _sign_to_choice(value: float) -> Choice:
    if value < 0:
        return Choice.A
    if value > 0:
        return Choice.B
    return Choice.TIE


# --- MT-bench human judgments -----------------------------------------------------------------


def load_mtbench(path: Path, *, anonymise_sources: bool = True) -> PreferenceSet:
    """MT-bench expert judgments: one row per (judge, question, turn, model pair).

    An item is a question, a turn and an unordered model pair; A is the model whose id sorts
    first. ``shown_first`` is the model the row lists as ``model_a`` (the dataset stores both
    orders for the same pair, which suggests the stored order is the display order; the card
    does not say so explicitly). For turn 2 each model answers a follow-up to its *own* first
    answer, so those items get ``shared_context=False``.

    With ``anonymise_sources`` the six model names become ``model-1`` .. ``model-6`` in
    alphabetical order of the original names; ``meta["source_names"]`` keeps the mapping.
    """
    table = pq.read_table(
        path,
        columns=[
            "question_id",
            "model_a",
            "model_b",
            "winner",
            "judge",
            "conversation_a",
            "conversation_b",
            "turn",
        ],
    )
    rows = table.to_pylist()
    names = sorted({r["model_a"] for r in rows} | {r["model_b"] for r in rows})
    alias = {n: (f"model-{i + 1}" if anonymise_sources else n) for i, n in enumerate(names)}

    items: dict[str, Item] = {}
    judgments: list[Judgment] = []
    seen: set[tuple[str, str]] = set()
    duplicates = 0
    for r in rows:
        turn = int(r["turn"])
        ma, mb = alias[r["model_a"]], alias[r["model_b"]]
        if ma == mb:
            raise ValueError(f"row compares {ma} with itself")
        lo, hi = sorted((ma, mb))
        conv = {ma: r["conversation_a"], mb: r["conversation_b"]}
        item_id = f"mtb-q{r['question_id']}-t{turn}-{lo}-{hi}"
        if item_id not in items:
            items[item_id] = Item(
                item_id=item_id,
                prompt=_mtbench_prompt(conv[lo], turn),
                response_a=_assistant_turn(conv[lo], turn),
                response_b=_assistant_turn(conv[hi], turn),
                source_a=lo,
                source_b=hi,
                split=f"turn{turn}",
                shared_context=turn == 1,
            )
        if (item_id, r["judge"]) in seen:
            duplicates += 1
            continue
        seen.add((item_id, r["judge"]))
        side_of = {lo: Choice.A, hi: Choice.B}
        outcome = {"model_a": side_of[ma], "model_b": side_of[mb], "tie": Choice.TIE}
        if r["winner"] not in outcome:
            raise ValueError(f"unexpected winner value {r['winner']!r}")
        judgments.append(
            Judgment(
                item_id=item_id,
                choice=outcome[r["winner"]],
                rater_id=r["judge"],
                shown_first=side_of[ma],
            )
        )
    meta: dict[str, Any] = {"duplicate_judgments_dropped": duplicates}
    if anonymise_sources:
        meta["source_names"] = {v: k for k, v in alias.items()}
    return PreferenceSet(name="mtbench", items=items, judgments=judgments, meta=meta)


def _assistant_turn(conversation: list[dict[str, str]], turn: int) -> str:
    return conversation[2 * turn - 1]["content"]


def _mtbench_prompt(conversation: list[dict[str, str]], turn: int) -> str:
    if turn == 1:
        return conversation[0]["content"]
    return f"{conversation[0]['content']}\n\n[follow-up] {conversation[2]['content']}"


# --- dispatch ---------------------------------------------------------------------------------


def load_dataset(spec: str, data_dir: Path = Path("data")) -> PreferenceSet:
    """Load a preference set by name.

    ``helpsteer2`` (``:train`` / ``:val`` for one split), ``mtbench``, ``synthetic``
    (``:<seed>`` for another seed), or a path to a flat JSON-lines file in the schema of
    ``PreferenceSet.to_jsonl``.
    """
    name, _, option = spec.partition(":")
    if name == "helpsteer2":
        path = _require(raw_path("helpsteer2", data_dir))
        return load_helpsteer2(path, (option,) if option else ("train", "val"))
    if name == "mtbench":
        return load_mtbench(_require(raw_path("mtbench", data_dir)))
    if name == "synthetic":
        from .synthetic import SynthConfig, generate

        return generate(SynthConfig(seed=int(option or 0))).pset
    path = Path(spec)
    if path.suffix == ".jsonl" and path.exists():
        return PreferenceSet.from_jsonl(path)
    raise ValueError(f"unknown dataset {spec!r} (helpsteer2, mtbench, synthetic or a .jsonl path)")


def _require(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `prefkit download` first")
    return path
