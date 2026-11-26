"""Shared test helpers: fixture paths and a tiny preference-set builder."""

from __future__ import annotations

from pathlib import Path

from prefkit.schema import Choice, Item, Judgment, PreferenceSet

FIXTURES = Path(__file__).parent / "fixtures"
# Raw-format samples of the two public datasets (CC-BY-4.0), see README "Testing".
HELPSTEER2_SAMPLE = FIXTURES / "helpsteer2_preference_sample.jsonl.gz"
MTBENCH_SAMPLE = FIXTURES / "mtbench_human_sample.parquet"


def make_set(rows: list[tuple[str, str, str, str | None]], **item_overrides: Item) -> PreferenceSet:
    """Tiny preference set from (item_id, rater, choice, shown_first) rows.

    Item texts default to distinct short strings; pass ``item_id=Item(...)`` to override.
    """
    items: dict[str, Item] = {}
    judgments = []
    for item_id, rater, choice, shown in rows:
        items.setdefault(
            item_id,
            item_overrides.get(
                item_id,
                Item(item_id, f"prompt {item_id}", f"answer a {item_id}", f"answer b {item_id}"),
            ),
        )
        judgments.append(
            Judgment(item_id, Choice(choice), rater, shown_first=Choice(shown) if shown else None)
        )
    return PreferenceSet("test", items, judgments)
