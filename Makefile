.PHONY: install data report export lint test clean

install:
	uv sync --locked

# HelpSteer2 preference (15 MB) and MT-bench human judgments (0.7 MB), pinned revisions, SHA-256 checked.
data:
	uv run prefkit download

report:
	uv run prefkit report --out reports

# Filtered training files for the next steps (reward model, DPO); written to data/exports/.
export:
	uv run prefkit export helpsteer2 --format dpo --out data/exports/helpsteer2_dpo.jsonl --max-chars 6000
	uv run prefkit export helpsteer2 --format rm --out data/exports/helpsteer2_rm.jsonl --max-chars 6000

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest -q

clean:
	rm -rf .pytest_cache .ruff_cache data/exports
