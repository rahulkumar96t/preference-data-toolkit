from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from helpers import HELPSTEER2_SAMPLE, MTBENCH_SAMPLE

from prefkit.datasets import REMOTE_FILES
from prefkit.synthetic import SynthConfig, SynthData, generate


@pytest.fixture(scope="session")
def synth() -> SynthData:
    return generate(SynthConfig(seed=3, n_items=1200))


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """A data folder laid out as `prefkit download` leaves it, filled with the samples."""
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    shutil.copy(HELPSTEER2_SAMPLE, raw / REMOTE_FILES["helpsteer2"].filename)
    shutil.copy(MTBENCH_SAMPLE, raw / REMOTE_FILES["mtbench"].filename)
    return tmp_path / "data"
