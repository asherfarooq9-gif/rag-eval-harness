from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples" / "toy_rag"))


@pytest.fixture
def mini_dataset() -> Path:
    return ROOT / "data" / "mini_dataset.jsonl"


@pytest.fixture
def calibration_file() -> Path:
    return ROOT / "data" / "calibration.jsonl"
