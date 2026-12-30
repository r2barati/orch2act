"""The recipes in docs/ must run as printed."""

import doctest
from pathlib import Path

import pytest

GUIDE = Path(__file__).parents[1] / "docs" / "REPLICATION.md"


def test_replication_recipes():
    pytest.importorskip("pandas")
    result = doctest.testfile(str(GUIDE), module_relative=False)
    assert result.attempted > 10 and result.failed == 0
