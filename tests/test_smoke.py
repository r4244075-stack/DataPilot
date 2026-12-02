"""Smoke test to verify project package metadata and basic imports."""

from datapilot import __version__
from datapilot.config import APP_NAME, VERSION


def test_package_metadata():
    assert __version__ == "0.1.0"
    assert VERSION == "0.1.0"
    assert "DataPilot" in APP_NAME
