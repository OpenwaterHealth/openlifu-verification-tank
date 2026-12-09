"""conftest.py: shared fixtures for the openlifu_verification test suite."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from openlifu_verification import paths


@pytest.fixture(autouse=True)
def isolated_user_dir(tmp_path, monkeypatch) -> Path:
    """Point the per-user setup data location at a tmp dir so tests
    never read or change the machine's active setup data folder."""
    user = tmp_path / "user"
    monkeypatch.setattr(paths, "DEFAULT_SETUP_DATA_DIR", user / "setup_data")
    monkeypatch.setattr(paths, "SETUP_DATA_LOCATION_FILE",
                        user / "setup_data_location.txt")
    return user


@pytest.fixture()
def clean_cwd(tmp_path, monkeypatch):
    """Change into an empty tmp directory for the duration of the test.

    Useful for anything that reads or writes ``config/*.json`` at
    module scope — keeps the repo tree clean.
    """
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture()
def repo_root() -> Path:
    """Absolute path to the repository root."""
    return Path(__file__).resolve().parent.parent


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true",
                     help="also run tests marked slow (e.g. the 10-minute VER-14 fake session)")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes minutes; skipped unless --run-slow")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow"):
        return
    skip = pytest.mark.skip(reason="slow: pass --run-slow to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
