# SPDX-License-Identifier: Apache-2.0
"""The package imports without the PicoSDK driver; using the scope needs it."""
from __future__ import annotations

import runpy
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from picosdk import library
from picosdk.errors import CannotFindPicoSDKError


@pytest.fixture
def no_driver(monkeypatch):
    """Make the driver lookup fail, even on a station that has the PicoSDK."""
    monkeypatch.setattr(library, "find_library", lambda name: None)
    monkeypatch.delitem(sys.modules, "picosdk.ps5000a", raising=False)


def test_package_imports_without_driver():
    code = (
        "import sys\n"
        "from picosdk import library\n"
        "library.find_library = lambda name: None\n"
        "import openlifu_verification\n"
        "import openlifu_verification.hardware_status\n"
        "assert 'picosdk.ps5000a' not in sys.modules\n"
    )
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_hardware_use_without_driver_reports_missing_sdk(no_driver):
    from openlifu_verification import Picoscope, hardware_status

    with pytest.raises(CannotFindPicoSDKError, match="ps5000a"):
        Picoscope().open_unit()
    with pytest.raises(CannotFindPicoSDKError, match="ps5000a"):
        hardware_status.picoscope_present()


def test_open_unit_calls_driver_when_available(monkeypatch):
    from openlifu_verification import Picoscope

    driver = MagicMock()
    driver.ps5000aOpenUnit.return_value = 0
    driver.ps5000aMaximumValue.return_value = 0
    monkeypatch.setitem(sys.modules, "picosdk.ps5000a",
                        SimpleNamespace(ps5000a=driver))
    scope = Picoscope(resolution="15BIT")
    scope.open_unit()
    assert driver.ps5000aOpenUnit.call_args.args[2] == 3  # PS5000A_DR_15BIT
    assert scope._is_open


def test_enum_literals_match_picosdk(monkeypatch):
    from openlifu_verification import picoscope

    # Run the real wrapper module against a fake DLL to get its enums.
    monkeypatch.setattr(library.Library, "_load", lambda self: MagicMock())
    sdk = runpy.run_module("picosdk.ps5000a")["ps5000a"]

    assert picoscope.RANGES_MV == {
        round(volts * 1000): enum
        for enum, volts in sdk.PICO_VOLTAGE_RANGE.items()}
    assert picoscope.CHANNELS == sdk.PICO_CHANNEL
    assert picoscope.COUPLING == sdk.PICO_COUPLING
    assert picoscope.RESOLUTION_MAP == {
        name.removeprefix("PS5000A_DR_"): enum
        for name, enum in sdk.PS5000A_DEVICE_RESOLUTION.items()}
