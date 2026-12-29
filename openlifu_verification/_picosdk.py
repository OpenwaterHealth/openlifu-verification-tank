# SPDX-License-Identifier: Apache-2.0
"""Deferred access to the PicoSDK ``ps5000a`` driver.

Importing ``picosdk.ps5000a`` loads the driver DLL and raises
``CannotFindPicoSDKError`` if it is not installed. ``ps`` postpones
that import until a driver attribute is first used, so the package can
be imported (dry run, tests, report tools) without the PicoSDK.
"""
from __future__ import annotations


class _LazyPs5000a:
    def __getattr__(self, name):
        # A plain import statement, so PyInstaller still bundles picosdk.
        from picosdk.ps5000a import ps5000a
        return getattr(ps5000a, name)


ps = _LazyPs5000a()
