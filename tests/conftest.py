# -*- coding: utf-8 -*-
"""Pytest bootstrap for the PYMIAM test suite.

Responsibilities
----------------
* put the repository root on ``sys.path`` (so ``import pymiam`` works whatever
  the invocation directory) and the ``tests/`` directory on it too (so
  ``import vtk_reader`` / ``import harness`` / ``import reference_impl`` work);
* expose the golden data directory and its SHA256 manifest;
* expose the **diagnostic** import status of ``local_orientation_field``.

The import status is a fixture rather than a bare ``importorskip`` precisely
because a silent skip hides a real error behind a misleading green run: the
reason string names the failing frame inside ``pymiam`` and distinguishes
"the package does not import" from "the module does not exist yet".
"""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data")

for path in (HERE, REPO):
    if path not in sys.path:
        sys.path.insert(0, path)

import harness  # noqa: E402  (needs sys.path set up first)


# --------------------------------------------------------------------------
# golden data
# --------------------------------------------------------------------------


@pytest.fixture(scope="session")
def data_dir():
    """Absolute path of ``tests/data``, checked for the 5 reference files."""
    required = (
        "FILLED-PM5S-Etat0-100x100x100.vtk",
        "SCALAR-R2-FILLED-PM5S-Etat0-100x100x100.vtk",
        "VEC-R2-FILLED-PM5S-Etat0-100x100x100.vtk",
        "SCALAR-R2-SMOOTHED-FILLED-PM5S-Etat0-100x100x100.vtk",
        "VEC-R2-SMOOTHED-FILLED-PM5S-Etat0-100x100x100.vtk",
    )
    if not os.path.isdir(DATA):
        pytest.skip("tests/data absent: the reference goldens were not copied")
    missing = [f for f in required if not os.path.isfile(os.path.join(DATA, f))]
    if missing:
        pytest.skip("missing goldens in tests/data: %s" % ", ".join(missing))
    return DATA


@pytest.fixture(scope="session")
def sha256sums_path():
    return os.path.join(DATA, "SHA256SUMS.txt")


# --------------------------------------------------------------------------
# diagnostic availability of the module
# --------------------------------------------------------------------------


@pytest.fixture(scope="session")
def import_status():
    """``harness.ImportStatus`` -- never raises, always explains itself."""
    return harness.probe_local_orientation_field()


@pytest.fixture(scope="session")
def lof_status():
    """The same status, under a name that reads better in a test signature."""
    return harness.probe_local_orientation_field()


@pytest.fixture(scope="session")
def local_orientation_field(lof_status):
    """The module's ``local_orientation_field``, or a **reasoned** skip.

    Skip reasons produced here (one line each):

    * ``package_unimportable: the `pymiam` package itself does not import (...) ->
      pymiam/analysis.py:31 (...)`` -- a package-level import problem, nothing
      to do with local_orientations;
    * ``submodule_missing: the `pymiam` package imports but the sub-module does
      not exist among 'pymiam.local_orientations'`` -- the module is not there
      (or not ported) yet;
    * ``symbol_missing: `...` imports but does not export
      `local_orientation_field```.
    """
    if not lof_status.ok:
        pytest.skip(lof_status.skip_reason(), allow_module_level=True)
    return lof_status.function


@pytest.fixture(scope="session")
def lof_module_path(local_orientation_field, lof_status):
    """Which module path was actually used (informational, for the report)."""
    return lof_status.module_path