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
"the package does not import" from "the module is not ported yet".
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
        pytest.skip("tests/data absent: les goldens py2 n'ont pas ete copies")
    missing = [f for f in required if not os.path.isfile(os.path.join(DATA, f))]
    if missing:
        pytest.skip("goldens manquants dans tests/data: %s" % ", ".join(missing))
    return DATA


@pytest.fixture(scope="session")
def sha256sums_path():
    return os.path.join(DATA, "SHA256SUMS.txt")


# --------------------------------------------------------------------------
# diagnostic availability of the ported module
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
    """The ported ``local_orientation_field``, or a **reasoned** skip.

    Skip reasons produced here (one line each):

    * ``package_unimportable: le paquet `pymiam` ne s'importe pas (...) ->
      pymiam/analysis.py:31 (...)`` -- a package-level import problem, nothing
      to do with the port;
    * ``submodule_missing: le paquet `pymiam` s'importe mais aucun sous-module
      parmi 'pymiam.local_orientations',
      'pymiam.TODOconvert_from27_to_3.local_orientations' n'existe`` -- the
      module is not there (or not ported) yet;
    * ``symbol_missing: `...` s'importe mais n'exporte pas
      `local_orientation_field```.
    """
    if not lof_status.ok:
        pytest.skip(lof_status.skip_reason(), allow_module_level=True)
    return lof_status.function


@pytest.fixture(scope="session")
def lof_module_path(local_orientation_field, lof_status):
    """Which module path was actually used (informational, for the report)."""
    return lof_status.module_path