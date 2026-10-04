# -*- coding: utf-8 -*-
"""Repository-root pytest bootstrap.

Everything interesting lives in ``tests/conftest.py``; this file only guarantees
that ``pytest.ini`` markers are declared and that a collection from any
directory still finds ``pymiam`` and the ``tests`` helpers.

Note on the ``regression`` marker: the non-regression tests against the
Python-2 goldens skip *loudly* (with the exact reason) whenever
``local_orientation_field`` cannot be imported.  They never silently pass.
"""

import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(ROOT, "tests")

for path in (TESTS, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)


def pytest_report_header(config):
    """Make the availability of the port visible in the header of every run."""
    try:
        import harness
    except Exception as exc:  # pragma: no cover
        return "pymiam port status: harness unavailable (%s)" % exc
    st = harness.probe_local_orientation_field()
    if st.ok:
        return "pymiam port status: OK via %s" % st.module_path
    return "pymiam port status: %s" % st.skip_reason()