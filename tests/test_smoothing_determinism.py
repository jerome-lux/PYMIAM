# -*- coding: utf-8 -*-
"""Non-regression of the **smoothing determinism**.

The defect this file exists to prevent
--------------------------------------
A smoothing pass in which a **single** ``prange`` both *reads* ``x[ci, cj, ck]``
from the neighbourhood and *writes* ``x[ci, cj, ck]`` back into the same array is
**Gauss-Seidel**: whether a neighbour sees the pre-update or the post-update
value depends on the order in which the threads visit the voxels, which is not
defined.  Consequences, both measured on the goldens:

* ``VEC-R2-...vtk`` and ``VEC-R2-SMOOTHED-...vtk`` differ byte for byte
  (sha256 ``22224cdf...`` vs ``45e3ba06...``) although the smoothing is only
  supposed to *re-orient* the vectors, not to make the field independent of
  itself;
* two runs of the *same* call with ``parallel=True`` give different fields.

The contract is **Jacobi with a double buffer**: read a frozen snapshot, write a
distinct buffer, so the result is order-independent *by construction*.

Why this test must be red on a Gauss-Seidel pass
------------------------------------------------
It asserts **exact** equality (``np.array_equal``, never ``allclose``).  A
tolerance here would defeat the purpose: the property under test is bit-for-bit
reproducibility, not closeness.  A Gauss-Seidel pass makes the run-to-run test
fail with a non-zero number of differing voxels, which is the proof that the
test bites.

``NUMBA_NUM_THREADS`` can only be set **before** numba is imported, so each
thread count is exercised in its own **subprocess** with a modified ``env``.
A ``monkeypatch`` would be a no-op and would silently report a false PASS.
"""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import analytic

pytestmark = [pytest.mark.determinism]

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


# --------------------------------------------------------------------------
# a volume on which smoothing is *not* trivially order-independent
# --------------------------------------------------------------------------

#: A uniform cube is useless here: every neighbour vector is identical, so the
#: running average is order-independent whatever the traversal order.  The
#: volume has to carry *competing* orientations whose Gauss-Seidel in-place
#: update genuinely changes the outcome.
SHAPE = (48, 48, 48)


def make_test_volume(seed=20261004):
    """48^3 binary volume: two crossing oblique fibres plus an axis-aligned rod.

    Deterministic (fixed seed), non-trivial: the fibres give two clearly
    different principal directions that meet in the middle, so an in-place
    Gauss-Seidel traversal smears them differently depending on the order.
    """
    a = analytic.fibre(n=46, axis=analytic.OBLIQUE_AXIS, radius=7.0,
                       half_length=19.0, pad=0)
    b = analytic.fibre(n=46, axis=analytic.OBLIQUE_AXIS_OTHER, radius=7.0,
                       half_length=19.0, pad=0)
    vol = np.zeros((46, 46, 46), dtype=np.uint8)
    vol |= np.maximum(a, b)
    g = np.mgrid[3:43, 3:43, 3:43].astype(np.float64)
    rod = ((np.abs(g[0] - 21) < 4) & (np.abs(g[1] - 21) < 4)
           & (np.abs(g[2] - 21) < 18))
    vol[3:43, 3:43, 3:43][rod] = 1

    out = np.zeros((48, 48, 48), dtype=np.uint8)
    out[1:47, 1:47, 1:47] = vol
    obj = out > 0
    assert 3000 < int(obj.sum()) < 12000, (
        "unexpected test volume: %d object voxels" % int(obj.sum()))
    return out


@pytest.fixture(scope="module")
def volume():
    return make_test_volume()


def _run(lof, img, parallel, dtype=None):
    kwargs = {}
    if dtype is not None:
        kwargs["dtype"] = dtype
    return np.stack(lof(img, rank=2, mode="length", n_dir=2, smooth=True,
                        smoothsize=1, parallel=parallel, **kwargs))


def _accepts_dtype(lof):
    import inspect

    return "dtype" in inspect.signature(lof).parameters


# --------------------------------------------------------------------------
# 1. the simplest possible screen: two identical calls must agree exactly
# --------------------------------------------------------------------------


def test_two_identical_parallel_runs_are_bit_identical(local_orientation_field,
                                                       volume):
    """THE screen that must bite: rerun the very same call, expect the same bits.

    This is deliberately the dumbest test in the file.  It needs no thread
    count, no subprocess, no parameter -- and on the Gauss-Seidel code it
    already fails, because ``prange`` schedules voxels differently from one run
    to the next.
    """
    lof = local_orientation_field
    a = _run(lof, volume, True)
    b = _run(lof, volume, True)

    for name, lhs, rhs in zip(("x", "y", "z", "scalars"), a, b):
        assert np.array_equal(lhs, rhs, equal_nan=False), (
            "two identical calls to local_orientation_field(smooth=True, "
            "parallel=True) return different arrays for '%s': "
            "%d/%d voxels differ, max gap = %.6g. "
            "The smoothing is Gauss-Seidel: it reads and writes the same "
            "field, so the thread traversal order changes the result."
            % (name, int((lhs != rhs).sum()), lhs.size,
               float(np.abs(lhs - rhs).max()) if lhs.size else 0.0))


# --------------------------------------------------------------------------
# 1b. the same screens in float32 AND float64 storage
# --------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_bit_identical_runs_hold_in_both_storage_precisions(
        local_orientation_field, volume, dtype):
    """Reproducibility does not depend on the storage precision.

    The outputs are stored in ``dtype`` (float32 by default, float64 on
    explicit request) while the arithmetic stays in float64.  Rounding is a
    deterministic function of the input, so quantising the *result* cannot
    introduce or remove any order dependence: the exact-equality screen must
    hold in both precisions.

    This is the one place where a float32 default could plausibly have broken
    the determinism guarantee, so it is checked explicitly rather than assumed.
    """
    lof = local_orientation_field
    if _accepts_dtype(lof):
        want = np.dtype(dtype)
    else:
        # the parameter does not exist: fall back on whatever the module
        # returns, and say which precision was actually exercised
        want = _run(lof, volume, True).dtype
    if want != np.dtype(dtype):
        pytest.skip("`dtype` is not exposed: only %s is testable" % want)

    a = _run(lof, volume, True, dtype=want)
    b = _run(lof, volume, False, dtype=want)
    for name, lhs, rhs in zip(("x", "y", "z", "scalars"), a, b):
        assert lhs.dtype == want, name
        assert np.array_equal(lhs, rhs, equal_nan=False), (
            "%s in %s: parallel=True and parallel=False differ on %d voxels"
            % (name, np.dtype(dtype).name, int((lhs != rhs).sum())))


# --------------------------------------------------------------------------
# 2. parallel=True vs parallel=False -- exact equality
# --------------------------------------------------------------------------


def test_parallel_true_and_false_are_bit_identical(local_orientation_field,
                                                   volume):
    """The contract of ``docs/API.md`` §2 (``parallel`` is bit-for-bit neutral).

    Both branches run the same kernels, but they traverse the voxels in
    different orders, so this is a genuine test of order dependence and not a
    tautology.
    """
    lof = local_orientation_field
    par = _run(lof, volume, True)
    ser = _run(lof, volume, False)

    for name, lhs, rhs in zip(("x", "y", "z", "scalars"), par, ser):
        assert np.array_equal(lhs, rhs, equal_nan=False), (
            "parallel=True and parallel=False differ on '%s': "
            "%d/%d voxels, max gap = %.6g"
            % (name, int((lhs != rhs).sum()), lhs.size,
               float(np.abs(lhs - rhs).max()) if lhs.size else 0.0))


# --------------------------------------------------------------------------
# 3. NUMBA_NUM_THREADS -- one subprocess per value, env set before the import
# --------------------------------------------------------------------------

_SUBPROCESS_TEMPLATE = textwrap.dedent(
    """
    import os, sys, pickle
    import numpy as np
    sys.path.insert(0, {repo!r})
    sys.path.insert(0, {tests!r})
    import analytic
    import harness

    status = harness.probe_local_orientation_field()
    if not status.ok:
        sys.stderr.write(status.skip_reason())
        raise SystemExit(3)
    lof = status.function

    vol = np.zeros((48, 48, 48), dtype=np.uint8)
    a = analytic.fibre(n=46, axis=analytic.OBLIQUE_AXIS, radius=7.0,
                       half_length=19.0, pad=0)
    b = analytic.fibre(n=46, axis=analytic.OBLIQUE_AXIS_OTHER, radius=7.0,
                       half_length=19.0, pad=0)
    v = np.zeros((46, 46, 46), dtype=np.uint8)
    v |= np.maximum(a, b)
    g = np.mgrid[3:43, 3:43, 3:43].astype(np.float64)
    v[3:43, 3:43, 3:43][(np.abs(g[0]-21) < 4) & (np.abs(g[1]-21) < 4)
                        & (np.abs(g[2]-21) < 18)] = 1
    vol[1:47, 1:47, 1:47] = v

    out = np.stack(lof(vol, rank=2, mode="length", n_dir=2, smooth=True,
                       smoothsize=1, parallel=True))

    import numba
    payload = {{
        "nthreads_env": os.environ.get("NUMBA_NUM_THREADS"),
        "numba_num_threads": int(numba.get_num_threads()),
        "arrays": [np.asarray(u).tobytes() for u in out],
        "shapes": [np.asarray(u).shape for u in out],
    }}
    with open({outfile!r}, "wb") as fh:
        pickle.dump(payload, fh)
    """
)

THREAD_COUNTS = (1, 2, 5, 20)


def _run_in_subprocess(nthreads, tmp_path):
    import pickle

    outfile = str(tmp_path / ("threads_%d.pkl" % nthreads))
    env = dict(os.environ)
    env["NUMBA_NUM_THREADS"] = str(nthreads)
    # keep the child quiet and single-machine
    env.setdefault("PYTHONHASHSEED", "0")
    code = _SUBPROCESS_TEMPLATE.format(repo=REPO, tests=HERE, outfile=outfile)
    proc = subprocess.run([sys.executable, "-c", code], env=env,
                          capture_output=True, cwd=REPO)
    if proc.returncode != 0:
        if proc.returncode == 3:
            pytest.skip("the module is not importable in the subprocess: %s"
                        % proc.stderr.decode("utf-8", "replace").strip())
        raise AssertionError(
            "the NUMBA_NUM_THREADS=%d subprocess failed (code %d)\n"
            "--- stdout ---\n%s\n--- stderr ---\n%s"
            % (nthreads, proc.returncode,
               proc.stdout.decode("utf-8", "replace")[-4000:],
               proc.stderr.decode("utf-8", "replace")[-4000:]))
    with open(outfile, "rb") as fh:
        return pickle.load(fh)


@pytest.mark.parametrize("nthreads", THREAD_COUNTS)
def test_smoothing_is_independent_of_the_numba_thread_count(nthreads, tmp_path):
    """``NUMBA_NUM_THREADS`` in {1, 2, 5, 20}: the result must not move.

    The environment variable is read once, when numba is imported, so this
    genuinely needs one subprocess per value -- ``monkeypatch.setenv`` after
    the import would change nothing and would report a meaningless PASS.
    """
    payload = _run_in_subprocess(nthreads, tmp_path)
    assert payload["nthreads_env"] == str(nthreads)
    assert payload["numba_num_threads"] == nthreads, (
        "NUMBA_NUM_THREADS=%d was not taken into account (numba sees %d): "
        "the test then proves nothing, it needs one subprocess per value"
        % (nthreads, payload["numba_num_threads"]))
    assert len(payload["arrays"]) == 4


def test_all_thread_counts_agree_bit_for_bit(tmp_path):
    """The real assertion: the 4 thread counts must return the *same bytes*."""
    reference = None
    seen = {}
    for n in THREAD_COUNTS:
        payload = _run_in_subprocess(n, tmp_path)
        if reference is None:
            reference, ref_n = payload["arrays"], n
            continue
        for k, (name, want, got) in enumerate(
                zip(("x", "y", "z", "scalars"), reference, payload["arrays"])):
            if want == got:
                continue
            a = np.frombuffer(want, dtype=np.float64)
            b = np.frombuffer(got, dtype=np.float64)
            nd = int((a != b).sum())
            pytest.fail(
                "the smoothing depends on the thread count: '%s' differs between "
                "NUMBA_NUM_THREADS=%d and %d on %d/%d voxels, max gap = %.6g. "
                "That is the exact signature of an in-place Gauss-Seidel pass "
                "(the pass reads and writes x in the same array)."
                % (name, ref_n, n, nd, a.size,
                   float(np.abs(a - b).max()) if a.size else 0.0))
        seen[n] = True
    assert len(seen) == len(THREAD_COUNTS) - 1


# --------------------------------------------------------------------------
# 4. the harness used for the comparison must itself be order-insensitive
# --------------------------------------------------------------------------


def test_the_unsmoothed_field_is_order_independent(local_orientation_field,
                                                   volume):
    """Control experiment: **without** smoothing, ``parallel`` is bit-neutral.

    ``docs/API.md`` §6 promises this, and it isolates the defect: if this test
    ever fails, the problem is no longer the traversal order of the smoothing
    pass but the first pass.
    """
    lof = local_orientation_field
    a = np.stack(lof(volume, rank=2, mode="length", n_dir=2, smooth=False,
                     parallel=True))
    b = np.stack(lof(volume, rank=2, mode="length", n_dir=2, smooth=False,
                     parallel=False))
    for name, lhs, rhs in zip(("x", "y", "z", "scalars"), a, b):
        assert np.array_equal(lhs, rhs, equal_nan=False), (
            "the FIRST pass already depends on the order ('%s', %d voxels): "
            "the defect is no longer confined to the smoothing"
            % (name, int((lhs != rhs).sum())))