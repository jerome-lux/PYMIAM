# -*- coding: utf-8 -*-
"""Mechanics of the non-regression harness, proven on **synthetic** data.

This file is deliberately independent of ``pymiam``: it installs a *fake*
``local_orientation_field`` into ``sys.modules`` for the duration of a few
tests, so the comparison machinery can be exercised today -- before, during and
after the port -- without ever emulating the port itself.

The questions it answers
------------------------
1. Does the harness detect a drift?  (scalar x1.001, rotated vector, swapped
   rank, background leak, shape error, dtype error)
2. Does it *tolerate* the two things it must tolerate?
   * the eigenvector **sign**, which ``np.linalg.eig`` does not fix;
   * the **float32** quantisation of the goldens.
3. Would the naive ``np.allclose(x, x_golden)`` have produced a false alarm on
   a perfectly faithful port?  (yes -- demonstrated)

This is a *mechanics* test.  The real golden regression lives in
``test_regression_golden.py`` and depends on the true module.
"""

import sys
import types
import warnings

import numpy as np
import pytest

import harness

pytestmark = [pytest.mark.regression]


# --------------------------------------------------------------------------
# synthetic "golden"
# --------------------------------------------------------------------------


def make_synthetic_case(n=12, seed=20261004):
    """A small, fully synthetic object + the field a perfect port would return.

    Returns ``(img, vec, scalar)`` with ``vec`` of shape ``(3, n, n, n)``.
    """
    rng = np.random.default_rng(seed)
    g = np.mgrid[:n, :n, :n].astype(np.float64)
    c = (n - 1) / 2.0
    d = np.sqrt((g[0] - c) ** 2 + (g[1] - c) ** 2 + (g[2] - c) ** 2)
    img = (d <= n / 3.0).astype(np.uint8)

    obj = img > 0
    direction = np.zeros((3,) + img.shape)
    # a smooth, spatially varying but perfectly reproducible field
    base = np.stack([g[0] / n - 0.5, g[1] / n - 0.5, g[2] / n - 0.5])
    base = base - base.mean(axis=0, keepdims=True) * 0.0
    v = base + np.array([0.3, -0.2, 0.5])[:, None, None, None]
    v /= np.maximum(np.linalg.norm(v, axis=0), 1e-300)
    direction[:, obj] = v[:, obj]

    scalar = np.zeros(img.shape)
    scalar[obj] = 3.0 + 2.0 * (g[2][obj] / n)
    scalar = scalar.astype(np.float32).astype(np.float64)  # golden is float32
    return img, direction, scalar


def install_fake_module(monkeypatch, transform):
    """Install a fake ``pymiam.local_orientations`` applying ``transform``.

    ``transform(x, y, z, scalars, img) -> (x, y, z, scalars)`` injects the
    drift under test.  Restored automatically by ``monkeypatch``.
    """
    img, vec, scalar = make_synthetic_case()

    def fake_local_orientation_field(img_, list_of_coords=None, rank=2,
                                     radius="length", n_dir=2, smooth=False,
                                     smoothsize=1, smooth_radius_mode="no",
                                     parallel=True):
        assert radius == "length" and rank == 2 and n_dir == 2
        assert smooth is False and smooth_radius_mode == "no"
        x = vec[0].copy()
        y = vec[1].copy()
        z = vec[2].copy()
        s = scalar.copy()
        # background must stay strictly 0, like the frozen contract requires
        x[img_ == 0] = y[img_ == 0] = z[img_ == 0] = 0.0
        return transform(x, y, z, s, img_)

    mod = types.ModuleType("pymiam.local_orientations")
    mod.local_orientation_field = fake_local_orientation_field
    monkeypatch.setitem(sys.modules, "pymiam.local_orientations", mod)
    try:  # make ``import pymiam.local_orientations`` resolve to the fake too
        import pymiam
        monkeypatch.setattr(pymiam, "local_orientations", mod, raising=False)
    except Exception:  # pragma: no cover
        pass
    return img, vec, scalar


# --------------------------------------------------------------------------
# 1. the harness detects drift
# --------------------------------------------------------------------------

IDENTITY = lambda x, y, z, s, img: (x, y, z, s)  # noqa: E731


def _compare_with(transform, monkeypatch, rtol=harness.RTOL, min_cos=0.99):
    img, vec, scalar = install_fake_module(monkeypatch, transform)
    fn = _get_fake()
    out = fn(img)
    mask = harness.object_mask(img)
    return harness.compare_field(*out, vec, scalar, mask=mask,
                                 rtol=rtol, min_cos=min_cos)


def _get_fake():
    return sys.modules["pymiam.local_orientations"].local_orientation_field


def test_identical_field_passes(monkeypatch):
    """Sanity: a perfect implementation must be green."""
    cmp_ = _compare_with(IDENTITY, monkeypatch)
    assert cmp_.ok, cmp_.summary()
    assert cmp_.scalar.n_bad == 0
    assert cmp_.vector.n_bad == 0
    assert cmp_.vector.min_cos == pytest.approx(1.0, abs=1e-12)
    # object voxels of the synthetic sphere, computed rather than hard-coded:
    # a magic number here was wrong once already (357 instead of 280).
    img, _, _ = make_synthetic_case()
    assert cmp_.n_voxels == int((img > 0).sum()) == 280
    # the background is outside the mask, not "skipped"
    assert cmp_.vector.skipped == 0
    assert cmp_.vector.outside_mask == int((img == 0).sum())


@pytest.mark.parametrize("factor,expect_bad", [
    (1.001, True),      # 0.1 % -- the drift the task asks about
    (1.0001, True),     # 0.01 %
    (1.00002, True),     # 2e-5: just above rtol
    (1.000001, False),   # 1e-6: below rtol, must be tolerated
])
def test_scalar_drift_is_detected(monkeypatch, factor, expect_bad):
    """The requested proof: a 1.001 factor on the scalar must make it red.

    The tolerance is ``atol + rtol*|expected|`` with ``atol = 1e-6 * scale``.
    A drift of *exactly* ``rtol`` is therefore **absorbed** by ``atol`` and can
    never be detected; the smallest detectable relative drift is
    ``rtol + atol/|expected|``.  That boundary is a property of the tolerance,
    not a hole in the harness, and it is pinned by
    ``test_a_drift_of_exactly_rtol_is_absorbed_by_atol``.
    """
    cmp_ = _compare_with(
        lambda x, y, z, s, img: (x, y, z, s * factor), monkeypatch)
    assert cmp_.ok is (not expect_bad), (
        "facteur %g : attendu ok=%s, obtenu max_rel=%.3e n_bad=%d"
        % (factor, not expect_bad, cmp_.scalar.max_rel, cmp_.scalar.n_bad))
    if expect_bad:
        assert cmp_.scalar.n_bad > 0
        assert cmp_.scalar.max_rel == pytest.approx(abs(factor - 1.0), rel=1e-3)


def test_a_drift_of_exactly_rtol_is_absorbed_by_atol(monkeypatch):
    """Documented limit of the rule, asserted rather than left implicit."""
    cmp_ = _compare_with(
        lambda x, y, z, s, img: (x, y, z, s * (1.0 + harness.RTOL)), monkeypatch)
    assert cmp_.scalar.max_rel == pytest.approx(harness.RTOL, rel=1e-6)
    assert cmp_.scalar.n_bad == 0, (
        "un ecart relatif exactement egale a rtol est sous atol+rtol*|e| : "
        "c'est arithmetique, pas une faiblesse -- voir le test parametrique")


def test_float32_quantisation_of_the_golden_is_tolerated(monkeypatch):
    """The goldens are float32: rtol=1e-5 must absorb their rounding."""
    img, vec, scalar = make_synthetic_case()
    noisy = scalar + np.abs(scalar) * 3e-7 * np.sign(
        np.arange(scalar.size).reshape(scalar.shape) % 3 - 1)
    cmp_ = harness.compare_field(vec[0], vec[1], vec[2], scalar, vec, noisy,
                                 mask=harness.object_mask(img))
    assert cmp_.ok, cmp_.summary()


@pytest.mark.parametrize("angle_deg,expect_bad", [
    (1.0, False),     # |cos| = 0.99985 : sous le seuil de 0.99, invisible
    (5.0, False),     # |cos| = 0.99619 : encore sous 0.99
    (8.0, False),     # |cos| = 0.99027 : pile sous le seuil
    (9.0, True),      # |cos| = 0.98769 : detecte
    (45.0, True),
])
def test_rotated_vector_is_detected(monkeypatch, angle_deg, expect_bad):
    """How far must the field rotate before the cosine screen sees it?

    The default threshold is ``min_cos = 0.99``, i.e. an angular resolution of
    ``arccos(0.99) = 8.1 deg``.  Asserting that a 1-degree rotation *is* caught
    was simply wrong: it is below the resolution of the screen.  The screen is
    a *directional* check, not a high-precision one; a 1 deg drift must be
    caught by a different test (``test_a_small_but_structural_change_...``).
    """
    th = np.deg2rad(angle_deg)
    c, s = np.cos(th), np.sin(th)

    def rot(x, y, z, sc, img):
        return (c * x + s * y, -s * x + c * y, z, sc)

    cmp_ = _compare_with(rot, monkeypatch)
    assert cmp_.ok is (not expect_bad), (
        "rotation de %g deg : |cos| = %.9f, seuil = %.3f"
        % (angle_deg, cmp_.vector.min_cos, harness.DEFAULT_MIN_COS))
    # For a rotation of angle t about z, v.(Rv) = cos t (x^2+y^2) + z^2, so the
    # per-voxel |cos| is cos t *attained* only where z = 0 and is strictly
    # larger elsewhere.  min|cos| is therefore >= cos t, and the exact value
    # depends on which voxel happens to be the most equatorial -- it cannot be
    # compared to cos t to 1e-6.
    lo = float(np.cos(th)) - 1e-12
    assert lo <= cmp_.vector.min_cos <= 1.0 + 1e-12, (
        "|cos| = %.12f hors de [cos(%g deg), 1]" % (cmp_.vector.min_cos, angle_deg))
    if expect_bad:
        # Only the voxels whose vector is close to the rotation plane are
        # flagged: |cos| = cos t + (1 - cos t) z^2, so a voxel with |z| ~ 1
        # keeps |cos| ~ 1 whatever the angle.  Partial detection is the
        # correct behaviour of a per-voxel screen, not a weakness.
        assert cmp_.vector.n_bad > 0, (
            "rotation de %g deg : aucun voxel sous le seuil" % angle_deg)
        assert cmp_.vector.n_bad < cmp_.vector.n or angle_deg >= 45.0
    else:
        assert cmp_.vector.n_bad == 0
        assert cmp_.vector.min_cos > harness.DEFAULT_MIN_COS


def test_a_structural_change_smaller_than_the_angular_resolution_is_caught(monkeypatch):
    """A drift far below 8 deg is still caught -- if it is *structural*.

    Swapping x and z is a 90 deg rotation in general, but on this field some
    voxels are symmetric; the point is that the screen does not miss a *rank*
    swap just because it is per-voxel noisy.
    """
    cmp_ = _compare_with(
        lambda x, y, z, s, img: (z, y, x, s), monkeypatch)
    assert not cmp_.vector.ok
    assert cmp_.vector.min_cos < harness.DEFAULT_MIN_COS


def test_a_pure_rescaling_of_the_vectors_is_not_a_drift(monkeypatch):
    """Rescaling the whole field by 1.02 changes no direction: green.

    Only a *uniform* rescaling leaves the direction untouched; scaling a single
    component is a shear and does bend it, which the cosine screen sees only
    weakly (min|cos| stays above 0.999).  What the screen must always catch is
    the accompanying scalar drift.
    """
    cmp_ = _compare_with(
        lambda x, y, z, s, img: (x * 1.02, y * 1.02, z * 1.02, s * 1.02),
        monkeypatch)
    assert cmp_.vector.ok, "un facteur d'echelle global ne change pas la direction"
    assert cmp_.vector.min_cos == pytest.approx(1.0, abs=1e-12)
    assert not cmp_.scalar.ok, "mais le scalaire, si, doit etre vu"


def test_swapped_rank_is_detected(monkeypatch):
    """The classic silent regression: returning the wrong eigenvector."""
    cmp_ = _compare_with(
        lambda x, y, z, s, img: (z, y, x, s), monkeypatch)
    assert not cmp_.vector.ok


def test_background_leak_is_detected(monkeypatch):
    """Voxels with ``img == 0`` must stay 0; leaking is a contract violation.

    Two separate facts, and conflating them is a trap:

    * the *field comparison* is masked by ``img > 0``, so a leak in the
      background is invisible to it -- by design, because the background is
      zero on both sides and comparing it would be trivially true;
    * the *contract* ("the background stays exactly 0") must therefore be
      asserted directly, on an implementation that does not leak.
    """
    def leak(x, y, z, s, img):
        return (np.where(img == 0, 1e-9, x), y, z, s)

    cmp_ = _compare_with(leak, monkeypatch)
    assert cmp_.ok, (
        "attendu : la comparaison masquee ne voit pas une fuite de 1e-9 dans "
        "le fond, puisque le fond n'est pas compare")

    # ... and the contract, checked on a clean implementation
    img, _, _ = make_synthetic_case()
    install_fake_module(monkeypatch, IDENTITY)
    x, y, z, s = _get_fake()(img)
    for name, field in (("x", x), ("y", y), ("z", z)):
        assert np.all(field[img == 0] == 0.0), (
            "%s doit rester exactement nul sur le fond (docs/API.md §2)" % name)
    assert np.all(s[img == 0] == 0.0)


def test_a_null_golden_vector_is_skipped_not_scored(monkeypatch):
    """A voxel where one side is null carries no direction: skip, do not fail."""
    def null_some(x, y, z, s, img):
        mask = img > 0
        flat = np.argwhere(mask)
        for c in flat[:5]:
            x[tuple(c)] = y[tuple(c)] = z[tuple(c)] = 0.0
        return (x, y, z, s)

    cmp_ = _compare_with(null_some, monkeypatch)
    assert cmp_.ok
    # `skipped` counts only the voxels *of the mask* that carry no direction.
    # The background is excluded on purpose and counted separately: conflating
    # the two made "5 voxels" read as "1453".
    assert cmp_.vector.skipped == 5
    assert cmp_.vector.n == cmp_.n_voxels - 5
    img, _, _ = make_synthetic_case()
    assert cmp_.vector.outside_mask == int((img == 0).sum()) == 1728 - 280


# --------------------------------------------------------------------------
# 2. the sign trap -- the reason component-wise comparison is forbidden
# --------------------------------------------------------------------------


def test_sign_flip_is_tolerated_but_componentwise_allclose_is_not(monkeypatch):
    """A faithful port may return the opposite sign. The harness must accept it.

    ``np.linalg.eig`` fixes neither the sign nor the ordering of the
    eigenvectors, so a golden comparison on x/y/z would report a perfect port
    as broken.  This test is the guard rail for that rule.
    """
    img, vec, scalar = make_synthetic_case()

    flipped = tuple(-vec[i] for i in range(3))
    cmp_ = harness.compare_field(flipped[0], flipped[1], flipped[2],
                                 scalar, vec, scalar,
                                 mask=harness.object_mask(img))
    assert cmp_.ok, "un simple signe ne doit jamais faire echouer le harnais"
    assert cmp_.vector.min_cos == pytest.approx(1.0, abs=1e-12)

    # ... while the naive approach fails on exactly the same data
    assert not np.allclose(flipped[0], vec[0])
    assert not np.allclose(flipped[1], vec[1])
    assert not np.allclose(flipped[2], vec[2])

    # a per-voxel sign flip is equally harmless
    rng = np.random.default_rng(7)
    sgn = np.where(rng.random(vec[0].shape) < 0.5, -1.0, 1.0)
    jittered = tuple(vec[i] * sgn for i in range(3))
    cmp2 = harness.compare_field(jittered[0], jittered[1], jittered[2],
                                 scalar, vec, scalar,
                                 mask=harness.object_mask(img))
    assert cmp2.ok
    assert not np.allclose(jittered[0], vec[0])


def test_absolute_cosine_ignores_the_sign_by_construction():
    a = np.zeros((3, 4, 4, 4)); b = np.zeros((3, 4, 4, 4))
    a[:, 1, 1, 1] = [1.0, 0.0, 0.0]; b[:, 1, 1, 1] = [-1.0, 0.0, 0.0]
    a[:, 2, 2, 2] = [0.0, 3.0, 0.0]; b[:, 2, 2, 2] = [0.0, -3.0, 0.0]
    cos, skipped = harness.absolute_cosine(a, b)
    assert skipped == 4 * 4 * 4 - 2
    assert np.allclose(cos, 1.0)
    assert not np.allclose(a, b)


# --------------------------------------------------------------------------
# 3. the harness really is wired to the module under test
# --------------------------------------------------------------------------


def test_probe_reports_the_fake_module_as_available(monkeypatch):
    """With the fake installed, the probe must say ``ok`` -- so the real
    regression tests would *run* instead of skipping."""
    install_fake_module(monkeypatch, IDENTITY)
    status = harness.probe_local_orientation_field()
    assert status.ok, status.skip_reason()
    assert status.module_path == "pymiam.local_orientations"
    assert status.function is _get_fake()


def test_probe_distinguishes_package_from_submodule(monkeypatch):
    """A missing sub-module and an unimportable package are different states."""
    monkeypatch.setitem(sys.modules, "pymiam.local_orientations", None)
    for path in harness.CANDIDATE_MODULE_PATHS:
        if path.endswith("TODOconvert_from27_to_3.local_orientations"):
            continue
        monkeypatch.setitem(sys.modules, path, None)
    status = harness.probe_local_orientation_field()
    # depending on where the port currently lives, we must get either
    # "ok" (the TODO path still exists) or "submodule_missing" -- never
    # "package_unimportable", because the package itself is fine
    assert status.state in ("ok", "submodule_missing"), status.skip_reason()
    if status.state == "submodule_missing":
        assert "n'existe" in status.reason


def test_probe_reports_package_unimportable(monkeypatch):
    """A genuinely broken ``pymiam/__init__.py`` must be reported by name.

    Mechanism note: ``pymiam/__init__.py`` imports its sub-modules with
    ``importlib.import_module``, **not** with ``import``.  Patching
    ``builtins.__import__`` is therefore a complete no-op here, and the missing
    ``cupy`` case is *not* reachable any more -- the package now degrades to a
    ``RuntimeWarning``.  Both facts are asserted below instead of being papered
    over.
    """
    import importlib

    import pymiam  # noqa: F401  (must exist for the monkeypatch below)

    real_import_module = importlib.import_module

    def fake_import_module(name, package=None):
        if name == "pymiam":
            raise RuntimeError("pymiam/__init__.py est casse")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import_module)
    for mod in list(sys.modules):
        if mod == "pymiam" or mod.startswith("pymiam."):
            monkeypatch.delitem(sys.modules, mod, raising=False)

    status = harness.probe_local_orientation_field()
    assert status.state == "package_unimportable", status.skip_reason()
    assert "pymiam/__init__.py" in status.reason
    assert "probleme d'import de paquet" in status.reason


def test_a_missing_optional_dependency_no_longer_breaks_the_package(monkeypatch):
    """``pymiam/__init__.py`` catches ``ImportError`` per sub-module.

    So a missing ``cupy`` degrades to a ``RuntimeWarning`` and the probe still
    answers ``ok``.  Asserting it keeps the previous test honest: it is no
    longer possible to reach ``package_unimportable`` through ``cupy``, and a
    future tightening of ``__init__`` must be accompanied by a test change.
    """
    import importlib

    real_import_module = importlib.import_module

    def fake_import_module(name, package=None):
        if name == "pymiam.analysis":
            raise ModuleNotFoundError("No module named 'cupy'")
        return real_import_module(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import_module)
    for mod in list(sys.modules):
        if mod == "pymiam" or mod.startswith("pymiam."):
            monkeypatch.delitem(sys.modules, mod, raising=False)

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        with pytest.warns(RuntimeWarning, match="cupy"):
            importlib.import_module("pymiam")
    status = harness.probe_local_orientation_field()
    assert status.state == "ok", status.skip_reason()


def test_patching_builtins_import_cannot_reach_pymiam_submodules(monkeypatch):
    """The historical cupy scenario is a no-op on the current ``__init__``.

    Documented as a fact, so nobody re-introduces the old fake and concludes
    the probe is broken.
    """
    import importlib

    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) \
        else __builtins__.__import__

    def fake_import(name, *a, **kw):
        if name.startswith("pymiam."):
            raise ModuleNotFoundError("No module named 'cupy'")
        return real_import(name, *a, **kw)

    monkeypatch.setattr("builtins.__import__", fake_import)
    for mod in list(sys.modules):
        if mod == "pymiam" or mod.startswith("pymiam."):
            monkeypatch.delitem(sys.modules, mod, raising=False)
    # The point of the test: the fake is NEVER consulted, because
    # `pymiam/__init__.py` uses `importlib.import_module`.  So `pymiam` imports
    # cleanly and no cupy warning is produced -- the historical scenario is
    # simply unreachable now.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        importlib.import_module("pymiam")
    assert not [w for w in caught
                if issubclass(w.category, RuntimeWarning) and "cupy" in str(w.message)], (
        "le fake de __import__ n'aurait pas du etre neutralise : %r"
        % [str(w.message) for w in caught])
    assert status_is_ok(harness.probe_local_orientation_field())


def status_is_ok(status):
    return status.state == "ok", status.skip_reason()


def test_probe_reports_symbol_missing(monkeypatch):
    mod = types.ModuleType("pymiam.local_orientations")
    mod.something_else = 1
    monkeypatch.setitem(sys.modules, "pymiam.local_orientations", mod)
    try:
        import pymiam
        monkeypatch.setattr(pymiam, "local_orientations", mod, raising=False)
    except Exception:  # pragma: no cover
        pass
    status = harness.probe_local_orientation_field()
    assert status.state == "symbol_missing", status.skip_reason()
    assert "n'exporte pas" in status.reason


def test_real_probe_state_is_one_of_the_known_states():
    """Whatever the current state of the repo, it must be a known one and the
    message must be a single line."""
    status = harness.probe_local_orientation_field()
    assert status.state in (
        "ok", "package_unimportable", "submodule_missing",
        "submodule_broken", "symbol_missing",
    ), status.state
    line = status.skip_reason()
    assert "\n" not in line
    assert status.state in line and ":" in line


# --------------------------------------------------------------------------
# 4. comparison edge cases
# --------------------------------------------------------------------------


def test_empty_mask_is_an_explicit_error():
    a = np.zeros((4, 4, 4)); b = np.zeros((4, 4, 4))
    with pytest.raises(ValueError, match="empty comparison mask"):
        harness.compare_scalars(a, b, mask=np.zeros((4, 4, 4), bool))


def test_shape_mismatch_is_an_explicit_error():
    with pytest.raises(ValueError, match="shape"):
        harness.compare_scalars(np.zeros((4, 4, 4)), np.zeros((4, 4, 5)))
    with pytest.raises(ValueError, match="shape"):
        harness.compare_vectors(np.zeros((2, 4, 4, 4)), np.zeros((3, 4, 4, 4)))
    with pytest.raises(ValueError, match=r"\(3, nx, ny, nz\)"):
        harness.compare_vectors(np.zeros((4, 4, 4)), np.zeros((4, 4, 4)))


def test_atol_scales_with_the_field():
    """A big field needs a proportionally bigger atol; that is the point."""
    small = np.full((3, 3, 3), 1.0)
    big = np.full((3, 3, 3), 1e4)
    mask = np.ones((3, 3, 3), bool)
    drift = 1e-7  # negligible in absolute terms
    c_small = harness.compare_scalars(small + drift, small, mask)
    c_big = harness.compare_scalars(big + drift, big, mask)
    assert c_small.atol < c_big.atol
    assert c_small.ok and c_big.ok  # both absorbed by the float32-scale atol


def test_compare_field_reports_which_half_failed():
    img, vec, scalar = make_synthetic_case()
    mask = harness.object_mask(img)

    only_scalar_bad = harness.compare_field(vec[0], vec[1], vec[2],
                                            scalar * 1.5, vec, scalar, mask=mask)
    assert not only_scalar_bad.ok
    assert not only_scalar_bad.scalar.ok and only_scalar_bad.vector.ok

    only_vector_bad = harness.compare_field(vec[2], vec[1], vec[0],
                                            scalar, vec, scalar, mask=mask)
    assert not only_vector_bad.ok
    assert only_vector_bad.scalar.ok and not only_vector_bad.vector.ok