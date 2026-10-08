# -*- coding: utf-8 -*-
"""Tests for the public API of ``pymiam.ops``.

Public functions covered:

    * ``dilation`` / ``erosion``  -- must match ``scipy.ndimage``
      (``grey_dilation`` / ``grey_erosion``) exactly, in 2-D and 3-D, for
      symmetric and asymmetric footprints, every boundary mode, ``cval``,
      ``origin``, the ``output`` parameter and all common dtypes.
    * ``infrec`` / ``suprec``     -- CPU (Numba) morphological
      reconstruction, checked against an explicit scipy-based iterative
      reference, against analytic cases, and for the ``connectivity``
      parameter (chessboard vs taxicab).
    * ``label``                   -- connected-component labeling, must be
      bit-identical to ``scipy.ndimage.label`` (partition and numbering).
    * ``gaussian_filter``         -- separable Gaussian smoothing, must be
      bit-identical to ``scipy.ndimage.gaussian_filter`` (kernel, modes,
      and per-axis rounding to the output dtype).
    * ``infrec_cupy`` / ``suprec_cupy`` -- GPU counterparts, checked for
      equivalence with the CPU versions.

Run with::

    pytest tests/test_ops.py -v
"""
import numpy as np
import pytest
import scipy.ndimage as nd

from pymiam import ops

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
_RNG = np.random.default_rng(2024)


@pytest.fixture(scope="module")
def img2():
    """2-D grayscale float32 image."""
    return _RNG.integers(0, 100, size=(14, 16)).astype(np.float32)


@pytest.fixture(scope="module")
def img3():
    """3-D grayscale int32 image."""
    return _RNG.integers(0, 100, size=(12, 14, 16)).astype(np.int32)


@pytest.fixture(scope="module")
def bin3():
    """3-D binary uint8 image."""
    return (_RNG.random((10, 10, 10)) > 0.5).astype(np.uint8)


@pytest.fixture(scope="module")
def foot_asym2():
    """Asymmetric 2-D footprint (not invariant under flipping)."""
    return np.array([[0, 1], [1, 1]], dtype=bool)


@pytest.fixture(scope="module")
def foot_asym3():
    """Asymmetric 3-D footprint (not invariant under flipping)."""
    f = np.zeros((3, 3, 3), dtype=bool)
    f[1, 1, :] = True
    f[1, 0, 1] = True
    return f


def _ones(ndim):
    return np.ones((3,) * ndim, dtype=bool)


def _assert_equal(name, a, b):
    if a.dtype.kind in "iu":
        assert np.array_equal(a, b), (
            f"{name}: {int((a != b).sum())} of {a.size} values differ, "
            f"max abs diff {int(np.max(np.abs(a.astype('i8') - b.astype('i8'))))}"
        )
    else:
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-6, err_msg=name)


# ---------------------------------------------------------------------------
# dilation / erosion vs scipy.ndimage
# ---------------------------------------------------------------------------
class TestDilationVsScipy:
    """``ops.dilation`` must be identical to ``scipy.ndimage.grey_dilation``."""

    def test_2d_default_footprint(self, img2):
        _assert_equal("dilation 2d default",
                      ops.dilation(img2),
                      nd.grey_dilation(img2, footprint=_ones(2)))

    def test_3d_default_footprint(self, img3):
        _assert_equal("dilation 3d default",
                      ops.dilation(img3),
                      nd.grey_dilation(img3, footprint=_ones(3)))

    def test_explicit_footprints(self, img2, img3):
        for foot in (_ones(2), np.ones((5, 5), bool),
                     nd.generate_binary_structure(2, 1)):
            _assert_equal("dilation 2d foot",
                          ops.dilation(img2, footprint=foot),
                          nd.grey_dilation(img2, footprint=foot))
        for foot in (_ones(3), np.ones((5, 5, 5), bool),
                     nd.generate_binary_structure(3, 1)):
            _assert_equal("dilation 3d foot",
                          ops.dilation(img3, footprint=foot),
                          nd.grey_dilation(img3, footprint=foot))

    def test_asymmetric_footprint_2d(self, img2, foot_asym2):
        # valid origins for a 2x2 footprint per scipy: -1..0 per axis
        for origin in (0, (0, -1), (-1, 0), (-1, -1)):
            _assert_equal(f"dilation 2d asym origin={origin}",
                          ops.dilation(img2, footprint=foot_asym2, origin=origin),
                          nd.grey_dilation(img2, footprint=foot_asym2, origin=origin))

    def test_asymmetric_footprint_3d(self, img3, foot_asym3):
        for origin in (0, 1, -1, (1, 0, -1)):
            _assert_equal(f"dilation 3d asym origin={origin}",
                          ops.dilation(img3, footprint=foot_asym3, origin=origin),
                          nd.grey_dilation(img3, footprint=foot_asym3, origin=origin))

    @pytest.mark.parametrize("mode", ["reflect", "nearest", "mirror", "wrap"])
    def test_boundary_modes(self, img3, mode):
        _assert_equal(f"dilation mode={mode}",
                      ops.dilation(img3, mode=mode),
                      nd.grey_dilation(img3, footprint=_ones(3), mode=mode))

    @pytest.mark.parametrize("cval", [0.0, 7.0, 999.0])
    def test_constant_mode_cval(self, img3, cval):
        _assert_equal(f"dilation constant cval={cval}",
                      ops.dilation(img3, mode="constant", cval=cval),
                      nd.grey_dilation(img3, footprint=_ones(3),
                                       mode="constant", cval=cval))

    @pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.int32,
                                       np.float32, np.float64])
    def test_dtypes(self, dtype):
        x = (_RNG.random((9, 10, 11)) * 100).astype(dtype)
        _assert_equal(f"dilation dtype={dtype.__name__}",
                      ops.dilation(x),
                      nd.grey_dilation(x, footprint=_ones(3)))

    def test_binary_input(self, bin3):
        _assert_equal("dilation binary",
                      ops.dilation(bin3),
                      nd.grey_dilation(bin3, footprint=_ones(3)))

    def test_1d_fallback(self):
        x = _RNG.integers(0, 50, size=17).astype(np.int32)
        _assert_equal("dilation 1d",
                      ops.dilation(x),
                      nd.grey_dilation(x, footprint=_ones(1)))

    def test_output_parameter(self, img3):
        out = np.zeros_like(img3)
        r = ops.dilation(img3, output=out)
        assert r is out
        np.testing.assert_array_equal(out,
                                      nd.grey_dilation(img3, footprint=_ones(3)))

    def test_footprint_dimension_mismatch_raises(self, img3):
        with pytest.raises(ValueError):
            ops.dilation(img3, footprint=np.ones((3, 3), bool))

    def test_invalid_mode_raises(self, img3):
        with pytest.raises(ValueError):
            ops.dilation(img3, mode="bogus")


class TestErosionVsScipy:
    """``ops.erosion`` must be identical to ``scipy.ndimage.grey_erosion``."""

    def test_2d_default_footprint(self, img2):
        _assert_equal("erosion 2d default",
                      ops.erosion(img2),
                      nd.grey_erosion(img2, footprint=_ones(2)))

    def test_3d_default_footprint(self, img3):
        _assert_equal("erosion 3d default",
                      ops.erosion(img3),
                      nd.grey_erosion(img3, footprint=_ones(3)))

    def test_explicit_footprints(self, img2, img3):
        for foot in (_ones(2), np.ones((5, 5), bool),
                     nd.generate_binary_structure(2, 1)):
            _assert_equal("erosion 2d foot",
                          ops.erosion(img2, footprint=foot),
                          nd.grey_erosion(img2, footprint=foot))
        for foot in (_ones(3), np.ones((5, 5, 5), bool),
                     nd.generate_binary_structure(3, 1)):
            _assert_equal("erosion 3d foot",
                          ops.erosion(img3, footprint=foot),
                          nd.grey_erosion(img3, footprint=foot))

    def test_asymmetric_footprint_2d(self, img2, foot_asym2):
        for origin in (0, (0, -1), (-1, 0), (-1, -1)):
            _assert_equal(f"erosion 2d asym origin={origin}",
                          ops.erosion(img2, footprint=foot_asym2, origin=origin),
                          nd.grey_erosion(img2, footprint=foot_asym2, origin=origin))

    def test_asymmetric_footprint_3d(self, img3, foot_asym3):
        for origin in (0, 1, -1, (1, 0, -1)):
            _assert_equal(f"erosion 3d asym origin={origin}",
                          ops.erosion(img3, footprint=foot_asym3, origin=origin),
                          nd.grey_erosion(img3, footprint=foot_asym3, origin=origin))

    @pytest.mark.parametrize("mode", ["reflect", "nearest", "mirror", "wrap"])
    def test_boundary_modes(self, img3, mode):
        _assert_equal(f"erosion mode={mode}",
                      ops.erosion(img3, mode=mode),
                      nd.grey_erosion(img3, footprint=_ones(3), mode=mode))

    @pytest.mark.parametrize("cval", [0.0, 7.0, 999.0])
    def test_constant_mode_cval(self, img3, cval):
        _assert_equal(f"erosion constant cval={cval}",
                      ops.erosion(img3, mode="constant", cval=cval),
                      nd.grey_erosion(img3, footprint=_ones(3),
                                      mode="constant", cval=cval))

    @pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.int32,
                                       np.float32, np.float64])
    def test_dtypes(self, dtype):
        x = (_RNG.random((9, 10, 11)) * 100).astype(dtype)
        _assert_equal(f"erosion dtype={dtype.__name__}",
                      ops.erosion(x),
                      nd.grey_erosion(x, footprint=_ones(3)))

    def test_binary_input(self, bin3):
        _assert_equal("erosion binary",
                      ops.erosion(bin3),
                      nd.grey_erosion(bin3, footprint=_ones(3)))

    def test_1d_fallback(self):
        x = _RNG.integers(0, 50, size=17).astype(np.int32)
        _assert_equal("erosion 1d",
                      ops.erosion(x),
                      nd.grey_erosion(x, footprint=_ones(1)))

    def test_output_parameter(self, img3):
        out = np.zeros_like(img3)
        r = ops.erosion(img3, output=out)
        assert r is out
        np.testing.assert_array_equal(out,
                                      nd.grey_erosion(img3, footprint=_ones(3)))

    def test_footprint_dimension_mismatch_raises(self, img3):
        with pytest.raises(ValueError):
            ops.erosion(img3, footprint=np.ones((3, 3), bool))

    def test_invalid_mode_raises(self, img3):
        with pytest.raises(ValueError):
            ops.erosion(img3, mode="bogus")


# ---------------------------------------------------------------------------
# infrec / suprec (CPU)
# ---------------------------------------------------------------------------
def _ref_infrec(input, marker, se):
    """Reference infimum reconstruction: iterative scipy dilation."""
    marker = np.array(marker, copy=True)
    while True:
        temp = marker.copy()
        marker = np.minimum(nd.grey_dilation(marker, footprint=se,
                                             mode="reflect"), input)
        if np.array_equal(marker, temp):
            break
    return marker


def _ref_suprec(input, marker, se):
    """Reference supremum reconstruction: iterative scipy erosion."""
    marker = np.array(marker, copy=True)
    while True:
        temp = marker.copy()
        marker = np.maximum(nd.grey_erosion(marker, footprint=se,
                                            mode="reflect"), input)
        if np.array_equal(marker, temp):
            break
    return marker


class TestInfRec:
    @pytest.mark.parametrize("connectivity", ["chessboard", "taxicab"])
    def test_2d_matches_reference(self, connectivity):
        im = _RNG.integers(0, 100, size=(12, 14)).astype(np.int16)
        marker = np.zeros_like(im)
        marker[3, 4] = 50
        marker[9, 10] = 20
        # well-posed: marker <= input at the seed locations
        im[3, 4] = max(im[3, 4], 50)
        im[9, 10] = max(im[9, 10], 20)
        se = nd.generate_binary_structure(2, 2 if connectivity == "chessboard" else 1)
        got = ops.infrec(im, marker, connectivity)
        _assert_equal("infrec 2d", got, _ref_infrec(im, marker, se))

    @pytest.mark.parametrize("connectivity", ["chessboard", "taxicab"])
    def test_3d_matches_reference(self, connectivity):
        im = _RNG.integers(0, 100, size=(12, 13, 14)).astype(np.int16)
        marker = np.zeros_like(im)
        marker[3, 4, 5] = 50
        im[3, 4, 5] = max(im[3, 4, 5], 50)
        se = nd.generate_binary_structure(3, 3 if connectivity == "chessboard" else 1)
        got = ops.infrec(im, marker, connectivity)
        _assert_equal("infrec 3d", got, _ref_infrec(im, marker, se))

    def test_analytic_full_propagation(self):
        # A single seed of 50 in a flat 100 image: the seed value
        # propagates everywhere (upper bound 100 is never reached).
        im = np.full((9, 9), 100, dtype=np.int32)
        marker = np.zeros_like(im)
        marker[4, 4] = 50
        np.testing.assert_array_equal(ops.infrec(im, marker),
                                     np.full((9, 9), 50, dtype=np.int32))

    def test_connectivity_is_used(self):
        # 2x2 with an anti-diagonal wall of 0: the 50 seed reaches the
        # opposite corner through the diagonal (chessboard) but not
        # through face steps (taxicab).
        im = np.array([[100, 0], [0, 100]], dtype=np.int32)
        marker = np.array([[50, 0], [0, 0]], dtype=np.int32)
        cb = ops.infrec(im, marker, "chessboard")
        tx = ops.infrec(im, marker, "taxicab")
        assert cb[1, 1] == 50
        assert tx[1, 1] == 0

    def test_bounds_and_fixed_point(self):
        im = _RNG.integers(0, 100, size=(10, 11)).astype(np.int16)
        marker = np.zeros_like(im)
        marker[2, 3] = 40
        res = ops.infrec(im, marker)
        assert np.all(marker <= res)
        assert np.all(res <= im)
        se = nd.generate_binary_structure(2, 2)
        np.testing.assert_array_equal(
            np.minimum(nd.grey_dilation(res, footprint=se, mode="reflect"), im),
            res)


class TestSupRec:
    @pytest.mark.parametrize("connectivity", ["chessboard", "taxicab"])
    def test_2d_matches_reference(self, connectivity):
        im = _RNG.integers(0, 100, size=(12, 14)).astype(np.int16)
        marker = np.full_like(im, 100)
        marker[3, 4] = 50
        marker[9, 10] = 20
        # well-posed: marker >= input at the seed locations
        im[3, 4] = min(im[3, 4], 50)
        im[9, 10] = min(im[9, 10], 20)
        se = nd.generate_binary_structure(2, 2 if connectivity == "chessboard" else 1)
        got = ops.suprec(im, marker, connectivity)
        _assert_equal("suprec 2d", got, _ref_suprec(im, marker, se))

    @pytest.mark.parametrize("connectivity", ["chessboard", "taxicab"])
    def test_3d_matches_reference(self, connectivity):
        im = _RNG.integers(0, 100, size=(12, 13, 14)).astype(np.int16)
        marker = np.full_like(im, 100)
        marker[3, 4, 5] = 50
        im[3, 4, 5] = min(im[3, 4, 5], 50)
        se = nd.generate_binary_structure(3, 3 if connectivity == "chessboard" else 1)
        got = ops.suprec(im, marker, connectivity)
        _assert_equal("suprec 3d", got, _ref_suprec(im, marker, se))

    def test_analytic_full_propagation(self):
        # A single 50 seed in a flat 0 image: the 50 propagates
        # everywhere (lower bound 0 is never reached from above).
        im = np.zeros((9, 9), dtype=np.int32)
        marker = np.full((9, 9), 100, dtype=np.int32)
        marker[4, 4] = 50
        np.testing.assert_array_equal(ops.suprec(im, marker),
                                     np.full((9, 9), 50, dtype=np.int32))

    def test_connectivity_is_used(self):
        # Dual of the infrec case: a 0 seed in a 2x2 image whose
        # main diagonal is 0. The 0 reaches the opposite corner through
        # the diagonal (chessboard) but not through face steps (taxicab).
        im = np.array([[0, 100], [100, 0]], dtype=np.int32)
        marker = np.array([[0, 100], [100, 100]], dtype=np.int32)
        cb = ops.suprec(im, marker, "chessboard")
        tx = ops.suprec(im, marker, "taxicab")
        assert cb[1, 1] == 0
        assert tx[1, 1] == 100

    def test_bounds_and_fixed_point(self):
        im = _RNG.integers(0, 100, size=(10, 11)).astype(np.int16)
        marker = np.full_like(im, 100)
        marker[2, 3] = 40
        res = ops.suprec(im, marker)
        assert np.all(im <= res)
        assert np.all(res <= marker)
        se = nd.generate_binary_structure(2, 2)
        np.testing.assert_array_equal(
            np.maximum(nd.grey_erosion(res, footprint=se, mode="reflect"), im),
            res)


# ---------------------------------------------------------------------------
# label (Numba) vs scipy.ndimage.label
# ---------------------------------------------------------------------------
class TestLabel:
    """``ops.label`` must be bit-identical to ``scipy.ndimage.label``
    (same partition *and* the same 1..N numbering, which is what the
    higher-level filters rely on via ``argmax(volumes)``)."""

    @pytest.mark.parametrize("ndim,shape", [(2, (21, 33)), (3, (15, 17, 19)), (1, (40,))])
    @pytest.mark.parametrize("conn", ["chessboard", "taxicab"])
    def test_random_matches_scipy(self, ndim, shape, conn):
        x = _RNG.random(shape) < 0.4
        se = nd.generate_binary_structure(ndim, ndim if conn == "chessboard" else 1)
        ref_lab, ref_n = nd.label(x, structure=se)
        got_lab, got_n = ops.label(x, structure=se)
        assert got_n == ref_n
        assert got_lab.dtype == ref_lab.dtype
        np.testing.assert_array_equal(got_lab, ref_lab)

    def test_crossing_lines(self):
        # Two bars crossing: one component (chessboard and taxicab both
        # connect them here).
        x = np.zeros((10, 10), dtype=bool)
        x[2, 2:8] = True
        x[5, 1:6] = True
        for conn in (2, 1):
            se = nd.generate_binary_structure(2, conn)
            ref_lab, ref_n = nd.label(x, structure=se)
            got_lab, got_n = ops.label(x, structure=se)
            np.testing.assert_array_equal(got_lab, ref_lab)
            assert got_n == ref_n

    def test_border_wrap_regression(self):
        # Foreground on the first and last columns: the left neighbor of
        # the first column must NOT wrap to the last column of the
        # previous row (taxicab keeps the two columns separate).
        x = np.zeros((6, 6), dtype=bool)
        x[:, 0] = True
        x[:, 5] = True
        se = nd.generate_binary_structure(2, 1)
        ref_lab, ref_n = nd.label(x, structure=se)
        got_lab, got_n = ops.label(x, structure=se)
        assert got_n == ref_n == 2
        np.testing.assert_array_equal(got_lab, ref_lab)

    def test_diagonal_border_chessboard(self):
        # Diagonals touching the border connect under chessboard.
        x = np.zeros((9, 9), dtype=bool)
        x[0, 0] = x[1, 1] = x[2, 2] = True
        x[8, 0] = x[7, 1] = True
        se = nd.generate_binary_structure(2, 2)
        ref_lab, ref_n = nd.label(x, structure=se)
        got_lab, got_n = ops.label(x, structure=se)
        np.testing.assert_array_equal(got_lab, ref_lab)
        assert got_n == ref_n == 2

    def test_all_zero_and_all_one(self):
        z, n = ops.label(np.zeros((5, 5), dtype=bool))
        assert n == 0 and not z.any()
        o, n = ops.label(np.ones((5, 5), dtype=bool))
        assert n == 1 and (o == 1).all()

    def test_returns_int32_labels(self):
        lab, _ = ops.label(_RNG.random((8, 8)) > 0.5)
        assert lab.dtype == np.int32


# ---------------------------------------------------------------------------
# gaussian_filter (Numba) vs scipy.ndimage.gaussian_filter
# ---------------------------------------------------------------------------
def _assert_close_scipy(got, ref):
    """``ops.gaussian_filter`` is single-precision, so it agrees with the
    double-precision ``scipy.ndimage.gaussian_filter`` reference to within
    a few ULPs of the output dtype (not bit-exactly)."""
    if np.issubdtype(got.dtype, np.integer):
        d = int(np.abs(got.astype(np.int64) - ref.astype(np.int64)).max())
        assert d <= 2, "max abs diff vs scipy = %d (expected <= 2)" % d
    else:
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-3)


class TestGaussianFilter:
    """``ops.gaussian_filter`` must match ``scipy.ndimage.gaussian_filter``
    (same kernel, boundary modes, per-axis rounding) to within a few ULPs
    of the output dtype -- single precision, not bit-identical."""

    @pytest.mark.parametrize("shape", [(30,), (8, 10), (6, 7, 9)])
    @pytest.mark.parametrize("sigma", [0.5, 1.0, 2.3])
    @pytest.mark.parametrize("mode", ["reflect", "constant", "nearest", "mirror", "wrap"])
    def test_f64_matches_scipy(self, shape, sigma, mode):
        cval = 0.5 if mode == "constant" else 0.0
        x = _RNG.random(shape)
        ref = nd.gaussian_filter(x, sigma, mode=mode, cval=cval)
        got = ops.gaussian_filter(x, sigma, mode=mode, cval=cval)
        _assert_close_scipy(got, ref)

    @pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.int32])
    def test_dtype_roundtrip_matches_scipy(self, dtype):
        # scipy stores each axis pass in the output dtype, so the result for
        # a lossy dtype tracks scipy's per-axis truncation (within a ULP).
        for shape in ((6, 7, 8), (9, 11), (25,)):
            x = (_RNG.random(shape) * 255).astype(dtype)
            ref = nd.gaussian_filter(x, 1.0)
            got = ops.gaussian_filter(x, 1.0)
            assert got.dtype == ref.dtype
            _assert_close_scipy(got, ref)

    def test_per_axis_sigma(self):
        x = _RNG.random((5, 6, 7))
        _assert_close_scipy(
            ops.gaussian_filter(x, [0.7, 1.3, 2.1]),
            nd.gaussian_filter(x, [0.7, 1.3, 2.1]))

    def test_sigma_zero_axis_skipped(self):
        x = _RNG.random((5, 6, 7))
        _assert_close_scipy(
            ops.gaussian_filter(x, [0.0, 1.3, 2.1]),
            nd.gaussian_filter(x, [0.0, 1.3, 2.1]))

    def test_sigma_zero_identity(self):
        x = _RNG.random((5, 5))
        np.testing.assert_array_equal(ops.gaussian_filter(x, 0), x)

    def test_truncate(self):
        x = _RNG.random((20,))
        _assert_close_scipy(
            ops.gaussian_filter(x, 1.0, truncate=2.0),
            nd.gaussian_filter(x, 1.0, truncate=2.0))

    def test_constant_image(self):
        c = np.full((6, 6, 6), 7.0)
        _assert_close_scipy(
            ops.gaussian_filter(c, 1.2), nd.gaussian_filter(c, 1.2))

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            ops.gaussian_filter(_RNG.random((5, 5)), 1.0, mode="bogus")

    def test_invalid_sigma_raises(self):
        with pytest.raises(ValueError):
            ops.gaussian_filter(_RNG.random((5, 5)), -1.0)


# ---------------------------------------------------------------------------
# infrec_cupy / suprec_cupy (GPU) vs CPU
# ---------------------------------------------------------------------------
class TestInfSupRecCupy:
    def _data(self):
        im = _RNG.integers(0, 100, size=(12, 13, 14)).astype(np.int16)
        marker = np.zeros_like(im)
        marker[3, 4, 5] = 50
        marker[8, 9, 10] = 25
        # well-posed: marker <= input at the seed locations
        im[3, 4, 5] = max(im[3, 4, 5], 50)
        im[8, 9, 10] = max(im[8, 9, 10], 25)
        return im, marker

    def _data_sup(self):
        im = _RNG.integers(0, 100, size=(12, 13, 14)).astype(np.int16)
        marker = np.full_like(im, 100)
        marker[3, 4, 5] = 50
        marker[8, 9, 10] = 25
        # well-posed: marker >= input at the seed locations
        im[3, 4, 5] = min(im[3, 4, 5], 50)
        im[8, 9, 10] = min(im[8, 9, 10], 25)
        return im, marker

    @pytest.mark.parametrize("connectivity", ["chessboard", "taxicab"])
    def test_infrec_cupy_matches_cpu(self, connectivity):
        pytest.importorskip("cupy")
        im, marker = self._data()
        _assert_equal("infrec_cupy",
                      ops.infrec_cupy(im, marker, connectivity),
                      ops.infrec(im, marker, connectivity))

    @pytest.mark.parametrize("connectivity", ["chessboard", "taxicab"])
    def test_suprec_cupy_matches_cpu(self, connectivity):
        pytest.importorskip("cupy")
        im, marker = self._data_sup()
        _assert_equal("suprec_cupy",
                      ops.suprec_cupy(im, marker, connectivity),
                      ops.suprec(im, marker, connectivity))

    @pytest.mark.parametrize("connectivity", ["chessboard", "taxicab"])
    def test_ill_posed_cpu_gpu_agree(self, connectivity):
        """Even when the marker is not bounded by the input, both
        variants must converge to the same fixed point (regression
        test for the CPU iteration cap)."""
        pytest.importorskip("cupy")
        im = _RNG.integers(0, 50, size=(10, 11, 12)).astype(np.int16)
        marker = _RNG.integers(0, 80, size=(10, 11, 12)).astype(np.int16)
        _assert_equal("infrec ill-posed",
                      ops.infrec_cupy(im, marker, connectivity),
                      ops.infrec(im, marker, connectivity))
        im2 = _RNG.integers(0, 50, size=(10, 11, 12)).astype(np.int16)
        marker2 = _RNG.integers(0, 80, size=(10, 11, 12)).astype(np.int16)
        _assert_equal("suprec ill-posed",
                      ops.suprec_cupy(im2, marker2, connectivity),
                      ops.suprec(im2, marker2, connectivity))

    def test_infrec_cupy_returns_numpy(self):
        cp = pytest.importorskip("cupy")
        im, marker = self._data()
        res = ops.infrec_cupy(im, marker)
        assert type(res) is np.ndarray
