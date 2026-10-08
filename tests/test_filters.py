# -*- coding: utf-8 -*-
"""Tests for the public API of ``pymiam.filters``.

Public functions covered:

    * ``anisotropic_diffusion`` -- Numba PDE solver (2-D/3-D, both modes,
      both conduction options, parallel/serial equivalence, argument
      validation, smoothing behavior).
    * ``regmin`` / ``regmax`` and their ``_numba`` / ``_cupy`` variants --
      regional minima / maxima, checked against scikit-image and against
      a scipy-based iterative reference for taxicab connectivity.
    * ``normalize`` -- min/max normalization to [0, 1].
    * ``sharpen`` / ``sharpen_cupy`` -- unsharp masking, CPU/GPU parity.
    * ``contrast`` / ``contrast_cupy`` -- toggle contrast filter,
      CPU/GPU parity and morphological invariants.
    * ``area_opening`` / ``area_opening_cupy`` -- connected-component
      filtering by (summed) volume, CPU/GPU parity.
    * ``fill_holes`` / ``fill_holes_cupy`` -- keep the solid part(s)
      touching the borders (largest one), CPU/GPU parity.
    * ``fill_noisy_holes`` / ``fill_noisy_holes_cupy`` -- fill enclosed
      cavities, keep border-connected holes, CPU/GPU parity.
    * ``openrec`` / ``closerec`` and their ``_cupy`` variants -- opening
      and closing by reconstruction, checked against scikit-image.

GPU tests are skipped automatically when ``cupy`` is not installed.

Run with::

    pytest tests/test_filters.py -v
"""
import numpy as np
import pytest
import scipy.ndimage as nd

from pymiam import filters

pytest.importorskip("numba")

_RNG = np.random.default_rng(7)


# ---------------------------------------------------------------------------
# anisotropic_diffusion
# ---------------------------------------------------------------------------
class TestAnisotropicDiffusion:
    @pytest.fixture
    def img3(self):
        return (_RNG.random((16, 16, 16)) * 10).astype(np.float32)

    @pytest.fixture
    def img2(self):
        return (_RNG.random((12, 14)) * 10).astype(np.float32)

    def test_shape_and_dtype(self, img3):
        out = filters.anisotropic_diffusion(img3, it=3)
        assert out.shape == img3.shape
        assert out.dtype == img3.dtype

    def test_int_dtype_preserved(self):
        x = (_RNG.random((8, 8, 8)) * 100).astype(np.int16)
        assert filters.anisotropic_diffusion(x, it=2).dtype == np.int16

    def test_it_zero_is_identity(self, img3):
        np.testing.assert_array_equal(
            filters.anisotropic_diffusion(img3, it=0), img3)

    def test_parallel_serial_bit_identical(self, img3):
        a = filters.anisotropic_diffusion(img3, it=5, parallel=True)
        b = filters.anisotropic_diffusion(img3, it=5, parallel=False)
        np.testing.assert_array_equal(a, b)

    def test_smooths_noise(self, img3):
        flat = img3.mean()
        out = filters.anisotropic_diffusion(
            img3, it=20, conductance=25, option=1)
        assert np.std(out - flat) < np.std(img3 - flat)

    def test_constant_image_invariant(self):
        c = np.full((8, 8, 8), 7.0, dtype=np.float64)
        np.testing.assert_array_equal(
            filters.anisotropic_diffusion(c, it=5), c)

    def test_2d(self, img2):
        out = filters.anisotropic_diffusion(img2, it=3)
        assert out.shape == img2.shape
        assert out.dtype == img2.dtype

    def test_curvature_mode_and_options(self, img3):
        for option in (1, 2, 3):
            out = filters.anisotropic_diffusion(
                img3, it=2, mode="curvature", option=option)
            assert out.shape == img3.shape
        for option in (1, 2, 3):
            out = filters.anisotropic_diffusion(img3, it=2, option=option)
            assert out.shape == img3.shape

    def test_voxelspacing_changes_result(self):
        x = (_RNG.random((10, 10, 10)) * 10).astype(np.float32)
        r1 = filters.anisotropic_diffusion(x, it=5)
        r2 = filters.anisotropic_diffusion(x, it=5, voxelspacing=(1, 2, 1))
        assert not np.array_equal(r1, r2)

    def test_input_not_modified(self, img3):
        snapshot = img3.copy()
        filters.anisotropic_diffusion(img3, it=3)
        np.testing.assert_array_equal(img3, snapshot)

    @pytest.mark.parametrize("kwargs", [
        dict(mode="bogus"),
        dict(option=9),
        dict(it=-1),
        dict(dt=0),
        dict(conductance=0),
        dict(voxelspacing=(1, 1)),
    ])
    def test_invalid_arguments_raise(self, img3, kwargs):
        with pytest.raises(ValueError):
            filters.anisotropic_diffusion(img3, **kwargs)


# ---------------------------------------------------------------------------
# regmin / regmax (+ _numba / _cupy variants)
# ---------------------------------------------------------------------------
def _ref_suprec(input, marker, se):
    """Reference supremum reconstruction (iterative scipy erosion)."""
    marker = np.array(marker, copy=True)
    while True:
        temp = marker.copy()
        marker = np.maximum(
            nd.grey_erosion(marker, footprint=se, mode="reflect"), input)
        if np.array_equal(marker, temp):
            break
    return marker


def _ref_infrec(input, marker, se):
    """Reference infimum reconstruction (iterative scipy dilation)."""
    marker = np.array(marker, copy=True)
    while True:
        temp = marker.copy()
        marker = np.minimum(
            nd.grey_dilation(marker, footprint=se, mode="reflect"), input)
        if np.array_equal(marker, temp):
            break
    return marker


class TestRegMinRegMax:
    @pytest.fixture
    def f(self):
        return _RNG.integers(0, 20, size=(16, 16, 16)).astype(np.int32)

    def test_regmin_vs_skimage(self, f):
        try:
            from skimage import morphology as m
        except ImportError:
            pytest.skip("scikit-image not installed")
        got = filters.regmin(f, h=3, connectivity="chessboard")
        ref = (m.reconstruction(f + 3, f, method="erosion") - f) > 0
        np.testing.assert_array_equal(got, ref)

    def test_regmin_taxicab_vs_scipy_reference(self, f):
        se = nd.generate_binary_structure(3, 1)
        got = filters.regmin(f, h=3, connectivity="taxicab")
        ref = (_ref_suprec(f, np.clip(f + 3, -2**31, 2**31 - 1), se)
               .astype(np.int32) - f) > 0
        np.testing.assert_array_equal(got, ref)

    def test_regmax_vs_skimage(self, f):
        try:
            from skimage import morphology as m
        except ImportError:
            pytest.skip("scikit-image not installed")
        got = filters.regmax(f, h=5, connectivity="chessboard")
        ref = (f - m.reconstruction(f - 5, f, method="dilation")) > 0
        np.testing.assert_array_equal(got, ref)

    def test_regmax_taxicab_vs_scipy_reference(self, f):
        se = nd.generate_binary_structure(3, 1)
        got = filters.regmax(f, h=5, connectivity="taxicab")
        ref = (f - _ref_infrec(
            f, np.clip(f - 5, -2**31, 2**31 - 1), se).astype(np.int32)) > 0
        np.testing.assert_array_equal(got, ref)

    def test_h_domes_hierarchy(self, f):
        # a larger h gives a superset of h-dominos
        r1, r5 = filters.regmin(f, 1), filters.regmin(f, 5)
        assert bool(((r1 & ~r5) == 0).all())
        m1, m5 = filters.regmax(f, 1), filters.regmax(f, 5)
        assert bool(((m1 & ~m5) == 0).all())

    def test_regmin_regmax_disjoint(self, f):
        assert bool((filters.regmin(f, 3) & filters.regmax(f, 3)).sum() == 0)

    def test_numba_variants_match(self, f):
        np.testing.assert_array_equal(
            filters.regmin_numba(f, 3), filters.regmin(f, 3))
        np.testing.assert_array_equal(
            filters.regmax_numba(f, 5), filters.regmax(f, 5))

    def test_cupy_variants_match(self, f):
        pytest.importorskip("cupy")
        np.testing.assert_array_equal(
            filters.regmin_cupy(f, 3), filters.regmin(f, 3))
        np.testing.assert_array_equal(
            filters.regmax_cupy(f, 5), filters.regmax(f, 5))
        np.testing.assert_array_equal(
            filters.regmin_cupy(f, 3, "taxicab"),
            filters.regmin(f, 3, "taxicab"))


# ---------------------------------------------------------------------------
# normalize
# ---------------------------------------------------------------------------
class TestNormalize:
    def test_range_and_endpoints(self):
        x = (_RNG.random((4, 4, 4)) * 10 + 3).astype(np.float64)
        out = filters.normalize(x)
        assert out.min() == 0.0
        assert out.max() == 1.0
        assert np.argmin(out) == np.argmin(x)
        assert np.argmax(out) == np.argmax(x)

    def test_dtype_float32(self):
        assert filters.normalize(_RNG.random((3, 3, 3))).dtype == np.float32

    def test_constant_input_to_zeros(self):
        out = filters.normalize(np.full((5, 5, 5), 7.0))
        np.testing.assert_array_equal(out, np.zeros((5, 5, 5), np.float32))

    def test_1d_linear(self):
        out = filters.normalize(np.array([1.0, 2.0, 3.0]))
        np.testing.assert_allclose(out, [0.0, 0.5, 1.0])


# ---------------------------------------------------------------------------
# sharpen
# ---------------------------------------------------------------------------
class TestSharpen:
    @pytest.fixture
    def im(self):
        return (_RNG.random((16, 16, 16)) * 255).astype(np.uint8)

    def test_output_uint8_range(self, im):
        out = filters.sharpen(im, alpha=1.0)
        assert out.dtype == np.uint8
        assert out.shape == im.shape
        assert int(out.min()) >= 0 and int(out.max()) <= 255

    def test_alpha_zero_identity(self, im):
        np.testing.assert_array_equal(filters.sharpen(im, 0.0), im)

    def test_changes_noisy_image(self, im):
        assert bool((filters.sharpen(im, 1.0) != im).any())

    def test_constant_image_cpu(self):
        const = np.full((8, 8, 8), 128, np.uint8)
        np.testing.assert_array_equal(filters.sharpen(const, 1.0), const)

    def test_cpu_gpu_parity(self, im):
        cp = pytest.importorskip("cupy")
        a = filters.sharpen(im, alpha=1.5)
        b = filters.sharpen_cupy(im, alpha=1.5)
        # GPU gaussian runs in float32: allow a 1-level rounding drift
        assert np.abs(a.astype(np.int16) - b.astype(np.int16)).max() <= 1
        assert int((a != b).sum()) < 0.01 * a.size


# ---------------------------------------------------------------------------
# contrast
# ---------------------------------------------------------------------------
class TestContrast:
    @pytest.fixture
    def im(self):
        return (_RNG.random((16, 16, 16)) * 255).astype(np.uint8)

    def test_cpu_gpu_parity_default_se(self, im):
        cp = pytest.importorskip("cupy")
        np.testing.assert_array_equal(
            filters.contrast(im), filters.contrast_cupy(im))

    def test_cpu_gpu_parity_custom_se(self, im):
        cp = pytest.importorskip("cupy")
        se = nd.generate_binary_structure(3, 1)
        np.testing.assert_array_equal(
            filters.contrast(im, se), filters.contrast_cupy(im, se))

    @pytest.mark.parametrize(
        "se,se_used",
        [(None, np.ones((3, 3, 3), bool)),
         (nd.generate_binary_structure(3, 1),
          nd.generate_binary_structure(3, 1))],
        ids=["default-chessboard", "taxicab"])
    def test_morphological_invariants(self, im, se, se_used):
        c = filters.contrast(im, se)
        dil = nd.grey_dilation(im, footprint=se_used)
        ero = nd.grey_erosion(im, footprint=se_used)
        assert bool(((c >= ero) & (c <= dil)).all())
        assert bool(((c == dil) | (c == ero) | (c == im)).all())


# ---------------------------------------------------------------------------
# area_opening
# ---------------------------------------------------------------------------
def _ref_area_opening(im, n, connectivity):
    """Pure scipy reference implementation."""
    d = im.ndim
    k = d if connectivity == "chessboard" else 1
    se = nd.generate_binary_structure(d, k)
    labels, nlab = nd.label(im, structure=se)
    vol = nd.sum(im, labels=labels, index=list(range(0, nlab + 1)))
    ind = np.where(vol > n, 1, 0).astype(np.uint8)
    return ind[labels]


class TestAreaOpening:
    @pytest.fixture
    def im(self):
        im = np.zeros((20, 20, 20), np.uint8)
        im[2:7, 2:7, 2:7] = 1      # 125-voxel component
        im[12:14, 12:14, 12:14] = 1  # 8-voxel component
        im[15, 15, 15] = 1          # 1-voxel component
        return im

    def test_remove_small_components(self, im):
        out = filters.area_opening(im, n=10)
        assert out.dtype == np.uint8
        assert bool(out[3, 3, 3])
        assert bool((out[12:14, 12:14, 12:14] == 0).all())
        assert not bool(out[15, 15, 15])

    def test_threshold_semantics_summed_volume(self):
        # "volume" is the sum of the component values: two voxels of
        # value 2 give volume 4, kept when 4 > n and removed when 4 <= n
        a = np.zeros((8, 8, 8), np.uint8)
        a[2, 2, 2] = 2
        a[2, 2, 3] = 2
        assert bool(filters.area_opening(a, 3).sum() == 2)
        assert bool((filters.area_opening(a, 4) == 0).all())

    def test_n_zero_binary_identity(self):
        b = (_RNG.random((10, 10, 10)) > 0.5).astype(np.uint8)
        np.testing.assert_array_equal(filters.area_opening(b, 0), b)

    def test_connectivity_diagonal(self):
        d = np.zeros((10, 10, 10), np.uint8)
        d[0, 0, 0] = 1
        d[1, 1, 1] = 1
        d[2, 2, 2] = 1
        # one 3-voxel component (chessboard) vs three 1-voxel components
        # (taxicab); n=1 keeps volume > 1 only
        assert bool(filters.area_opening(
            d, 1, "chessboard").sum() == 3)
        assert bool((filters.area_opening(d, 1, "taxicab") == 0).all())

    def test_2d(self):
        im = np.zeros((12, 12), np.uint8)
        im[2:6, 2:6] = 1
        im[8, 8] = 1
        out = filters.area_opening(im, n=5)
        assert bool((out[2:6, 2:6] == 1).all())
        assert not bool(out[8, 8])

    def test_matches_scipy_reference(self, im):
        np.testing.assert_array_equal(
            filters.area_opening(im, 10), _ref_area_opening(im, 10, "chessboard"))
        np.testing.assert_array_equal(
            filters.area_opening(im, 10, "taxicab"),
            _ref_area_opening(im, 10, "taxicab"))

    def test_cpu_gpu_parity(self, im):
        cp = pytest.importorskip("cupy")
        np.testing.assert_array_equal(
            filters.area_opening(im, 10), filters.area_opening_cupy(im, 10))
        np.testing.assert_array_equal(
            filters.area_opening(im, 10, "taxicab"),
            filters.area_opening_cupy(im, 10, "taxicab"))


# ---------------------------------------------------------------------------
# fill_holes
# ---------------------------------------------------------------------------
class TestFillHoles:
    def test_remove_isolated_solid(self):
        im = np.zeros((11, 11, 11), np.uint8)
        im[0, 0, 0] = 1
        im[0, 0, 1:4] = 1   # solid part touching the border
        im[5, 5, 5] = 1     # isolated solid dot
        out = filters.fill_holes(im)
        assert not bool(out[5, 5, 5])
        assert bool(out[0, 0, 0])

    def test_keep_only_largest(self):
        im = np.zeros((11, 11, 11), np.uint8)
        im[0:8, 0, :] = 1        # big bar touching the border (88 voxels)
        im[10, 10, 10] = 1       # isolated dot
        im[10, 10, 0:3] = 1      # small bar touching the border (3 voxels)
        out = filters.fill_holes(im)
        assert bool(out[4, 0, 4])
        assert not bool(out[10, 10, 1])
        assert not bool(out[10, 10, 10])

    def test_cpu_gpu_parity(self):
        cp = pytest.importorskip("cupy")
        im = np.zeros((11, 11, 11), np.uint8)
        im[0:8, 0, :] = 1
        im[5, 5, 5] = 1
        im[10, 10, 0:3] = 1
        np.testing.assert_array_equal(
            filters.fill_holes(im), filters.fill_holes_cupy(im))
        np.testing.assert_array_equal(
            filters.fill_holes(im, "taxicab"),
            filters.fill_holes_cupy(im, "taxicab"))


# ---------------------------------------------------------------------------
# fill_noisy_holes
# ---------------------------------------------------------------------------
class TestFillNoisyHoles:
    @pytest.fixture
    def small_cavity(self):
        im = np.zeros((21, 21, 21), np.uint8)
        im[3:18, 3:18, 3:18] = 1
        im[10:12, 10:12, 10:12] = 0   # small enclosed cavity
        return im

    @pytest.fixture
    def large_cavity(self):
        im = np.zeros((31, 31, 31), np.uint8)
        im[4:27, 4:27, 4:27] = 1
        im[12:20, 12:20, 12:20] = 0   # large enclosed cavity
        im[0:2, 14:17, 14:17] = 0     # border-connected hole
        return im

    def test_small_cavity_filled(self, small_cavity):
        out = filters.fill_noisy_holes(small_cavity, size=1)
        assert out.dtype == np.uint8
        assert bool(out[10, 10, 10]) and bool(out[11, 11, 11])
        assert bool(out[3, 3, 3])

    def test_large_cavity_filled(self, large_cavity):
        out = filters.fill_noisy_holes(large_cavity, size=1)
        assert bool(out[14, 14, 14]) and bool(out[19, 19, 19])

    def test_border_hole_preserved(self, large_cavity):
        out = filters.fill_noisy_holes(large_cavity, size=1)
        assert not bool(out[0, 15, 15])

    def test_all_zero_input(self):
        z = np.zeros((10, 10, 10), np.uint8)
        np.testing.assert_array_equal(
            filters.fill_noisy_holes(z, 1), z)

    def test_all_one_input(self):
        o = np.ones((10, 10, 10), np.uint8)
        np.testing.assert_array_equal(
            filters.fill_noisy_holes(o, 1), o)

    def test_size_and_d_parameters(self, small_cavity):
        for size in (1, 2):
            for d in (1, 2, 3):
                out = filters.fill_noisy_holes(small_cavity, size=size, d=d)
                assert out.shape == small_cavity.shape
                assert out.dtype == np.uint8

    def test_cpu_gpu_parity(self, small_cavity, large_cavity):
        cp = pytest.importorskip("cupy")
        for im in (small_cavity, large_cavity):
            for size in (1, 2):
                np.testing.assert_array_equal(
                    filters.fill_noisy_holes(im, size),
                    filters.fill_noisy_holes_cupy(im, size))
        for d in (1, 2, 3):
            np.testing.assert_array_equal(
                filters.fill_noisy_holes(small_cavity, 1, d=d),
                filters.fill_noisy_holes_cupy(small_cavity, 1, d=d))
        z = np.zeros((10, 10, 10), np.uint8)
        np.testing.assert_array_equal(
            filters.fill_noisy_holes(z, 1), filters.fill_noisy_holes_cupy(z, 1))


# ---------------------------------------------------------------------------
# openrec / closerec (+ _cupy)
# ---------------------------------------------------------------------------
class TestOpenRecClosRec:
    @pytest.fixture
    def im(self):
        return (_RNG.random((14, 14, 14)) * 100).astype(np.int16)

    def test_openrec_chessboard_vs_skimage(self, im):
        try:
            from skimage import morphology as m
        except ImportError:
            pytest.skip("scikit-image not installed")
        se = nd.generate_binary_structure(3, 3)
        got = filters.openrec(im, se, "chessboard")
        ref = m.reconstruction(
            nd.minimum_filter(im, footprint=se), im, method="dilation")
        np.testing.assert_array_equal(got, ref)

    def test_openrec_taxicab_vs_scipy_reference(self, im):
        se = nd.generate_binary_structure(3, 1)
        got = filters.openrec(im, se, "taxicab")
        ref = _ref_infrec(im, nd.minimum_filter(im, footprint=se), se)
        np.testing.assert_array_equal(got, ref)

    def test_closerec_chessboard_vs_skimage(self, im):
        try:
            from skimage import morphology as m
        except ImportError:
            pytest.skip("scikit-image not installed")
        se = nd.generate_binary_structure(3, 3)
        got = filters.closerec(im, se, "chessboard")
        ref = m.reconstruction(
            nd.maximum_filter(im, footprint=se), im, method="erosion")
        np.testing.assert_array_equal(got, ref)

    def test_closerec_taxicab_vs_scipy_reference(self, im):
        se = nd.generate_binary_structure(3, 1)
        got = filters.closerec(im, se, "taxicab")
        ref = _ref_suprec(im, nd.maximum_filter(im, footprint=se), se)
        np.testing.assert_array_equal(got, ref)

    def test_openrec_bounded_above(self, im):
        se = nd.generate_binary_structure(3, 3)
        assert bool((filters.openrec(im, se) <= im).all())

    def test_closerec_bounded_below(self, im):
        se = nd.generate_binary_structure(3, 3)
        assert bool((filters.closerec(im, se) >= im).all())

    def test_openrec_removes_single_peak(self):
        im = np.zeros((9, 9, 9), np.uint8)
        im[4, 4, 4] = 255
        se = nd.generate_binary_structure(3, 3)
        np.testing.assert_array_equal(filters.openrec(im, se),
                                      np.zeros_like(im))

    def test_closerec_fills_hole(self):
        im = np.zeros((9, 9, 9), np.uint8)
        im[2:7, 2:7, 2:7] = 255
        im[4, 4, 4] = 0
        se = nd.generate_binary_structure(3, 3)
        out = filters.closerec(im, se)
        assert out[4, 4, 4] == 255
        assert bool((out[2:7, 2:7, 2:7] == 255).all())

    @pytest.mark.parametrize("connectivity,k", [
        ("chessboard", 3), ("taxicab", 1)])
    def test_cpu_gpu_parity(self, im, connectivity, k):
        cp = pytest.importorskip("cupy")
        se = nd.generate_binary_structure(3, k)
        np.testing.assert_array_equal(
            filters.openrec(im, se, connectivity),
            filters.openrec_cupy(im, se, connectivity))
        np.testing.assert_array_equal(
            filters.closerec(im, se, connectivity),
            filters.closerec_cupy(im, se, connectivity))
