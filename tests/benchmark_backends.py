# -*- coding: utf-8 -*-
"""Backend benchmark for ``pymiam``: CuPy (GPU) vs Numba (CPU) vs
Scipy/NumPy (CPU), on a big 3-D image (default 256^3).

Standalone script (not collected by pytest)::

    python tests/benchmark_backends.py                # 256^3, 3 reps
    python tests/benchmark_backends.py --size 128     # faster
    python tests/benchmark_backends.py --reps 5 --it 10

For every operation the script:
  1. checks that the backends agree (exact match, or a 1-level rounding
     tolerance for the float32 GPU gaussian in ``sharpen``);
  2. warms up each backend (Numba JIT, CuPy allocation);
  3. times ``--reps`` runs and reports the median time and the speedup
     versus the slowest backend.
"""
import argparse
import sys
import time

import numpy as np
import scipy.ndimage as nd

from pymiam import filters, ops

_CUPY = None
try:
    import cupy as _CUPY
    from cupyx.scipy.ndimage import (
        grey_dilation as _cnd_gd,
        grey_erosion as _cnd_ge,
    )
except ImportError:  # pragma: no cover
    _CUPY = None


# ---------------------------------------------------------------------------
# Scipy/NumPy reference implementations (the "plain CPU" baselines)
# ---------------------------------------------------------------------------
def _sharpen_numpy(im, alpha=1.0):
    blurred = nd.gaussian_filter(im, 1).astype(np.float32)
    im_f = im.astype(np.float32)
    return np.clip(im_f + alpha * (im_f - blurred), 0, 255).astype(np.uint8)


def _area_opening_numpy(im, n, connectivity="chessboard"):
    d = im.ndim
    k = d if connectivity == "chessboard" else 1
    se = nd.generate_binary_structure(d, k)
    labels, nlab = nd.label(im, structure=se)
    vol = nd.sum(im, labels=labels, index=list(range(0, nlab + 1)))
    ind = np.where(vol > n, 1, 0).astype(np.uint8)
    return ind[labels]


def _normalize_numpy(arr):
    a = np.asarray(arr)
    mn, mx = a.min(), a.max()
    if mx == mn:
        return np.zeros_like(a, dtype=np.float32)
    return ((a - mn) / (mx - mn)).astype(np.float32)


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
def _sync():
    if _CUPY is not None:
        _CUPY.cuda.Device().synchronize()


def timeit(fn, reps):
    fn()  # warm-up: Numba JIT compilation, CuPy device allocation
    _sync()
    times = []
    for _ in range(reps):
        _sync()
        t0 = time.perf_counter()
        fn()
        _sync()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def _fmt(t):
    if t >= 10:
        return f"{t:8.2f}"
    if t >= 0.01:
        return f"{t:8.3f}"
    return f"{t:8.4f}"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def make_data(size, seed):
    rng = np.random.default_rng(seed)
    shape = (size, size, size)

    gray = rng.integers(0, 256, size=shape, dtype=np.uint8)

    # structured solid for the binary morphology filters: a big block
    # with one enclosed cavity and one border-connected hole
    solid = np.zeros(shape, dtype=np.uint8)
    lo, hi = size // 4, 3 * size // 4
    solid[lo:hi, lo:hi, lo:hi] = 1
    c1, c2 = size // 2 - 4, size // 2 + 4
    solid[c1:c2, c1:c2, c1:c2] = 0
    solid[0:size // 16, size // 3:2 * size // 3, size // 3:2 * size // 3] = 0

    # grayscale image for the reconstruction-based filters
    f = rng.integers(0, 128, size=shape).astype(np.int16)

    return gray, solid, f


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
def build_benchmarks(size, it):
    gray, solid, f = make_data(size, seed=0)
    ones3 = np.ones((3, 3, 3), dtype=bool)
    cross = nd.generate_binary_structure(3, 1)
    B = []

    def add(name, entries):
        B.append((name, entries))

    # -- grey-level morphology (3 backends) --------------------------------
    # the CuPy entries round-trip through NumPy (H2D + compute + D2H),
    # like the public *cupy filters, so every backend is measured on
    # the same input/output convention
    if _CUPY is not None:
        add("dilation (3x3x3)", [
            ("Numba", lambda: ops.dilation(gray)),
            ("Scipy", lambda: nd.grey_dilation(gray, footprint=ones3)),
            ("CuPy", lambda: _CUPY.asnumpy(
                _cnd_gd(_CUPY.asarray(gray), footprint=_CUPY.asarray(ones3)))),
        ])
        add("erosion (3x3x3)", [
            ("Numba", lambda: ops.erosion(gray)),
            ("Scipy", lambda: nd.grey_erosion(gray, footprint=ones3)),
            ("CuPy", lambda: _CUPY.asnumpy(
                _cnd_ge(_CUPY.asarray(gray), footprint=_CUPY.asarray(ones3)))),
        ])
    else:
        add("dilation (3x3x3)", [
            ("Numba", lambda: ops.dilation(gray)),
            ("Scipy", lambda: nd.grey_dilation(gray, footprint=ones3)),
        ])
        add("erosion (3x3x3)", [
            ("Numba", lambda: ops.erosion(gray)),
            ("Scipy", lambda: nd.grey_erosion(gray, footprint=ones3)),
        ])

    # -- sharpen (3 backends) ----------------------------------------------
    entries = [
        ("Numba", lambda: filters.sharpen(gray, alpha=1.0)),
        ("Scipy/NumPy", lambda: _sharpen_numpy(gray, alpha=1.0)),
    ]
    if _CUPY is not None:
        entries.append(("CuPy", lambda: filters.sharpen_cupy(gray, alpha=1.0)))
    add("sharpen (gaussian + unsharp)", entries)

    # -- contrast -----------------------------------------------------------
    entries = [("Scipy/NumPy", lambda: filters.contrast(gray))]
    if _CUPY is not None:
        entries.append(("CuPy", lambda: filters.contrast_cupy(gray)))
    add("contrast (toggle)", entries)

    # -- area_opening -------------------------------------------------------
    n = size * size // 10
    entries = [
        ("Numba", lambda: filters.area_opening(solid, n)),
        ("Scipy/NumPy", lambda: _area_opening_numpy(solid, n)),
    ]
    if _CUPY is not None:
        entries.append(("CuPy", lambda: filters.area_opening_cupy(solid, n)))
    add(f"area_opening (n={n})", entries)

    # -- fill_holes / fill_noisy_holes --------------------------------------
    entries = [("Scipy/NumPy", lambda: filters.fill_holes(solid))]
    if _CUPY is not None:
        entries.append(("CuPy", lambda: filters.fill_holes_cupy(solid)))
    add("fill_holes", entries)

    entries = [("Scipy/NumPy", lambda: filters.fill_noisy_holes(solid, 1))]
    if _CUPY is not None:
        entries.append(("CuPy", lambda: filters.fill_noisy_holes_cupy(solid, 1)))
    add("fill_noisy_holes (size=1)", entries)

    # -- reconstruction-based filters (Numba vs CuPy) -----------------------
    if _CUPY is not None:
        add("regmin (h=1)", [
            ("Numba", lambda: filters.regmin(f, 1)),
            ("CuPy", lambda: filters.regmin_cupy(f, 1)),
        ])
        add("regmax (h=1)", [
            ("Numba", lambda: filters.regmax(f, 1)),
            ("CuPy", lambda: filters.regmax_cupy(f, 1)),
        ])
        add("openrec (cross SE)", [
            ("Numba", lambda: filters.openrec(f, cross, "taxicab")),
            ("CuPy", lambda: filters.openrec_cupy(f, cross, "taxicab")),
        ])
        add("closerec (cross SE)", [
            ("Numba", lambda: filters.closerec(f, cross, "taxicab")),
            ("CuPy", lambda: filters.closerec_cupy(f, cross, "taxicab")),
        ])

    # -- anisotropic diffusion (Numba parallel vs serial) -------------------
    add(f"anisotropic_diffusion (it={it})", [
        ("Numba parallel",
         lambda: filters.anisotropic_diffusion(gray, it=it, conductance=10)),
        ("Numba serial",
         lambda: filters.anisotropic_diffusion(gray, it=it, conductance=10,
                                               parallel=False)),
    ])

    # -- normalize -----------------------------------------------------------
    add("normalize", [
        ("Numba", lambda: filters.normalize(gray)),
        ("NumPy", lambda: _normalize_numpy(gray)),
    ])

    return B


def check_results(B):
    """Run every backend once and check that the results agree."""
    print("\n[check] backend agreement (exact, or <= 1 for float32 gaussian)")
    n_ok = n_bad = 0
    for name, entries in B:
        if len(entries) < 2:
            continue
        results = [fn() for _, fn in entries]
        ref = results[0]
        ok = True
        for (label, _), r in zip(entries[1:], results[1:]):
            if np.array_equal(ref, r):
                continue
            if np.abs(ref.astype(np.int16) - r.astype(np.int16)).max() <= 1:
                continue
            ok = False
            break
        tag = "ok" if ok else "MISMATCH"
        n_ok += ok
        n_bad += (not ok)
        print(f"  {name:38s} {tag}")
    _sync()
    return n_ok, n_bad


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Benchmark pymiam backends: CuPy vs Numba vs Scipy/NumPy")
    ap.add_argument("--size", type=int, default=256,
                    help="cube edge in voxels (default: 256)")
    ap.add_argument("--reps", type=int, default=3,
                    help="timed repetitions, median reported (default: 3)")
    ap.add_argument("--it", type=int, default=5,
                    help="anisotropic_diffusion iterations (default: 5)")
    ap.add_argument("--no-check", action="store_true",
                    help="skip the backend agreement check")
    args = ap.parse_args(argv)

    n_vox = args.size ** 3
    print("=" * 66)
    print(" Benchmark: pymiam backends (CuPy vs Numba vs Scipy/NumPy)")
    print(f" cube: {args.size}^3 = {n_vox:,} voxels | "
          f"reps: {args.reps} | anisotropic it: {args.it}")
    print(f" cupy: {'yes' if _CUPY is not None else 'NOT INSTALLED (skipped)'}")
    print("=" * 66)

    B = build_benchmarks(args.size, args.it)

    if not args.no_check:
        check_results(B)

    print()
    for name, entries in B:
        times = {}
        for label, fn in entries:
            times[label] = timeit(fn, args.reps)
        slowest = max(times.values())
        width = max(len(l) for l in times)
        print(f"{name}")
        for label, t in times.items():
            print(f"  {label:<{width}}  {_fmt(t)} s   {slowest / t:5.2f}x")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
