# -*- coding: utf-8 -*-
"""Compare pymiam.analysis distance transforms (Numba) against scipy references.

Runs 2D (128x128) and 3D (128^3) binary images for the euclidean, taxicab and
chessboard metrics, reports max abs/rel differences, a known-shape sanity check
and a simple benchmark (Numba vs scipy).

Convention
----------
The Numba kernel (distance_transform_numba) returns, for each FOREGROUND (True/1)
voxel, the distance to the nearest BACKGROUND (False/0) voxel, and 0 on the
background. This is the distance map used by granulometry.

scipy's distance_transform_edt / distance_transform_cdt / distance_transform_bf
use the SAME convention (verified empirically: a single foreground voxel gives a
distance at that voxel and 0 on the background; EDT and BF-euclidean agree to
bit equality; CDT and BF agree exactly for taxicab/chessboard). So NO mask
inversion is needed: scipy_fn(binary) is the direct reference.

scipy references used (all exact, all fast on 128^3):
  - euclidean   -> distance_transform_edt
  - taxicab     -> distance_transform_cdt(metric='taxicab')
  - chessboard  -> distance_transform_cdt(metric='chessboard')
"""

import time

import numpy as np
import scipy.ndimage as nd

from pymiam.analysis import distance_transform_numba


def scipy_reference(metric, binary):
    if metric == "euclidean":
        return nd.distance_transform_edt(binary)
    if metric == "taxicab":
        return nd.distance_transform_cdt(binary, metric="taxicab")
    if metric == "chessboard":
        return nd.distance_transform_cdt(binary, metric="chessboard")
    raise ValueError(metric)


def make_binary(shape, p=0.4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random(shape) < p


def warmup():
    """Compile the Numba kernels on a tiny array so benchmarks exclude JIT."""
    small3 = np.zeros((8, 8, 8), dtype=bool)
    small3[2:6, 2:6, 2:6] = True
    for m in ("euclidean", "taxicab", "chessboard"):
        distance_transform_numba(small3, metric=m)
    small2 = np.zeros((8, 8), dtype=bool)
    small2[2:6, 2:6] = True
    for m in ("euclidean", "taxicab", "chessboard"):
        distance_transform_numba(small2, metric=m)


def compare(metric, binary):
    res = np.asarray(distance_transform_numba(binary, metric=metric), dtype=np.float64)
    ref = np.asarray(scipy_reference(metric, binary), dtype=np.float64)

    if res.shape != ref.shape:
        return dict(ok=False, note=f"shape mismatch {res.shape} vs {ref.shape}")

    diff = np.abs(res - ref)
    max_abs = float(diff.max())
    nz = ref > 0
    max_rel = float((diff[nz] / np.maximum(ref[nz], 1e-12)).max()) if nz.any() else 0.0

    # float32 (numba) vs float64 (scipy): allow a small rounding tolerance
    atol, rtol = 1e-4, 1e-5
    tol = atol + rtol * np.abs(ref)
    n_bad = int((diff > tol).sum())

    out = dict(ok=n_bad == 0, max_abs=max_abs, max_rel=max_rel, n_bad=n_bad,
               n_total=res.size, n_foreground=int(binary.sum()))
    if n_bad:
        worst = np.dstack(np.unravel_index(np.argsort(diff.ravel())[-5:], ref.shape))[0]
        out["worst"] = [(tuple(i), float(res[i]), float(ref[i])) for i in worst]
    return out


def sanity_sphere():
    """Single inscribed sphere (radius 20) in 64^3: max DT should be ~radius."""
    shape = (64, 64, 64)
    img = np.zeros(shape, dtype=bool)
    zz, yy, xx = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]]
    c = ((shape[0] - 1) / 2, (shape[1] - 1) / 2, (shape[2] - 1) / 2)
    r = 20.0
    img[(zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2 <= r * r] = True

    res = distance_transform_numba(img, metric="euclidean")
    ref = nd.distance_transform_edt(img)
    return dict(numba_max=float(res.max()), scipy_max=float(ref.max()),
                max_abs_diff=float(np.max(np.abs(res - ref))))


def benchmark(metric, binary, n_runs=3):
    t_numba, t_scipy = [], []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        distance_transform_numba(binary, metric=metric)
        t_numba.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        scipy_reference(metric, binary)
        t_scipy.append(time.perf_counter() - t0)
    return float(np.median(t_numba)), float(np.median(t_scipy))


def main():
    warmup()

    cases = [
        ("2D 128x128", make_binary((128, 128), p=0.4, seed=0)),
        ("3D 128^3", make_binary((128, 128, 128), p=0.4, seed=1)),
    ]
    metrics = ["euclidean", "taxicab", "chessboard"]

    print("=" * 78)
    print("CORRECTNESS (Numba vs scipy, 'foreground-to-background' convention)")
    print("=" * 78)
    for label, binary in cases:
        print(f"\n### {label}  (foreground voxels: {int(binary.sum())})")
        for m in metrics:
            r = compare(m, binary)
            if "note" in r:
                print(f"  {m:10s}  NOTE: {r['note']}")
                continue
            status = "OK  " if r["ok"] else "FAIL"
            print(f"  {m:10s}  [{status}] max_abs={r['max_abs']:.3e}  "
                  f"max_rel={r['max_rel']:.3e}  n_bad={r['n_bad']}/{r['n_total']}")
            if r.get("worst"):
                for pos, rv, rf in r["worst"]:
                    print(f"             worst at {pos}: numba={rv!r}  scipy={rf!r}")

    print("\n" + "=" * 78)
    print("SANITY CHECK (single inscribed sphere, radius 20, 64^3)")
    print("=" * 78)
    s = sanity_sphere()
    print(f"  numba max dt = {s['numba_max']:.4f}   scipy max dt = {s['scipy_max']:.4f}   "
          f"max abs diff = {s['max_abs_diff']:.3e}")

    print("\n" + "=" * 78)
    print("BENCHMARK (median of 3 runs, JIT pre-compiled)")
    print("=" * 78)
    for label, binary in cases:
        print(f"\n### {label}")
        for m in metrics:
            tn, ts = benchmark(m, binary)
            print(f"  {m:10s}  numba={tn:8.4f}s   scipy={ts:8.4f}s   speedup={ts / tn:7.2f}x")


if __name__ == "__main__":
    main()
