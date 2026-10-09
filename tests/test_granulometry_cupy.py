# -*- coding: utf-8 -*-
"""Validate granulometry_cupy (GPU) against the CPU granulometry (euclidean).

The GPU path must return results identical to the CPU path: same maximal
balls, same per-radius volumes. Skipped if cupy is not available.
"""

import numpy as np

try:
    import cupy as cp  # noqa: F401

    from pymiam.analysis import granulometry, granulometry_cupy

    HAVE_CUPY = True
except ImportError:
    HAVE_CUPY = False


def make_spheres():
    shape = (64, 64, 64)
    img = np.zeros(shape, dtype=bool)
    zz, yy, xx = np.mgrid[0:64, 0:64, 0:64]
    for r, (cz, cy, cx) in zip([5, 3, 8, 2], [(16, 16, 16), (16, 40, 16), (40, 16, 16), (40, 40, 40)]):
        img[(zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = True
    return img


def make_spheres_2d():
    img = np.zeros((80, 80), dtype=bool)
    yy, xx = np.mgrid[0:80, 0:80]
    for r, (cy, cx) in zip([4, 7, 2], [(20, 20), (50, 30), (30, 55)]):
        img[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = True
    return img


def main():
    if not HAVE_CUPY:
        print("cupy not available, skipping")
        return True

    rng = np.random.default_rng(42)
    cases = [
        ("spheres 64^3", make_spheres(), np.arange(1, 13)),
        ("spheres 2D", make_spheres_2d(), np.arange(1, 10)),
        ("random 2D 96x96", rng.random((96, 96)) > 0.5, np.arange(1, 13)),
        ("random 3D 48^3", rng.random((48, 48, 48)) > 0.5, np.arange(1, 10)),
        ("random 3D 64^3 dense", rng.random((64, 64, 64)) > 0.3, np.arange(1, 10)),
        ("float radii", make_spheres(), np.array([0.5, 1.5, 2.5, 8.5, 100.0, -1.0])),
        ("empty 3D", np.zeros((16, 16, 16), dtype=bool), np.arange(1, 6)),
    ]

    single = np.zeros((16, 16, 16), dtype=bool)
    single[8, 8, 8] = True
    cases.append(("single voxel", single, np.arange(1, 6)))

    big = np.zeros((101, 101, 101), dtype=bool)
    zz, yy, xx = np.mgrid[0:101, 0:101, 0:101]
    big[(zz - 50) ** 2 + (yy - 50) ** 2 + (xx - 50) ** 2 <= 30 * 30] = True
    cases.append(("single big sphere", big, np.arange(1, 35)))

    all_ok = True
    for name, img, radii in cases:
        cpu = np.asarray(granulometry(img, radii, metric="euclidean"))
        gpu = np.asarray(granulometry_cupy(img, radii, metric="euclidean"))
        ok = np.array_equal(cpu, gpu)
        all_ok &= ok
        print(f"  {name:24s} : {'OK' if ok else 'MISMATCH'}" + ("" if ok else f"\n    cpu {cpu}\n    gpu {gpu}"))

    # error paths
    try:
        granulometry_cupy(np.zeros((8, 8), dtype=bool), np.arange(1, 3), metric="taxicab")
        print("  taxicab error path     : FAIL (no exception)")
        all_ok = False
    except ValueError:
        print("  taxicab error path     : OK")
    try:
        granulometry_cupy(np.zeros(8), np.arange(1, 3))
        print("  1D error path          : FAIL (no exception)")
        all_ok = False
    except ValueError:
        print("  1D error path          : OK")

    print("ALL PASS:", all_ok)
    return all_ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
