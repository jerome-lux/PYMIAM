# -*- coding: utf-8 -*-
"""Validate extract_percolating_pixels_cupy (GPU) against the CPU/Numba
extract_percolating_pixels.

The GPU path (two-pass `binary_fill_holes` via `cupyx.scipy.ndimage`)
must return a mask identical to the CPU path (single-pass union-find
connected-component labeling).  Skipped if cupy is not available.
"""

import numpy as np

try:
    import cupy as cp  # noqa: F401

    from pymiam.analysis import extract_percolating_pixels, extract_percolating_pixels_cupy

    HAVE_CUPY = True
except ImportError:
    HAVE_CUPY = False


def _cases():
    """A spread of synthetic and random porous volumes."""
    rng = np.random.default_rng(0)
    cases = []

    # Pore channels crossing the whole volume, one per axis.
    im = np.ones((10, 10, 10), dtype=np.int8)
    im[5, 5, :] = 0
    im[3, 5, :] = 0
    cases.append(("x-channel (axis 2)", im))

    im = np.ones((10, 10, 10), dtype=np.int8)
    im[:, 5, 5] = 0
    cases.append(("y-channel (axis 1)", im))

    im = np.ones((10, 10, 10), dtype=np.int8)
    im[5, :, 5] = 0
    cases.append(("z-channel (axis 0)", im))

    # A single closed pore in the middle (never percolates).
    im = np.ones((10, 10, 10), dtype=np.int8)
    im[4:6, 4:6, 4:6] = 0
    cases.append(("closed pore", im))

    # A pore touching only one face (does not percolate).
    im = np.ones((12, 12, 12), dtype=np.int8)
    im[0, 6, 6] = 0
    im[1:4, 5:8, 5:8] = 0
    cases.append(("one-face pore", im))

    # Random porous volumes at several porosities.
    for seed, p in zip(range(4), [0.30, 0.45, 0.55, 0.70]):
        im = (rng.random((24, 24, 24)) < p).astype(np.int8)
        cases.append((f"random 24^3 poro={p}", im))

    # Degenerate volumes.
    cases.append(("all pore", np.zeros((8, 8, 8), dtype=np.int8)))
    cases.append(("all solid", np.ones((8, 8, 8), dtype=np.int8)))

    # Bool input (as used by the rest of the codebase).
    im = (rng.random((20, 20, 20)) < 0.5)
    cases.append(("random bool", im))

    return cases


def main():
    if not HAVE_CUPY:
        print("cupy not available, skipping")
        return True

    all_ok = True
    for name, im in _cases():
        for face in ("x", "y", "z"):
            for conn in ("cityblock", "chessboard"):
                cpu = np.asarray(extract_percolating_pixels(im.copy(), face=face, connectivity=conn))
                gpu = extract_percolating_pixels_cupy(im.copy(), face=face, connectivity=conn)
                gpu = gpu.get() if hasattr(gpu, "get") else np.asarray(gpu)
                ok = np.array_equal(np.asarray(cpu), gpu)
                all_ok &= ok
                if not ok:
                    diff = int((np.asarray(cpu) != gpu).sum())
                    print(f"  {name:20s} face={face} conn={conn:10s} : MISMATCH (diff={diff})")
                else:
                    print(f"  {name:20s} face={face} conn={conn:10s} : OK")

    # Error paths.
    try:
        extract_percolating_pixels_cupy(np.zeros((4, 4, 4)), face="w")
        print("  bad face error path    : FAIL (no exception)")
        all_ok = False
    except ValueError:
        print("  bad face error path    : OK")

    try:
        extract_percolating_pixels_cupy(np.zeros((4, 4, 4)), connectivity="queen")
        print("  bad connectivity path  : FAIL (no exception)")
        all_ok = False
    except ValueError:
        print("  bad connectivity path  : OK")

    try:
        extract_percolating_pixels_cupy(np.zeros((4, 4)))
        print("  2D error path          : FAIL (no exception)")
        all_ok = False
    except ValueError:
        print("  2D error path          : OK")

    # Input must never be modified.
    im = np.ones((10, 10, 10), dtype=np.int8)
    im[5, 5, :] = 0
    snapshot = im.copy()
    extract_percolating_pixels_cupy(im, face="x")
    if np.array_equal(im, snapshot):
        print("  input not modified     : OK")
    else:
        print("  input not modified     : FAIL (input changed)")
        all_ok = False

    print("ALL PASS:", all_ok)
    return all_ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
