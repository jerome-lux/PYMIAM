#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare ``granulometry_dt_numba`` (CPU, Numba) with
``granulometry_dt_cupy`` (GPU, CuPy).

Both implement the same distance-transform / local-thickness granulometry
(a pixel survives the opening of radius ``r`` iff it lies in a
disk/sphere of radius ``>= r`` inscribed in the foreground). The Numba
version replaces the CuPy operations with the Numba Euclidean distance
transforms (``_edt_2d`` / ``_edt_3d`` of ``pymiam.analysis``) and plain
NumPy boolean bookkeeping, so the two are intended to return the **same
result** (both work in float32).

The script checks, for 2-D and 3-D images and for several parameter
combinations (default, ``border_value=0``, ``invert=True``, capped
``maxit``):

  * the spectrum ``vol`` (deleted pixels per radius),
  * the probability ``prob``,
  * the local-thickness map (``return_img=True``),

and prints a Numba vs CuPy benchmark.

Pass criteria (allowing for float32 ULP flips in the ``DT >= r``
comparisons):

  * ``|vol_numba - vol_cupy| <= max(2, 1% of the deleted volume)`` per bin,
  * at most 0.1% of the foreground pixels have a different local thickness,
    and any difference is bounded by 1 radius,
  * ``prob`` agrees to ``rtol=1e-12``.

Exits with status 0 if all comparisons pass, 1 otherwise.

Requires cupy (``pip install pymiam[gpu]``). Run::

    python tests/compare_dt_numba_vs_cupy.py [--size2d 256] [--N3d 128]
"""
import argparse
import contextlib
import io
import sys
import time

import numpy as np

import pymiam.analysis as A


# ---------------------------------------------------------------------------
# Test images (same shapes as tests/compare_dt_vs_opening.py)
# ---------------------------------------------------------------------------
def make_2d(S):
    img = np.zeros((S, S), dtype=bool)
    yy, xx = np.indices((S, S))
    img |= (xx - S // 2) ** 2 + (yy - S // 2) ** 2 <= (0.20 * S) ** 2
    img |= (xx - 0.30 * S) ** 2 + (yy - 0.30 * S) ** 2 <= (0.13 * S) ** 2
    img |= (xx - 0.41 * S) ** 2 + (yy - 0.37 * S) ** 2 <= (0.10 * S) ** 2
    s = int(0.16 * S)
    z0 = int(0.62 * S)
    img[z0:z0 + s, z0:z0 + s] = True
    return img


def make_3d(N):
    img = np.zeros((N, N, N), dtype=bool)
    c = N // 2
    zz, yy, xx = np.indices((N, N, N))
    img |= (xx - c) ** 2 + (yy - c) ** 2 + (zz - c) ** 2 <= (0.16 * N) ** 2
    img |= (xx - 0.30 * N) ** 2 + (yy - 0.30 * N) ** 2 + (zz - 0.30 * N) ** 2 \
        <= (0.12 * N) ** 2
    img |= (xx - 0.40 * N) ** 2 + (yy - 0.36 * N) ** 2 + (zz - 0.37 * N) ** 2 \
        <= (0.09 * N) ** 2
    s = int(0.16 * N)
    z0 = int(0.62 * N)
    img[z0:z0 + s, z0:z0 + s, z0:z0 + s] = True
    return img


# ---------------------------------------------------------------------------
def _call(fn, img, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        out = fn(img, return_img=True, **kw)
    vol, prob, lt = out
    if hasattr(lt, "get"):
        lt = lt.get()  # CuPy array -> NumPy
    return np.asarray(vol, dtype=np.float64), np.asarray(prob, dtype=np.float64), np.asarray(lt)


def compare(img, invert=False, **kw):
    """One numba-vs-cupy comparison; returns (ok, report dict)."""
    vn, pn, ltn = _call(A.granulometry_dt_numba, img, invert=invert, **kw)
    vc, pc, ltc = _call(A.granulometry_dt_cupy, img, invert=invert, **kw)

    if len(vn) != len(vc):
        return False, dict(ok=False, note="spectrum length mismatch %d vs %d" % (len(vn), len(vc)))

    eff_fg = (img > 0) if not invert else ~(img > 0)
    n_fg = int(eff_fg.sum())

    if ltn.shape != ltc.shape:
        return False, dict(ok=False, note="lt shape mismatch %s vs %s" % (ltn.shape, ltc.shape))

    dvol = np.abs(vn - vc)
    max_vol = float(dvol.max()) if vn.size else 0.0
    tol_vol = max(2.0, 0.01 * vn.sum())
    n_vol_diff = int((dvol > 0).sum())

    dlt = np.abs(ltn - ltc)
    max_lt = float(dlt.max()) if ltn.size else 0.0
    n_lt_diff = int((ltn != ltc).sum())
    tol_lt_count = 0.001 * n_fg

    prob_ok = bool(np.allclose(pn, pc, rtol=1e-12, atol=1e-15))
    ok = (max_vol <= tol_vol and n_lt_diff <= tol_lt_count
          and max_lt <= 1.0 and prob_ok)
    return ok, dict(ok=ok, n_fg=n_fg,
                    max_vol_diff=max_vol, tol_vol=tol_vol, n_vol_diff=n_vol_diff,
                    max_lt_diff=max_lt, n_lt_diff=n_lt_diff, tol_lt_count=tol_lt_count,
                    prob_max_diff=float(np.abs(pn - pc).max()),
                    vol_sum=int(vn.sum()),
                    bit_exact=bool((dvol == 0).all() and (dlt == 0).all()))


def _time(fn, img, n=3, **kw):
    best = None
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(n):
            t0 = time.perf_counter()
            fn(img, **kw)
            dt = time.perf_counter() - t0
            if best is None or dt < best:
                best = dt
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size2d", type=int, default=256)
    ap.add_argument("--N3d", type=int, default=128)
    ap.add_argument("--n-bench", type=int, default=3)
    args = ap.parse_args()

    # warmup: compile the Numba kernels on a tiny array
    with contextlib.redirect_stdout(io.StringIO()):
        A.granulometry_dt_numba(make_2d(16))

    cases = [
        ("2-D %dx%d" % (args.size2d, args.size2d), make_2d(args.size2d),
         [("default", {}), ("border_value=0", dict(border_value=0)),
          ("invert", dict(invert=True)), ("maxit=20", dict(maxit=20))]),
        ("3-D %d^3" % args.N3d, make_3d(args.N3d),
         [("default", {}), ("border_value=0", dict(border_value=0)),
          ("invert", dict(invert=True)), ("maxit=10", dict(maxit=10))]),
    ]

    all_ok = True
    print("=" * 78)
    print("PARITY  granulometry_dt_numba (CPU, Numba)  vs  granulometry_dt_cupy (GPU, CuPy)")
    print("=" * 78)
    for label, img, variants in cases:
        print("\n### %s  (foreground pixels: %d)" % (label, int(img.sum())))
        for name, kw in variants:
            ok, r = compare(img, invert=kw.pop("invert", False), **kw)
            all_ok &= ok
            status = "OK  " if ok else "FAIL"
            exact = "  [bit-exact]" if r.get("bit_exact") else ""
            if "note" in r:
                print("  %-16s [%s] %s" % (name, status, r["note"]))
                continue
            print("  %-16s [%s]%s vol_diff(max=%g/%g, n=%d)  lt_diff(max=%g, n=%d/%d)  "
                  "prob_maxdiff=%.2e  vol_sum=%d"
                  % (name, status, exact, r["max_vol_diff"], r["tol_vol"], r["n_vol_diff"],
                     r["max_lt_diff"], r["n_lt_diff"], r["n_fg"],
                     r["prob_max_diff"], r["vol_sum"]))

    print("\n" + "=" * 78)
    print("BENCHMARK (best of %d runs, JIT pre-compiled)" % args.n_bench)
    print("=" * 78)
    for label, img, _ in cases:
        tn = _time(A.granulometry_dt_numba, img, n=args.n_bench)
        tc = _time(A.granulometry_dt_cupy, img, n=args.n_bench)
        print("  %-16s numba=%8.3f s   cupy=%8.3f s   speedup(cupy/numba)=%.2f x"
              % (label, tn, tc, tc / tn if tn > 0 else float("nan")))

    print("\n" + "=" * 78)
    print("RESULT: %s" % ("PASS" if all_ok else "FAIL"))
    print("=" * 78)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
