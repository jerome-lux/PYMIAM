#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pure-Python reference + benchmark of the numba port of local_orientations.

weave does not run under Python 3.13: there is NO executable
baseline of the original code. The only honest baseline is an
independent reimplementation of the same march algorithm, written
here in pure Python/NumPy (no numba). It serves both as a speed
reference and as a numerical reference.

The public API being verified:

* ``local_orientation_field(img, ..., rank, mode)`` -- the
  orientation field, ``mode`` in {"length", "average"};
* ``eigen_orientation_field(img, ...)`` -- the eigensystem of the
  local orientation tensor (no smoothing, single pass);
* ``anisotropy_field(img, ...)`` -- the anisotropy map
  (lambda_max - lambda_mid) / (lambda_max + lambda_mid), also a
  single pass.

Usage:
    python docs/bench_local_orientations.py --all

NOT part of `pymiam`: this is a development tool.
"""

import argparse
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from pymiam import local_orientations as lo  # noqa: E402


# ---------------------------------------------------------------------------
# Reading the reference volume
# ---------------------------------------------------------------------------

DEFAULT_VTK = r"C:\Users\jerom\Nextcloud\Codes\python27\local-directions\FILLED-PM5S-Etat0-100x100x100.vtk"


def read_vtk_uint8(path):
    """Minimal reader for VTK legacy BINARY STRUCTURED_POINTS, uint8.

    The data is stored in Fortran order (the X axis varies
    fastest), hence the reshape(order='F').

    Prefer `tests/data/FILLED-PM5S-Etat0-100x100x100.vtk` if the
    test team deposited it there, otherwise fall back to the py2
    archive path.
    """
    raw = open(path, "rb").read()
    head = raw[:4096]
    marker = head.find(b"COLOR_SCALARS")
    if marker < 0:
        marker = head.find(b"SCALARS")
    if marker < 0:
        raise ValueError("SCALARS/COLOR_SCALARS not found: %s" % path)
    eol = head.find(b"\n", marker)
    dims = None
    for line in head[:marker].split(b"\n"):
        parts = line.split()
        if len(parts) == 4 and parts[0] == b"DIMENSIONS":
            dims = [int(p) for p in parts[1:4]]
            break
    if dims is None:
        raise ValueError("DIMENSIONS not found: %s" % path)
    n = int(np.prod(dims))
    # The header is padded: the dataset starts at
    # (file size - n) bytes.
    arr = np.frombuffer(raw, dtype=np.uint8, count=n, offset=len(raw) - n)
    return np.ascontiguousarray(arr.reshape(dims, order="F")), dims


# ---------------------------------------------------------------------------
# Pure-Python reference -- the same algorithm as the numba kernel
# ---------------------------------------------------------------------------

def ref_walk_pair(img, origin, v, limit):
    """March along +v then along -v. Returns (half-chord +v, half-chord -v).

    Direct translation of the py2 `inline()` block (with the fixes
    listed in the milestone-A report: float distance, out-of-image
    = background).
    """
    nx, ny, nz = img.shape
    if limit == 0.0:
        limit = float(nx)
        if ny > limit:
            limit = float(ny)
        if nz > limit:
            limit = float(nz)

    d = [v[0] * limit, v[1] * limit, v[2] * limit]
    nstep = int(math.floor(max(abs(d[0]), abs(d[1]), abs(d[2])) + 0.5))
    if nstep < 1:
        nstep = 1

    out = []
    for l in range(2):
        sign = 1.0 if l == 0 else -1.0
        st = [d[0] * sign / nstep, d[1] * sign / nstep, d[2] * sign / nstep]
        p = [origin[0], origin[1], origin[2]]
        t = [origin[0], origin[1], origin[2]]
        dist = 0.0
        end = 0
        for _ in range(nstep):
            p[0] += st[0]
            p[1] += st[1]
            p[2] += st[2]
            ii = int(p[0])
            jj = int(p[1])
            kk = int(p[2])
            if ii < 0 or ii >= nx or jj < 0 or jj >= ny or kk < 0 or kk >= nz:
                value = 0
            else:
                value = img[ii, jj, kk]
            if value < 1:
                l1 = math.sqrt((t[0] - origin[0]) ** 2 + (t[1] - origin[1]) ** 2
                               + (t[2] - origin[2]) ** 2)
                l2 = math.sqrt((p[0] - t[0]) ** 2 + (p[1] - t[1]) ** 2
                               + (p[2] - t[2]) ** 2)
                dist = l1 + l2 / 2.0
                end = 1
                break
            t[0] = p[0]
            t[1] = p[1]
            t[2] = p[2]
        if end == 0:
            dist = math.sqrt((t[0] - origin[0]) ** 2 + (t[1] - origin[1]) ** 2
                             + (t[2] - origin[2]) ** 2)
        out.append(dist)
    return out[0], out[1]


def ref_half_chords(img, origin, vectors, limit):
    """(2n, 3) with rows n..2n-1 the opposites of rows 0..n-1."""
    n = vectors.shape[0]
    hc = np.empty((2 * n, 3), dtype=np.float64)
    for k in range(n):
        d0, d1 = ref_walk_pair(img, origin, vectors[k], limit)
        half = (d0 + d1) / 2.0
        hc[k] = vectors[k] * half
        hc[n + k] = -vectors[k] * half
    return hc


def ref_average_radius(hc, vectors, v, avg=1):
    n = vectors.shape[0]
    r = []
    for i in range(n):
        nrm = math.sqrt(float(np.dot(hc[i], hc[i])))
        c = abs(float(np.dot(v, vectors[i])))
        c = min(max(c, 0.0), 1.0)
        r.append(nrm * abs(math.sin(math.acos(c))))
    r.sort()
    a = avg
    if a is None:
        a = n // 4
    midpoint = n // 2
    hi = min(midpoint + a, n)
    lo = max(midpoint - a, 0)
    d = float(np.mean(r[lo:hi]))
    while d == 0.0 and hi < n:
        midpoint += 1
        hi = min(midpoint + a, n)
        lo = max(midpoint - a, 0)
        d = float(np.mean(r[lo:hi]))
    return d


def ref_eigensystem(img, origin, vectors, limit_hc):
    """Orientation tensor eigensystem of one voxel, pure Python."""
    hc = ref_half_chords(img, origin, vectors, limit_hc)
    return lo.orientation_tensor(hc)


def ref_scalar(img, origin, vectors, rank, mode, limit_hc, limit_seg):
    """The scalar of `mode` for one voxel, pure Python."""
    hc = ref_half_chords(img, origin, vectors, limit_hc)
    eigenval, eigenvec = lo.orientation_tensor(hc)
    v = eigenvec[:, rank].astype(np.float64)

    if mode == "length":
        l1, l2 = ref_walk_pair(img, origin, v, limit_seg)
        return (l1 + l2) / 2.0
    if mode == "average":
        return ref_average_radius(hc, vectors, v, 1)
    if mode == "eigenval":
        return float(eigenval[rank])
    if mode == "anisotropy":
        return float((eigenval[2] - eigenval[1])
                     / (eigenval[2] + eigenval[1]))
    raise ValueError(mode)


def ref_field(img, coords, vectors, rank=2, mode="length",
              limit_hc=None, limit_seg=0.0):
    """Full field (x, y, z, scalars) by the pure-Python reference."""
    if limit_hc is None:
        limit_hc = float(2 * max(img.shape))
    shape = img.shape
    x = np.zeros(shape)
    y = np.zeros(shape)
    z = np.zeros(shape)
    s = np.zeros(shape)
    for c in coords:
        c = (int(c[0]), int(c[1]), int(c[2]))
        hc = ref_half_chords(img, c, vectors, limit_hc)
        eigenval, eigenvec = lo.orientation_tensor(hc)
        v = eigenvec[:, rank].astype(np.float64)
        d = ref_scalar(img, c, vectors, rank, mode,
                       limit_hc, limit_seg)
        x[c] = v[0]
        y[c] = v[1]
        z[c] = v[2]
        s[c] = d
    return x, y, z, s


# ---------------------------------------------------------------------------
# Cross-check
# ---------------------------------------------------------------------------

def _gap_report(img, obj, vectors, limit_hc):
    """Relative gap between the two smallest eigenvalues: quantifies
    the degeneracy that makes rank 0/1 indeterminate."""
    gaps = []
    for c in obj:
        ct = (int(c[0]), int(c[1]), int(c[2]))
        hc = ref_half_chords(img, ct, vectors, limit_hc)
        w, _ = lo.orientation_tensor(hc)
        gaps.append((w[1] - w[0]) / max(w[2], 1e-30))
    gaps = np.asarray(gaps)
    print("   relative gap (lam1-lam0)/lam2 : median=%.3e max=%.3e"
          % (np.median(gaps), gaps.max()))


def cross_check(img, n_samples=200, seed=0, modes=None):
    """Compare the numba kernels to the pure-Python reference on a
    sample of voxels, for both geometric modes and both ranks, plus
    the two tensor-derived single-pass functions.

    Vector comparison by |dot product|: the sign of an eigenvector
    is indeterminate, and, in a degenerate subspace, its direction
    itself is not determined by the data.
    """
    modes = modes or ["length", "average"]
    obj = np.array(np.where(img > 0), dtype=np.int64).T
    rng = np.random.default_rng(seed)
    if obj.shape[0] > n_samples:
        obj = obj[rng.choice(obj.shape[0], size=n_samples, replace=False)]
    vectors = np.asarray(lo.directions_endpoints(2), dtype=np.float64)
    limit_hc = float(2 * max(img.shape))

    print("cross-check : %d voxels, modes=%s" % (obj.shape[0], modes))
    _gap_report(img, obj, vectors, limit_hc)

    ok = True

    # --- local_orientation_field : every rank, every geometric mode
    # Tolerances: the kernels store float32, the reference is
    # float64. One ulp of float32 is 1.2e-7, so a stored unit
    # vector deviates from its float64 self by ~1e-7 in |cos|,
    # and a stored eigenvalue of magnitude ~18 by ~2e-6.
    VEC_TOL = 1e-6
    for rank in (0, 1, 2):
        for mode in modes:
            x, y, z, s = lo.local_orientation_field(
                img, list_of_coords=obj, rank=rank, mode=mode,
                parallel=True)
            dots = []
            ds = 0.0
            for c in obj:
                ct = (int(c[0]), int(c[1]), int(c[2]))
                rx, ry, rz, rd = _ref_voxel_full(
                    img, ct, vectors, rank, mode, limit_hc, 0.0)
                dots.append(rx * x[ct] + ry * y[ct] + rz * z[ct])
                ds = max(ds, abs(rd - s[ct]))
            dots = np.asarray(dots)
            # exactly opposite sign in every case -> valid data
            vec_ok = bool(np.abs(np.abs(dots) - 1.0).max() < VEC_TOL)
            flips = int(np.count_nonzero(dots < 0))
            # The scalar of the geometric modes is invariant under
            # rotation in the degenerate subspace only if the
            # degeneracy is zero; 1e-9 is tolerated when the two
            # vectors are collinear, otherwise it is reported.
            scal_ok = ds < 1e-9
            print("   rank=%d mode=%-10s  |1-|dot||max=%.3e  opposites=%2d/%d"
                  "  |ds|max=%.3e  %s"
                  % (rank, mode, np.abs(np.abs(dots) - 1.0).max(), flips,
                     dots.size, ds, "OK" if (vec_ok and scal_ok) else "GAP"))
            ok = ok and vec_ok and scal_ok

    # --- eigen_orientation_field : eigensystem, single pass
    eigenvals, eigenvecs = lo.eigen_orientation_field(
        img, list_of_coords=obj, n_dir=2, parallel=True)
    val_ok = True
    vec_ok = True
    ds = 0.0
    for c in obj:
        ct = (int(c[0]), int(c[1]), int(c[2]))
        w, v = ref_eigensystem(img, ct, vectors, limit_hc)
        for k in range(3):
            scale = max(1.0, abs(float(w[k])))
            ds = max(ds, abs(float(eigenvals[k][ct]) - float(w[k]))
                     / scale)
            # a tuple inside a subscript would index a single axis:
            # spell the three voxel indices out.
            dot = abs(float(np.dot(
                eigenvecs[k, :, ct[0], ct[1], ct[2]], v[:, k])))
            vec_ok = vec_ok and abs(dot - 1.0) < VEC_TOL
    val_ok = ds < 1e-6
    print("   eigen_orientation_field : rel |d lam|max=%.3e  "
          "eigenvectors |cos| dev < %.0e : %s  %s"
          % (ds, VEC_TOL, vec_ok, "OK" if (val_ok and vec_ok) else "GAP"))
    ok = ok and val_ok and vec_ok

    # --- anisotropy_field : (lam2 - lam1) / (lam2 + lam1), single pass
    aniso = lo.anisotropy_field(img, list_of_coords=obj, n_dir=2,
                                parallel=True)
    ds = 0.0
    for c in obj:
        ct = (int(c[0]), int(c[1]), int(c[2]))
        w, _ = ref_eigensystem(img, ct, vectors, limit_hc)
        ref = (w[2] - w[1]) / (w[2] + w[1])
        ds = max(ds, abs(float(aniso[ct]) - float(ref)))
    aniso_ok = ds < 1e-6
    print("   anisotropy_field : |ds|max=%.3e  %s"
          % (ds, "OK" if aniso_ok else "GAP"))
    ok = ok and aniso_ok

    return ok


def _ref_voxel_full(img, origin, vectors, rank, mode, limit_hc,
                    limit_seg):
    """(vx, vy, vz, d) for one voxel, pure Python."""
    hc = ref_half_chords(img, origin, vectors, limit_hc)
    eigenval, eigenvec = lo.orientation_tensor(hc)
    v = eigenvec[:, rank].astype(np.float64)
    d = ref_scalar(img, origin, vectors, rank, mode, limit_hc,
                   limit_seg)
    return float(v[0]), float(v[1]), float(v[2]), float(d)


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def bench_field(img, mode="length", parallel=True, repeat=3, label=""):
    coords = np.array(np.where(img > 0), dtype=np.int64).T
    t = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        lo.local_orientation_field(img, list_of_coords=coords,
                                   mode=mode, parallel=parallel)
        t.append(time.perf_counter() - t0)
    dt = min(t)
    print("   %-46s %9.4f s  (%d voxels, parallel=%s, min of %d)"
          % (label or mode, dt, coords.shape[0], parallel, repeat))
    return dt


def bench_reference(img, mode="length", label=""):
    coords = np.array(np.where(img > 0), dtype=np.int64).T
    vectors = np.asarray(lo.directions_endpoints(2), dtype=np.float64)
    t0 = time.perf_counter()
    ref_field(img, coords, vectors, rank=2, mode=mode)
    dt = time.perf_counter() - t0
    print("   %-46s %9.4f s  (%d voxels, pure Python)"
          % (label or ("reference " + mode), dt, coords.shape[0]))
    return dt


def bench_walk_only(img, parallel=True):
    """Time of the march alone (49 directions), without tensor or eigh.

    Used to isolate the cost of the ray-casting in the per-step
    breakdown.

    Two distinct Python functions, not a flag passed to `njit()`:
    the numba cache key (caching._index_key) does not contain the
    compilation options, so a single object file shared between
    parallel=True and parallel=False would reload from disk the
    version already compiled by the other, and the "serial"
    chrono would actually measure the parallel code.
    """
    coords = np.ascontiguousarray(
        np.array(np.where(img > 0), dtype=np.int64).T)
    vectors = np.ascontiguousarray(np.asarray(lo.directions_endpoints(2),
                                              dtype=np.float64))
    limit = float(2 * max(img.shape))
    out = np.zeros(coords.shape[0])

    # The arguments are passed explicitly: a numba closure captures
    # the arrays as read-only constants, it could not write to them.
    def walk_kernel_parallel(img, vectors, coords, limit, out):
        for c in lo.prange(coords.shape[0]):
            hc = lo._half_chords_at(img, float(coords[c, 0]), float(coords[c, 1]),
                                    float(coords[c, 2]), vectors, limit)
            s = 0.0
            for i in range(hc.shape[0]):
                s += hc[i, 0] + hc[i, 1] + hc[i, 2]
            out[c] = s

    def walk_kernel_serial(img, vectors, coords, limit, out):
        for c in lo.prange(coords.shape[0]):
            hc = lo._half_chords_at(img, float(coords[c, 0]), float(coords[c, 1]),
                                    float(coords[c, 2]), vectors, limit)
            s = 0.0
            for i in range(hc.shape[0]):
                s += hc[i, 0] + hc[i, 1] + hc[i, 2]
            out[c] = s

    kernel = lo.njit(cache=True, parallel=True, nogil=True)(walk_kernel_parallel)
    if not parallel:
        kernel = lo.njit(cache=True, parallel=False, nogil=True)(walk_kernel_serial)

    kernel(img, vectors, coords, limit, out)  # compilation / cache load
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        kernel(img, vectors, coords, limit, out)
        times.append(time.perf_counter() - t0)
    dt = min(times)
    print("   %-46s %9.4f s  (march alone, parallel=%s, min of 3)"
          % ("walk 49 directions", dt, parallel))
    return dt


def bench_eigen(img, parallel=True, repeat=3, label=""):
    """Time of `eigen_orientation_field`: the march, the tensor
    and `eigh`, and nothing else."""
    coords = np.array(np.where(img > 0), dtype=np.int64).T
    t = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        lo.eigen_orientation_field(img, list_of_coords=coords,
                                     parallel=parallel)
        t.append(time.perf_counter() - t0)
    dt = min(t)
    print("   %-46s %9.4f s  (%d voxels, parallel=%s, min of %d)"
          % (label or "eigen_orientation_field", dt,
             coords.shape[0], parallel, repeat))
    return dt


def center_crop(vol, n):
    """Central sub-volume n^3, so that the comparison at equal
    volume bears on a volume with a representative object density
    (a corner cut contains only a few object voxels)."""
    s = vol.shape[0]
    a = (s - n) // 2
    return np.ascontiguousarray(vol[a:a + n, a:a + n, a:a + n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="run everything")
    ap.add_argument("--vtk", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    vtk = args.vtk
    if vtk is None:
        cand = os.path.join(_ROOT, "tests", "data",
                            "FILLED-PM5S-Etat0-100x100x100.vtk")
        vtk = cand if os.path.exists(cand) else DEFAULT_VTK

    print("volume :", vtk)
    full, dims = read_vtk_uint8(vtk)
    print("shape  :", full.shape, " voxels > 0 :", int((full > 0).sum()))

    if args.check or args.all:
        cross_check(full, n_samples=120)

    if args.bench or args.all:
        for n in (32, 64):
            sub = center_crop(full, n)
            print("\n--- central sub-volume %d^3 (%d object voxels) ---"
                  % (n, int((sub > 0).sum())))
            tn = bench_field(sub, mode="length", parallel=True,
                             label="numba mode=length parallel")
            tr = bench_reference(sub, mode="length")
            print("   %-46s %9.2fx" % ("RATIO numba / pure Python", tr / tn))
            if n == 32:
                tw = bench_walk_only(sub, parallel=True)
                bench_walk_only(sub, parallel=False)
                tns = bench_field(sub, mode="length", parallel=False,
                                  label="numba mode=length SERIAL")

        print("\n--- full volume %s (%d object voxels) ---"
              % ("x".join(str(d) for d in dims), int((full > 0).sum())))
        res = {}
        res["eigen"] = bench_eigen(
            full, parallel=True,
            label="numba eigen_orientation_field parallel")
        for mode in ("length", "average"):
            res[mode] = bench_field(full, mode=mode, parallel=True,
                                    label="numba mode=%s parallel" % mode)
        res["serial"] = bench_field(full, mode="length", parallel=False,
                                    label="numba mode=length SERIAL")
        print("   %-46s %9.4f s" % ("march alone (49 dirs), parallel",
                                     bench_walk_only(full, parallel=True)))
        print("   %-46s %9.4f s" % ("march alone (49 dirs), SERIAL",
                                     bench_walk_only(full, parallel=False)))
        print("\n   PER-STEP BREAKDOWN (100^3, parallel) :")
        print("      walk+tensor+eigh alone (eigen_orientation_field) :"
              " %8.4f s" % res["eigen"])
        print("      + 1 march along an eigenvector      : %8.4f s" % res["length"])
        print("      + sort + mean radius (mode=average)       : %8.4f s" % res["average"])
        print("      prange gain (length, parallel vs serial)    : %8.2fx"
              % (res["serial"] / res["length"]))


if __name__ == "__main__":
    main()
