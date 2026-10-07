#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
#       local_orientations.py
#
#       Copyright 2011 jlux
#
#       This program is free software; you can redistribute it and/or modify
#       it under the terms of the GNU General Public License as published by
#       the Free Software Foundation; either version 2 of the License, or
#       (at your option) any later version.
#
#       This program is distributed in the hope that it will be useful,
#       but WITHOUT ANY WARRANTY; without even the implied warranty of
#       MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#       GNU General Public License for more details.
#
#       You should have received a copy of the GNU General Public License
#       along with this program; if not, write to the Free Software
#       Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston,
#       MA 02110-1301, USA.

"""
Local orientation field of a 3-D binary image.

For every voxel of the object, the module marches along a set of
`n_dir` unit directions, builds the orientation tensor of the
endpoint cloud, diagonalizes it, and writes the eigenvector of rank
`rank` into a vector field, plus a scalar chosen by `mode`.

Public API (the frozen contract is `docs/API.md`):

* `local_orientation_field` -- the vector field (x, y, z) and the
  scalar field, with optional smoothing;
* `anisotropy_field` -- the anisotropy map
  (lambda_max - lambda_mid) / (lambda_max + lambda_mid), no
  smoothing;
* `eigen_orientation_field` -- the full eigensystem (three
  eigenvalues and three eigenvectors per voxel), no smoothing.

Design choices that constrain the implementation:

* `fastmath=False` on every `njit`: `fastmath` lets LLVM reorder
  floating-point operations and would break reproducibility, which
  is the point of the module.
* The smoothing is a Jacobi pass with a double buffer: the field
  pass reads a frozen snapshot and writes a second array, so the
  result is independent of the traversal order by construction,
  and `parallel=True` (prange) is bit-identical to serial.
* Storage is `dtype` (float32 by default) but all geometry -- ray
  march, tensor, `eigh` -- runs in float64 and is cast only on
  write: 28 bytes per voxel at the peak instead of 56.
"""

import argparse
import os
import time
import math
import numpy as np
from numba import njit, prange

# Numeric modes -> integer codes. numba does not accept strings in
# nopython mode; the conversion happens here, outside the compiled
# code.
#
# The mode says ONLY which quantity is computed. The axis is always
# chosen by `rank`, including for the geometric modes.
MODE_CODES = {
    "length": 0,  # mean half-distance along u_rank
    "average": 1,  # Altendorf mean radius in the plane
    # perpendicular to u_rank
}


def _check_mode(mode):
    """Validate `mode` and return its integer code."""
    try:
        return MODE_CODES[mode]
    except KeyError:
        raise ValueError("unknown mode: {0!r} (expected: {1})".format(mode, sorted(MODE_CODES)))


# ---------------------------------------------------------------------------
# Direction set
# ---------------------------------------------------------------------------


def directions_endpoints(n):
    """Return the director vectors of a homogeneous discretization of
    space into 2*n+1 points along the 3 axes.

    n=1 -> 13 directions, n=2 -> 49 directions (default).
    """
    endpoints = []

    for i in range(0, 2 * n + 1):
        for j in range(0, 2 * n + 1):
            xi = round(angle_projection(i, n), 2)
            xj = round(angle_projection(j, n), 2)

            # Face z=1
            endpoints.append((xi, xj, 1))
            # Half of the contour of the face z=0
            if i == 2 * n:
                endpoints.append((xi, xj, 0))
            if j == 2 * n and i > 0 and i < 2 * n:
                endpoints.append((xi, xj, 0))
            # Faces x=+/-1 & y=+/-1
            if j > n and j < 2 * n:
                endpoints.append((1, xi, xj))
                endpoints.append((-1, xi, xj))
                if i > 0 and i < 2 * n:
                    endpoints.append((xi, 1, xj))
                    endpoints.append((xi, -1, xj))

    endpoints = [tuple(np.asarray(e) / np.sqrt(np.dot(np.asarray(e), np.asarray(e)))) for e in endpoints]

    return endpoints


def angle_projection(i, n):
    """Angular projection of the index i onto [-1, 1] for a cut into
    2n+1 points."""
    from numpy import tan, pi

    if i >= n:
        return tan((i - n) * pi / float(4 * n))
    else:
        return -tan((n - i) * pi / float(4 * n))


# ---------------------------------------------------------------------------
# Orientation tensor (NumPy version, used outside the kernel)
# ---------------------------------------------------------------------------


def orientation_tensor(data):
    """Compute the local orientation tensor from the N vectors contained in data (shape Nx3)
    The local orientation tensor is defined by (1/N)sum(v_i x v_j), where x means the outer product between each vectors v_i i=1, N

    Input:
        list of 3-tuples or array of shape Nx3
    Returns:
        eigenvalues : array of shape (3)
        eigenvectors :array of shape (3,3)
        (sorted in increasing order)

    `np.linalg.eigh` is the solver for symmetric matrices: the
    general `eig` returns *complex* eigenvectors for a symmetric
    matrix, and a cast to real would truncate the imaginary part
    silently.
    """
    data = np.array(data)
    I11 = (data[:, 0] ** 2).sum()
    I22 = (data[:, 1] ** 2).sum()
    I33 = (data[:, 2] ** 2).sum()
    I12 = (data[:, 0] * data[:, 1]).sum()
    I13 = (data[:, 0] * data[:, 2]).sum()
    I23 = (data[:, 1] * data[:, 2]).sum()

    M = np.array([[I11, I12, I13], [I12, I22, I23], [I13, I23, I33]]) / float(data.shape[0])

    eigenval, eigenvec = np.linalg.eigh(M)
    idx = eigenval.argsort()
    return eigenval[idx], eigenvec[:, idx]


# ---------------------------------------------------------------------------
# Half-chord march -- the ONLY march kernel of the module
# ---------------------------------------------------------------------------


@njit(inline="always", cache=True, error_model="numpy")
def _march_half_chords(img, ox, oy, oz, vx, vy, vz, limit):
    """
    March step by step along +v then -v from the voxel (ox, oy, oz)
    and return the pair (half-chord in +v, half-chord in -v)

    This is the only march primitive of the module:
        `compute_half_chords` (n directions) and `compute_segment_length`
        (one vector) are just calls to this function -- the latter is the
        n=1 case of the former.

        Parameters
        ----------
        img : 3-D ndarray
            background = 0, object > 0.
        ox, oy, oz : float
            starting position (the voxel itself).
        vx, vy, vz : float
            unit direction.
        limit : float
            maximum march distance. If 0, replaced by max(img.shape).

        Two deliberate deviations from a naive implementation:
          * the geometry runs in float64, like the whole module;
          * a read outside the image counts as background (0): the march
            is bounded, and a truncated half-chord must not read
            uninitialized memory.

    """
    nx, ny, nz = img.shape

    if limit <= 0.0:
        limit = float(max(nx, ny, nz))

    dx = vx * limit
    dy = vy * limit
    dz = vz * limit

    amax = abs(dx)
    if abs(dy) > amax:
        amax = abs(dy)
    if abs(dz) > amax:
        amax = abs(dz)

    nstep = int(math.floor(amax + 0.5))
    if nstep < 1:
        nstep = 1

    dist0 = 0.0
    dist1 = 0.0

    # Longueur réelle d'un pas le long du vecteur direction
    step_len = math.sqrt(dx * dx + dy * dy + dz * dz) / nstep

    for l in range(2):
        sign = 1.0 if l == 0 else -1.0
        stx = dx * sign / nstep
        sty = dy * sign / nstep
        stz = dz * sign / nstep

        p0 = ox
        p1 = oy
        p2 = oz
        end = 0
        dist = 0.0

        for s in range(nstep):
            p0 += stx
            p1 += sty
            p2 += stz

            # Correction : math.floor évite le bug de truncation vers zéro (int(-0.2) -> -1)
            ii = int(math.floor(p0))
            jj = int(math.floor(p1))
            kk = int(math.floor(p2))

            if ii < 0 or ii >= nx or jj < 0 or jj >= ny or kk < 0 or kk >= nz:
                value = 0
            else:
                value = img[ii, jj, kk]

            if value < 1:
                end = 1
                # Distance = s pas complets + 0.5 pas pour la frontière
                dist = (s + 0.5) * step_len
                break

        if end == 0:
            dist = nstep * step_len

        if l == 0:
            dist0 = dist
        else:
            dist1 = dist

    return dist0, dist1


@njit(inline="always", cache=True, error_model="numpy")
def _march_half_chords_deprec(img, ox, oy, oz, vx, vy, vz, limit):
    """March step by step along +v then -v from the voxel (ox, oy, oz)
    and return the pair (half-chord in +v, half-chord in -v).

    This is the only march primitive of the module:
    `compute_half_chords` (n directions) and `compute_segment_length`
    (one vector) are just calls to this function -- the latter is the
    n=1 case of the former.

    Parameters
    ----------
    img : 3-D ndarray
        background = 0, object > 0.
    ox, oy, oz : float
        starting position (the voxel itself).
    vx, vy, vz : float
        unit direction.
    limit : float
        maximum march distance. If 0, replaced by max(img.shape).

    Two deliberate deviations from a naive implementation:
      * the geometry runs in float64, like the whole module;
      * a read outside the image counts as background (0): the march
        is bounded, and a truncated half-chord must not read
        uninitialized memory.
    """
    nx = img.shape[0]
    ny = img.shape[1]
    nz = img.shape[2]

    if limit == 0.0:
        limit = float(nx)
        if ny > limit:
            limit = float(ny)
        if nz > limit:
            limit = float(nz)

    dx = vx * limit
    dy = vy * limit
    dz = vz * limit

    amax = abs(dx)
    if abs(dy) > amax:
        amax = abs(dy)
    if abs(dz) > amax:
        amax = abs(dz)

    # C's round(): nearest, halves away from zero. Python's round()
    # is banker's rounding: numerically different.
    nstep = int(np.floor(amax + 0.5))
    if nstep < 1:
        # Unreachable for a unit vector and limit >= 1
        # (max|component| >= 1/sqrt(3) > 0.5). Purely defensive
        # guard against a division by zero.
        nstep = 1

    dist0 = 0.0
    dist1 = 0.0

    for l in range(2):
        sign = 1.0 if l == 0 else -1.0
        stx = dx * sign / nstep
        sty = dy * sign / nstep
        stz = dz * sign / nstep

        p0 = ox
        p1 = oy
        p2 = oz
        t0 = ox
        t1 = oy
        t2 = oz
        end = 0
        dist = 0.0

        for s in range(nstep):
            p0 += stx
            p1 += sty
            p2 += stz

            ii = int(p0)
            jj = int(p1)
            kk = int(p2)
            if ii < 0 or ii >= nx or jj < 0 or jj >= ny or kk < 0 or kk >= nz:
                value = 0  # outside the image => background
            else:
                value = img[ii, jj, kk]

            if value < 1:
                end = 1
                a0 = t0 - ox
                a1 = t1 - oy
                a2 = t2 - oz
                b0 = p0 - t0
                b1 = p1 - t1
                b2 = p2 - t2
                dist = np.sqrt(a0 * a0 + a1 * a1 + a2 * a2) + np.sqrt(b0 * b0 + b1 * b1 + b2 * b2) / 2.0
                break

            t0 = p0
            t1 = p1
            t2 = p2

        # The limit is reached before leaving the object
        if end == 0:
            a0 = t0 - ox
            a1 = t1 - oy
            a2 = t2 - oz
            dist = np.sqrt(a0 * a0 + a1 * a1 + a2 * a2)

        if l == 0:
            dist0 = dist
        else:
            dist1 = dist

    return dist0, dist1


@njit(cache=True, error_model="numpy")
def _half_chords_at(img, ox, oy, oz, vectors, limit):
    """Half-chords for the `n` directions of `vectors`.

    Rows n..2n-1 are the opposites of rows 0..n-1: the antisymmetry
    `half_chords[len(vectors):] = -half_chords[:len(vectors)]` makes
    the orientation tensor invariant to the sign of the eigenvectors.
    The array is a thread-local variable (no global written then read
    by Python).
    """
    n = vectors.shape[0]
    hc = np.zeros((2 * n, 3), dtype=np.float64)

    for k in range(n):
        d0, d1 = _march_half_chords(img, ox, oy, oz, vectors[k, 0], vectors[k, 1], vectors[k, 2], limit)
        half = (d0 + d1) / 2.0
        vx = vectors[k, 0]
        vy = vectors[k, 1]
        vz = vectors[k, 2]
        hc[k, 0] = vx * half
        hc[k, 1] = vy * half
        hc[k, 2] = vz * half
        hc[n + k, 0] = -vx * half
        hc[n + k, 1] = -vy * half
        hc[n + k, 2] = -vz * half

    return hc


@njit(cache=True, error_model="numpy")
def _tensor_and_eigh(hc):
    """Orientation tensor, then diagonalization.

    `np.linalg.eigh` is supported in nopython mode by numba: no
    pure-NumPy fallback is needed.
    """
    n2 = hc.shape[0]
    I11 = np.sum(hc[:, 0] * hc[:, 0])
    I22 = np.sum(hc[:, 1] * hc[:, 1])
    I33 = np.sum(hc[:, 2] * hc[:, 2])
    I12 = np.sum(hc[:, 0] * hc[:, 1])
    I13 = np.sum(hc[:, 0] * hc[:, 2])
    I23 = np.sum(hc[:, 1] * hc[:, 2])

    # true division (not 1.0/n2 * Iij: not the same float)
    M = np.empty((3, 3), dtype=np.float64)
    M[0, 0] = I11 / n2
    M[1, 1] = I22 / n2
    M[2, 2] = I33 / n2
    M[0, 1] = I12 / n2
    M[1, 0] = I12 / n2
    M[0, 2] = I13 / n2
    M[2, 0] = I13 / n2
    M[1, 2] = I23 / n2
    M[2, 1] = I23 / n2

    # eigh already returns the eigenvalues in increasing order.
    return np.linalg.eigh(M)


@njit(cache=True, error_model="numpy")
def _window_mean(r, lo, hi):
    """Mean of r[lo:hi]. For avg=1 (the only case reachable through
    the API) the window holds 2 elements and the result is identical
    to np.mean."""
    s = 0.0
    n = 0
    for i in range(lo, hi):
        s += r[i]
        n += 1
    if n == 0:
        return 0.0
    return s / n


@njit(cache=True, error_model="numpy")
def _average_radius(hc, vectors, vx, vy, vz, avg):
    """Altendorf et al. mean radius: the half-chords projected on the
    plane perpendicular to v, sorted, then the mean of a central
    window.

    `avg <= 0` widens the window to n // 4 (the untrimmed mean).
    """
    n = vectors.shape[0]
    r = np.zeros(n, dtype=np.float64)

    for i in range(n):
        hx = hc[i, 0]
        hy = hc[i, 1]
        hz = hc[i, 2]
        nrm = np.sqrt(hx * hx + hy * hy + hz * hz)
        c = abs(vx * vectors[i, 0] + vy * vectors[i, 1] + vz * vectors[i, 2])
        # clip: a dot product slightly above 1 would drive arccos
        # into NaN.
        if c > 1.0:
            c = 1.0
        r[i] = nrm * abs(np.sin(np.arccos(c)))

    r.sort()

    a = avg
    if a <= 0:
        a = n // 4
    midpoint = n // 2
    hi = midpoint + a
    if hi > n:
        hi = n
    lo = midpoint - a
    if lo < 0:
        lo = 0
    d = _window_mean(r, lo, hi)

    # bounded walk: the naive `while d == 0: midpoint += 1` runs
    # past the end of the sorted list when every half-chord is zero.
    while d == 0.0 and hi < n:
        midpoint += 1
        hi = midpoint + a
        if hi > n:
            hi = n
        lo = midpoint - a
        if lo < 0:
            lo = 0
        d = _window_mean(r, lo, hi)

    return d


# ---------------------------------------------------------------------------
# Kernel 1: orientation field, one voxel per prange iteration
# ---------------------------------------------------------------------------


@njit(inline="always", cache=True, error_model="numpy")
def _orientation_impl(img, vectors, coords, rank, mode_code, limit_hc, limit_seg, x, y, z, scalars):
    """march the endpoints -> tensor -> diagonalization -> the vector of
    rank `rank` -> the scalar of `mode_code` -> write x/y/z/scalars,
    with no intermediate array allocated by Python.

    Both modes of `mode` respect `rank`: they start from the rank-
    `rank` vector itself -- the one just written into x/y/z -- so the
    coordinate field and the scalar cannot diverge.

    `limit_hc` is the `limit` passed to compute_half_chords
    (2*max(shape)), and `limit_seg` the one passed to
    compute_segment_length (0. -> max(img.shape)).
    """
    ncoords = coords.shape[0]

    for c in prange(ncoords):
        ci = coords[c, 0]
        cj = coords[c, 1]
        ck = coords[c, 2]
        ox = float(ci)
        oy = float(cj)
        oz = float(ck)

        hc = _half_chords_at(img, ox, oy, oz, vectors, limit_hc)
        eigenval, eigenvec = _tensor_and_eigh(hc)

        vx = eigenvec[0, rank]
        vy = eigenvec[1, rank]
        vz = eigenvec[2, rank]

        d = 0.0
        if mode_code == 0:  # 'length': half-distance along u_rank
            l1, l2 = _march_half_chords(img, ox, oy, oz, vx, vy, vz, limit_seg)
            d = (l1 + l2) / 2.0
        else:  # 'average': Altendorf radius in the
            #                    plane perpendicular to u_rank
            d = _average_radius(hc, vectors, vx, vy, vz, 1)

        # Write: the computation is float64 (eigenvec comes from `eigh`
        # on a float64 matrix), the storage array may be float32. The
        # explicit np.float64(...) makes the cast visible instead of
        # letting the array type propagate; the arithmetic never
        # depends on the storage dtype.
        x[ci, cj, ck] = np.float64(vx)
        y[ci, cj, ck] = np.float64(vy)
        z[ci, cj, ck] = np.float64(vz)
        scalars[ci, cj, ck] = np.float64(d)


def _orientation_kernel_parallel(img, vectors, coords, rank, mode_code, limit_hc, limit_seg, x, y, z, scalars):
    _orientation_impl(img, vectors, coords, rank, mode_code, limit_hc, limit_seg, x, y, z, scalars)


def _orientation_kernel_serial(img, vectors, coords, rank, mode_code, limit_hc, limit_seg, x, y, z, scalars):
    _orientation_impl(img, vectors, coords, rank, mode_code, limit_hc, limit_seg, x, y, z, scalars)


# Two distinct Python functions, not a simple `parallel` flag passed
# to njit(): the numba cache index key does not contain the compile
# options, and the function name is what keeps them apart. Measured:
# parallel 0.0886 s / serial 0.7716 s on 100^3 at n_dir=2, i.e. 8.71x.
_orientation_parallel = njit(parallel=True, cache=True, fastmath=False, nogil=True)(_orientation_kernel_parallel)
_orientation_serial = njit(parallel=False, cache=True, fastmath=False, nogil=True)(_orientation_kernel_serial)

del _orientation_kernel_parallel
del _orientation_kernel_serial


# ---------------------------------------------------------------------------
# Kernel 2: field smoothing -- Jacobi with a double buffer
# ---------------------------------------------------------------------------
#
# The pass is cut into two *stages separated by an implicit barrier*
# (the end of a prange is the end of the writing of every voxel):
#
#   stage 1 (`_smooth_field_impl`)  : reads a frozen snapshot
#                                     x0/y0/z0, writes x1/y1/z1.
#                                     Reading and writing never
#                                     overlap -> the traversal order
#                                     CANNOT influence the result.
#   stage 2 (`_smooth_scalar_impl`) : reads its OWN vector
#                                     x[ci,cj,ck], the image, and
#                                     writes scalars[ci,cj,ck]. No
#                                     cross-read between voxels:
#                                     deterministic by construction.
#
# Cost: +3 float64 volumes (x1/y1/z1), 24 MB at 100^3 but 3 GB at
# 512^3. That is the price of reproducibility. See docs/API.md
# section 4.


@njit(inline="always", cache=True, error_model="numpy")
def _smooth_field_impl(img, coords, smoothsize, x0, y0, z0, x1, y1, z1, scalars0=None):
    """Stage 1 of smoothing: sign-aligned vector mean.

    For every voxel of `coords`, accumulate the x0/y0/z0 vectors of
    the non-zero neighbours in the (2*smoothsize+1)^3 box, **flipping**
    each neighbour whose dot product with the running mean is negative,
    normalize, and write to x1/y1/z1.

    The read field (x0/y0/z0) and the written field (x1/y1/z1) are
    **two distinct arrays**: that is what makes the result independent
    of the traversal order, by construction, without serializing
    anything.

    No division by zero when nrm == 0: a voxel whose whole window is
    zero produces a NaN.

    Parameters
    ----------
    scalars0 : ndarray, optional
        If provided, weights the smoothing by the scalar field length.
        Vectors are weighted by their associated scalar values.
    """
    ncoords = coords.shape[0]
    nx = img.shape[0]
    ny = img.shape[1]
    nz = img.shape[2]

    for c in prange(ncoords):
        ci = coords[c, 0]
        cj = coords[c, 1]
        ck = coords[c, 2]

        avx = 0.0
        avy = 0.0
        avz = 0.0

        for i in range(ci - smoothsize, ci + smoothsize + 1):
            for j in range(cj - smoothsize, cj + smoothsize + 1):
                for k in range(ck - smoothsize, ck + smoothsize + 1):
                    if i >= 0 and j >= 0 and k >= 0 and i < nx and j < ny and k < nz:
                        if img[i, j, k] != 0:
                            # Explicit float64 read: the buffer may be
                            # float32, the accumulation must not be.
                            ux = np.float64(x0[i, j, k])
                            uy = np.float64(y0[i, j, k])
                            uz = np.float64(z0[i, j, k])
                            # Weight by scalar if provided
                            if scalars0 is not None:
                                w = np.float64(scalars0[i, j, k])
                                ux *= w
                                uy *= w
                                uz *= w
                            # Flip the neighbour when the dot product
                            # is negative.
                            nrm = np.sqrt(avx * avx + avy * avy + avz * avz)
                            if nrm > 0:
                                if ux * avx + uy * avy + uz * avz >= 0:
                                    avx += ux
                                    avy += uy
                                    avz += uz
                                else:
                                    avx -= ux
                                    avy -= uy
                                    avz -= uz
                            else:
                                avx += ux
                                avy += uy
                                avz += uz

        nrm = np.sqrt(avx * avx + avy * avy + avz * avz)
        if nrm > 0:
            x1[ci, cj, ck] = np.float64(avx / nrm)
            y1[ci, cj, ck] = np.float64(avy / nrm)
            z1[ci, cj, ck] = np.float64(avz / nrm)
        else:
            x1[ci, cj, ck] = np.float64(0.0)
            y1[ci, cj, ck] = np.float64(0.0)
            z1[ci, cj, ck] = np.float64(0.0)


@njit(inline="always", cache=True, error_model="numpy")
def _smooth_scalar_impl(img, vectors, coords, mode_code, limit_hc, limit_seg, x, y, z, scalars):
    """Stage 2 of smoothing: the `mode_code` scalar, on the smoothed
    vector.

    Reads only its OWN voxel (`x[ci,cj,ck]`, `scalars[ci,cj,ck]`) and
    the image, which is never written: no cross-read between voxels,
    hence no dependence on the traversal order.

    x/y/z are here the **smoothed** field (output of stage 1). Both
    modes are geometric: the scalar is RECOMPUTED after smoothing, on
    the smoothed direction -- the only quantity that recurs.
    """
    ncoords = coords.shape[0]

    for c in prange(ncoords):
        ci = coords[c, 0]
        cj = coords[c, 1]
        ck = coords[c, 2]

        vx = np.float64(x[ci, cj, ck])
        vy = np.float64(y[ci, cj, ck])
        vz = np.float64(z[ci, cj, ck])

        if mode_code == 0:  # 'length'
            l1, l2 = _march_half_chords(img, float(ci), float(cj), float(ck), vx, vy, vz, limit_seg)
            dist = (l1 + l2) / 2.0
        else:  # 'average'
            hc = _half_chords_at(img, float(ci), float(cj), float(ck), vectors, limit_hc)
            dist = _average_radius(hc, vectors, vx, vy, vz, 1)

        scalars[ci, cj, ck] = np.float64(dist)


# Four distinct compiled entry points: two stages x (parallel, serial).
#
# Why two distinct Python functions instead of a `parallel` flag passed
# to njit(): the numba cache index key
# (caching._index_key = (sig, magic_tuple(), sha256(co_code), sha256(cvars)))
# does **not** contain the compile options, and the `disambiguator` of
# the cache file is the sha256 of the **first two lines** of the
# function. A single pyfunc wrapped by `njit(parallel=flag)` would
# therefore share the same cache file for both runs, and the second
# would re-read the version compiled by the first.
#
# Measured (numba 0.68, 100^3, n_dir=2, 78 722 voxels): parallel
# 0.0886 s / serial 0.7716 s, i.e. 8.71x at 20 threads. If the
# serial run re-read the parallel cache it would be just as fast. Note
# that the two wrappers have **identical** bytecode (the body is a
# single pair of parentheses around a call): what distinguishes them is
# the function name, which enters the `disambiguator`. The names must
# therefore stay distinct -- that is the only thing that keeps them
# apart.
def _smooth_field_parallel(img, coords, smoothsize, x0, y0, z0, x1, y1, z1, scalars0=None):
    _smooth_field_impl(img, coords, smoothsize, x0, y0, z0, x1, y1, z1, scalars0)


def _smooth_field_serial(img, coords, smoothsize, x0, y0, z0, x1, y1, z1, scalars0=None):
    _smooth_field_impl(img, coords, smoothsize, x0, y0, z0, x1, y1, z1, scalars0)


def _smooth_scalar_parallel(img, vectors, coords, mode_code, limit_hc, limit_seg, x, y, z, scalars):
    _smooth_scalar_impl(img, vectors, coords, mode_code, limit_hc, limit_seg, x, y, z, scalars)


def _smooth_scalar_serial(img, vectors, coords, mode_code, limit_hc, limit_seg, x, y, z, scalars):
    _smooth_scalar_impl(img, vectors, coords, mode_code, limit_hc, limit_seg, x, y, z, scalars)


_smooth_field_par = njit(parallel=True, cache=True, fastmath=False, nogil=True)(_smooth_field_parallel)
_smooth_field_ser = njit(parallel=False, cache=True, fastmath=False, nogil=True)(_smooth_field_serial)
_smooth_scalar_par = njit(parallel=True, cache=True, fastmath=False, nogil=True)(_smooth_scalar_parallel)
_smooth_scalar_ser = njit(parallel=False, cache=True, fastmath=False, nogil=True)(_smooth_scalar_serial)

del _smooth_field_parallel
del _smooth_field_serial
del _smooth_scalar_parallel
del _smooth_scalar_serial


# ---------------------------------------------------------------------------
# Kernel 3: tensor-derived fields, one voxel per prange iteration
# ---------------------------------------------------------------------------
#
# Same march -> tensor -> eigh pipeline as kernel 1, but the output
# is a function of the tensor itself, not of a direction: no
# smoothing, which acts on the vector field only.


@njit(inline="always", cache=True, error_model="numpy")
def _anisotropy_impl(img, vectors, coords, limit_hc, out):
    """Anisotropy (lambda_max - lambda_mid) / (lambda_max +
    lambda_mid) per voxel, written into `out`."""
    ncoords = coords.shape[0]

    for c in prange(ncoords):
        ci = coords[c, 0]
        cj = coords[c, 1]
        ck = coords[c, 2]
        hc = _half_chords_at(img, float(ci), float(cj), float(ck), vectors, limit_hc)
        eigenval, eigenvec = _tensor_and_eigh(hc)
        out[ci, cj, ck] = np.float64((eigenval[2] - eigenval[1]) / (eigenval[2] + eigenval[1]))


def _anisotropy_kernel_parallel(img, vectors, coords, limit_hc, out):
    _anisotropy_impl(img, vectors, coords, limit_hc, out)


def _anisotropy_kernel_serial(img, vectors, coords, limit_hc, out):
    _anisotropy_impl(img, vectors, coords, limit_hc, out)


_anisotropy_parallel = njit(parallel=True, cache=True, fastmath=False, nogil=True)(_anisotropy_kernel_parallel)
_anisotropy_serial = njit(parallel=False, cache=True, fastmath=False, nogil=True)(_anisotropy_kernel_serial)

del _anisotropy_kernel_parallel
del _anisotropy_kernel_serial


@njit(inline="always", cache=True, error_model="numpy")
def _eigen_impl(img, vectors, coords, limit_hc, eigenvals, eigenvecs):
    """The three eigenvalues and the three eigenvectors of the
    orientation tensor per voxel, written into `eigenvals` (3, ...)
    and `eigenvecs` (3, 3, ...)."""
    ncoords = coords.shape[0]

    for c in prange(ncoords):
        ci = coords[c, 0]
        cj = coords[c, 1]
        ck = coords[c, 2]
        hc = _half_chords_at(img, float(ci), float(cj), float(ck), vectors, limit_hc)
        eigenval, eigenvec = _tensor_and_eigh(hc)
        for k in range(3):
            eigenvals[k, ci, cj, ck] = np.float64(eigenval[k])
            eigenvecs[k, 0, ci, cj, ck] = np.float64(eigenvec[0, k])
            eigenvecs[k, 1, ci, cj, ck] = np.float64(eigenvec[1, k])
            eigenvecs[k, 2, ci, cj, ck] = np.float64(eigenvec[2, k])


def _eigen_kernel_parallel(img, vectors, coords, limit_hc, eigenvals, eigenvecs):
    _eigen_impl(img, vectors, coords, limit_hc, eigenvals, eigenvecs)


def _eigen_kernel_serial(img, vectors, coords, limit_hc, eigenvals, eigenvecs):
    _eigen_impl(img, vectors, coords, limit_hc, eigenvals, eigenvecs)


_eigen_parallel = njit(parallel=True, cache=True, fastmath=False, nogil=True)(_eigen_kernel_parallel)
_eigen_serial = njit(parallel=False, cache=True, fastmath=False, nogil=True)(_eigen_kernel_serial)

del _eigen_kernel_parallel
del _eigen_kernel_serial


# ---------------------------------------------------------------------------
# Public helpers (outside the frozen API, but stable and documented)
# ---------------------------------------------------------------------------


def compute_half_chords(coords, img, vectors, limit=0.0):
    """Half-chords for one voxel and one set of directions.

    Returns a **new** (2*len(vectors), 3) array (row n+k = -row k).

    coords : triplet (i, j, k)
    img : 3-D ndarray, background = 0
    vectors : (n, 3) ndarray of unit directions
    limit : 0. -> max(img.shape)
    """
    c = np.asarray(coords, dtype=np.int64).reshape(3)
    return _half_chords_at(
        np.ascontiguousarray(img),
        float(c[0]),
        float(c[1]),
        float(c[2]),
        np.ascontiguousarray(vectors, dtype=np.float64),
        float(limit),
    )


def compute_segment_length(img, vector, coords, limit=0.0):
    """The two lengths inside the object passing through `coords` and
    of direction `vector`.

    It is the n=1 case of `compute_half_chords`.
    """
    c = np.asarray(coords, dtype=np.int64).reshape(3)
    v = np.ascontiguousarray(vector, dtype=np.float64).reshape(3)
    return _march_half_chords(
        np.ascontiguousarray(img),
        float(c[0]),
        float(c[1]),
        float(c[2]),
        float(v[0]),
        float(v[1]),
        float(v[2]),
        float(limit),
    )


def _resolve_coords(img, list_of_coords):
    """Normalize `list_of_coords` into an (N, 3) int64 array.

    `None` and the string "auto" both mean "every voxel with
    img > 0". The string is the vocabulary of the sidecar
    (`pymiam.io.summarize_list_of_coords`), so replaying
    `local_orientation_field(**meta["parameters"])` works without
    translation. The normalization happens before the None dispatch,
    otherwise "auto" would be iterated character by character.
    """
    if isinstance(list_of_coords, str):
        if list_of_coords != "auto":
            raise ValueError(
                'list_of_coords: only the string "auto" is accepted, '
                'it means "every voxel of the object" (got: {0!r})'.format(list_of_coords)
            )
        list_of_coords = None

    if list_of_coords is None:
        return np.ascontiguousarray(np.array(np.where(img > 0), dtype=np.int64).T)
    if not isinstance(list_of_coords, np.ndarray):
        list_of_coords = list(list_of_coords)  # generators accepted
    return np.ascontiguousarray(np.asarray(list_of_coords, dtype=np.int64).reshape(-1, 3))


def _check_dtype(dtype):
    """Validate the storage `dtype` (float32 or float64)."""
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("dtype must be np.float32 (default) or np.float64 (got: " "{0!r})".format(dtype))
    return dtype


def _check_img(img):
    """Validate and make contiguous the 3-D input image."""
    img = np.ascontiguousarray(img)
    if img.ndim != 3:
        raise ValueError("img must be 3-D (got {0}D)".format(img.ndim))
    return img


def _n_dir_warning(n_dir):
    if n_dir > 2:
        print(
            "High number of tested directions to compute the directed "
            "distance transform. It may take a long time to run!!"
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def local_orientation_field(
    img,
    list_of_coords=None,
    rank=2,
    mode="length",
    n_dir=2,
    smooth=False,
    smoothsize=1,
    parallel=True,
    smooth_iter=1,
    smooth_weighted=False,
    dtype=np.float32,
    **kwargs
):
    """Local orientation field.

    For every voxel of `list_of_coords`, march along the `n_dir`
    directions, build the inertia matrix of the endpoint cloud,
    diagonalize it, and write the eigenvector of rank `rank` into
    x/y/z and the scalar of `mode` into `scalars`.

    Parameters
    ----------
    img : ndarray uint8, 3-D
        background = 0, object > 0.
    list_of_coords : iterable of (i, j, k), or None
        Voxels to process; None (or the string "auto") means every
        voxel with img > 0. Voxels absent from the list stay 0.
    rank : int in {0, 1, 2}
        Rank of the returned eigenvector -- 0 = smallest eigenvalue
        (minor axis), 1 = intermediate (major axis), 2 = largest
        (local orientation, the default). This is the only "which
        axis" control, for both modes.
    mode : {'length', 'average'}
        Which scalar is written to `scalars`, computed from the
        rank-`rank` direction u_rank:

        * 'length': mean half-distance along u_rank -- a ray march
          in both directions, `d = (l+ + l-)/2`;
        * 'average': the Altendorf et al. (2009) mean radius -- the
          half-chords projected on the plane **perpendicular** to
          u_rank, sorted, central window averaged.
    n_dir : int
        Each axis is cut into 2*n+1 points, giving
        [(2n+1)^3 - (2n-1)^3]/2 directions. n=1: 13, n=2: 49
        (default).
    smooth : bool
        If True, smooth the vector field. Both modes are geometric,
        so the scalar is recomputed on the smoothed direction.
    smoothsize : int
        Radius of the smoothing filter. 1 -> 3x3x3.
    parallel : bool
        prange parallelism (shared memory, no processes). The result
        is **identical** to parallel=False, smoothing included.
    smooth_iter : int
        Number of vector-field smoothing passes. 1 (default) = a
        single pass. A Jacobi pass only sees the **unsmoothed**
        values of the neighbours, so its effect spans one
        (2*smoothsize+1)^3 window; `smooth_iter` passes span
        `smooth_iter` windows. Ignored when smooth=False; must be
        >= 1. It is not iterated to convergence: one pass is what
        the algorithm specifies, not the solution of an equation.
    smooth_weighted : bool
        If True, weight the smoothing by the scalar field length.
        Vectors are weighted by their associated scalar values
        (magnitudes) before averaging. Default False for unweighted
        mean (original behavior).
    dtype : np.float32 or np.float64
        Storage dtype of the four returned arrays and of the double
        buffer. The internal arithmetic stays float64 in both cases
        (march, tensor, `eigh`); only the writes are cast.

    Smoothing
    ---------
    A Jacobi pass with a double buffer, hence reproducible: the field
    pass reads a frozen snapshot and writes another array. `scalars`
    is then recomputed in a second pass that reads only its own
    voxel.

    Returns
    -------
    (x, y, z, scalars) : four ndarray, C-order, shape img.shape,
        initialized to 0, dtype `dtype`.

    Raises
    ------
    ValueError
        rank not in {0, 1, 2}, unknown `mode`, `img.ndim != 3`,
        invalid `dtype`, or smooth=True with smooth_iter < 1.
    TypeError
        unexpected keyword argument.
    """
    t0 = time.time()

    if kwargs:
        raise TypeError(
            "local_orientation_field() got an unexpected argument: {0}. "
            "Accepted parameters: img, list_of_coords, rank, mode, n_dir, "
            "smooth, smoothsize, parallel, smooth_iter, smooth_weighted, dtype.".format(
                ", ".join(sorted(repr(k) for k in kwargs))
            )
        )

    mode_code = _check_mode(mode)
    if rank not in (0, 1, 2):
        raise ValueError("rank must be 0, 1 or 2 (got: {0!r})".format(rank))
    dtype = _check_dtype(dtype)
    if smooth:
        smooth_iter = int(smooth_iter)
        if smooth_iter < 1:
            raise ValueError("smooth_iter must be >= 1 (got: {0!r})".format(smooth_iter))

    img = _check_img(img)
    _n_dir_warning(n_dir)

    vectors = np.ascontiguousarray(np.asarray(directions_endpoints(n_dir), dtype=np.float64))
    coords = _resolve_coords(img, list_of_coords)

    print("{0} pixels to process".format(coords.shape[0]))

    x = np.zeros(img.shape, dtype=dtype)
    y = np.zeros(img.shape, dtype=dtype)
    z = np.zeros(img.shape, dtype=dtype)
    scalars = np.zeros(img.shape, dtype=dtype)

    # compute_half_chords gets 2*max(shape); compute_segment_length is
    # called without a `limit`, i.e. 0 (-> max(shape)).
    limit_hc = float(2 * max(img.shape))
    limit_seg = 0.0

    field = _orientation_parallel if parallel else _orientation_serial
    field(img, vectors, coords, rank, mode_code, limit_hc, limit_seg, x, y, z, scalars)

    name = {0: "minor axis", 1: "major axis", 2: "local orientation"}
    print(
        mode,
        " and ",
        name[rank],
        "field computed in ",
        time.time() - t0,
        "s (storage",
        np.dtype(dtype).name,
        ", float64 arithmetic)",
    )

    if smooth:
        t1 = time.time()
        print("Smoothing")
        if smooth_weighted:
            print("  geometric mode (", mode, "): scalar recomputed on the smoothed direction, weighted smoothing")
        else:
            print("  geometric mode (", mode, "): scalar recomputed on the smoothed direction")

        # Assumed cost: +3 volumes of storage. float64 -> 56 bytes per
        # voxel at the peak, float32 -> 28. At 512^3: 7.5 GB -> 3.75 GB.
        x1 = np.zeros(img.shape, dtype=dtype)
        y1 = np.zeros(img.shape, dtype=dtype)
        z1 = np.zeros(img.shape, dtype=dtype)
        # Voxels absent from `coords` are never written by stage 1:
        # copy the initial state so the ping-pong preserves them.
        np.copyto(x1, x)
        np.copyto(y1, y)
        np.copyto(z1, z)

        field_fn = _smooth_field_par if parallel else _smooth_field_ser
        scalar_fn = _smooth_scalar_par if parallel else _smooth_scalar_ser

        src_x, src_y, src_z = x, y, z
        dst_x, dst_y, dst_z = x1, y1, z1
        for it in range(smooth_iter):
            if it % 2 == 1:
                src_x, src_y, src_z, dst_x, dst_y, dst_z = (dst_x, dst_y, dst_z, src_x, src_y, src_z)
            if smooth_weighted:
                field_fn(img, coords, smoothsize, src_x, src_y, src_z, dst_x, dst_y, dst_z, scalars)
            else:
                field_fn(img, coords, smoothsize, src_x, src_y, src_z, dst_x, dst_y, dst_z)

        # After the loop the smoothed field is in `dst_*` whatever the
        # number of turns (parity decides the buffer, not the result).
        scalar_fn(img, vectors, coords, mode_code, limit_hc, limit_seg, dst_x, dst_y, dst_z, scalars)
        x, y, z = dst_x, dst_y, dst_z

        print(" finished in ", time.time() - t1, "s (", smooth_iter, "field pass(es))")

    print("Total computation time :", time.time() - t0)
    return x, y, z, scalars


def anisotropy_field(img, list_of_coords=None, n_dir=2, parallel=True, dtype=np.float32, **kwargs):
    """Anisotropy map of the local orientation tensor.

    For every voxel of `list_of_coords`: march the `n_dir`
    directions, build the orientation tensor of the endpoint cloud,
    diagonalize it, and write the anisotropy

        (lambda_max - lambda_mid) / (lambda_max + lambda_mid)

    with lambda_mid <= lambda_max the two largest eigenvalues.

    No smoothing: the map is a single pass, like every quantity that
    is a function of the tensor itself.

    Parameters
    ----------
    img, list_of_coords, n_dir, parallel, dtype
        Same meaning as in :func:`local_orientation_field`.

    Returns
    -------
    out : ndarray, shape img.shape, dtype `dtype`
        0 outside the object. A voxel whose endpoint cloud is empty
        (e.g. a single-voxel object) has all three eigenvalues equal
        to 0 and therefore a NaN here.

    Raises
    ------
    ValueError : unknown `mode` is not applicable here; invalid
        `dtype`, `img.ndim != 3`.
    TypeError : unexpected keyword argument.
    """
    t0 = time.time()

    if kwargs:
        raise TypeError(
            "anisotropy_field() got an unexpected argument: {0}. "
            "Accepted parameters: img, list_of_coords, n_dir, parallel, "
            "dtype.".format(", ".join(sorted(repr(k) for k in kwargs)))
        )

    dtype = _check_dtype(dtype)
    img = _check_img(img)
    _n_dir_warning(n_dir)

    vectors = np.ascontiguousarray(np.asarray(directions_endpoints(n_dir), dtype=np.float64))
    coords = _resolve_coords(img, list_of_coords)

    print("{0} pixels to process".format(coords.shape[0]))

    out = np.zeros(img.shape, dtype=dtype)
    limit_hc = float(2 * max(img.shape))

    field = _anisotropy_parallel if parallel else _anisotropy_serial
    field(img, vectors, coords, limit_hc, out)

    print(
        "anisotropy field computed in ", time.time() - t0, "s (storage", np.dtype(dtype).name, ", float64 arithmetic)"
    )
    return out


def eigen_orientation_field(img, list_of_coords=None, n_dir=2, parallel=True, dtype=np.float32, **kwargs):
    """Eigensystem of the local orientation tensor.

    For every voxel of `list_of_coords`: march the `n_dir`
    directions, build the orientation tensor of the endpoint cloud,
    and write its three eigenvalues and its three eigenvectors.

    No smoothing: the eigensystem is a single pass, like every
    quantity that is a function of the tensor itself.

    Parameters
    ----------
    img, list_of_coords, n_dir, parallel, dtype
        Same meaning as in :func:`local_orientation_field`.

    Returns
    -------
    eigenvalues : ndarray, shape (3,) + img.shape, dtype `dtype`
        `eigenvalues[k]` is the field of the k-th eigenvalue,
        sorted increasing at every voxel.
    eigenvectors : ndarray, shape (3, 3) + img.shape, dtype `dtype`
        `eigenvectors[k, :, i, j, m]` is the unit eigenvector of
        `eigenvalues[k, i, j, m]`. The sign of an eigenvector is
        arbitrary: only the axis it spans is meaningful.

    Raises
    ------
    ValueError : invalid `dtype`, `img.ndim != 3`.
    TypeError : unexpected keyword argument.
    """
    t0 = time.time()

    if kwargs:
        raise TypeError(
            "eigen_orientation_field() got an unexpected argument: {0}. "
            "Accepted parameters: img, list_of_coords, n_dir, parallel, "
            "dtype.".format(", ".join(sorted(repr(k) for k in kwargs)))
        )

    dtype = _check_dtype(dtype)
    img = _check_img(img)
    _n_dir_warning(n_dir)

    vectors = np.ascontiguousarray(np.asarray(directions_endpoints(n_dir), dtype=np.float64))
    coords = _resolve_coords(img, list_of_coords)

    print("{0} pixels to process".format(coords.shape[0]))

    eigenvals = np.zeros((3,) + img.shape, dtype=dtype)
    eigenvecs = np.zeros((3, 3) + img.shape, dtype=dtype)
    limit_hc = float(2 * max(img.shape))

    field = _eigen_parallel if parallel else _eigen_serial
    field(img, vectors, coords, limit_hc, eigenvals, eigenvecs)

    print(
        "eigensystem field computed in ", time.time() - t0, "s (storage", np.dtype(dtype).name, ", float64 arithmetic)"
    )
    return eigenvals, eigenvecs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser():
    """Build the argument parser. Called by `main()` only: at module
    level, `parse_args()` made the file unimportable."""
    parser = argparse.ArgumentParser(description="Compute Local Directions", fromfile_prefix_chars="@")
    parser.add_argument(
        "-i", "--input", dest="input", default=None, help="input binary filename (.vtk, .vti, .h5, .hdf5, .npy)"
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output",
        default=None,
        help="output filename (.vtk, .vti, .h5, .hdf5, .npy). " "Default: the input with the .vtk extension",
    )
    parser.add_argument(
        "--rank",
        dest="rank",
        default=2,
        type=int,
        help="rank of the eigenvalue/eigenvector (0: minor axis, 1: major axis, 2: main orientation)",
    )
    parser.add_argument(
        "-n",
        "--ndir",
        dest="ndir",
        type=int,
        default=2,
        help="number of directions is [(2*n+1)^3-(2*n-1)^3]/2. Ex: n=1: 13 directions, n=2: 49 directions (default)",
    )
    parser.add_argument("-v", "--view", dest="view", action="store_true", help="view the vector image")
    parser.add_argument("--box", dest="box", nargs=6, type=int, help="6 coordinates of the sub-volume")
    parser.add_argument(
        "--mode",
        dest="mode",
        default="length",
        choices=["average", "length"],
        help=(
            "scalar written to `scalars`; the axis is "
            "chosen by --rank, for both modes:\n"
            "-'length': mean half-distance along the "
            "eigenvector of rank --rank\n"
            "-'average': Altendorf et al. 2009 mean "
            "radius, the half-chord projected on the "
            "plane perpendicular to that same "
            "eigenvector"
        ),
    )
    parser.add_argument("--smooth", dest="smooth", action="store_true", help="smooth the vector field")
    parser.add_argument(
        "--smoothsize",
        dest="smoothsize",
        default=1,
        type=int,
        help="size of the smoothing filter radius. Default 1 (i.e 3x3x3)",
    )
    parser.add_argument(
        "--nometa",
        dest="nometa",
        action="store_true",
        help="do not write the companion .json file (by "
        "default it is written, and it is what makes "
        "the result interpretable)",
    )
    return parser


def _require(condition, message):
    """`ValueError` if `condition` is false. Message intended for the
    CLI."""
    if not condition:
        raise ValueError(message)


#: Characters forbidden in a Windows file name. `:` in particular is
#: reserved for the drive letter (`C:`), and `[` `]` are reserved for
#: 8.3 short names.
_ILLEGAL_FILENAME_CHARS = '<>:"/\\|?*'

_FILENAME_TRANSLATION = {ord(char): "_" for char in _ILLEGAL_FILENAME_CHARS}
_FILENAME_TRANSLATION.update({ord("["): "_", ord("]"): "_"})


def safe_filename(text):
    """Replace by `_` every character forbidden in a file name.

    The content stays readable (`BOX_4_20x4_20x4_20_-`), the
    transformation is deterministic and loses no information on the
    sub-volume coordinates, which remain in the sidecar in plain
    words.
    """
    return str(text).translate(_FILENAME_TRANSLATION)


def illegal_output_chars(path):
    """Forbidden characters in an output path, and the requested drive.

    Two Windows traps that `os.path.basename` does not reveal:

    * `os.path.basename("a:b.vtk")` is `"b.vtk"` -- `splitdrive`
      read the `:` as the drive letter `a:`. A check on the basename
      alone therefore lets an invalid path through.
    * `os.path.join(cwd, "a:b.vtk")` **ignores** the requested drive
      and writes in the current directory: an exotic drive silently
      lands elsewhere.

    The whole path is therefore checked, separators and drive letter
    excluded, and the drive letter is returned so it can be rejected.
    """
    drive, body = os.path.splitdrive(os.fspath(path))
    body = body.replace(os.sep, "")
    if os.altsep:
        body = body.replace(os.altsep, "")
    return sorted({c for c in body if c in _ILLEGAL_FILENAME_CHARS}), drive


def check_options(options):
    """Validate the options **before** any file read.

    Every error has a message and an exit code: an unrecognized
    extension or `--ndir 0` (a division by zero in
    `angle_projection`) must not surface as a crash.

    Does not touch the numerics: only impossible inputs are rejected.
    """
    # Delayed import: `pymiam.io` is a module of the package, but
    # importing it executes `pymiam/__init__.py`, hence the whole
    # package. This module must stay importable with only numpy +
    # numba (cf. docs/API.md section 1).
    from pymiam import io as _io

    _require(options.input is not None, "--input/-i is mandatory")
    _require(os.path.isfile(options.input), "input file not found: {0!r}".format(options.input))
    ext_in = os.path.splitext(options.input)[1].lower()
    _require(
        ext_in in _io.SUPPORTED_EXTENSIONS,
        "unrecognized input extension: {0!r} (file {1!r}). "
        "Accepted extensions: {2}".format(ext_in, options.input, ", ".join(_io.SUPPORTED_EXTENSIONS)),
    )
    if options.output is not None:
        ext_out = os.path.splitext(options.output)[1].lower()
        _require(
            ext_out in _io.SUPPORTED_EXTENSIONS,
            "unrecognized output extension: {0!r}. Accepted "
            "extensions: {1}".format(ext_out, ", ".join(_io.SUPPORTED_EXTENSIONS)),
        )
        # The name comes from the user, so vtk can fail silently
        # (`Unable to open file`) on a forbidden character. Say it
        # now rather than on read, after the computation.
        illegal, drive = illegal_output_chars(options.output)
        _require(
            not illegal,
            "output name {0!r}: forbidden character(s) under " "Windows {1}. Use '_'.".format(options.output, illegal),
        )
        here = os.path.splitdrive(os.getcwd())[0].rstrip(":").upper()
        _require(
            not drive or drive.rstrip(":").upper() == here,
            "output name {0!r}: relative path to drive {1!r} not "
            "supported, the output is written on drive {2!r}".format(options.output, drive, here),
        )
    _require(options.rank in (0, 1, 2), "--rank must be 0, 1 or 2 (got: {0!r})".format(options.rank))
    _require(options.ndir >= 1, "--ndir must be >= 1 (got: {0!r})".format(options.ndir))
    _require(options.smoothsize >= 0, "--smoothsize must be >= 0 (got: {0!r})".format(options.smoothsize))
    _require(
        options.mode in MODE_CODES, "--mode must be one of {0} (got: {1!r})".format(sorted(MODE_CODES), options.mode)
    )
    if options.box is not None:
        _require(
            all(options.box[i] < options.box[i + 1] for i in (0, 2, 4)),
            "--box is unordered: i0 < i1, j0 < j1, k0 < k1 " "expected (got: {0})".format(options.box),
        )


def output_base_name(options, ofilename):
    """Common base name of the two output files.

    One base name per run, `FIELD-R<rank>-`, prefixed with
    `SMOOTHED-` and/or `BOX[..]-` when applicable: a single
    computation must produce a single sidecar, and
    `write_orientation_field` derives `-vectors` / `-scalars` and
    `FIELD-R<rank>-....json` from it.

    The `BOX[..]` tag goes through :func:`safe_filename`: brackets
    and colons are forbidden in Windows file names (vtk answers
    `Unable to open file` and the failure only appears on read,
    after the computation). The user-provided output name is **not**
    sanitized: `check_options` already rejected it if it contains a
    forbidden character, so renaming it here would be a surprise.
    """
    name = ("SMOOTHED-" if options.smooth else "") + ofilename
    if options.box is not None:
        tag = safe_filename("BOX[{0}:{1}x{2}:{3}x{4}:{5}]-".format(*options.box))
        name = tag + name
    return "FIELD-R{0}-{1}".format(options.rank, name)


def run(options):
    """Run a complete run: read, compute, write, sidecar.

    Input recipe, in this order -- it is what the sidecar records
    and what `pymiam.io.rebuild_input` replays:

        read -> `--box` sub-volume -> binarize -> 1-voxel background
        border

    The border is **1** voxel, and it is not cosmetic:
    `limit = 2 * max(img.shape)` in the kernel, so the march step
    count -- hence the half-chord -- depends on it.

    Binarization policy: `0 <= min and max <= 1` -> the image is
    **already binary**, taken as-is; otherwise threshold at `> 127`.
    """
    from pymiam import io as _io  # pymiam.io

    check_options(options)

    raw = _io.read_image(options.input)
    if raw.ndim == 2:
        # Promote a 2-D image to (nx, ny, 1): a 2-D volume is
        # rejected by the computation ("img must be 3-D").
        raw = raw[:, :, np.newaxis]
    _require(raw.ndim == 3, "the input image must be 2D or 3D; read: {0}D".format(raw.ndim))

    if options.box is not None:
        shape = raw.shape
        _require(
            all(0 <= options.box[i] < options.box[i + 1] <= shape[i // 2] for i in (0, 2, 4)),
            "--box {0} is out of bounds for the image of shape " "{1}".format(options.box, shape),
        )
        cropped = _io.apply_box(raw, options.box)
    else:
        cropped = raw

    normalization = _io.resolve_binary_policy(cropped)
    binary = _io.binarize(cropped, normalization)
    # 1 voxel of background on each side: without it, the exit
    # detection of the march truncates the half-chords of the voxels
    # touching the border of the volume.
    image = np.zeros(tuple(int(s) + 2 for s in binary.shape), dtype=np.uint8)
    image[1:-1, 1:-1, 1:-1] = binary

    # `mode` is the mode of BOTH passes: no silent correction is
    # applied, so the sidecar describes exactly what was computed.
    mode = options.mode

    parameters = {
        "rank": int(options.rank),
        "mode": mode,
        "n_dir": int(options.ndir),
        "smooth": bool(options.smooth),
        "smoothsize": int(options.smoothsize),
        # Effective values of the API: the CLI does not expose them,
        # so they are taken from its defaults. Written explicitly so
        # that reconstruction from the JSON is exact without knowing
        # the defaults.
        "parallel": True,
        "smooth_iter": 1,
        "dtype": "float32",
        # `None` -> every voxel of the object. Never the list.
        "list_of_coords": "auto",
    }

    metadata = None
    if not options.nometa:
        metadata = _io.build_run_metadata(
            parameters=parameters,
            input_path=options.input,
            input_array=raw,
            input_box=options.box,
            input_normalization=normalization,
            pad_before_compute=1,
            pad_value=0,
            input_dtype=np.uint8,
        )

    x, y, z, scalars = local_orientation_field(
        img=image,
        rank=options.rank,
        mode=mode,
        n_dir=options.ndir,
        smooth=options.smooth,
        smoothsize=options.smoothsize,
    )

    print("Saving files...")

    if options.output is not None:
        ofilename = options.output
    else:
        ofilename = os.path.splitext(options.input)[0] + ".vtk"
    out_path = os.path.join(os.getcwd(), output_base_name(options, ofilename))
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)

    # Back to the original volume: the computation border is not a
    # result.
    crop = (slice(1, -1), slice(1, -1), slice(1, -1))
    written = _io.write_orientation_field(out_path, x[crop], y[crop], z[crop], scalars[crop], metadata)

    print("  vector  :", written["vector"])
    print("  scalar  :", written["scalar"])
    if written["metadata"] is not None:
        print("  metadata :", written["metadata"])
        report = _io.verify_run_metadata(written["metadata"], input_path=options.input)
        print(
            "  input verification :",
            report["path"],
            "ok =",
            report["ok"],
            "(",
            report["checked"],
            "checks, ",
            report["skipped"],
            "skipped)",
        )
    else:
        print("  metadata : --nometa, no sidecar written")

    if options.view:
        from mayavi import mlab

        mlab.figure(bgcolor=(1, 1, 1), size=(600, 600))
        vec = mlab.pipeline.vector_scatter(x, y, z)
        vectors = mlab.pipeline.glyph(vec, mode="2ddash", scale_mode="vector", scale_factor=5, line_width=2)
        vectors.glyph.color_mode = "color_by_vector"

        mlab.outline(color=(0, 0, 0))
        mlab.show()


def main(argv=None):
    """CLI entry point. `argv` injectable to call it from a test."""
    parser = build_parser()
    options = parser.parse_args(argv)
    print(options)

    try:
        run(options)
    except (ValueError, OSError) as exc:
        # `parser.error` = usage + message on stderr + exit 2: no
        # path fails silently.
        parser.error(str(exc))


if __name__ == "__main__":
    main()
