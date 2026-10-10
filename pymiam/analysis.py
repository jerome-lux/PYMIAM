# -*- coding: utf-8 -*-
#
#       untitled.py
#
#       Copyright 2011 jlux <jlux@tohubohus>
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

from typing import Optional
import numpy as np
import scipy.ndimage as nd
import skimage.morphology as skmorph
from skimage.util import apply_parallel
from . import io
import os
from numba import njit, prange

# cupy is an optional dependency (`pip install pymiam[gpu]`). The
# import happens in `_import_cupy()`, called by `granulo_cupy`,
# and not at module level: `pymiam/__init__.py` does `import *`
# on this module, so a module-level import would bring down the
# whole package on a machine without GPU.


def _import_cupy():
    """Import cupy and its morphological tools on demand.

    Returns (cp, binary_erosion, binary_dilation). Raises an
    `ImportError` with an explicit message if cupy is absent --
    only at call time, never at module import.
    """
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import binary_erosion, binary_dilation
    except ImportError as exc:
        raise ImportError(
            "cupy is required for this function: install it with "
            "`pip install pymiam[gpu]` (cupy is absent: %s)." % exc
        ) from exc
    return cp, binary_erosion, binary_dilation


# ==============================================================================
# 1D EUCLIDEAN PARABOLA ENVELOPE (Felzenszwalb & Huttenlocher)
# ==============================================================================


@njit(fastmath=True)
def _dt_1d_euclidean(f: np.ndarray, d: np.ndarray, v: np.ndarray, z: np.ndarray) -> None:
    n = len(f)
    k = 0
    v[0] = 0
    z[0] = -1e30
    z[1] = 1e30

    for q in range(1, n):
        s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0 * q - 2.0 * v[k])
        while s <= z[k]:
            k -= 1
            s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2.0 * q - 2.0 * v[k])
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = 1e30

    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        dx = q - v[k]
        d[q] = dx * dx + f[v[k]]


# ==============================================================================
# EUCLIDEAN DISTANCE TRANSFORM (2D & 3D)
# ==============================================================================


@njit(parallel=True, fastmath=True)
def _edt_2d(binary_img: np.ndarray) -> np.ndarray:
    ny, nx = binary_img.shape
    inf = 1e12

    dt_sq = np.empty((ny, nx), dtype=np.float64)
    for y in range(ny):
        for x in range(nx):
            dt_sq[y, x] = 0.0 if not binary_img[y, x] else inf

    # Pass 1: X axis
    for y in prange(ny):
        v = np.empty(nx, dtype=np.int32)
        z = np.empty(nx + 1, dtype=np.float64)
        out = np.empty(nx, dtype=np.float64)
        _dt_1d_euclidean(dt_sq[y, :], out, v, z)
        dt_sq[y, :] = out

    # Pass 2: Y axis
    for x in prange(nx):
        v = np.empty(ny, dtype=np.int32)
        z = np.empty(ny + 1, dtype=np.float64)
        out = np.empty(ny, dtype=np.float64)
        _dt_1d_euclidean(dt_sq[:, x], out, v, z)
        dt_sq[:, x] = out

    return np.sqrt(dt_sq).astype(np.float32)


@njit(parallel=True, fastmath=True)
def _edt_3d(binary_vol: np.ndarray) -> np.ndarray:
    nz, ny, nx = binary_vol.shape
    inf = 1e12

    dt_sq = np.empty((nz, ny, nx), dtype=np.float64)
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                dt_sq[z, y, x] = 0.0 if not binary_vol[z, y, x] else inf

    # Pass 1: X axis
    for z in prange(nz):
        v = np.empty(nx, dtype=np.int32)
        z_bounds = np.empty(nx + 1, dtype=np.float64)
        out = np.empty(nx, dtype=np.float64)
        for y in range(ny):
            _dt_1d_euclidean(dt_sq[z, y, :], out, v, z_bounds)
            dt_sq[z, y, :] = out

    # Pass 2: Y axis
    for z in prange(nz):
        v = np.empty(ny, dtype=np.int32)
        z_bounds = np.empty(ny + 1, dtype=np.float64)
        out = np.empty(ny, dtype=np.float64)
        for x in range(nx):
            _dt_1d_euclidean(dt_sq[z, :, x], out, v, z_bounds)
            dt_sq[z, :, x] = out

    # Pass 3: Z axis
    for y in prange(ny):
        v = np.empty(nz, dtype=np.int32)
        z_bounds = np.empty(nz + 1, dtype=np.float64)
        out = np.empty(nz, dtype=np.float64)
        for x in range(nx):
            _dt_1d_euclidean(dt_sq[:, y, x], out, v, z_bounds)
            dt_sq[:, y, x] = out

    return np.sqrt(dt_sq).astype(np.float32)


# ==============================================================================
# TAXICAB (L1) AND CHESSBOARD (L_INF) DISTANCE TRANSFORMS (CORRECTED 3D)
# ==============================================================================


@njit(fastmath=True)
def _dt_taxicab_chessboard_2d(binary_img: np.ndarray, metric: str) -> np.ndarray:
    ny, nx = binary_img.shape
    dt = np.full((ny, nx), 1e9, dtype=np.float32)
    use_taxicab = metric == "taxicab"

    for y in range(ny):
        for x in range(nx):
            if not binary_img[y, x]:
                dt[y, x] = 0.0

    # Forward pass
    for y in range(ny):
        for x in range(nx):
            if dt[y, x] == 0.0:
                continue
            val = dt[y, x]
            if y > 0:
                val = min(val, dt[y - 1, x] + 1.0)
            if x > 0:
                val = min(val, dt[y, x - 1] + 1.0)
            if y > 0 and x > 0:
                cost = 2.0 if use_taxicab else 1.0
                val = min(val, dt[y - 1, x - 1] + cost)
            if y > 0 and x < nx - 1:
                cost = 2.0 if use_taxicab else 1.0
                val = min(val, dt[y - 1, x + 1] + cost)
            dt[y, x] = val

    # Backward pass
    for y in range(ny - 1, -1, -1):
        for x in range(nx - 1, -1, -1):
            if dt[y, x] == 0.0:
                continue
            val = dt[y, x]
            if y < ny - 1:
                val = min(val, dt[y + 1, x] + 1.0)
            if x < nx - 1:
                val = min(val, dt[y, x + 1] + 1.0)
            if y < ny - 1 and x < nx - 1:
                cost = 2.0 if use_taxicab else 1.0
                val = min(val, dt[y + 1, x + 1] + cost)
            if y < ny - 1 and x > 0:
                cost = 2.0 if use_taxicab else 1.0
                val = min(val, dt[y + 1, x - 1] + cost)
            dt[y, x] = val

    return dt


@njit(fastmath=True)
def _dt_taxicab_chessboard_3d(binary_vol: np.ndarray, metric: str) -> np.ndarray:
    nz, ny, nx = binary_vol.shape
    dt = np.full((nz, ny, nx), 1e9, dtype=np.float32)
    use_taxicab = metric == "taxicab"

    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                if not binary_vol[z, y, x]:
                    dt[z, y, x] = 0.0

    # Full 13-neighbor causal mask for 3D forward pass
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                if dt[z, y, x] == 0.0:
                    continue
                val = dt[z, y, x]

                # Plane z - 1 (9 neighbors)
                if z > 0:
                    for dy in range(-1, 2):
                        ny_idx = y + dy
                        if 0 <= ny_idx < ny:
                            for dx in range(-1, 2):
                                nx_idx = x + dx
                                if 0 <= nx_idx < nx:
                                    dist_step = abs(dy) + abs(dx) + 1 if use_taxicab else 1.0
                                    val = min(val, dt[z - 1, ny_idx, nx_idx] + dist_step)

                # Plane z, line y - 1 (3 neighbors)
                if y > 0:
                    for dx in range(-1, 2):
                        nx_idx = x + dx
                        if 0 <= nx_idx < nx:
                            dist_step = 1 + abs(dx) if use_taxicab else 1.0
                            val = min(val, dt[z, y - 1, nx_idx] + dist_step)

                # Plane z, line y, voxel x - 1 (1 neighbor)
                if x > 0:
                    val = min(val, dt[z, y, x - 1] + 1.0)

                dt[z, y, x] = val

    # Full 13-neighbor anti-causal mask for 3D backward pass
    for z in range(nz - 1, -1, -1):
        for y in range(ny - 1, -1, -1):
            for x in range(nx - 1, -1, -1):
                if dt[z, y, x] == 0.0:
                    continue
                val = dt[z, y, x]

                # Plane z + 1 (9 neighbors)
                if z < nz - 1:
                    for dy in range(-1, 2):
                        ny_idx = y + dy
                        if 0 <= ny_idx < ny:
                            for dx in range(-1, 2):
                                nx_idx = x + dx
                                if 0 <= nx_idx < nx:
                                    dist_step = abs(dy) + abs(dx) + 1 if use_taxicab else 1.0
                                    val = min(val, dt[z + 1, ny_idx, nx_idx] + dist_step)

                # Plane z, line y + 1 (3 neighbors)
                if y < ny - 1:
                    for dx in range(-1, 2):
                        nx_idx = x + dx
                        if 0 <= nx_idx < nx:
                            dist_step = 1 + abs(dx) if use_taxicab else 1.0
                            val = min(val, dt[z, y + 1, nx_idx] + dist_step)

                # Plane z, line y, voxel x + 1 (1 neighbor)
                if x < nx - 1:
                    val = min(val, dt[z, y, x + 1] + 1.0)

                dt[z, y, x] = val

    return dt


# ==============================================================================
# MAIN PUBLIC API
# ==============================================================================


def distance_transform_numba(binary_image: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    metric_clean = metric.lower().strip()
    valid_metrics = {"euclidean", "taxicab", "manhattan", "chessboard", "chebyshev"}

    if metric_clean not in valid_metrics:
        raise ValueError(f"Unknown metric '{metric}'. Valid options: {valid_metrics}")

    if metric_clean == "manhattan":
        metric_clean = "taxicab"
    elif metric_clean == "chebyshev":
        metric_clean = "chessboard"

    if binary_image.ndim == 2:
        if metric_clean == "euclidean":
            return _edt_2d(binary_image.astype(np.bool_))
        else:
            return _dt_taxicab_chessboard_2d(binary_image.astype(np.bool_), metric_clean)

    elif binary_image.ndim == 3:
        if metric_clean == "euclidean":
            return _edt_3d(binary_image.astype(np.bool_))
        else:
            return _dt_taxicab_chessboard_3d(binary_image.astype(np.bool_), metric_clean)

    else:
        raise ValueError(f"Unsupported image dimension: {binary_image.ndim}D.")


# ==============================================================================
# 2D IMPLEMENTATION
# ==============================================================================


@njit(fastmath=True)
def _extract_maximal_balls_2d(dt: np.ndarray, metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract non-redundant maximal balls from a 2D distance transform map.

    Parameters
    ----------
    dt : np.ndarray
        2D floating-point distance transform map.
    metric : str
        'euclidean', 'taxicab' or 'chessboard'. Must match the metric used to
        compute the distance transform, so that the "ball" geometry (and the
        redundancy test) is consistent.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Arrays of (y_coords, x_coords, radii, squared_radii).
    """
    ny, nx = dt.shape

    # 1. Local maxima detection (3x3 neighborhood)
    max_candidates = np.zeros((ny, nx), dtype=np.bool_)
    count = 0
    for y in range(1, ny - 1):
        for x in range(1, nx - 1):
            r = dt[y, x]
            # morphological radius of the ball = ceil(dt) - 1 (the largest
            # integer strictly below the distance to the complement); valid for
            # euclidean, taxicab and chessboard. Keep only balls of radius >= 1.
            if r <= 1.0:
                continue
            is_max = True
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    if dy == 0 and dx == 0:
                        continue
                    if dt[y + dy, x + dx] > r:
                        is_max = False
                        break
                if not is_max:
                    break
            if is_max:
                max_candidates[y, x] = True
                count += 1

    # 2. Extract coordinates
    y_cand = np.empty(count, dtype=np.int32)
    x_cand = np.empty(count, dtype=np.int32)
    r_cand = np.empty(count, dtype=np.float32)

    idx = 0
    for y in range(ny):
        for x in range(nx):
            if max_candidates[y, x]:
                y_cand[idx] = y
                x_cand[idx] = x
                r_cand[idx] = np.ceil(dt[y, x]) - 1.0
                idx += 1

    # Sort descending by radius
    sort_idx = np.argsort(-r_cand)
    y_cand = y_cand[sort_idx]
    x_cand = x_cand[sort_idx]
    r_cand = r_cand[sort_idx]

    # 3. Filter included balls
    use_taxi = metric == "taxicab"
    use_chess = metric == "chessboard"
    valid = np.ones(count, dtype=np.bool_)
    for i in range(count):
        if not valid[i]:
            continue
        y1, x1, r1 = y_cand[i], x_cand[i], r_cand[i]
        for j in range(i + 1, count):
            if not valid[j]:
                continue
            y2, x2, r2 = y_cand[j], x_cand[j], r_cand[j]
            dy = abs(y1 - y2)
            dx = abs(x1 - x2)
            if use_chess:
                dist = max(dy, dx)
            elif use_taxi:
                dist = dy + dx
            else:
                dist = np.sqrt(dy * dy + dx * dx)
            if dist + r2 <= r1:
                valid[j] = False

    y_final = y_cand[valid]
    x_final = x_cand[valid]
    r_final = r_cand[valid]
    r_sq_final = r_final**2

    return y_final, x_final, r_final, r_sq_final


@njit(parallel=True, fastmath=True)
def _fast_granulometry_2d(
    shape: tuple[int, int],
    y_centers: np.ndarray,
    x_centers: np.ndarray,
    r_sq_centers: np.ndarray,
    r_centers: np.ndarray,
    radii_to_eval: np.ndarray,
    metric: str,
) -> np.ndarray:
    """
    Compute cumulative pixel volume passing for each radius in 2D.

    Parameters
    ----------
    shape : tuple[int, int]
        Dimensions (ny, nx) of the image.
    y_centers : np.ndarray
        Y coordinates of maximal balls.
    x_centers : np.ndarray
        X coordinates of maximal balls.
    r_sq_centers : np.ndarray
        Squared radii of maximal balls.
    r_centers : np.ndarray
        Radii of maximal balls.
    radii_to_eval : np.ndarray
        Opening radii to evaluate.
    metric : str
        'euclidean', 'taxicab' or 'chessboard'. Determines the "inside the
        ball" test; must match the metric of the distance transform.

    Returns
    -------
    np.ndarray
        Cumulative volume remaining for each radius.
    """
    ny, nx = shape
    n_radii = len(radii_to_eval)
    volumes = np.zeros(n_radii, dtype=np.int64)
    n_balls = len(y_centers)
    use_taxi = metric == "taxicab"
    use_chess = metric == "chessboard"

    for k in prange(n_radii):
        r_thresh = radii_to_eval[k]
        grid = np.zeros((ny, nx), dtype=np.bool_)

        for i in range(n_balls):
            if r_centers[i] < r_thresh:
                continue

            yc, xc = y_centers[i], x_centers[i]
            r, r_sq = r_centers[i], r_sq_centers[i]

            y_min = max(0, int(yc - r))
            y_max = min(ny, int(yc + r + 1))
            x_min = max(0, int(xc - r))
            x_max = min(nx, int(xc + r + 1))

            for y in range(y_min, y_max):
                dy = abs(y - yc)
                dy_sq = dy * dy
                for x in range(x_min, x_max):
                    dx = abs(x - xc)
                    if use_chess:
                        inside = max(dy, dx) <= r
                    elif use_taxi:
                        inside = dy + dx <= r
                    else:
                        inside = (dy_sq + dx * dx) <= r_sq
                    if inside:
                        grid[y, x] = True

        volumes[k] = np.sum(grid)

    return volumes


# ==============================================================================
# 3D IMPLEMENTATION
# ==============================================================================


@njit(fastmath=True)
def _extract_maximal_balls_3d(
    dt: np.ndarray, metric: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract non-redundant maximal spheres from a 3D distance transform map.

    Parameters
    ----------
    dt : np.ndarray
        3D floating-point distance transform map.
    metric : str
        'euclidean', 'taxicab' or 'chessboard'. Must match the metric used to
        compute the distance transform, so that the "ball" geometry (and the
        redundancy test) is consistent.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        Arrays of (z_coords, y_coords, x_coords, radii, squared_radii).
    """
    nz, ny, nx = dt.shape

    # 1. Local maxima detection (3x3x3 neighborhood)
    max_candidates = np.zeros((nz, ny, nx), dtype=np.bool_)
    count = 0
    for z in range(1, nz - 1):
        for y in range(1, ny - 1):
            for x in range(1, nx - 1):
                r = dt[z, y, x]
                # morphological radius of the ball = ceil(dt) - 1 (largest integer
                # strictly below the distance to the complement); keep radius >= 1
                if r <= 1.0:
                    continue
                is_max = True
                for dz in range(-1, 2):
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            if dz == 0 and dy == 0 and dx == 0:
                                continue
                            if dt[z + dz, y + dy, x + dx] > r:
                                is_max = False
                                break
                        if not is_max:
                            break
                    if not is_max:
                        break
                if is_max:
                    max_candidates[z, y, x] = True
                    count += 1

    # 2. Extract coordinates
    z_cand = np.empty(count, dtype=np.int32)
    y_cand = np.empty(count, dtype=np.int32)
    x_cand = np.empty(count, dtype=np.int32)
    r_cand = np.empty(count, dtype=np.float32)

    idx = 0
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                if max_candidates[z, y, x]:
                    z_cand[idx] = z
                    y_cand[idx] = y
                    x_cand[idx] = x
                    r_cand[idx] = np.ceil(dt[z, y, x]) - 1.0
                    idx += 1

    # Sort descending by radius
    sort_idx = np.argsort(-r_cand)
    z_cand = z_cand[sort_idx]
    y_cand = y_cand[sort_idx]
    x_cand = x_cand[sort_idx]
    r_cand = r_cand[sort_idx]

    # 3. Filter included spheres
    use_taxi = metric == "taxicab"
    use_chess = metric == "chessboard"
    valid = np.ones(count, dtype=np.bool_)
    for i in range(count):
        if not valid[i]:
            continue
        z1, y1, x1, r1 = z_cand[i], y_cand[i], x_cand[i], r_cand[i]
        for j in range(i + 1, count):
            if not valid[j]:
                continue
            z2, y2, x2, r2 = z_cand[j], y_cand[j], x_cand[j], r_cand[j]
            dz = abs(z1 - z2)
            dy = abs(y1 - y2)
            dx = abs(x1 - x2)
            if use_chess:
                dist = max(dz, max(dy, dx))
            elif use_taxi:
                dist = dz + dy + dx
            else:
                dist = np.sqrt(dz * dz + dy * dy + dx * dx)
            if dist + r2 <= r1:
                valid[j] = False

    z_final = z_cand[valid]
    y_final = y_cand[valid]
    x_final = x_cand[valid]
    r_final = r_cand[valid]
    r_sq_final = r_final**2

    return z_final, y_final, x_final, r_final, r_sq_final


@njit(parallel=True, fastmath=True)
def _fast_granulometry_3d(
    shape: tuple[int, int, int],
    z_centers: np.ndarray,
    y_centers: np.ndarray,
    x_centers: np.ndarray,
    r_sq_centers: np.ndarray,
    r_centers: np.ndarray,
    radii_to_eval: np.ndarray,
    metric: str,
) -> np.ndarray:
    """
    Compute cumulative voxel volume passing for each radius in 3D.

    Parameters
    ----------
    shape : tuple[int, int, int]
        Dimensions (nz, ny, nx) of the volume.
    z_centers : np.ndarray
        Z coordinates of maximal spheres.
    y_centers : np.ndarray
        Y coordinates of maximal spheres.
    x_centers : np.ndarray
        X coordinates of maximal spheres.
    r_sq_centers : np.ndarray
        Squared radii of maximal spheres.
    r_centers : np.ndarray
        Radii of maximal spheres.
    radii_to_eval : np.ndarray
        Opening radii to evaluate.
    metric : str
        'euclidean', 'taxicab' or 'chessboard'. Determines the "inside the
        ball" test; must match the metric of the distance transform.

    Returns
    -------
    np.ndarray
        Cumulative volume remaining for each radius.
    """
    nz, ny, nx = shape
    n_radii = len(radii_to_eval)
    volumes = np.zeros(n_radii, dtype=np.int64)
    n_balls = len(z_centers)
    use_taxi = metric == "taxicab"
    use_chess = metric == "chessboard"

    for k in prange(n_radii):
        r_thresh = radii_to_eval[k]
        grid = np.zeros((nz, ny, nx), dtype=np.bool_)

        for i in range(n_balls):
            if r_centers[i] < r_thresh:
                continue

            zc, yc, xc = z_centers[i], y_centers[i], x_centers[i]
            r, r_sq = r_centers[i], r_sq_centers[i]

            z_min = max(0, int(zc - r))
            z_max = min(nz, int(zc + r + 1))
            y_min = max(0, int(yc - r))
            y_max = min(ny, int(yc + r + 1))
            x_min = max(0, int(xc - r))
            x_max = min(nx, int(xc + r + 1))

            for z in range(z_min, z_max):
                dz = abs(z - zc)
                dz_sq = dz * dz
                for y in range(y_min, y_max):
                    dy = abs(y - yc)
                    dy_dz_sq = dz_sq + dy * dy
                    for x in range(x_min, x_max):
                        dx = abs(x - xc)
                        if use_chess:
                            inside = max(dz, max(dy, dx)) <= r
                        elif use_taxi:
                            inside = dz + dy + dx <= r
                        else:
                            inside = (dy_dz_sq + dx * dx) <= r_sq
                        if inside:
                            grid[z, y, x] = True

        volumes[k] = np.sum(grid)

    return volumes


# ==============================================================================
# MAIN PUBLIC API
# ==============================================================================


def _write_granulometry_csv(
    binary_image: np.ndarray, radii: np.ndarray, remaining: np.ndarray, metric: str, image_name: str
) -> str:
    """
    Write the granulometry results to a CSV file.

    Columns: iteration, rayon, deleted voxels/pixels, probability,
    cumulative probability. Probability is the deleted amount at each
    step divided by the total deleted amount (so the cumulative
    probability reaches 1), following the same convention as
    `granulo_cupy`.

    The file is written in the current working directory as
    `GRANULO-<metric>-<image_name>.csv` (extension stripped from
    `image_name` if present).

    Returns
    -------
    str
        Path of the written CSV file.
    """
    import csv

    stem = os.path.splitext(os.path.basename(str(image_name)))[0]
    output = os.path.join(os.getcwd(), f"GRANULO-{metric}-{stem}.csv")

    initial = float(np.asarray(binary_image).sum())
    remaining = np.asarray(remaining, dtype=np.float64)
    deleted = np.empty_like(remaining)
    deleted[0] = initial - remaining[0]
    deleted[1:] = remaining[:-1] - remaining[1:]

    total_deleted = deleted.sum()
    if total_deleted > 0:
        probability = deleted / total_deleted
    else:
        probability = np.zeros_like(deleted)
    cumulative = np.cumsum(probability)

    with open(output, "w", newline="") as f:
        writer = csv.writer(f, dialect="excel")
        writer.writerow(["iteration", "rayon", "deleted voxels/pixels", "probability", "cumulative probability"])
        for i in range(len(radii)):
            writer.writerow([i + 1, radii[i], int(deleted[i]), probability[i], cumulative[i]])

    return output


def granulometry(
    binary_image: np.ndarray, radii: np.ndarray, metric="euclidean", output_filename: Optional[str] = None
) -> np.ndarray:
    """
    Main wrapper to compute granulometry via a distance transform.
    Automatically supports 2D and 3D binary arrays.

    Parameters
    ----------
    binary_image : np.ndarray
        2D or 3D binary image (True/1 for phase of interest, False/0 for background).
    radii : np.ndarray
        1D array of opening radii to evaluate.
    metric : str, optional
        'euclidean' (default), 'taxicab' (L1 / octahedron SE) or 'chessboard'
        (Linf / cube SE). The distance transform, the maximal-ball redundancy
        test and the volume-counting test all use this metric, so the result is
        consistent with a granulometry by opening with the matching
        structuring element.
    image_name : str, optional
        Name of the input image (e.g. 'sample.tif'). When given, the results
        are written to a CSV file `GRANULO-<metric>-<name>.csv` in the
        current working directory, with columns: iteration, rayon, deleted
        voxels/pixels, probability, cumulative probability.

    Returns
    -------
    np.ndarray
        Cumulative volume (pixel/voxel count) remaining for each radius.

    Raises
    ------
    ValueError
        If binary_image dimension is not 2 or 3.
    """
    metric_clean = metric.lower().strip()
    if metric_clean == "manhattan":
        metric_clean = "taxicab"
    elif metric_clean == "chebyshev":
        metric_clean = "chessboard"
    if metric_clean not in ("euclidean", "taxicab", "chessboard"):
        raise ValueError(f"Unknown metric '{metric}'. Valid: euclidean, taxicab, chessboard.")

    radii_f32 = radii.astype(np.float32)
    dt = distance_transform_numba(binary_image, metric=metric_clean).astype(np.float32)

    if binary_image.ndim == 2:
        y_c, x_c, r_c, r_sq_c = _extract_maximal_balls_2d(dt, metric_clean)
        result = _fast_granulometry_2d(binary_image.shape, y_c, x_c, r_sq_c, r_c, radii_f32, metric_clean)

    elif binary_image.ndim == 3:
        z_c, y_c, x_c, r_c, r_sq_c = _extract_maximal_balls_3d(dt, metric_clean)
        result = _fast_granulometry_3d(binary_image.shape, z_c, y_c, x_c, r_sq_c, r_c, radii_f32, metric_clean)

    else:
        raise ValueError(f"Unsupported image dimension: {binary_image.ndim}D. Only 2D and 3D are supported.")

    if output_filename is not None:
        _write_granulometry_csv(binary_image, radii, result, metric_clean, output_filename)

    return result


# ==============================================================================
# CUPY (GPU) IMPLEMENTATION
# ==============================================================================


def _maximal_balls_cupy(dt, cp):
    """
    Extract interior local maxima of a CuPy distance transform and the radius
    of their maximal balls.

    Same criteria as `_extract_maximal_balls_2d` / `_extract_maximal_balls_3d`:
    a voxel is a local maximum when no neighbor is strictly greater, the ball
    radius is `ceil(dt) - 1` (kept only when >= 1).

    Parameters
    ----------
    dt : cupy.ndarray
        2D or 3D distance transform (distance to the background, 0 on the
        background).
    cp : module
        The cupy module.

    Returns
    -------
    (coords, radii)
        coords : tuple of host int arrays, (y, x) or (z, y, x).
        radii : host float64 array of ball radii (integer values).
    """
    from itertools import product

    ndim = dt.ndim
    center = dt[tuple(slice(1, -1) for _ in range(ndim))]
    is_max = cp.ones(center.shape, dtype=cp.bool_)
    for off in product((-1, 0, 1), repeat=ndim):
        if not any(off):
            continue
        sl = tuple(slice(1 + o, n - 1 + o) for o, n in zip(off, dt.shape))
        is_max &= ~(dt[sl] > center)
    is_max &= center > 1.0

    # nonzero gives indices relative to the interior array: offset by 1.
    coords = tuple((t + 1).get() for t in cp.nonzero(is_max))
    radii = (cp.ceil(center[is_max]) - 1.0).get()
    return coords, radii


def _redundant_balls_cupy(coords, radii, cp):
    """
    Remove the balls contained in a larger ball (Euclidean metric).

    Same inclusion filter as in `_extract_maximal_balls_2d` /
    `_extract_maximal_balls_3d`: ball j is redundant when some ball i has
    `r_i >= r_j` and `dist(i, j) + r_j <= r_i`, rewritten without sqrt as
    `d2(i, j) <= (r_i - r_j) ** 2` (exact, both sides are integer squares).
    The final set is independent of the processing order (containment is
    transitive for balls of the same metric), so this matches the sequential
    CPU filter exactly.

    Runs on the GPU when the n x n matrix is affordable (n <= 16384),
    otherwise falls back to host numpy.

    Parameters
    ----------
    coords : tuple of host int arrays
        Ball centers, one array per dimension.
    radii : host float64 array
        Ball radii (integer values).
    cp : module
        The cupy module.

    Returns
    -------
    (coords, radii)
        The same arrays with the redundant balls removed.
    """
    n = len(radii)
    if n == 0:
        return coords, radii

    # GPU for moderate/large n (kernel launches amortize); numpy is cheaper
    # for tiny n and for matrices too large to fit comfortably.
    if 1024 <= n <= 16384:
        r = cp.array(radii, dtype=cp.float64)
        d2 = cp.zeros((n, n), dtype=cp.float64)
        for c in coords:
            cc = cp.array(c, dtype=cp.float64)
            d = cc[:, None] - cc[None, :]
            d2 += d * d
        ri = r[:, None]
        rj = r[None, :]
        dr = ri - rj
        cond = (ri >= rj) & (d2 <= dr * dr)
        idx = cp.arange(n)
        cond[idx, idx] = False
        removed = cond.any(axis=0).get()
    else:
        d2 = np.zeros((n, n), dtype=np.float64)
        for c in coords:
            d = c[:, None] - c[None, :]
            d2 += d * d
        ri = radii[:, None]
        rj = radii[None, :]
        cond = (ri >= rj) & (d2 <= (ri - rj) * (ri - rj))
        np.fill_diagonal(cond, False)
        removed = cond.any(axis=0)

    keep = ~removed
    return tuple(c[keep] for c in coords), radii[keep]


_SURVIVAL_KERNEL_SRC = r"""
extern "C" __global__
void granulometry_survival_kernel(int* w,
                                  const int* cz, const int* cy, const int* cx,
                                  const int* z0, const int* y0, const int* x0,
                                  const int* bz, const int* by, const int* bx,
                                  const int* rr,
                                  const long long* prefix,
                                  int n_balls, int n1, int n2) {
    long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    // Binary search: largest k with prefix[k] <= tid (prefix is sorted).
    int lo = 0, hi = n_balls - 1, k = n_balls - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (prefix[mid] <= tid) { k = mid; lo = mid + 1; }
        else { hi = mid - 1; }
    }
    long long local = tid - prefix[k];
    long long box = (long long)bz[k] * by[k] * bx[k];
    if (local >= box) return;
    int r = rr[k];
    int lz = (int)(local / ((long long)by[k] * bx[k]));
    int ly = (int)((local / bx[k]) % by[k]);
    int lx = (int)(local % bx[k]);
    int z = z0[k] + lz;
    int y = y0[k] + ly;
    int x = x0[k] + lx;
    int dz = z - cz[k];
    int dy = y - cy[k];
    int dx = x - cx[k];
    if (dz * dz + dy * dy + dx * dx <= r * r) {
        long long idx = (long long)z * n1 * n2 + (long long)y * n2 + x;
        atomicMax(w + idx, r);
    }
}
"""

_SURVIVAL_KERNEL = None


def _get_survival_kernel(cp):
    global _SURVIVAL_KERNEL
    if _SURVIVAL_KERNEL is None:
        _SURVIVAL_KERNEL = cp.RawKernel(
            _SURVIVAL_KERNEL_SRC,
            "granulometry_survival_kernel",
        )
    return _SURVIVAL_KERNEL


def _survival_kernel_cupy(shape, balls, cp):
    """Run the fused survival-radius kernel.

    `balls` is a list of per-ball dicts with keys z0, y0, x0, bz, by, bx,
    cz, cy, cx, r (all ints, unused dimensions set so that the box extent
    is 1, e.g. 2D images use z0=0, bz=1, cz=0). Returns the int32 `w` array.
    """
    n_balls = len(balls)
    ndim = len(shape)
    n1 = shape[1] if ndim > 1 else 1
    n2 = shape[2] if ndim > 2 else 1

    def col(key):
        return cp.array(np.array([b[key] for b in balls], dtype=np.int32))

    sizes = np.array([b["bz"] * b["by"] * b["bx"] for b in balls], dtype=np.int64)
    prefix = np.empty(n_balls, dtype=np.int64)
    prefix[0] = 0
    prefix[1:] = np.cumsum(sizes)[:-1]

    w = cp.full(shape, -1, dtype=cp.int32)
    total = int(sizes.sum())
    block = 256
    grid = (int((total + block - 1) // block), 1)
    _get_survival_kernel(cp)(
        grid,
        (block,),
        (
            w,
            col("cz"),
            col("cy"),
            col("cx"),
            col("z0"),
            col("y0"),
            col("x0"),
            col("bz"),
            col("by"),
            col("bx"),
            col("r"),
            cp.array(prefix),
            n_balls,
            n1,
            n2,
        ),
    )
    return w


def _survival_volumes_cupy(shape, coords, radii, radii_to_eval, cp):
    """
    Compute the volume remaining for each opening radius, on the GPU.

    A voxel survives the opening at radius `rho` iff it belongs to some
    maximal ball `(c_i, r_i)` with `r_i >= rho` and `dist(p, c_i) <= r_i`.
    For each voxel the maximum of the radii of the balls containing it is
    computed once (a "survival radius"), and the volume at radius `rho` is
    the number of voxels whose survival radius is >= `rho`. This is exactly
    the union-of-balls rasterization performed per radius by
    `_fast_granulometry_2d` / `_fast_granulometry_3d`, in a single pass.

    Since the survival radius only takes the value -1 (not covered) or one
    of the (integer) ball radii, the volume at any `rho` is derived from a
    histogram of the distinct radii, with one GPU pass per distinct radius.

    The main work is a single fused kernel: one thread per voxel of each
    ball's bounding box (work proportional to the balls' volume, not the
    grid volume), so it stays fast both for few large balls and for many
    small ones. `w` is an int32 array (radii are integers) updated with
    `atomicMax`, which is exact. A vectorized per-ball fallback is used
    when the total bounding-box work exceeds 2**31 - 1 threads.

    Parameters
    ----------
    shape : tuple of int
        Dimensions of the image.
    coords : tuple of host int arrays
        Ball centers, one array per dimension.
    radii : host float64 array
        Ball radii (integer values).
    radii_to_eval : np.ndarray
        Opening radii to evaluate.
    cp : module
        The cupy module.

    Returns
    -------
    np.ndarray
        Cumulative volume (pixel/voxel count) remaining for each radius.
    """
    ndim = len(shape)
    n_balls = len(radii)

    # Per-ball bounding boxes (clamped to the grid), host side. Dimensions
    # that do not exist (2D images) get extent 1 at coordinate 0.
    balls = []
    total = 0
    for k in range(n_balls):
        b = {"bz": 1, "by": 1, "bx": 1, "z0": 0, "y0": 0, "x0": 0,
             "cz": 0, "cy": 0, "cx": 0, "r": int(radii[k])}
        for d, n in enumerate(shape):
            c = int(coords[d][k])
            r = b["r"]
            lo, hi = max(0, c - r), min(n, c + r + 1)
            if d == 0:
                b["z0"], b["bz"], b["cz"] = lo, hi - lo, c
            elif d == 1:
                b["y0"], b["by"], b["cy"] = lo, hi - lo, c
            else:
                b["x0"], b["bx"], b["cx"] = lo, hi - lo, c
        size = b["bz"] * b["by"] * b["bx"]
        balls.append(b)
        total += size

    if n_balls == 0:
        w = cp.full(shape, -1, dtype=cp.int32)
    elif total <= 2**31 - 1:
        w = _survival_kernel_cupy(shape, balls, cp)
    else:
        # Fallback: one vectorized pass per ball over the full grid.
        w = cp.full(shape, -1.0, dtype=cp.float64)
        axes = []
        for k, n in enumerate(shape):
            shp = [1] * ndim
            shp[k] = n
            axes.append(cp.arange(n, dtype=cp.float64).reshape(shp))
        for k in range(n_balls):
            r = radii[k]
            d = axes[0] - coords[0][k]
            d2 = d * d
            for a, c in zip(axes[1:], coords[1:]):
                d = a - c[k]
                d2 = d2 + d * d
            w = cp.maximum(w, cp.where(d2 <= r * r, r, -1.0))

    # Histogram over the distinct ball radii (w only takes these values, or -1).
    uniq = np.unique(radii)
    counts = np.array([int(cp.sum(w == r).get()) for r in uniq], dtype=np.int64)
    order = np.argsort(uniq)
    u = uniq[order]
    c = counts[order]
    total = int(c.sum())
    tail = np.cumsum(c[::-1])[::-1]  # tail[j] = voxels with survival radius >= u[j]

    volumes = np.zeros(len(radii_to_eval), dtype=np.int64)
    for i, rho in enumerate(radii_to_eval):
        rho = float(rho)
        if rho <= 0:
            volumes[i] = total
            continue
        if uniq.size == 0:
            continue
        if rho > u[-1]:
            continue
        if rho <= u[0]:
            volumes[i] = total
            continue
        j = int(np.searchsorted(u, int(np.ceil(rho)), side="left"))
        volumes[i] = int(tail[j])
    return volumes


def granulometry_cupy(
    binary_image: np.ndarray, radii: np.ndarray, metric: str = "euclidean", output_filename: Optional[str] = None
) -> np.ndarray:
    """
    GPU (CuPy) version of `granulometry`: granulometry via a
    distance transform, for 2D and 3D binary arrays.

    The distance transform is computed with
    `cupyx.scipy.ndimage.distance_transform_edt` (exact Euclidean); the
    maximal balls are extracted on the GPU and the per-radius volumes come
    from a single "survival radius" pass over the volume (a voxel survives
    the opening at radius `rho` iff it belongs to a maximal ball of radius
    at least `rho`). For the euclidean metric the result is identical to
    the CPU `granulometry`.

    Parameters
    ----------
    binary_image : np.ndarray
        2D or 3D binary image (True/1 for phase of interest, False/0 for background).
    radii : np.ndarray
        1D array of opening radii to evaluate.
    metric : str, optional
        Only 'euclidean' is supported, as this is what
        `cupyx.scipy.ndimage` provides. Use the CPU `granulometry` for
        'taxicab' or 'chessboard'.
    output_filename : str, optional
        Name of the input image (e.g. 'sample.tif'). When given, the results
        are written to a CSV file `GRANULO-<metric>-<name>.csv` in the
        current working directory, with columns: iteration, rayon, deleted
        voxels/pixels, probability, cumulative probability.

    Returns
    -------
    np.ndarray
        Cumulative volume (pixel/voxel count) remaining for each radius.

    Raises
    ------
    ValueError
        If binary_image dimension is not 2 or 3, or if metric is not
        'euclidean'.
    ImportError
        If cupy is not installed (`pip install pymiam[gpu]`).
    """
    metric_clean = metric.lower().strip()
    if metric_clean == "manhattan":
        metric_clean = "taxicab"
    elif metric_clean == "chebyshev":
        metric_clean = "chessboard"
    if metric_clean != "euclidean":
        raise ValueError(
            f"granulometry_cupy supports the 'euclidean' metric only (got '{metric}'); "
            "use granulometry (CPU) for 'taxicab' or 'chessboard'."
        )
    if binary_image.ndim not in (2, 3):
        raise ValueError(f"Unsupported image dimension: {binary_image.ndim}D. Only 2D and 3D are supported.")

    cp, _, _ = _import_cupy()
    from cupyx.scipy.ndimage import distance_transform_edt

    # cupyx EDT requires a cupy array: a numpy input breaks inside cupy.pad
    # with this cupy version.
    dt = distance_transform_edt(cp.asarray(binary_image))

    coords, ball_radii = _maximal_balls_cupy(dt, cp)
    coords, ball_radii = _redundant_balls_cupy(coords, ball_radii, cp)
    result = _survival_volumes_cupy(binary_image.shape, coords, ball_radii, np.asarray(radii), cp)

    if output_filename is not None:
        _write_granulometry_csv(binary_image, radii, result, metric_clean, output_filename)

    return result


def granulo_by_opening_cupy(
    image, output=None, selem="ball", maxit=-1, invert=False, normalize=True, border_value=1, return_img=False
):
    """Compute the granulometry by opening of a 3-D binary image
    on GPU.

    The openings are applied sequentially: the result of the opening at
    radius i-1 is the input of the opening at radius i. Each voxel is thus
    attributed to the first (smallest) radius that removes it, and the
    spectrum (deleted pixels per radius) is guaranteed non-negative and
    monotone, since each step is an anti-extensive opening of the previous
    result. Due to discretization effect, this functin does not give the same
    results as the distance transform based approach.

    Parameters:
    -----------
    image : np.ndarray
        3-D binary input image (CPU).
    output : str, optional
        Path of the output CSV file.
    selem : str
        Type of structuring element ('ball', 'cube', 'oct').
    maxit : int
        Maximum number of iterations.
    invert : bool
        If True, invert the phases (0 and 1).
    normalize : bool
        If True, normalize by the deleted pixels, else by the
        initial pixels.
    border_value : int
        Border value for the morphology.
    """
    import csv

    cp, binary_erosion, binary_dilation = _import_cupy()

    # Initial transfer to the GPU and inversion if needed
    img_gpu = cp.array(image, dtype=cp.uint8)
    if invert:
        img_gpu = (img_gpu + 1) % 2
    else:
        img_gpu = img_gpu % 2

    nini = float(img_gpu.sum())
    npix = nini
    vol = []
    diameters = []
    i = 0
    im_dims = img_gpu.shape

    if maxit < 0:
        maxit = max(im_dims) // 2

    # Selection of the structuring element (generated on CPU then
    # sent to GPU)
    se_func = {
        "ball": skmorph.ball,
        "cube": skmorph.cube,
        "oct": skmorph.octahedron,
    }.get(selem, skmorph.ball)

    print(f"Total pixels: {nini} - Dimensions: {im_dims}")

    # Preparation of the CSV file
    writer = None
    outputfile = None
    if output:
        if not output.endswith(".csv"):
            output = os.path.splitext(output)[0] + ".csv"
        outputfile = open(output, "w", newline="")
        writer = csv.writer(outputfile, dialect="excel")
        writer.writerow(["Granulometry by opening (CuPy)"])
        writer.writerow(["Diameter", "pixel area", "probability", "cumulative"])

    def binary_opening(x, structure, iterations, border_value):
        x = binary_erosion(x, structure=structure, iterations=iterations, border_value=border_value)
        x = binary_dilation(x, structure=structure, iterations=iterations, border_value=0)
        return x

    # Morphological loop on GPU
    while npix > 0 and i < maxit:
        i += 1
        print(f"Iteration {i:3d}: ", end="")

        # Generation of the structuring element and VRAM copy
        se_cpu = se_func(i) if selem == "ball" else se_func(1 if selem == "oct" else 3)
        se_gpu = cp.array(se_cpu, dtype=cp.uint8)

        # Parallelized morphological opening
        if selem == "ball":
            opened_gpu = binary_opening(img_gpu, structure=se_gpu, iterations=1, border_value=border_value)
        else:
            opened_gpu = binary_opening(img_gpu, structure=se_gpu, iterations=i, border_value=border_value)

        npixtemp = float(opened_gpu.sum())
        deleted = npix - npixtemp
        vol.append(deleted)
        diameters.append(2 * i)

        print(f"{deleted:10.0f} pixels deleted, {npixtemp:10.0f} left")
        npix = npixtemp

        # Sequential openings: the next opening is applied to the previous
        # result, so already-deleted voxels stay attributed to this radius
        # and the spectrum is guaranteed non-negative.
        img_gpu = opened_gpu

    # Statistics (light scalars brought back to CPU)
    vol = np.array(vol)
    diameters = np.array(diameters)

    if len(vol) == 0 or vol.sum() == 0:
        print("No pixel was deleted. Check your thresholds or your image size.")
        return [], []

    prob = vol / vol.sum() if normalize else vol / nini
    avg = np.average(diameters, weights=prob)
    stdev = np.sqrt(np.average((diameters - avg) ** 2, weights=prob))

    # Final write
    if writer:
        for idx, size in enumerate(diameters):
            writer.writerow([size, vol[idx], prob[idx], prob[: idx + 1].sum()])
        writer.writerow(["AVG:", avg])
        writer.writerow(["STDEV:", stdev])
        outputfile.close()

    if return_img:
        return vol, prob, opened_gpu
    else:
        return vol, prob


def pREV(array, n=1, nstep=10):

    import random as rd
    import time

    """Compute the porosity in volumes of increasing sizes centered at n random locations
    return dict of dict res[key1][key2][value]
    key1: (i,j,k) center of volume,
    key2: volume size
    value: porosity """

    rd.seed(time.time())
    if nstep <= 0:
        nstep = 10

    step = int(np.rint(np.max(array.shape) / (nstep)))

    nx, ny, nz = array.shape
    res = {}

    for _ in range(n):

        i = rd.randint(0, nx - 1)
        j = rd.randint(0, ny - 1)
        k = rd.randint(0, nz - 1)
        incr = 0
        counter = 0
        key = "{0},{1},{2}".format(i, j, k)
        res[key] = {}

        while counter < nstep:
            incr += step
            counter += 1
            a = array[
                max(0, i - incr) : min(nx, i + incr + 1),
                max(0, j - incr) : min(ny, j + incr + 1),
                max(0, k - incr) : min(nz, k + incr + 1),
            ]
            res[key][a.shape] = 1.0 - a.sum() / np.prod(a.shape)

    return res


@njit(cache=True)
def _percolate_3d(
    pore: np.ndarray,
    face_axis: int,
    n_off: int,
    offsets: np.ndarray,
) -> np.ndarray:
    """Find percolating pore voxels in a 3-D binary image.

    A pore voxel percolates along ``face_axis`` when it belongs to a
    connected component (under the given connectivity) that touches
    **both** opposite faces along that axis.

    The algorithm is a single-pass connected-component scan in C order
    with union-find (the same technique as ``pymiam.ops.label``),
    followed by a check of which component roots appear on both
    opposite faces.  The result is a boolean mask, ``True`` where the
    pore percolates.

    Parameters
    ----------
    pore : (nz, ny, nx) bool array
        ``True`` where pore.
    face_axis : int
        Axis (0, 1, or 2) along which percolation is checked.
    n_off : int
        Number of past-neighbor offsets.
    offsets : (n_off, 3) int32 array
        Past-neighbor displacements ``(dz, dy, dx)`` (those with
        negative flat C-order offset).

    Returns
    -------
    (nz, ny, nx) bool array
        ``True`` where the pore percolates.
    """
    nz, ny, nx = pore.shape
    size = pore.size

    stride = np.empty(3, dtype=np.int64)
    stride[2] = 1
    stride[1] = nx
    stride[0] = ny * nx

    # --- single-pass labeling with union-find (C scan order) ---
    labels = np.zeros(size, dtype=np.int32)
    parent = np.empty(size + 1, dtype=np.int64)
    next_label = 1

    for flat in range(size):
        if not pore.flat[flat]:
            continue

        # decompose flat index into (z, y, x)
        z = flat // (ny * nx)
        rem = flat % (ny * nx)
        y = rem // nx
        x = rem % nx

        root = -1
        for k in range(n_off):
            dz = int(offsets[k, 0])
            dy = int(offsets[k, 1])
            dx = int(offsets[k, 2])
            nz_ = z + dz
            ny_ = y + dy
            nx_ = x + dx
            if nz_ < 0 or nz_ >= nz or ny_ < 0 or ny_ >= ny or nx_ < 0 or nx_ >= nx:
                continue
            nflat = nz_ * (ny * nx) + ny_ * nx + nx_
            l = labels[nflat]
            if l > 0:
                if root < 0:
                    root = l
                else:
                    # union-find: merge root and l, keep the smaller
                    ra = root
                    while parent[ra] != ra:
                        parent[ra] = parent[parent[ra]]
                        ra = parent[ra]
                    rb = l
                    while parent[rb] != rb:
                        parent[rb] = parent[parent[rb]]
                        rb = parent[rb]
                    if ra != rb:
                        if ra > rb:
                            ra, rb = rb, ra
                        parent[rb] = ra
                        root = ra
        if root < 0:
            parent[next_label] = next_label
            root = next_label
            next_label += 1
        labels[flat] = root

    # --- resolve final labels ---
    # Map each component root to a compact id, then check face presence
    ncomp = next_label - 1
    if ncomp == 0:
        return np.zeros((nz, ny, nx), dtype=np.bool_)

    rootmap = np.zeros(next_label, dtype=np.int64)
    nfinal = 0
    for lid in range(1, next_label):
        # find root of lid
        r = lid
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        if r == lid:
            nfinal += 1
            rootmap[lid] = nfinal

    # relabel
    final_labels = np.empty(size, dtype=np.int32)
    for flat in range(size):
        l = labels[flat]
        if l > 0:
            r = l
            while parent[r] != r:
                parent[r] = parent[parent[r]]
                r = parent[r]
            final_labels[flat] = rootmap[r]
        else:
            final_labels[flat] = 0

    # --- check which components touch both opposite faces ---
    touch0 = np.zeros(nfinal + 1, dtype=np.bool_)
    touch1 = np.zeros(nfinal + 1, dtype=np.bool_)

    if face_axis == 0:
        for y in range(ny):
            for x in range(nx):
                l0 = final_labels[0 * (ny * nx) + y * nx + x]
                l1 = final_labels[(nz - 1) * (ny * nx) + y * nx + x]
                if l0 > 0:
                    touch0[l0] = True
                if l1 > 0:
                    touch1[l1] = True
    elif face_axis == 1:
        for z in range(nz):
            for x in range(nx):
                l0 = final_labels[z * (ny * nx) + 0 * nx + x]
                l1 = final_labels[z * (ny * nx) + (ny - 1) * nx + x]
                if l0 > 0:
                    touch0[l0] = True
                if l1 > 0:
                    touch1[l1] = True
    else:
        for z in range(nz):
            for y in range(ny):
                l0 = final_labels[z * (ny * nx) + y * nx + 0]
                l1 = final_labels[z * (ny * nx) + y * nx + (nx - 1)]
                if l0 > 0:
                    touch0[l0] = True
                if l1 > 0:
                    touch1[l1] = True

    # percolating = components touching both faces
    percolating = np.zeros(nfinal + 1, dtype=np.bool_)
    for c in range(1, nfinal + 1):
        if touch0[c] and touch1[c]:
            percolating[c] = True

    # build output mask
    out = np.zeros((nz, ny, nx), dtype=np.bool_)
    for flat in range(size):
        l = final_labels[flat]
        if l > 0 and percolating[l]:
            out.flat[flat] = True
    return out


def extract_percolating_pixels(im, face="x", connectivity="cityblock"):
    """Extract percolating pores from a 3-D binary image (Numba).

    A pore percolates along an axis when it is connected (using the
    given connectivity) to **both** opposite faces of the volume along
    that axis.  All non-percolating pores are closed (set to 1).

    Parameters
    ----------
    im : np.ndarray
        3-D binary image where 0 = pore (porosity) and 1 = solid.
        The input is never modified.
    face : str, optional
        Axis along which to check percolation: ``'x'``, ``'y'``, or
        ``'z'`` (default ``'x'``).
    connectivity : str, optional
        ``'cityblock'`` (6-connectivity, default) or ``'chessboard'``
        (26-connectivity).

    Returns
    -------
    np.ndarray
        Boolean array of the same shape as ``im`` (same convention as
        the input): ``False`` where the pore percolates (connected to
        both opposite faces, kept as porosity 0), ``True`` elsewhere
        (solid, or non-percolating pore that has been closed).

    Raises
    ------
    ValueError
        If ``face`` is not one of ``'x'``, ``'y'``, ``'z'``, if
        ``connectivity`` is not ``'cityblock'`` or ``'chessboard'``,
        or if ``im`` does not have 3 dimensions.

    Notes
    -----
    The core operation is a Numba-compiled single-pass connected-component
    labeling with union-find (``_percolate_3d``), followed by a check of
    which component roots appear on both opposite faces.  This is
    equivalent to the classical two-pass ``binary_fill_holes`` approach
    but avoids the padding step and the Python overhead of
    ``scipy.ndimage``.
    """
    if face not in ("x", "y", "z"):
        raise ValueError(f"face must be 'x', 'y', or 'z' (got {face!r})")
    if connectivity not in ("cityblock", "chessboard"):
        raise ValueError(
            f"connectivity must be 'cityblock' or 'chessboard' (got {connectivity!r})"
        )

    im = np.asanyarray(im)
    if im.ndim != 3:
        raise ValueError(f"Input must be 3-D (got {im.ndim} dimension(s))")

    face_axis = {"x": 0, "y": 1, "z": 2}[face]
    nz, ny, nx = im.shape

    # Compute past-neighbor offsets (negative flat C-order offset)
    # for the single-pass union-find labeling.
    if connectivity == "cityblock":
        all_offs = [
            (-1, 0, 0), (1, 0, 0),
            (0, -1, 0), (0, 1, 0),
            (0, 0, -1), (0, 0, 1),
        ]
    else:
        all_offs = [
            (dz, dy, dx)
            for dz in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if not (dz == 0 and dy == 0 and dx == 0)
        ]

    # Keep only the past neighbors (negative flat offset in C order)
    past = [
        (dz, dy, dx) for dz, dy, dx in all_offs
        if dz * ny * nx + dy * nx + dx < 0
    ]
    offsets = np.array(past, dtype=np.int32)
    n_off = offsets.shape[0]

    pore = im == 0
    percolating_mask = _percolate_3d(pore, face_axis, n_off, offsets)

    # Match the input convention: porosity = False (0), solid = True (1).
    return ~percolating_mask


def extract_percolating_pixels_cupy(im, face="x", connectivity="cityblock"):
    """Extract percolating pores from a 3-D binary image (CuPy, GPU).

    GPU version of `extract_percolating_pixels`.  A pore percolates along
    an axis when it is connected (using the given connectivity) to **both**
    opposite faces of the volume along that axis.  All non-percolating
    pores are closed (set to 1).

    The algorithm is the classical two-pass `binary_fill_holes` method
    (the original implementation), executed entirely on the GPU via
    `cupyx.scipy.ndimage`:

    1. Pad the volume with solid (1) and seed the first face as pore (0);
       `binary_fill_holes` then closes every pore not connected to that
       face.
    2. Close the first face and seed the opposite face, then run
       `binary_fill_holes` again; the pores that survive both passes are
       exactly those connected to **both** opposite faces.

    This is equivalent to the single-pass union-find connected-component
    labeling used by the CPU/Numba `extract_percolating_pixels`
    (`_percolate_3d`); for binary inputs the results are identical.

    Parameters
    ----------
    im : np.ndarray or cupy.ndarray
        3-D binary image where 0 = pore (porosity) and 1 = solid.
        A NumPy array is copied to the GPU; a CuPy array is used in place.
        The input is never modified.
    face : str, optional
        Axis along which to check percolation: ``'x'``, ``'y'``, or
        ``'z'`` (default ``'x'``).
    connectivity : str, optional
        ``'cityblock'`` (6-connectivity, default) or ``'chessboard'``
        (26-connectivity).

    Returns
    -------
    cupy.ndarray
        Boolean array of the same shape as ``im`` (same convention as
        the input): ``False`` where the pore percolates (connected to
        both opposite faces, kept as porosity 0), ``True`` elsewhere
        (solid, or non-percolating pore that has been closed).

    Raises
    ------
    ValueError
        If ``face`` is not one of ``'x'``, ``'y'``, ``'z'``, if
        ``connectivity`` is not ``'cityblock'`` or ``'chessboard'``,
        or if ``im`` does not have 3 dimensions.
    ImportError
        If cupy is not installed (`pip install pymiam[gpu]`).
    """
    if face not in ("x", "y", "z"):
        raise ValueError(f"face must be 'x', 'y', or 'z' (got {face!r})")
    if connectivity not in ("cityblock", "chessboard"):
        raise ValueError(
            f"connectivity must be 'cityblock' or 'chessboard' (got {connectivity!r})"
        )

    cp, _, _ = _import_cupy()
    from cupyx.scipy.ndimage import binary_fill_holes, generate_binary_structure

    im = cp.asanyarray(im)
    if im.ndim != 3:
        raise ValueError(f"Input must be 3-D (got {im.ndim} dimension(s))")

    structure = generate_binary_structure(
        im.ndim, 1 if connectivity == "cityblock" else im.ndim
    )

    # Pad with solid (1) so that only pores explicitly seeded on a face
    # can survive the hole-filling passes.
    temp = cp.pad(im, pad_width=1, mode="constant", constant_values=1)

    # Pass 1: keep only the pores connected to the first face.
    if face == "x":
        temp[0, :, :] = 0
    elif face == "y":
        temp[:, 0, :] = 0
    else:
        temp[:, :, 0] = 0
    temp = binary_fill_holes(temp, structure=structure)

    # Pass 2: among those, keep only the pores also connected to the
    # opposite face.
    if face == "x":
        temp[0, :, :] = 1
        temp[-1, :, :] = 0
    elif face == "y":
        temp[:, 0, :] = 1
        temp[:, -1, :] = 0
    else:
        temp[:, :, 0] = 1
        temp[:, :, -1] = 0
    temp = binary_fill_holes(temp, structure=structure)

    # Unpad.  `binary_fill_holes` already returns bool, so the result
    # keeps the input convention: False (0) = pore kept, True (1) = solid.
    return temp[1:-1, 1:-1, 1:-1]


def pslices(array, direction):
    """Compute frcation of non zero voxel in slices in given direction (either 0,1 or 2)"""

    ax = [0, 1, 2]
    ax.remove(direction)
    surf = np.prod([array.shape[i] for i in ax])

    return array.sum(tuple(ax)) / surf
