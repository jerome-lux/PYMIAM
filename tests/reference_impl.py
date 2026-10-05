# -*- coding: utf-8 -*-
"""A deterministic, dependency-free reference implementation of
``local_orientation_field``, ``anisotropy_field`` and ``eigen_orientation_field``.

Why a *second* implementation?
------------------------------
The goldens in ``tests/data`` are the only numerical truth that exists, and the
code that produced them cannot be re-run.  This module re-implements the
algorithm in pure NumPy so that a small analytic volume can be computed by a
completely independent code path.

It therefore serves three purposes:

1. it proves the goldens are readable and the ordering assumptions are right;
2. it gives the production module a second opinion on small analytic volumes,
   so a discrepancy points at the production module, not at the oracle;
3. it runs with numpy alone -- no numba, no compiler.

Numerical fidelity notes (the non-obvious parts)
-----------------------------------------------
The arithmetic below reproduces the one that produced the goldens, **including
its quirks**:

* ``p``, ``temp``, ``d`` and ``stepsize`` are single precision: the whole ray
  march runs in **float32**, with ``p`` accumulated step by step in float32.
  Marching in float64 changes the ``int(p[i])`` voxel lookup, so this is not
  cosmetic.
* ``int(p[i])`` truncates towards zero.  The lookup is clipped to the array
  bounds; the goldens were produced with one background voxel around the
  object, so the clipping never changes a value.
* the two half-chord distances are **truncated to integers**, so the half-chords
  are quantised to half-integers.  That quantisation is a big part of why the
  field is reproducible at all.
* :func:`segment_length` does *not* truncate (its buffer is a single-precision
  float).  Two different quantisations in the same file.
* the step count ``nstep`` rounds the largest scaled direction component to the
  nearest integer, halves away from zero.
* a read outside the image counts as background, so a truncated half-chord never
  reads uninitialised memory.
* ``half_chords[len(vectors):] = -half_chords[:len(vectors)]``: the tensor is
  built over ``{+v, -v}``, which makes it invariant to the sign of the
  eigenvectors.

The two smoothing neighbourhoods are **not** equivalent; both are available
through ``smooth_mode``:

``'weighted'``
    the neighbourhood vectors are multiplied by the scalar field before
    averaging.  This is the variant that produced the goldens.

``'unweighted'``
    plain average of the 26-neighbourhood.

Both are applied **out of place** here: an in-place pass is visit-order
dependent and therefore not reproducible.
"""

from __future__ import division

import numpy as np

__all__ = [
    "angle_projection",
    "directions_endpoints",
    "orientation_tensor",
    "half_chords_at",
    "segment_length",
    "local_orientation_field",
    "anisotropy_field",
    "eigen_orientation_field",
    "pad_image",
    "py2_round",
    "NUMBER_OF_DIRECTIONS_FORMULA",
]


def number_of_directions(n):
    """``[(2n+1)^3 - (2n-1)^3] / 2`` -- the documented count of ray directions."""
    return ((2 * n + 1) ** 3 - (2 * n - 1) ** 3) // 2


NUMBER_OF_DIRECTIONS_FORMULA = number_of_directions


# --------------------------------------------------------------------------
# direction discretisation
# --------------------------------------------------------------------------


def angle_projection(i, n):
    """Angular projection of the index i onto [-1, 1] for a cut into 2n+1 points."""
    if i >= n:
        return np.tan((i - n) * np.pi / float(4 * n))
    return -np.tan((n - i) * np.pi / float(4 * n))


def py2_round(value, ndigits=0):
    """``round()`` with C semantics: halves away from zero.

    :func:`round` rounds halves to even, which is a genuinely different
    function.  The direction discretisation rounds to 2 decimals, so the two can
    only disagree on an exact ``*.005``; this helper exists to make that
    assumption testable instead of implicit.
    """
    factor = 10.0 ** ndigits
    scaled = float(value) * factor
    rounded = np.floor(scaled + 0.5) if scaled >= 0 else np.ceil(scaled - 0.5)
    return rounded / factor


def directions_endpoints(n):
    """The ray directions used by the algorithm: n=1 -> 13, n=2 -> 49."""
    endpoints = []
    for i in range(0, 2 * n + 1):
        for j in range(0, 2 * n + 1):
            xi = round(angle_projection(i, n), 2)
            xj = round(angle_projection(j, n), 2)

            # face z = +1
            endpoints.append((xi, xj, 1.0))
            # half of the contour of the face z = 0
            if i == 2 * n:
                endpoints.append((xi, xj, 0.0))
            if j == 2 * n and 0 < i < 2 * n:
                endpoints.append((xi, xj, 0.0))
            # faces x = +-1 and y = +-1
            if n < j < 2 * n:
                endpoints.append((1.0, xi, xj))
                endpoints.append((-1.0, xi, xj))
                if 0 < i < 2 * n:
                    endpoints.append((xi, 1.0, xj))
                    endpoints.append((xi, -1.0, xj))

    out = np.empty((len(endpoints), 3), dtype=np.float64)
    for k, e in enumerate(endpoints):
        e = np.asarray(e, dtype=np.float64)
        out[k] = e / np.sqrt(np.dot(e, e))
    return out


# --------------------------------------------------------------------------
# orientation tensor
# --------------------------------------------------------------------------


def orientation_tensor(data):
    """``(1/N) sum_i v_i (x) v_i`` and its sorted eigen decomposition.

    Returns ``(eigenvalues_increasing, eigenvectors)`` with shape ``(3,)`` and
    ``(3, 3)``: column ``k`` of ``eigenvectors`` belongs to ``eigenvalues[k]``.
    """
    data = np.asarray(data, dtype=np.float64)
    i11 = (data[:, 0] ** 2).sum()
    i22 = (data[:, 1] ** 2).sum()
    i33 = (data[:, 2] ** 2).sum()
    i12 = (data[:, 0] * data[:, 1]).sum()
    i13 = (data[:, 0] * data[:, 2]).sum()
    i23 = (data[:, 1] * data[:, 2]).sum()
    m = np.array([[i11, i12, i13], [i12, i22, i23], [i13, i23, i33]]) / float(
        data.shape[0]
    )
    eigenval, eigenvec = np.linalg.eig(m)
    idx = eigenval.argsort()
    return eigenval[idx], eigenvec[:, idx]


# --------------------------------------------------------------------------
# ray casting
# --------------------------------------------------------------------------


def _c_round(x):
    """C's ``round()`` -- half away from zero."""
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5))


def _sum3(t):
    """``(a0 + a1) + a2`` in float32, i.e. C's left-to-right accumulation."""
    return ((t[:, 0] + t[:, 1]) + t[:, 2]).astype(np.float32)


def _inside(img, p):
    """``img(int(p[0]), int(p[1]), int(p[2])) >= 1``, one boolean per ray."""
    idx = np.trunc(p).astype(np.int64)
    np.clip(idx, 0, np.array(img.shape, dtype=np.int64) - 1, out=idx)
    return img[idx[:, 0], idx[:, 1], idx[:, 2]] >= 1


def _march(img, origins, rays, limit, truncate=True):
    """March a flat list of ``(origin, direction)`` rays.

    Parameters
    ----------
    origins : (M, 3) float array of voxel coordinates.
    rays    : (M, 3) float array, one direction per origin, marched in its own
              direction.  To obtain both halves of a set of directions, pass the
              ``+v / -v`` pairs directly.
    limit   : ``2 * max(img.shape)``, as the kernel uses.
    truncate : bool
        ``True`` reproduces ``compute_half_chords``, whose ``dist`` buffer is an
        integer one and therefore truncates.  ``False`` reproduces
        ``compute_segment_length``, whose buffer is single precision.  The two
        differ, and getting it wrong is worth a whole voxel of half-chord.

    Returns
    -------
    (M,) float64 -- distance travelled before leaving the object.
    """
    origins = np.asarray(origins, dtype=np.float64)
    rays = np.asarray(rays, dtype=np.float64)
    if origins.shape != rays.shape:
        raise ValueError(
            "origins %r and rays %r must have the same shape"
            % (origins.shape, rays.shape)
        )

    d32 = (rays.astype(np.float32) * np.float32(limit)).astype(np.float32)
    nstep = _c_round(np.abs(d32).max(axis=1).astype(np.float64)).astype(np.int64)
    stepsize = (d32 / nstep[:, None].astype(np.float32)).astype(np.float32)

    origin32 = origins.astype(np.float32)
    p = origin32.copy()
    temp = p.copy()

    active = np.ones(p.shape[0], dtype=bool)
    dist = np.zeros(p.shape[0], dtype=np.float64)
    for _ in range(int(nstep.max()) if nstep.size else 0):
        if not active.any():
            break
        p[active] = (p[active] + stepsize[active]).astype(np.float32)
        ins = _inside(img, p)
        exited = active & ~ins
        if exited.any():
            eo = temp[exited]
            ep = p[exited]
            org = origin32[exited]
            l1 = _sum3((eo - org) * (eo - org))
            l2 = _sum3((ep - eo) * (ep - eo))
            val = np.sqrt(l1) + np.sqrt(l2) / np.float32(2.0)
            dist[exited] = _c_round(val) if truncate else val
        active &= ins
        temp[active] = p[active]

    # ran out of steps while still inside the object
    if active.any():
        eo = temp[active]
        org = origin32[active]
        val = np.sqrt(_sum3((eo - org) * (eo - org)))
        dist[active] = _c_round(val) if truncate else val

    return dist


def _ray_set(vectors):
    """Rows ordered ``[+v_0, -v_0, +v_1, -v_1, ...]`` -> (2R, 3)."""
    n = vectors.shape[0]
    out = np.empty((2 * n, 3), dtype=np.float64)
    out[0::2] = vectors
    out[1::2] = -vectors
    return out


def half_chords_at(img, coords, vectors, limit):
    """Half-chord vectors for a batch of voxels -> ``(B, 2R, 3)`` float64.

    Faithful to ``compute_half_chords`` plus the
    ``half_chords[R:] = -half_chords[:R]`` fix-up, integer truncation included.
    """
    coords = np.atleast_2d(np.asarray(coords, dtype=np.float64))
    nb = coords.shape[0]
    rays = _ray_set(vectors)  # (2R, 3)
    dist = _march(
        img,
        np.repeat(coords, rays.shape[0], axis=0),
        np.tile(rays, (nb, 1)),
        limit,
    ).reshape(nb, rays.shape[0])

    total = dist[:, 0::2] + dist[:, 1::2]  # (B, R), integer valued
    r = vectors.shape[0]
    out = np.empty((nb, 2 * r, 3), dtype=np.float64)
    out[:, :r, :] = vectors[None, :, :] * (total / 2.0)[:, :, None]
    out[:, r:, :] = -out[:, :r, :]
    return out


def segment_length(img, vector, coords, limit=0.0):
    """Directed distances along ``vector`` through each coordinate.

    ``vector`` is either a single ``(3,)`` direction applied to every voxel or a
    ``(B, 3)`` array with one direction per voxel.  Faithful to
    ``compute_segment_length``: its ``dist`` buffer is float32, so unlike
    :func:`half_chords_at` there is *no* integer truncation.
    """
    if not limit:
        limit = float(max(img.shape))
    coords = np.atleast_2d(np.asarray(coords, dtype=np.float64))
    vec = np.asarray(vector, dtype=np.float64)
    if vec.ndim == 1:
        vec = np.repeat(vec.reshape(1, 3), coords.shape[0], axis=0)
    if vec.shape != coords.shape:
        raise ValueError(
            "vector %r and coords %r are not compatible" % (vec.shape, coords.shape)
        )
    dist = _march(
        img,
        np.concatenate([coords, coords]),
        np.concatenate([vec, -vec]),
        limit,
        truncate=False,
    )
    return dist[: coords.shape[0]], dist[coords.shape[0] :]


# --------------------------------------------------------------------------
# field
# --------------------------------------------------------------------------


def pad_image(img, pad=1):
    """Zero-pad by ``pad`` voxels on every side, as the golden run did."""
    if pad <= 0:
        return np.ascontiguousarray(img)
    out = np.zeros(tuple(int(s) + 2 * pad for s in img.shape), dtype=img.dtype)
    out[pad:-pad, pad:-pad, pad:-pad] = img
    return out


def altendorf_radius(half_pos, vectors, direction, avg=1):
    """The Altendorf et al. mean radius.

    ``half_pos`` are the half-chords of the ``+v`` rays only (``R x 3``),
    ``vectors`` the unit directions (``R x 3``), ``direction`` the principal
    direction (unit).
    """
    lengths = np.linalg.norm(np.asarray(half_pos, dtype=np.float64), axis=1)
    cos = np.minimum(np.abs(np.asarray(vectors, dtype=np.float64).dot(direction)), 1.0)
    r = np.sort(lengths * np.abs(np.sin(np.arccos(cos))))
    if avg is None:
        avg = len(r) // 4
    midpoint = len(r) // 2
    dist = float(r[midpoint - avg : midpoint + avg].mean())
    # The `while dist == 0: midpoint += 1` slide has no bound: when every
    # half-chord is 0 the index walks off the end of the sorted list.  The bound
    # below raises the same failure with an explanation instead of hanging or
    # silently reading an empty slice.
    guard = 0
    while dist == 0:
        midpoint += 1
        guard += 1
        if midpoint + avg > len(r) or guard > 4 * len(r):
            raise IndexError(
                "'average' radius stayed 0 after %d increments: all half-chords "
                "of this voxel are zero, so the `while d == 0` slide walks past "
                "the end of the sorted list (IndexError / hang)." % guard
            )
        dist = float(r[midpoint - avg : midpoint + avg].mean())
    return dist


def _smooth_step(img, x, y, z, scalars, vectors, coords, limit, smoothsize,
                 radius_mode, weighted):
    """Deterministic (out of place) smoothing over the ``(2*size+1)^3`` window.

    ``radius_mode`` is the *internal* name of the geometric scalar:
    ``"radius"`` (the Altendorf mean radius) or ``"length"`` (the mean
    half-distance).  It is not the public ``mode`` vocabulary.
    """
    obj = img != 0
    stack = np.stack([x, y, z])
    if weighted:
        stack = stack * scalars  # the weighted variant: each neighbour carries
                                  # the scalar field as a weight

    n = stack.shape[1:]
    r = int(smoothsize)
    acc = np.zeros((3, coords.shape[0]), dtype=np.float64)
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            for dk in range(-r, r + 1):
                i = coords[:, 0] + di
                j = coords[:, 1] + dj
                k = coords[:, 2] + dk
                inside = (
                    (i >= 0) & (i < n[0])
                    & (j >= 0) & (j < n[1])
                    & (k >= 0) & (k < n[2])
                )
                if not inside.any():
                    continue
                ic = np.clip(i, 0, n[0] - 1)
                jc = np.clip(j, 0, n[1] - 1)
                kc = np.clip(k, 0, n[2] - 1)
                sel = inside & obj[ic, jc, kc]
                if not sel.any():
                    continue
                v = stack[:, ic[sel], jc[sel], kc[sel]]
                cur = acc[:, sel]
                cur_norm = np.linalg.norm(cur, axis=0)
                aligned = (v * cur).sum(axis=0) >= 0
                flip = np.where((cur_norm > 0) & (~aligned), -1.0, 1.0)
                acc[:, sel] = cur + v * flip

    norms = np.linalg.norm(acc, axis=0)
    unit = np.zeros_like(acc)
    good = norms > 0
    unit[:, good] = acc[:, good] / norms[good]

    dist = np.zeros(coords.shape[0], dtype=np.float64)
    for m in range(coords.shape[0]):
        if not good[m]:
            continue
        if radius_mode == "radius":
            hc = half_chords_at(img, coords[m : m + 1], vectors, limit)[0]
            dist[m] = altendorf_radius(hc[: vectors.shape[0]], vectors, unit[:, m])
        elif radius_mode == "length":
            p, q = segment_length(img, unit[:, m], coords[m : m + 1], limit)
            dist[m] = (p[0] + q[0]) / 2.0
        else:
            raise ValueError("unknown radius_mode %r" % (radius_mode,))
    return unit, dist


def _setup(img, coords, n_dir, pad=0):
    """Common prologue: validate ``img``, build ``coords``, derive the march data.

    Returns ``(img, coords, vectors, limit)`` with ``limit = 2*max(img.shape)``,
    exactly the value the kernel uses.
    """
    img = np.ascontiguousarray(img)
    if pad:
        img = pad_image(img, pad)
    if img.ndim != 3:
        raise ValueError("img must be a 3-D array, got shape %r" % (img.shape,))

    if coords is None:
        coords = np.argwhere(img > 0)
    coords = np.atleast_2d(np.asarray(coords))
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coords must have shape (N, 3), got %r" % (coords.shape,))

    return img, coords, directions_endpoints(n_dir), float(2 * max(img.shape))


def _eigensystem(img, coords, vectors, limit):
    """Orientation tensor of every voxel -> ``(eigval (N, 3), eigvec (N, 3, 3))``.

    ``eigvec[m][:, k]`` is the unit eigenvector of ``eigval[m, k]``; the
    eigenvalues are increasing.  The sign of a column is arbitrary.
    """
    half = half_chords_at(img, coords, vectors, limit)  # (B, 2R, 3)
    eigval = np.empty((coords.shape[0], 3), dtype=np.float64)
    eigvec = np.empty((coords.shape[0], 3, 3), dtype=np.float64)
    for m in range(coords.shape[0]):
        eigval[m], eigvec[m] = orientation_tensor(half[m])
    return eigval, eigvec


def local_orientation_field(
    img,
    coords=None,
    rank=2,
    mode="length",
    n_dir=2,
    smooth=False,
    smoothsize=1,
    smooth_mode="weighted",
    pad=0,
    return_eigen=False,
):
    """Deterministic reference implementation of the whole field.

    The signature mirrors the frozen contract of
    ``pymiam.local_orientations.local_orientation_field`` plus:

    coords : (N, 3) int array or None
        Restrict the computation to these voxels.  The unsmoothed result for a
        voxel depends only on the image and on that voxel, so this is
        *exactly* equivalent to a full run -- which is what makes a fast golden
        subset possible.
    mode : {'length', 'average'}
        The only two scalars.  Both are geometric and both respect ``rank``:
        they are measured along (or around) the rank-``rank`` eigenvector, so
        the coordinate field and the scalar cannot diverge.
    pad : int
        Zero-pad the image before computing (the golden run used 1).
    smooth_mode : {'weighted', 'unweighted'}
        Which of the two neighbourhood averages to emulate.  See the module
        docstring.
    """
    img, coords, vectors, limit = _setup(img, coords, n_dir, pad)

    eigval, eigvec = _eigensystem(img, coords, vectors, limit)
    vec = eigvec[:, :, int(rank)].astype(np.float64)

    if mode == "length":
        p, q = segment_length(img, vec, coords, limit)
        d = (p + q) / 2.0
    elif mode == "average":
        r = vectors.shape[0]
        half = half_chords_at(img, coords, vectors, limit)
        d = np.array(
            [altendorf_radius(half[m, :r], vectors, vec[m])
             for m in range(coords.shape[0])],
            dtype=np.float64,
        )
    else:
        raise ValueError(
            "unknown mode %r (expected 'length' or 'average')" % (mode,))

    def scatter(field):
        out = np.zeros(img.shape, dtype=np.float64)
        out[coords[:, 0], coords[:, 1], coords[:, 2]] = field
        return out

    x, y, z = scatter(vec[:, 0]), scatter(vec[:, 1]), scatter(vec[:, 2])
    scalars = scatter(d)

    if smooth:
        radius_mode = "radius" if mode == "average" else "length"
        unit, dist = _smooth_step(
            img, x, y, z, scalars, vectors, coords, limit, smoothsize, radius_mode,
            weighted=(smooth_mode == "weighted"),
        )
        cx, cy, cz = scatter(unit[0]), scatter(unit[1]), scatter(unit[2])
        x, y, z, scalars = cx, cy, cz, scatter(dist)

    if return_eigen:
        return x, y, z, scalars, (eigval, eigvec)
    return x, y, z, scalars


def anisotropy_field(img, list_of_coords=None, n_dir=2, pad=0):
    """Anisotropy map ``(lambda_max - lambda_mid) / (lambda_max + lambda_mid)``.

    Same march -> tensor -> diagonalisation as
    :func:`local_orientation_field`, with ``limit = 2 * max(img.shape)``, but
    the tensor itself is the output: no ``rank``, no smoothing, no second march.
    ``lambda_mid <= lambda_max`` are the two largest eigenvalues.

    Returns a float64 array of ``img.shape``, zero outside ``list_of_coords``.
    A voxel whose endpoint cloud is empty has three null eigenvalues and
    therefore a NaN here.
    """
    img, coords, vectors, limit = _setup(img, list_of_coords, n_dir, pad)
    eigval, _ = _eigensystem(img, coords, vectors, limit)

    out = np.zeros(img.shape, dtype=np.float64)
    out[coords[:, 0], coords[:, 1], coords[:, 2]] = \
        (eigval[:, 2] - eigval[:, 1]) / (eigval[:, 2] + eigval[:, 1])
    return out


def eigen_orientation_field(img, list_of_coords=None, n_dir=2, pad=0):
    """The three eigenvalues and the three eigenvectors per voxel.

    Returns ``(eigenvalues, eigenvectors)`` of shape ``(3,) + img.shape`` and
    ``(3, 3) + img.shape``, both float64 and zero outside ``list_of_coords``.
    ``eigenvalues[k]`` is increasing at every voxel and
    ``eigenvectors[k, :, i, j, m]`` is the unit eigenvector of
    ``eigenvalues[k, i, j, m]``.  The sign of an eigenvector is arbitrary: only
    the axis it spans is meaningful.
    """
    img, coords, vectors, limit = _setup(img, list_of_coords, n_dir, pad)
    eigval, eigvec = _eigensystem(img, coords, vectors, limit)

    values = np.zeros((3,) + img.shape, dtype=np.float64)
    vectors_out = np.zeros((3, 3) + img.shape, dtype=np.float64)
    ci, cj, ck = coords[:, 0], coords[:, 1], coords[:, 2]
    for k in range(3):
        values[k, ci, cj, ck] = eigval[:, k]
        for c in range(3):
            vectors_out[k, c, ci, cj, ck] = eigvec[:, c, k]
    return values, vectors_out