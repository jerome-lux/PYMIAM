# -*- coding: utf-8 -*-
"""A deterministic, dependency-free reference implementation of
``local_orientation_field``.

Why a *second* implementation?
------------------------------
The point of this module is to be an **oracle that exists before the port**.
``pymiam``'s ``local_orientations.py`` is still Python-2-only (it does not even
parse under Python 3: ``print`` statements), so there is currently nothing to
run.  This module re-implements the algorithm in pure NumPy, following the
original *C++ (weave) inner loops* literally, and it is validated against the
five Python-2 goldens in ``tests/data`` by ``test_reference_impl.py``.

It therefore serves three purposes:

1. it proves the goldens are readable and the ordering assumptions are right;
2. it gives the port a second opinion on small analytic volumes, so a
   discrepancy points at the port, not at the oracle;
3. it is the only thing that can actually be *executed* while the suite must
   stay green.

Fidelity notes (the non-obvious parts)
--------------------------------------
The original was three nested loops in C++ inside ``scipy.weave.inline``.
Everything below is faithful to it, **including its quirks**:

* ``p``, ``temp``, ``d`` and ``stepsize`` are ``std::valarray<float>``: the
  whole ray march runs in **float32**, with ``p`` accumulated step by step in
  float32.  Marching in float64 changes the ``int(p[i])`` voxel lookup, so this
  is not cosmetic.
* ``int(p[i])`` truncates towards zero and the lookup is *unchecked* in C++.
  We clip to the array bounds; the reference driver leaves one background
  voxel around the object, so this never changes a value.
* ``std::valarray<int> dist(2)`` in ``compute_half_chords``: the two half-chord
  distances are **truncated to integers**, so the half-chords are quantised to
  half-integers.  That quantisation is a big part of why the field is
  reproducible at all.
* ``compute_segment_length`` declares ``dist`` as **float32** instead, so that
  one is *not* truncated.  Two different quantisations in the same file.
* ``nstep = round(std::abs(d).max())`` uses C's ``round`` (half away from
  zero) followed by an implicit conversion to ``int``.
* the ``bc`` / boundary flag is dead code (all of its uses are commented out),
  so it is not reproduced; it cannot change the result.
* ``half_chords[len(vectors):] = -half_chords[:len(vectors)]``: the tensor is
  built over ``{+v, -v}``, which makes it invariant to the sign of the
  eigenvectors.

The two Python-2 *implementations* of the smoothing step are **not**
equivalent; both are provided (see ``smooth_mode``):

``'weighted'``
    ``python27/local-directions/directional_analysis.py`` -- the script that
    actually produced the goldens.  The neighbourhood vectors are multiplied by
    the scalar field before averaging, and the result is written **out of
    place**, which makes it deterministic.

``'unweighted'``
    ``pymiam/TODOconvert_from27_to_3/local_orientations.py``.  Plain average of
    the 26-neighbourhood, written back **in place**, hence visit-order
    dependent and therefore not reproducible under ``multiprocessing``.  We
    apply it out of place here, which is the deterministic reading of it.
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
    """Faithful copy of the original ``angle_projection``."""
    if i >= n:
        return np.tan((i - n) * np.pi / float(4 * n))
    return -np.tan((n - i) * np.pi / float(4 * n))


def py2_round(value, ndigits=0):
    """``round()`` with Python-2 / C semantics (half away from zero).

    Python 3's :func:`round` rounds halves to even, which is a genuine
    behavioural difference.  ``test_py2_to_py3.py`` proves that
    ``directions_endpoints`` never actually lands on a half for the ``n``
    values that matter, so this helper exists only to make that assumption
    testable instead of implicit.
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
    ``(3, 3)``, exactly like the original: column ``k`` of ``eigenvectors``
    belongs to ``eigenvalues[k]``.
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
    limit   : ``2 * max(img.shape)``, as in the original.
    truncate : bool
        ``True`` reproduces ``compute_half_chords``, whose ``dist`` buffer is
        ``std::valarray<int>`` and therefore truncates.  ``False`` reproduces
        ``compute_segment_length``, whose buffer is float32.  The two differ,
        and getting it wrong is worth a whole voxel of half-chord.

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
    """Zero-pad by ``pad`` voxels on every side, as the reference driver did."""
    if pad <= 0:
        return np.ascontiguousarray(img)
    out = np.zeros(tuple(int(s) + 2 * pad for s in img.shape), dtype=img.dtype)
    out[pad:-pad, pad:-pad, pad:-pad] = img
    return out


def altendorf_radius(half_pos, vectors, direction, avg=1):
    """The 'average radius' of Altendorf et al., verbatim from the original.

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
    # The original does `while dist == 0: midpoint += 1` with no bound: when
    # every half-chord is 0 the index walks off the end and numpy raises
    # IndexError.  Same failure, surfaced with an explanation.
    guard = 0
    while dist == 0:
        midpoint += 1
        guard += 1
        if midpoint + avg > len(r) or guard > 4 * len(r):
            raise IndexError(
                "'average' radius stayed 0 after %d increments: all half-chords "
                "of this voxel are zero, so the original `while d == 0` loop "
                "walks past the end of the sorted list (IndexError / hang)."
                % guard
            )
        dist = float(r[midpoint - avg : midpoint + avg].mean())
    return dist


def _smooth_step(img, x, y, z, scalars, vectors, coords, limit, smoothsize,
                 radius_mode, weighted):
    """Deterministic (out of place) smoothing over the ``(2*size+1)^3`` window."""
    obj = img != 0
    stack = np.stack([x, y, z])
    if weighted:
        stack = stack * scalars  # what directional_analysis.py does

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
        elif radius_mode in ("length", "maxlength", "minlength"):
            p, q = segment_length(img, unit[:, m], coords[m : m + 1], limit)
            if radius_mode == "length":
                dist[m] = (p[0] + q[0]) / 2.0
            elif radius_mode == "maxlength":
                dist[m] = max(p[0], q[0])
            else:
                dist[m] = min(p[0], q[0])
        else:
            dist[m] = scalars[m]
    return unit, dist


def local_orientation_field(
    img,
    coords=None,
    rank=2,
    radius="length",
    n_dir=2,
    smooth=False,
    smoothsize=1,
    smooth_radius_mode="no",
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
    pad : int
        Zero-pad the image before computing (the reference driver used 1).
    smooth_mode : {'weighted', 'unweighted'}
        Which of the two non-equivalent Python-2 smoothing implementations to
        emulate.  See the module docstring.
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

    limit = float(2 * max(img.shape))
    vectors = directions_endpoints(n_dir)

    half = half_chords_at(img, coords, vectors, limit)  # (B, 2R, 3)
    eigval = np.empty((coords.shape[0], 3), dtype=np.float64)
    eigvec = np.empty((coords.shape[0], 3, 3), dtype=np.float64)
    for m in range(coords.shape[0]):
        eigval[m], eigvec[m] = orientation_tensor(half[m])
    vec = eigvec[:, :, int(rank)].astype(np.float64)

    if radius == "max":
        p, q = segment_length(img, eigvec[:, :, 1], coords, limit)
        d = (p + q) / 2.0
    elif radius == "min":
        p, q = segment_length(img, eigvec[:, :, 0], coords, limit)
        d = (p + q) / 2.0
    elif radius == "length":
        p, q = segment_length(img, eigvec[:, :, 2], coords, limit)
        d = (p + q) / 2.0
    elif radius == "eigenval":
        d = eigval[:, int(rank)].astype(np.float64)
    elif radius == "anisotropy":
        d = (eigval[:, 2] - eigval[:, 1]) / (eigval[:, 2] + eigval[:, 1])
    elif radius == "average":
        r = vectors.shape[0]
        d = np.array(
            [altendorf_radius(half[m, :r], vectors, vec[m])
             for m in range(coords.shape[0])],
            dtype=np.float64,
        )
    else:
        raise ValueError("unknown radius mode %r" % (radius,))

    def scatter(field):
        out = np.zeros(img.shape, dtype=np.float64)
        out[coords[:, 0], coords[:, 1], coords[:, 2]] = field
        return out

    x, y, z = scatter(vec[:, 0]), scatter(vec[:, 1]), scatter(vec[:, 2])
    scalars = scatter(d)

    if smooth:
        mode = "no" if smooth_radius_mode == "no" else smooth_radius_mode
        unit, dist = _smooth_step(
            img, x, y, z, scalars, vectors, coords, limit, smoothsize, mode,
            weighted=(smooth_mode == "weighted"),
        )
        cx, cy, cz = scatter(unit[0]), scatter(unit[1]), scatter(unit[2])
        x, y, z, scalars = cx, cy, cz, scatter(dist)

    if return_eigen:
        return x, y, z, scalars, (eigval, eigvec)
    return x, y, z, scalars