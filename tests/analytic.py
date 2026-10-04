# -*- coding: utf-8 -*-
"""Synthetic volumes whose answer is known exactly.

Nothing here depends on the goldens: these fixtures validate the *physics* of
the algorithm, and they keep doing so independently of the Python-2 archive.

Every generator returns a **binary ``uint8``** volume (background ``0``, object
``1``) already surrounded by ``pad`` background voxels, because:

* the reference driver did ``image[1:-1,1:-1,1:-1] = input_image`` on a
  zero volume, so ``limit = 2 * max(img.shape)`` depends on that padding;
* the ray marching reads the image without bounds checks in the original C++,
  so an object that touches the array edge reads uninitialised memory.

Measured behaviour of the three fixtures (port ``local_orientation_field``,
``n_dir=2``, ``rank=2``, 33^3 volumes padded to 35^3) -- see
``test_analytic.py`` for the assertions that encode these numbers:

==========================  =====================  =====================
fixture                     object voxels          key measurement
==========================  =====================  =====================
``sphere(33, r=11)``        5575                   lambda3/lambda1 = 1.045
``cylinder_z(33, r=6)``     3277                   lambda3/lambda1 = 2.268,
                                                    |v2 . z| = 0.99997
``fibre(33, (1,1,1), r=7)`` 4505                   |v2 . (1,1,1)/sqrt3|
                                                    = 0.999997
==========================  =====================  =====================
"""

from __future__ import division

import numpy as np

__all__ = ["pad_image", "sphere", "cylinder_z", "fibre", "two_fibres",
           "isolated_voxel", "empty_volume", "OBLIQUE_AXIS", "OBLIQUE_AXIS_OTHER"]

#: the oblique axis used by the tests, and a second, clearly different one
OBLIQUE_AXIS = (1.0, 1.0, 1.0)
OBLIQUE_AXIS_OTHER = (1.0, 2.0, 0.5)


def pad_image(img, pad=1):
    """Surround ``img`` with ``pad`` background voxels."""
    img = np.asarray(img)
    if pad <= 0:
        return np.ascontiguousarray(img.astype(np.uint8))
    out = np.zeros(tuple(int(s) + 2 * pad for s in img.shape), dtype=np.uint8)
    out[pad:-pad, pad:-pad, pad:-pad] = img
    return out


def _grid(n):
    return np.mgrid[:n, :n, :n].astype(np.float64)


def sphere(n=33, radius=11.0, pad=1):
    """A full ball.  Rotationally symmetric => the half-chord cloud is
    isotropic => the orientation tensor is (almost) a multiple of the identity.

    Measured: lambda3/lambda1 = 1.045, i.e. no preferred direction.
    """
    c = (n - 1) / 2.0
    g = _grid(n)
    d = np.sqrt((g[0] - c) ** 2 + (g[1] - c) ** 2 + (g[2] - c) ** 2)
    return pad_image((d <= radius).astype(np.uint8), pad)


def cylinder_z(n=33, radius=6.0, half_length=14.0, pad=1):
    """A cylinder with its axis along **Z**, much longer than it is wide.

    This is *the* fixture that pins the rank semantics: the half-chord cloud is
    elongated along Z, so Z must carry the **largest** eigenvalue, and
    ``rank=2`` (largest) must come out along Z.

    Measured: lambda = [18.66, 19.92, 42.32], |v2 . z| = 0.99997.
    """
    c = (n - 1) / 2.0
    g = _grid(n)
    inside = ((g[0] - c) ** 2 + (g[1] - c) ** 2 <= radius ** 2) & \
             (np.abs(g[2] - c) <= half_length)
    return pad_image(inside.astype(np.uint8), pad)


def fibre(n=33, axis=OBLIQUE_AXIS, radius=7.0, half_length=15.0, pad=1):
    """A straight fibre of known unit ``axis``.

    Measured with ``axis=(1,1,1)``: |v2 . (1,1,1)/sqrt(3)| = 0.999997.
    """
    a = np.asarray(axis, dtype=np.float64)
    nrm = np.linalg.norm(a)
    if nrm == 0:
        raise ValueError("axis must be non null")
    a = a / nrm
    c = (n - 1) / 2.0
    g = _grid(n).reshape(3, -1).T - c
    t = g @ a
    perp = g - t[:, None] * a[None, :]
    inside = (np.linalg.norm(perp, axis=1) <= radius) & (np.abs(t) <= half_length)
    return pad_image(inside.reshape(n, n, n).astype(np.uint8), pad)


def two_fibres(n=41, radius=4.0, half_length=17.0, axes=((1.0, 1.0, 1.0),
                                                          (1.0, -1.0, 1.0)),
               pad=1):
    """Two crossing fibres.  Each fibre's own voxels must still come out along
    its own axis, which is what makes this fixture sensitive to a rank swap."""
    vol = np.zeros((n, n, n), dtype=np.uint8)
    for ax in axes:
        vol |= fibre(n=n, axis=ax, radius=radius, half_length=half_length, pad=0)
    return pad_image(vol, pad)


def isolated_voxel(n=17, index=(8, 8, 8), pad=2):
    """A single voxel of ``img > 0`` surrounded by background.

    Degenerate case: every ray leaves immediately, so the orientation tensor is
    exactly zero and *any* direction is a valid answer.  The field must not
    raise and must not leak values outside that voxel.
    """
    out = np.zeros((n, n, n), dtype=np.uint8)
    out[index] = 1
    return pad_image(out, pad)


def empty_volume(n=17, pad=1):
    """No object at all: ``img == 0`` everywhere."""
    return pad_image(np.zeros((n, n, n), dtype=np.uint8), pad)