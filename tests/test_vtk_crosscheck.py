# -*- coding: utf-8 -*-
"""Independent cross-check of ``tests/vtk_reader.py`` against ``vtk`` 9.7.1.

Why this file exists
--------------------
``tests/vtk_reader.py`` encodes three conventions that are **not** written
anywhere in the reference pipeline, because the Python-2 code that produced
the goldens called ``pymtools.io.numpy_to_vtk`` / ``numpy_vector_field_to_vtk``,
and those wrappers are gone:

1. the payload is **big endian** (legacy VTK binary always is);
2. the payload is in **Fortran order** of the original numpy array;
3. ``VECTORS`` on ``POINT_DATA`` is **interleaved per point**, not
   component-major.

Getting (2) or (3) wrong does not raise: it returns a scrambled volume that
still *looks* like a porous medium, and a whole regression suite can be green
while comparing noise.  ``vtk`` shares **no code** with ``vtk_reader.py`` and
implements the format from its own specification, so agreement between the two
is a genuine, independent certificate.

If ``vtk`` is not importable the tests skip (``pytest.importorskip``) -- the
suite must never *depend* on an optional package, and must never depend on
``pymiam.io``, which is being rewritten concurrently.
"""

import os

import numpy as np
import pytest

import vtk_reader as VR

pytestmark = [pytest.mark.regression]

GOLDEN_SHAPE = (100, 100, 100)

FILES = [
    "FILLED-PM5S-Etat0-100x100x100.vtk",
    "SCALAR-R2-FILLED-PM5S-Etat0-100x100x100.vtk",
    "SCALAR-R2-SMOOTHED-FILLED-PM5S-Etat0-100x100x100.vtk",
    "VEC-R2-FILLED-PM5S-Etat0-100x100x100.vtk",
    "VEC-R2-SMOOTHED-FILLED-PM5S-Etat0-100x100x100.vtk",
]


def _vtk_read(path):
    """Return ``(kind, array)`` using vtk only, in ``(nx, ny, nz)`` order.

    ``vtkStructuredPointsReader`` exposes the payload through
    ``GetPointData().GetScalars()`` / ``GetVectors()``.  vtk hands the scalars
    back as ``(npoints,)`` in the file's own point order (Fortran order of the
    original array), so a plain ``reshape(dims, order='F')`` recovers
    ``(nx, ny, nz)``.  Vectors come back as ``(npoints, 3)``, one row per
    point, which is precisely the "interleaved" convention.
    """
    vtk = pytest.importorskip("vtk")
    from vtk.util import numpy_support as ns

    reader = vtk.vtkStructuredPointsReader()
    reader.SetFileName(str(path))
    reader.Update()
    img = reader.GetOutput()
    dims = img.GetDimensions()
    pd = img.GetPointData()

    scalars = pd.GetScalars()
    if scalars is not None:
        arr = ns.vtk_to_numpy(scalars)
        return "scalars", arr.reshape(dims, order="F")

    vectors = pd.GetVectors()
    if vectors is not None:
        arr = ns.vtk_to_numpy(vectors)                 # (npoints, 3) -- interleaved
        assert arr.shape == (dims[0] * dims[1] * dims[2], 3), (
            "vtk rend VECTORS en (npoints, 3) -- entrelace par point ; "
            "recu %r" % (arr.shape,)
        )
        return "vectors", arr.reshape(dims + (3,), order="F")

    raise AssertionError("ni SCALARS ni VECTORS dans %s" % path)


@pytest.mark.parametrize("name", FILES)
def test_vtk_agrees_with_our_reader_on_every_golden(data_dir, name):
    """Exact equality, not allclose: both readers claim to be exact."""
    path = os.path.join(data_dir, name)
    kind, ref = _vtk_read(path)
    h = VR.read_vtk_header(path)

    expected_kind = {"color_scalars": "scalars"}.get(h.kind, h.kind)
    assert kind == expected_kind, (
        "%s : vtk lit %r, notre lecteur %r" % (name, kind, h.kind))

    mine = VR.read_vtk(path, dtype=None)
    if kind == "vectors":
        # our reader returns (3, nx, ny, nz); vtk gives (nx, ny, nz, 3)
        mine = np.moveaxis(mine, 0, -1)
        ref = ref.astype(mine.dtype.newbyteorder("="), copy=False)
    else:
        ref = ref.astype(mine.dtype.newbyteorder("="), copy=False)

    assert mine.shape == ref.shape, (
        "%s : formes differentes, notre lecteur %r, vtk %r"
        % (name, mine.shape, ref.shape))
    assert np.array_equal(mine, ref), (
        "%s : notre lecteur et vtk different sur %d/%d valeurs -- c'est soit "
        "l'endianness, soit l'ordre Fortran, soit l'entrelacement des VECTORS"
        % (name, int((mine != ref).sum()), mine.size))


def test_vtk_and_our_reader_agree_on_the_physical_facts(data_dir):
    """The numbers the whole regression suite rests on, certified by vtk."""
    _, img_v = _vtk_read(os.path.join(data_dir, FILES[0]))
    img_m = VR.read_vtk(os.path.join(data_dir, FILES[0]), dtype=np.uint8)
    assert img_m.shape == GOLDEN_SHAPE == img_v.shape
    assert set(np.unique(img_m).tolist()) == {0, 1}
    assert int((img_m > 0).sum()) == 78722 == int((img_v > 0).sum())

    # VECTORS: vtk's (npoints, 3) is the ground truth for the interleaving.
    _, vec = _vtk_read(os.path.join(data_dir, "VEC-R2-FILLED-PM5S-Etat0-100x100x100.vtk"))
    norms = np.linalg.norm(vec, axis=-1)
    obj = img_m > 0
    assert np.all(norms[~obj] == 0.0)
    # EXACTLY ONE object voxel carries no vector in the golden: (0, 17, 64),
    # on the i = 0 face of the volume.  It is not masked out silently -- it is
    # asserted, because a drift in that number is a real regression.
    nz = norms > 0
    assert int(obj.sum()) == 78722
    assert int(nz.sum()) == 78721
    void = np.argwhere(obj & ~nz)
    assert void.tolist() == [[0, 17, 64]], (
        "le voxel sans valeur a bouge : %r" % (void.tolist(),))
    assert float(np.abs(norms[nz] - 1.0).max()) < 1e-6, (
        "vtk dit que les VECTORS non nuls ne sont pas unitaires : le golden "
        "serait mal lu par *les deux* lecteurs")