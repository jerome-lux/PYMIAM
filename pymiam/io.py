# -*- coding: utf-8 -*-
"""Unified vtk / hdf5 / npy read / write.

Replaces the 2015 file, half of whose writers were **dead**:

* ``vtk_to_png`` did ``import scipy.misc`` -- removed from scipy as of
  1.12 (absent from scipy 1.17). The import was unused anyway: only
  ``vtk`` and ``PIL`` were used. The module is therefore not imported
  at all anymore; the function was rewritten on ``PIL`` alone.
* ``load_raw`` documented ``np.sctypeDict``, removed in numpy 2; the
  function body already used ``np.dtype``, which stays valid. Only the
  docstring was wrong.
* ``numpy_to_vtk`` and ``numpy_vector_field_to_vtk`` were written with
  ``tvtk``, which is not installed, has no Windows wheels and is no
  longer maintained. They are rewritten on ``vtk`` +
  ``vtk.util.numpy_support`` and return ``vtk.vtkImageData`` objects
  where they used to return ``tvtk.StructuredPoints`` objects.
* ``load_hdf5`` / ``load_ma_from_hdf5`` left the ``h5py.File`` open
  (descriptor leak) and ``load_hdf5`` returned "the first dataset in
  key order", which is silently wrong as soon as a file contains two.
  See ``_h5_dataset_name``.

The main API is ``read_image`` / ``write_image`` / ``read_scalar_field`` /
``read_vector_field`` / ``write_vector_field``, dispatching on the
extension, plus ``read_raw`` for headerless binary files (explicit
dtype, shape and byte order). The historical functions are kept as
thin wrappers: see the "backward compatibility" section of
``docs/API.md``.

The ordering trap
-----------------
VTK stores **x-fastest** (``p = i + nx*j + nx*ny*k``), numpy stores
**z-fastest**. The canonical conversion, used everywhere in this module,
is:

    read   ->  vtk_to_numpy(arr).reshape(dims[2], dims[1], dims[0]).transpose()
    write  ->  arr.transpose().ravel()

A wrong order raises nothing: you get a transposed volume, i.e. an image
that is **plausible but wrong**. The round-trip test
``write(read(f)) -> read == read(f)`` is therefore mandatory, not optional.

Vector field convention
-----------------------
A vector field is **always** stored as ``(3, nx, ny, nz)``:

* hdf5: a single dataset of shape ``(3, nx, ny, nz)``;
* npy: a single array of shape ``(3, nx, ny, nz)``;
* vtk: a single ``VECTORS``, i.e. interleaved
  ``(x0, y0, z0, x1, y1, z1, ...)``, which
  ``vtk.util.numpy_support`` exposes as an ``(npoints, 3)`` array.

A scalar is always ``(nx, ny, nz)`` (hdf5 / npy) or a ``SCALARS``
(vtk). ``read_vector_field`` **invents nothing**: on hdf5/npy it
requires a 4D array whose first axis is 3, on vtk it requires a
3-component ``VECTORS`` array; anything else raises a ``ValueError``
naming the function to use.

Sidecar file
------------
A result file without the parameters that produced it is not
interpretable. ``write_run_metadata`` / ``read_run_metadata`` /
``verify_run_metadata`` write, read and re-check a companion JSON whose
base name is the output **without extension**:

    SCALAR-R2-toto.vtk  ->  SCALAR-R2-toto.json
    champ.h5            ->  champ.json

The content is frozen by ``METADATA_SCHEMA = "pymiam.run/1"``: execution
environment, fingerprint of the input image **after padding**, and call
parameters. See the "sidecar" section further down in this file and
`docs/API.md`.
"""

import datetime
import hashlib
import json
import os
import platform
import struct
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Dispatch by extension
# ---------------------------------------------------------------------------

#: Extensions accepted by ``read_image`` / ``write_image`` & co.
SUPPORTED_EXTENSIONS = (".vtk", ".vti", ".h5", ".hdf5", ".npy")

_EXT_VTK = ".vtk"        # structured points legacy binary
_EXT_VTI = ".vti"        # XML ImageData
_EXT_NPY = ".npy"
_EXT_HDF5 = (".h5", ".hdf5")

#: numpy ``dtype`` -> VTK type. Deliberately **closed**:
#: ``numpy_support.get_vtk_array_type`` silently maps ``complex128``
#: onto ``VTK_DOUBLE`` (and ``bool`` / ``float16`` raise a
#: ``TypeError`` with no usable message). We therefore refuse
#: explicitly whatever VTK cannot represent, rather than writing
#: double the complexity.
_VTK_ARRAY_TYPES = {
    np.dtype(np.uint8): 3,     # VTK_UNSIGNED_CHAR
    np.dtype(np.int8): 15,     # VTK_CHAR
    np.dtype(np.int16): 4,     # VTK_SHORT
    np.dtype(np.uint16): 5,    # VTK_UNSIGNED_SHORT
    np.dtype(np.int32): 8,     # VTK_INT
    np.dtype(np.uint32): 9,    # VTK_UNSIGNED_INT
    np.dtype(np.float32): 10,  # VTK_FLOAT
    np.dtype(np.float64): 11,  # VTK_DOUBLE
}

def _resolve_dtype(arr, dtype):
    """Cast `arr` if `dtype` is requested. `None` = touch nothing."""
    if dtype is None:
        return arr
    dtype = np.dtype(dtype)
    if arr.dtype == dtype:
        return arr
    return arr.astype(dtype)


def _extension(path):
    """Lowercase extension, or ``ValueError`` listing what is accepted."""
    ext = os.path.splitext(os.fspath(path))[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "unrecognized file extension: {0!r} (file {1!r}). "
            "Accepted extensions: {2}".format(
                ext, os.fspath(path), ", ".join(SUPPORTED_EXTENSIONS))
        )
    return ext


def _is_hdf5(path):
    """True if the path ends with an hdf5 extension."""
    return os.path.splitext(os.fspath(path))[1].lower() in _EXT_HDF5


# ---------------------------------------------------------------------------
# Eigenvectors -- the two canonical primitives
# ---------------------------------------------------------------------------

def _vtk_scalar_to_numpy(vtki):
    """``SCALARS`` of a vtkImageData -> ``(nx, ny, nz)`` ndarray, transposed view.

    Applies the canonical conversion (see the module docstring).
    """
    import vtk.util.numpy_support as VN

    array = vtki.GetPointData().GetScalars()
    if array is None:
        raise ValueError(
            "file contains no SCALARS/COLOR_SCALARS array: "
            "is it a vector field? use read_vector_field()"
        )
    if array.GetNumberOfComponents() != 1:
        raise ValueError(
            "SCALARS with {0} components: this is not a scalar field. "
            "Use read_vector_field().".format(array.GetNumberOfComponents())
        )

    dims = tuple(int(d) for d in vtki.GetDimensions())
    flat = VN.vtk_to_numpy(array)
    npoints = dims[0] * dims[1] * dims[2]
    if flat.size != npoints:
        raise ValueError(
            "file declares DIMENSIONS {0} ({1} points) but contains "
            "{2} values".format(dims, npoints, flat.size)
        )
    return flat.reshape(dims[2], dims[1], dims[0]).transpose()


def _vtk_vectors_to_numpy(vtki):
    """``VECTORS`` of a vtkImageData -> ``(x, y, z)`` triplet of 3D ndarrays.

    vtk returns an **interleaved** ``(npoints, 3)`` array: row ``p``
    is the vector of point ``p``, this is **not** component-major.
    Slicing columns then applying the canonical conversion to each
    column gives the correct result; treating the array as
    ``(3, npoints)`` gives a transposed volume (and a mean |v| of
    0.13 instead of 1.0 on the goldens).
    """
    import vtk.util.numpy_support as VN

    array = vtki.GetPointData().GetVectors()
    if array is None:
        raise ValueError(
            "file contains no VECTORS array: is it a scalar "
            "field? use read_scalar_field()"
        )
    if array.GetNumberOfComponents() != 3:
        raise ValueError(
            "VECTORS with {0} components (3 expected)".format(
                array.GetNumberOfComponents())
        )

    dims = tuple(int(d) for d in vtki.GetDimensions())
    npoints = dims[0] * dims[1] * dims[2]
    table = VN.vtk_to_numpy(array)          # (npoints, 3), interleaved
    if table.ndim != 2 or table.shape != (npoints, 3):
        raise ValueError(
            "VECTORS: shape {0} unexpected for DIMENSIONS {1}".format(
                table.shape, dims)
        )

    out = []
    for comp in range(3):
        # `table[:, comp]` is a strided view, but with a stride
        # matching exactly p = i + nx*j + nx*ny*k: the 3D reshape
        # stays a view.
        out.append(table[:, comp].reshape(dims[2], dims[1], dims[0]).transpose())
    return out[0], out[1], out[2]


# ---------------------------------------------------------------------------
# Ecriture vtk
# ---------------------------------------------------------------------------

def _vtk_format(path, xml=True):
    """`'.vtk'` or `'.vti'` for a file name.

    The extension takes precedence over the `xml` flag, as in py2.
    If the extension is neither ``.vtk`` nor ``.vti`` but is valid
    for another format, writing vtk into it is refused; if it is
    absent, `xml` decides.
    """
    ext = os.path.splitext(os.fspath(path))[1].lower()
    if ext == _EXT_VTK:
        return _EXT_VTK
    if ext == _EXT_VTI:
        return _EXT_VTI
    if ext in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "numpy_to_vtk can only write vtk; {0!r} is an "
            "hdf5/npy format. Use write_image() or write_vector_field().".format(ext)
        )
    return _EXT_VTI if xml else _EXT_VTK


def _vtk_array_type(dtype):
    dtype = np.dtype(dtype)
    try:
        return _VTK_ARRAY_TYPES[dtype]
    except KeyError:
        raise ValueError(
            "VTK cannot represent dtype {0}. Accepted types: {1}. "
            "Convert explicitly (e.g. .astype(np.float32)).".format(
                dtype,
                ", ".join(sorted(str(d) for d in _VTK_ARRAY_TYPES)),
            )
        )


def _new_image_data(shape):
    import vtk

    if len(shape) == 2:
        shape = (shape[0], shape[1], 1)
    image = vtk.vtkImageData()
    image.SetDimensions(int(shape[0]), int(shape[1]), int(shape[2]))
    # pymiam reasons in unit voxels: the py2 SPACING/ORIGIN always
    # were (1,1,1)/(0,0,0) and were never read.
    image.SetSpacing(1.0, 1.0, 1.0)
    image.SetOrigin(0.0, 0.0, 0.0)
    return image


def _write_vtk(arr, path, fmt, vectors=False, name="scalars"):
    """Write `arr` (3D) or a triplet (x, y, z) to a vtk file."""
    import vtk
    import vtk.util.numpy_support as VN

    if fmt == _EXT_VTK:
        writer = vtk.vtkStructuredPointsWriter()
    elif fmt == _EXT_VTI:
        writer = vtk.vtkXMLImageDataWriter()
    else:  # pragma: no cover - _vtk_format only returns these two values
        raise ValueError("unknown vtk format: {0!r}".format(fmt))

    if vectors:
        x, y, z = arr
        stacked = np.stack([x, y, z], axis=0)       # (3, nx, ny, nz), C-order
        image = _new_image_data(x.shape)
        # `stacked.transpose()` is (nz, ny, nx, 3): the C-order ravel
        # gives x-fastest then component, exactly the VTK interleaving.
        flat = np.ascontiguousarray(stacked.transpose()).reshape(-1, 3)
        array = VN.numpy_to_vtk(flat, deep=1, array_type=_vtk_array_type(flat.dtype))
        array.SetName(name)
        image.GetPointData().SetVectors(array)
    else:
        if arr.ndim != 3:
            raise ValueError(
                "write_image only writes 3D scalars in vtk; "
                "shape received: {0}. Use write_vector_field() for "
                "a vector field.".format(arr.shape)
            )
        image = _new_image_data(arr.shape)
        # <- the canonical write conversion
        flat = np.ascontiguousarray(arr.transpose()).ravel()
        array = VN.numpy_to_vtk(flat, deep=1, array_type=_vtk_array_type(flat.dtype))
        array.SetName(name)
        image.GetPointData().SetScalars(array)

    writer.SetFileName(os.fspath(path))
    writer.SetInputData(image)
    if fmt == _EXT_VTK:
        writer.SetFileTypeToBinary()
    else:
        writer.SetDataModeToBinary()
    writer.Write()


# ---------------------------------------------------------------------------
# hdf5 / npy writing
# ---------------------------------------------------------------------------

def _write_h5(arr, path, dataset):
    import h5py

    with h5py.File(os.fspath(path), "w") as hf:
        hf.create_dataset(dataset, arr.shape, data=arr)


def _write_npy(arr, path):
    # `dataset` is meaningless for a .npy (single array per file):
    # it is ignored, which lets the caller pass the default name.
    np.save(os.fspath(path), np.ascontiguousarray(arr), allow_pickle=False)


# ---------------------------------------------------------------------------
# hdf5 dataset resolution
# ---------------------------------------------------------------------------

def _h5_dataset_name(hf, dataset):
    """Name of the dataset to read in an already-open ``h5py.File``.

    The py2 did ``list(f.keys())[0]``. That is fragile: the key order
    of an hdf5 file is **not** creation order, and a file with two
    datasets (e.g. those written by ``save_ma_as_hdf5``) silently
    returned the wrong one. Here ``dataset=None`` is only accepted if
    the file holds a single dataset; otherwise we raise, listing the
    names.
    """
    if dataset is not None:
        if dataset not in hf:
            raise ValueError(
                "dataset {0!r} absent from {1!r} ; datasets present: {2}".format(
                    dataset, hf.filename, ", ".join(sorted(hf.keys())) or "(none)"
                )
            )
        return dataset

    keys = sorted(hf.keys())
    if len(keys) == 1:
        return keys[0]
    if not keys:
        raise ValueError("{0!r} contains no dataset".format(hf.filename))
    raise ValueError(
        "{0!r} contains {1} datasets ({2}): the one to read must be "
        "named, e.g. dataset={3!r}".format(hf.filename, len(keys), ", ".join(keys),
                                           keys[0])
    )


def _read_h5_array(path, dataset):
    """ndarray read via hdf5 or npy, without interpretation.

    A ``.npy`` holds exactly one anonymous array: passing a dataset
    name is a call error, not a query.
    """
    if dataset is not None and not _is_hdf5(path):
        raise ValueError(
            "a {0} file contains exactly one anonymous array: "
            "`dataset` is meaningless. Use read_image({1!r}) "
            "directly.".format(_extension(path), os.fspath(path))
        )

    if _is_hdf5(path):
        import h5py

        with h5py.File(os.fspath(path), "r") as hf:
            name = _h5_dataset_name(hf, dataset)
            return np.asarray(hf[name][()])

    return np.load(os.fspath(path), allow_pickle=False)


def _is_h5py(path):
    return os.path.splitext(os.fspath(path))[1].lower() in _EXT_HDF5


# ---------------------------------------------------------------------------
# Shape checks
# ---------------------------------------------------------------------------

def _as_scalar_array(arr):
    """Validate a 2D/3D scalar and promote 2D -> (nx, ny, 1)."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    if arr.ndim != 3:
        raise ValueError(
            "a scalar field must be 2D or 3D, shape received: {0}".format(
                arr.shape)
        )
    return arr


def _as_vector_triplet(x, y, z):
    """Validate (x, y, z) and return a triplet of 3D ndarrays of equal shape."""
    comps = [np.asarray(c) for c in (x, y, z)]
    shapes = {c.shape for c in comps}
    if len(shapes) != 1:
        raise ValueError(
            "x, y and z must have the same shape; received: {0}".format(
                ", ".join(str(c.shape) for c in comps))
        )
    if comps[0].ndim == 2:
        comps = [c[:, :, np.newaxis] for c in comps]
    elif comps[0].ndim != 3:
        raise ValueError(
            "x, y and z must be 2D or 3D, shape received: {0}".format(
                comps[0].shape)
        )
    return comps


def _check_scalar_shape(arr, path):
    if arr.ndim == 4 and arr.shape[0] == 3:
        raise ValueError(
            "{0!r} contains an array of shape {1}: this is the vector "
            "convention (3, nx, ny, nz). Use read_vector_field().".format(
                os.fspath(path), arr.shape)
        )
    if arr.ndim not in (2, 3):
        raise ValueError(
            "read_scalar_field expects a 2D or 3D array in {0!r}, "
            "shape read: {1}".format(os.fspath(path), arr.shape)
        )
    return arr


def _check_vector_shape(arr, path):
    if arr.ndim != 4 or arr.shape[0] != 3:
        raise ValueError(
            "read_vector_field expects the (3, nx, ny, nz) convention; "
            "{0!r} contains an array of shape {1}. "
            "A scalar is read with read_scalar_field().".format(
                os.fspath(path), arr.shape)
        )
    return arr


# ---------------------------------------------------------------------------
# Main API
# ---------------------------------------------------------------------------

def read_image(path, dataset=None, dtype=None):
    """Read a volume and return a plain ndarray, without interpretation.

    Parameters
    ----------
    path : str or os.PathLike
        Supported extensions: ``.vtk``, ``.vti``, ``.h5``, ``.hdf5``,
        ``.npy``.
    dataset : str or None
        Name of the hdf5 dataset. ``None`` = "the file's only
        dataset"; if the file holds several, a ``ValueError`` lists
        them. No effect on ``.vtk``/``.vti``. Forbidden on ``.npy``
        (single anonymous array).
    dtype : numpy dtype or None
        ``None`` (default) = return the file's dtype. Otherwise a
        conversion, typically ``np.float32`` to save memory on a
        volumetric field. The goldens are already float32: the
        conversion is therefore lossless for them.

    Returns
    -------
    ndarray
        ``(nx, ny, nz)`` for a scalar, ``(3, nx, ny, nz)`` for a
        vector (convention of this module, see the module docstring).

    Raises
    ------
    ValueError
        Unknown extension, or absent / ambiguous dataset.

    Notes
    -----
    The vtk result is a **transposed view** (result of
    ``.transpose()``), hence not C-contiguous: that is the canonical
    conversion, with no copy. Use ``np.ascontiguousarray`` if a
    downstream computation requires it.
    """
    ext = _extension(path)

    if ext in (_EXT_VTK, _EXT_VTI):
        import vtk

        reader = (vtk.vtkStructuredPointsReader() if ext == _EXT_VTK
                  else vtk.vtkXMLImageDataReader())
        reader.SetFileName(os.fspath(path))
        reader.Update()
        image = reader.GetOutput()
        # A vtkImageData can carry SCALARS *and* VECTORS; the
        # historical API of this module always reads the SCALARS.
        return _resolve_dtype(_vtk_scalar_to_numpy(image), dtype)

    return _resolve_dtype(_read_h5_array(path, dataset), dtype)


def write_image(arr, path, dataset="data", dtype=None):
    """Write a volume.

    ``.vtk``/``.vti``: 3D scalar only (a `VECTORS` component goes
    through ``write_vector_field``). ``.h5``/``.hdf5``: one dataset
    of shape ``arr.shape``. ``.npy``: ``np.save`` -- `dataset` is
    then ignored, a .npy holding a single anonymous array.

    A 2D scalar is promoted to ``(nx, ny, 1)``, as the old
    ``save_image`` did.

    `dtype` : ``None`` (default) = write `arr`'s dtype. Otherwise a
    conversion before writing; that is the only place where a **lossy**
    conversion is possible, hence explicit and not automatic.
    """
    ext = _extension(path)
    arr = _resolve_dtype(np.asarray(arr), dtype)

    if arr.ndim == 4:
        if ext in (_EXT_VTK, _EXT_VTI):
            raise ValueError(
                "write_image only writes 3D scalars in vtk; shape "
                "received: {0}. Use write_vector_field() for a vector "
                "field (3, nx, ny, nz).".format(arr.shape)
            )
        # h5 / npy: the (3, nx, ny, nz) shape is this module's vector
        # convention and reads back with read_vector_field(). Accepted
        # as-is.

    if ext in (_EXT_VTK, _EXT_VTI):
        _write_vtk(_as_scalar_array(arr), path, ext, vectors=False,
                   name=dataset)
        return

    if _is_hdf5(path):
        _write_h5(np.asarray(arr), path, dataset)
        return

    _write_npy(arr, path)


def read_scalar_field(path, dataset=None, dtype=None):
    """Read a **scalar** field and explicitly refuse a vector field.

    Same read as ``read_image``, plus a shape check: on
    ``.h5``/``.npy``, an array of shape ``(3, nx, ny, nz)`` raises a
    ``ValueError`` naming ``read_vector_field``. Nothing is guessed.
    """
    arr = read_image(path, dataset, dtype)
    return _check_scalar_shape(arr, path)


def read_vector_field(path, dataset=None, dtype=None):
    """Read a **vector** field and return the ``(x, y, z)`` triplet.

    ``.vtk``/``.vti``: the ``VECTORS`` array (interleaved,
    ``(npoints, 3)``), split into three components then converted by
    the canonical rule. ``.h5``/``.hdf5``/``.npy``: a dataset/array
    of shape ``(3, nx, ny, nz)`` (the only convention of this module).
    Any other shape raises a ``ValueError`` naming
    ``read_scalar_field``: the function does not guess.

    The three returned ndarrays are **views** onto the read array.

    `dtype` : ``None`` (default) = the file's dtype. Otherwise the
    three components are returned in that dtype (a single copy of the
    interleaved array).
    """
    ext = _extension(path)

    if ext in (_EXT_VTK, _EXT_VTI):
        import vtk

        reader = (vtk.vtkStructuredPointsReader() if ext == _EXT_VTK
                  else vtk.vtkXMLImageDataReader())
        reader.SetFileName(os.fspath(path))
        reader.Update()
        out = _vtk_vectors_to_numpy(reader.GetOutput())
        if dtype is None:
            return out
        return tuple(_resolve_dtype(np.ascontiguousarray(c), dtype) for c in out)

    arr = _check_vector_shape(_resolve_dtype(_read_h5_array(path, dataset),
                                             dtype), path)
    return arr[0], arr[1], arr[2]


def write_vector_field(x, y, z, path, dataset="vectors", dtype=None):
    """Write a vector field given as three components.

    ``.vtk``/``.vti``: a single interleaved ``VECTORS`` array.
    ``.h5``/``.hdf5``: a single ``(3, nx, ny, nz)`` dataset.
    ``.npy``: a single ``(3, nx, ny, nz)`` array.

    `dataset` is the hdf5 dataset name and the VTK array name; it is
    ignored for ``.npy``. A 2D triplet is promoted to ``(nx, ny, 1)``.
    `dtype` : ``None`` (default) = the components' dtype; otherwise a
    conversion before writing (**lossy** conversion possible, hence
    explicit).
    """
    ext = _extension(path)
    comps = _as_vector_triplet(x, y, z)
    if dtype is not None:
        comps = [_resolve_dtype(c, dtype) for c in comps]

    if ext in (_EXT_VTK, _EXT_VTI):
        _write_vtk(comps, path, ext, vectors=True, name=dataset)
        return

    stacked = np.stack(comps, axis=0)
    if _is_hdf5(path):
        _write_h5(stacked, path, dataset)
        return

    _write_npy(stacked, path)


# ---------------------------------------------------------------------------
# Raw binary files -- no header: the user specifies everything
# ---------------------------------------------------------------------------

#: User-facing byte-order names -> numpy byte-order characters.
_BYTE_ORDERS = {
    "native": "=",
    "little": "<",
    "big": ">",
    "<": "<",
    ">": ">",
    "=": "=",
    "|": "|",
}


def read_raw(path, dtype, shape, endian="native"):
    """Read a headerless binary file as a numpy array.

    A raw file carries no metadata, so the user specifies
    **everything** about the content; the function invents
    nothing. The three specifications are mandatory in
    practice: a wrong guess does not fail silently on the
    values, it fails on the file size.

    Parameters
    ----------
    path : str or os.PathLike
        The raw file. Its size must be exactly
        ``prod(shape) * dtype.itemsize`` bytes.
    dtype : str or numpy dtype
        The voxel type: ``"uint8"``, ``"int16"``,
        ``"float32"``, ... A byte-order prefix in the string
        (``"<f4"``, ``">i2"``) is accepted and must agree
        with `endian`.
    shape : int or sequence of int
        The image dimensions, 1 to 4 axes (a bare ``int``
        means a 1-D image), in **numpy (C) order**: the last
        axis is the fastest varying one, as in every numpy
        array. For the VTK / ITK raw convention (x-fastest),
        use :func:`load_raw` or reshape the result.
    endian : {"native", "little", "big", "<", ">", "="}
        Byte order of the file. ``"native"`` (default) is the
        byte order of the machine. Irrelevant for 1-byte
        types (``uint8``, ...).

    Returns
    -------
    ndarray
        Array of the requested shape and **native** dtype: a
        file written in a non-native byte order is byteswapped
        on read, so ``arr.dtype`` is always the plain dtype
        (``uint16``, ...) with the correct values.

    Raises
    ------
    FileNotFoundError
        `path` does not exist (or is not a regular file).
    ValueError
        Unknown `endian`; a `dtype` whose byte order disagrees
        with `endian`; a `dtype` numpy does not know; a
        `shape` that is not 1-4 positive integers; or a file
        size that does not match ``prod(shape) * itemsize``.

    Examples
    --------
    >>> arr = read_raw("volume.raw", "uint8", (256, 256, 128))
    >>> arr = read_raw("swapped.raw", "int16", (640, 480),
    ...                 endian="big")
    >>> arr = read_raw("explicit.raw", ">i2", 1000)  # 1-D,
    ...                                              # order in the dtype
    """
    # -- byte order ------------------------------------------------
    # A byte-order prefix baked into a dtype *string* is the
    # strongest specification: it wins over the "native"
    # default, but must agree with an explicit `endian`.
    dtype_order = None
    if isinstance(dtype, str):
        spec = dtype.strip()
        if spec and spec[0] in "<>=":
            dtype_order = spec[0]
            dtype = spec[1:]

    try:
        order = _BYTE_ORDERS[str(endian).lower()]
    except KeyError:
        raise ValueError(
            "unknown endian: {0!r} (expected: one of {1})".format(
                endian, sorted(_BYTE_ORDERS))) from None

    if dtype_order is not None and order not in ("=", dtype_order):
        raise ValueError(
            "endian {0!r} disagrees with the byte order baked "
            "into dtype {1!r}".format(endian, dtype_order))

    # an explicit order in the dtype string beats the "native"
    # default; otherwise `endian` applies
    if dtype_order is not None and order == "=":
        order = dtype_order

    try:
        base = np.dtype(dtype)
    except TypeError as exc:
        raise ValueError(
            "unknown dtype: {0!r} ({1})".format(dtype, exc)) from None

    dtype_out = base if order == "=" else base.newbyteorder(order)

    # -- shape ------------------------------------------------------
    if isinstance(shape, (int, np.integer)):
        shape = (int(shape),)
    else:
        shape = tuple(shape)
    if not 1 <= len(shape) <= 4:
        raise ValueError(
            "shape must have 1 to 4 dimensions (got {0}: {1!r})".format(
                len(shape), shape))
    if not all(isinstance(n, (int, np.integer)) for n in shape):
        raise ValueError(
            "shape must be a sequence of integers (got {0!r})".format(
                shape))
    if any(n < 1 for n in shape):
        raise ValueError(
            "shape dimensions must be >= 1 (got {0!r})".format(shape))

    # -- the file ----------------------------------------------------
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "input file not found: {0}".format(path))

    size = 1
    for n in shape:
        size *= n
    nbytes = size * dtype_out.itemsize
    actual = os.path.getsize(path)
    if actual != nbytes:
        raise ValueError(
            "raw file size mismatch: {0} holds {1} bytes, "
            "shape {2} of {3} needs {4} bytes".format(
                path, actual, "x".join(str(n) for n in shape),
                dtype_out.str, nbytes))

    with open(path, "rb") as f:
        arr = np.fromfile(f, dtype=dtype_out, count=size)

    if dtype_out.byteorder not in ("=", "|"):
        # non-native file: byteswap to the native order (exact:
        # same values, no rounding), so the result always carries
        # a plain dtype
        arr = arr.astype(base)

    return arr.reshape(shape)


# ---------------------------------------------------------------------------
# Companion file -- schema "pymiam.run/1"
# ---------------------------------------------------------------------------
#
# Why this file exists
# --------------------------
# A volume of local directions, or an orientation field, says nothing
# about the configuration that produced it. Yet the configuration
# **changes the result**: `n_dir` changes the angular sampling, a
# border voxel changes what happens on voxels touching the border (and
# there always are some), the radius mode changes the scalar,
# `parallel` and the numba thread count appear in the execution
# context. A reference file without this information demands a **full
# sweep** to be interpreted; that is exactly the time this sidecar
# saves.
#
# Naming rule (a single one, no exception)
# -------------------------------------------
# The sidecar of an output file is the output path **without
# extension**, plus ``.json``:
#
#     SCALAR-R2-toto.vtk  ->  SCALAR-R2-toto.json
#     SCALAR-R2-toto.vti  ->  SCALAR-R2-toto.json
#     SCALAR-R2-toto.h5   ->  SCALAR-R2-toto.json
#
# So, for a `.h5` output holding several fields, the sidecar is all
# the more useful: the base name is **the file name itself**, and
# nothing in it distinguishes the vector field from the scalar field.
# It is the ``outputs`` block of the JSON that says which is which.
#
# What is written, and why
# ----------------------------
# * ``input.sha256``: fingerprint of the array as read **after** the
#   optional padding, i.e. the exact image sent to the kernel.
#   Without it, two different images -- typically the same image
#   stored in Fortran or in C order, or shifted by one voxel -- are
#   indistinguishable, and the resulting discrepancy is unexplained.
# * ``input.pad_before_compute``: number of background voxels added
#   before computing. This is not a presentation detail: with
#   `limit = 2 * max(img.shape)` in the kernel, the number of march
#   steps -- and therefore the half-chord -- depends directly on this
#   value. `1` is the value of the original driver.
# * ``input.shape`` is the shape **before** padding;
#   ``input.padded_shape`` that of the actually computed array. Both,
#   because that is precisely the confusion `pad_before_compute` is
#   meant to dispel.
# * ``input.file_sha256``: fingerprint of the **file bytes** as they
#   are on disk, before any normalization. It detects a change that
#   normalization would render invisible (passing 255 to 200 does not
#   change a thresholded image).
# * ``environment.numba_threads``: the thread count is part of the
#   execution context, just like the numba version.
# * ``parameters.list_of_coords``: `"auto"` if every object voxel was
#   processed, otherwise a **description** of the selection (count,
#   bounds, fingerprint). Never the list: 78,722 triplets in a JSON
#   are unreadable and add nothing to reproducibility.

#: Version of the companion JSON schema.
METADATA_SCHEMA = "pymiam.run/1"

_METADATA_EXT = ".json"

#: Binarization policies for an input image.
BINARY_POLICIES = ("auto", "already_binary", "threshold", "raw")


def metadata_path(output_path):
    """Path of the sidecar associated with an output file.

    Single rule: **the output path without extension**, plus ``.json``.
    Works for any extension, including an extension unknown to this
    module (``out.mhd`` -> ``out.json``): the rule bears on the base
    name, not the format.

    >>> metadata_path("SCALAR-R2-toto.vtk")
    'SCALAR-R2-toto.json'
    """
    return _sidecar_path(output_path)


def _sidecar_path(path):
    base = os.path.splitext(os.fspath(path))[0]
    return base + _METADATA_EXT


# --- fingerprints ------------------------------------------------------------

def sha256_file(path, chunk=1 << 20):
    """SHA256 of the **bytes** of a file, read in `chunk`-byte blocks.

    This is the fingerprint of the container, not of the image: it
    changes whenever the file changes, even when the logical content
    is identical (vtk header, data order, compression).
    """
    digest = hashlib.sha256()
    with open(os.fspath(path), "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def image_digest(arr):
    """Canonical SHA256 of an ndarray: **shape**, **dtype**, then C-order bytes.

    The function name is a deliberate trap: a file is not hashed,
    but the working array. Shape and dtype enter the fingerprint so
    that two arrays with the same bytes but different shapes (or
    transposed) do not share a fingerprint -- which is exactly this
    module's VTK ordering trap.

    Cost: one C-contiguous copy of the array if `arr` is not, plus
    the serialization of `arr.tobytes()` (i.e. one byte per voxel).
    At 512^3 in uint8 that is 134 MB -- the price of an honest
    fingerprint, avoidable by computing the SHA256 only once per
    write.
    """
    arr = np.ascontiguousarray(arr)
    digest = hashlib.sha256()
    digest.update("shape={0};dtype={1};".format(tuple(arr.shape),
                                                    arr.dtype.str).encode("utf-8"))
    digest.update(arr.tobytes())
    return digest.hexdigest()


def describe_environment():
    """``environment`` block: the execution context, measured, not declared.

    ``numba_threads`` is `numba.get_num_threads()`, i.e. the number
    of threads actually in use at write time. It is part of the
    execution context: with the original (non-reproducible)
    Gauss-Seidel smoothing it was the source of the problem; even
    reproducible, it documents how the run was done.

    No optional dependency is imported at module level: if `numba`
    is absent, ``null`` is written instead of raising.
    """
    numba_version = None
    numba_threads = None
    try:
        import numba

        numba_version = numba.__version__
        numba_threads = int(numba.get_num_threads())
    except Exception:  # pragma: no cover - depends on the environment
        pass

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba_version,
        "numba_threads": numba_threads,
        "platform": platform.platform(),
        "bitness": 8 * struct.calcsize("P"),
    }


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(
        timespec="seconds")


# --- input image normalization -------------------------------------

def resolve_binary_policy(img):
    """Choose the binarization policy for a read image.

    ``"already_binary"`` if the image holds only 0s and 1s, else
    ``"threshold"``. This is the only policy that works both on an
    already-binary image (sucking 0-1 out of 0-1 would give empty)
    and on a 0-255 image (letting it through would make `value < 1`
    false everywhere, hence a solid background).

    The test is `0 <= min and max <= 1` and not `max <= 1`: an
    entirely negative image must be thresholded, not reinterpreted as
    `uint8` (which would convert it to noise by overflow).
    """
    arr = np.asarray(img)
    if arr.size == 0:
        return "already_binary"
    if arr.min() >= 0 and arr.max() <= 1:
        return "already_binary"
    return "threshold"


def binarize(img, policy="auto"):
    """Make a `uint8` 0/1 image according to `policy`.

    ``"auto"``: delegate to :func:`resolve_binary_policy` -- take the
    image as-is if it is already binary, else threshold at ``> 127``.
    ``"already_binary"``: `astype(np.uint8)` without a test (the
    caller checked). ``"threshold"``: ``(img > 127)``, the original
    segmentation threshold. ``"raw"``: no transformation, just the
    `uint8` cast.
    """
    if policy not in BINARY_POLICIES:
        raise ValueError(
            "unknown binarization policy: {0!r} (expected: {1})".format(
                policy, list(BINARY_POLICIES))
        )
    arr = np.asarray(img)
    if policy == "auto":
        policy = resolve_binary_policy(arr)
        if policy == "already_binary":
            return binarize(arr, "already_binary")
    if policy == "threshold":
        return (arr > 127).astype(np.uint8)
    return arr.astype(np.uint8)


def pad_array(arr, pad=1, value=0):
    """Pad `arr` with `pad` voxels of `value` on the six faces.

    Byte-for-byte equivalent to the historical allocation
    ``np.zeros(shape + 2*pad)`` followed by
    ``out[pad:-pad, pad:-pad, pad:-pad] = arr`` -- hence exactly the
    same image that went to the kernel.
    """
    pad = int(pad)
    arr = np.ascontiguousarray(arr)
    if pad <= 0:
        return arr
    padded = np.pad(arr, pad, mode="constant", constant_values=int(value))
    return np.ascontiguousarray(padded)


def apply_box(arr, box):
    """Sub-volume `box = [i0, i1, j0, j1, k0, k1]` (exclusive bounds)."""
    if box is None:
        return np.asarray(arr)
    box = [int(v) for v in box]
    if len(box) != 6:
        raise ValueError(
            "box must hold 6 integers (i0, i1, j0, j1, k0, k1); "
            "received: {0!r}".format(box)
        )
    if arr.ndim != 3:
        raise ValueError(
            "--box / input.box only applies to a 3D image; the read "
            "image is {0}D".format(arr.ndim)
        )
    if any(box[i] >= box[i + 1] for i in (0, 2, 4)):
        raise ValueError(
            "box misordered: need i0 < i1, j0 < j1, k0 < k1; "
            "received: {0!r}".format(box)
        )
    return arr[box[0]:box[1], box[2]:box[3], box[4]:box[5]]


# --- voxel selection description ---------------------------------

def summarize_list_of_coords(list_of_coords):
    """Describe `list_of_coords` without ever dumping the triplets.

    ``None`` (or ``"auto"``) -> the string ``"auto"``, i.e. "every
    voxel of the object". Otherwise a compact dict:

        {"kind": "explicit", "count": 78722,
         "bbox": [[0, 99], [0, 99], [0, 99]], "sha256": "..."}

    ``count`` + ``bbox`` + a fingerprint of the coordinates suffice to
    replay and to compare two selections; 78,722 triplets would add
    nothing. An already-formed description (a dict with a ``kind``
    key) is accepted as-is, leaving the caller free to describe a
    selection that is not a list of triplets (mask, region, file...).
    """
    if list_of_coords is None:
        return "auto"
    if isinstance(list_of_coords, str):
        if list_of_coords != "auto":
            raise ValueError(
                "list_of_coords: only the string \"auto\" is accepted "
                "as a string (received: {0!r})".format(list_of_coords)
            )
        return "auto"
    if isinstance(list_of_coords, dict):
        kind = str(list_of_coords.get("kind", "")).lower()
        if kind not in ("auto", "explicit", "mask", "region", "file"):
            raise ValueError(
                "selection description: 'kind' must be auto / "
                "explicit / mask / region / file (received: {0!r})".format(kind)
            )
        return _jsonable(dict(list_of_coords))
    if not isinstance(list_of_coords, np.ndarray):
        list_of_coords = list(list_of_coords)
    coords = np.asarray(list_of_coords)
    if coords.size == 0:
        return {"kind": "explicit", "count": 0}
    coords = coords.reshape(-1, 3)
    return {
        "kind": "explicit",
        "count": int(coords.shape[0]),
        "bbox": [[int(coords[:, axis].min()), int(coords[:, axis].max())]
                 for axis in range(3)],
        "sha256": image_digest(np.ascontiguousarray(coords, dtype=np.int64)),
    }


# --- sidecar construction ------------------------------------------------

def describe_input(path=None, array=None, box=None, normalization="auto",
                   pad_before_compute=0, pad_value=0, dtype=np.uint8):
    """``input`` block: where the image comes from, and in which exact state.

    `array` is the image **as read from the file** (before
    binarization and before padding), 2D or 3D. If provided, the
    recurrence (box -> binarization -> cast -> padding) is replayed
    here, and `input.sha256` is the fingerprint of the resulting
    array: the one the kernel received.

    If `array` is absent, only `path` and `file_sha256` are known:
    `input.sha256` is then **absent** from the sidecar, and
    `verify_run_metadata` reports it as non-verifiable rather than
    lying.
    """
    info = {}
    if path is not None:
        info["path"] = os.fspath(path)
        try:
            info["file_sha256"] = sha256_file(path)
        except OSError as exc:
            info["file_sha256_error"] = str(exc)

    info["pad_before_compute"] = int(pad_before_compute)
    info["pad_value"] = int(pad_value)
    info["box"] = [int(v) for v in box] if box is not None else None

    if array is None:
        return info

    cropped = apply_box(np.asarray(array), box)
    if normalization not in BINARY_POLICIES:
        raise ValueError(
            "unknown normalization: {0!r} (expected: {1})".format(
                normalization, list(BINARY_POLICIES))
        )
    if normalization == "auto":
        normalization = resolve_binary_policy(cropped)
    binary = binarize(cropped, normalization).astype(dtype)

    info["normalization"] = normalization
    info["shape"] = [int(s) for s in binary.shape]
    info["dtype"] = np.dtype(dtype).name
    info["n_object_voxels"] = int(np.count_nonzero(binary))
    info["padded_shape"] = [int(s + 2 * int(pad_before_compute))
                            for s in binary.shape]
    info["sha256"] = image_digest(pad_array(binary, pad_before_compute,
                                            pad_value))
    return info


def build_run_metadata(parameters=None, input_path=None, input_array=None,
                       input_box=None, input_normalization="auto",
                       pad_before_compute=0, pad_value=0,
                       input_dtype=np.uint8, created_utc=None,
                       environment=None):
    """Assemble a complete sidecar, ready to be written.

    Fills what is measurable here -- `schema`, `created_utc`,
    `environment`, the `input` block -- and merely copies `parameters`,
    whose `list_of_coords` key is passed through the compactor
    :func:`summarize_list_of_coords`.

    `input_array` is the image as read (before binarization and before
    padding); without it, `input.sha256` cannot be known. See
    :func:`describe_input`.
    """
    meta = {
        "schema": METADATA_SCHEMA,
        "created_utc": created_utc if created_utc is not None else _utc_now(),
        "environment": (environment if environment is not None
                        else describe_environment()),
    }
    if parameters is not None:
        params = dict(parameters)
        if "list_of_coords" in params:
            params["list_of_coords"] = summarize_list_of_coords(
                params["list_of_coords"])
        meta["parameters"] = _jsonable(params)
    meta["input"] = describe_input(
        path=input_path, array=input_array, box=input_box,
        normalization=input_normalization, pad_before_compute=pad_before_compute,
        pad_value=pad_value, dtype=input_dtype)
    return meta


# --- read / write / verify --------------------------------------

def _jsonable(obj):
    """JSON-safe copy: numpy -> python, tuple -> list, Path -> str.

    The sidecar must survive a `json.dump` / `json.load` round trip
    without changing type: that is the condition for
    `read_run_metadata(f) == f` to hold. An `np.int64` or a `Path`
    in the metadata raises here a ``TypeError`` naming the faulty
    path, instead of producing a file nobody can read back.
    """
    if isinstance(obj, dict):
        return {str(key): _jsonable(val) for key, val in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(val) for val in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, os.PathLike):
        return os.fspath(obj)
    raise TypeError(
        "metadata not JSON-serializable: {0!r} ({1}). Use a "
        "scalar, a list or a dict of scalars.".format(obj, type(obj))
    )


def write_run_metadata(output_path, metadata):
    """Write the sidecar of `output_path` and return the written path.

    The file name is imposed by the single rule
    (``splitext(output_path)[0] + ".json"``): passing the output path
    rather than the JSON path avoids desynchronizing the two.

    Added if absent: `schema`, `created_utc`, `environment`.
    **Required**: the `input` and `parameters` blocks. The two
    secrets of this story (the fingerprint of the image after
    padding, and the number of padding voxels) are in `input`;
    accepting to omit them would make the sidecar decorative.
    `outputs` is optional: the caller writes the files and can
    therefore know their fingerprints.

    Writing is atomic (temporary file then replace): a process
    reading the sidecar while another writes it never sees a
    truncated JSON.
    """
    info = _jsonable(metadata)
    if not isinstance(info, dict):
        raise ValueError(
            "metadata must be a dict, received: {0}".format(type(metadata))
        )

    if "schema" in info and info["schema"] != METADATA_SCHEMA:
        raise ValueError(
            "schema {0!r} incompatible with this module ({1!r})".format(
                info["schema"], METADATA_SCHEMA)
        )
    info["schema"] = METADATA_SCHEMA
    info.setdefault("created_utc", _utc_now())
    info.setdefault("environment", describe_environment())

    missing = [key for key in ("input", "parameters") if key not in info]
    if missing:
        raise ValueError(
            "incomplete sidecar: missing block(s) {0}. Use "
            "build_run_metadata(parameters=..., input_array=...) to "
            "build them.".format(", ".join(missing))
        )

    path = _sidecar_path(output_path)
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)

    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(info, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)
    return path


def _load_json_object(path):
    with open(os.fspath(path), "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError(
            "{0!r} does not contain a JSON object but {1}".format(
                os.fspath(path), type(raw).__name__)
        )
    return raw


def read_run_metadata(metadata_path):
    """Read a sidecar and return its content as-is (dict).

    Accepts either the JSON path or **the path of an output**: in the
    latter case the naming rule is applied
    (`SCALAR-R2-toto.vtk` -> `SCALAR-R2-toto.json`), which avoids
    having to choose.

    Raises `ValueError` if the JSON is not an object, or if its
    `schema` is not this module's: a sidecar that cannot be
    interpreted must say so, not be returned as-is.
    """
    path = _sidecar_path(metadata_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "sidecar not found: {0!r}. An output file must be "
            "accompanied by its JSON (rule: output path without "
            "extension + {1!r}).".format(path, _METADATA_EXT)
        )
    raw = _load_json_object(path)
    schema = raw.get("schema")
    if schema != METADATA_SCHEMA:
        raise ValueError(
            "{0!r} : schema {1!r}, incompatible with {2!r}".format(
                path, schema, METADATA_SCHEMA)
        )
    return raw


def rebuild_input(metadata, input_path=None):
    """Replay the input recurrence described by a sidecar.

    Returns the array that was (or would have been) sent to the
    kernel: file read, `input.box` sub-volume, `input.normalization`
    binarization, `input.dtype` cast, padding of `input.pad_before_compute`
    voxels of `input.pad_value`.

    This is the function that gives the sidecar its meaning: from the
    JSON alone and the input file, the exact image is rebuilt, so an
    identical call is reproducible. `input_path` defaults to the
    sidecar's `input.path`.
    """
    meta = (read_run_metadata(metadata) if isinstance(metadata, (str, os.PathLike))
            else metadata)
    if not isinstance(meta, dict):
        raise ValueError("metadata must be a dict or a sidecar path")
    info = meta.get("input")
    if not isinstance(info, dict):
        raise ValueError(
            "the sidecar contains no 'input' block: the input image "
            "is not reconstructible"
        )

    path = input_path if input_path is not None else info.get("path")
    if path is None:
        raise ValueError(
            "no input image path: pass input_path=... "
            "explicitly"
        )
    arr = read_image(path)
    arr = apply_box(arr, info.get("box"))
    arr = binarize(arr, info.get("normalization", "auto")).astype(
        info.get("dtype", "uint8"))
    return pad_array(arr, info.get("pad_before_compute", 0),
                     info.get("pad_value", 0))


def verify_run_metadata(metadata_path, input_path=None, strict=False,
                        output_paths=None):
    """Re-check a sidecar and return a report.

    Parameters
    ----------
    metadata_path : str or os.PathLike
        The sidecar, or an output whose sidecar is derived.
    input_path : str or os.PathLike or None
        Input image to re-check. Without it, only the checks that
        require **no** file are made (schema, presence of the
        blocks): the report then shows `skipped > 0` and a very low
        `checked`, because a check that cannot fail is worth nothing.
    strict : bool
        `False` (default): an impossible check is recorded as *skipped*
        (`ok=None`) and does not topple the report.
        `True`: every check must have been possible. A skipped check
        makes `ok=False`, and an unknown `schema` raises a
        `ValueError` instead of merely being reported.
    output_paths : dict or None
        ``{"vector": path, "scalar": path}`` to re-hash the outputs and
        compare them against the recorded fingerprints. The outputs are
        only re-read on demand: it is the reader, bulky, that decides
        the cost.

    Returns
    -------
    dict
        ``{"ok": bool, "checks": [...], "path": str, "checked": int,
        "skipped": int}``, each check being
        ``{"name": str, "ok": True | False | None, "detail": str}``.
        The report's `ok` is ``no check failed`` (and, if `strict`,
        ``no check skipped``).

    Raises
    ------
    ValueError
        Unreadable sidecar, unknown schema, or inapplicable input
        recipe -- only if `strict=True`.
    """
    path = _sidecar_path(metadata_path)
    checks = []

    def record(name, ok, detail):
        checks.append({"name": name, "ok": ok, "detail": detail})

    try:
        meta = _load_json_object(path)
    except (OSError, ValueError) as exc:
        if strict:
            raise ValueError("unreadable sidecar {0!r} : {1}".format(path, exc))
        record("metadata_readable", False,
               "{0!r} : {1}".format(path, exc))
        return {"ok": False, "checks": checks, "path": path,
                "checked": 1, "skipped": 0}

    # --- schema -------------------------------------------------------------
    schema = meta.get("schema")
    if schema == METADATA_SCHEMA:
        record("schema", True, schema)
    elif strict:
        raise ValueError(
            "{0!r} : schema {1!r}, incompatible with {2!r}".format(
                path, schema, METADATA_SCHEMA)
        )
    else:
        record("schema", False,
               "schema {0!r}, expected {1!r}".format(schema, METADATA_SCHEMA))

    # --- mandatory blocks -------------------------------------------------
    for block in ("input", "parameters"):
        record("{0}_block".format(block), isinstance(meta.get(block), dict),
               "present" if isinstance(meta.get(block), dict)
               else "block {0!r} absent or mis-typed".format(block))

    info = meta.get("input") if isinstance(meta.get("input"), dict) else {}

    # --- input image fingerprint --------------------------------------
    if input_path is None:
        record("input_file_sha256", None,
               "input_path not provided: no input fingerprint re-checked")
        record("input_sha256", None,
               "input_path not provided: input image not replayed")
        record("input_padded_shape", None, "input_path not provided")
    else:
        expected_file = info.get("file_sha256")
        if not expected_file:
            record("input_file_sha256", None,
                   "input.file_sha256 absent from the sidecar")
        else:
            try:
                actual = sha256_file(input_path)
                record("input_file_sha256", actual == expected_file,
                       "{0} / expected {1}".format(actual, expected_file))
            except OSError as exc:
                record("input_file_sha256", False, str(exc))

        expected = info.get("sha256")
        if not expected:
            record("input_sha256", None, "input.sha256 absent from the sidecar")
            record("input_padded_shape", None, "input.sha256 absent from the sidecar")
        else:
            try:
                rebuilt = rebuild_input(meta, input_path)
                actual = image_digest(rebuilt)
                record("input_sha256", actual == expected,
                       "{0} / expected {1} (replayed shape {2}, "
                       "pad_before_compute={3})".format(
                           actual, expected, tuple(rebuilt.shape),
                           info.get("pad_before_compute")))
                expected_shape = info.get("padded_shape") or info.get("shape")
                if expected_shape is None:
                    record("input_padded_shape", None,
                           "neither padded_shape nor shape in the sidecar")
                else:
                    record("input_padded_shape",
                           list(rebuilt.shape) == [int(s) for s in expected_shape],
                           "{0} / expected {1}".format(
                               list(rebuilt.shape),
                               [int(s) for s in expected_shape]))
            except Exception as exc:
                record("input_sha256", False,
                       "input image not replayable: {0}: {1}".format(
                           type(exc).__name__, exc))
                record("input_padded_shape", None, "image not replayed")

    # --- outputs ------------------------------------------------------------
    outputs = meta.get("outputs")
    if not isinstance(outputs, dict):
        # A sidecar may legitimately trace no output (that is the case of
        # `build_run_metadata` as long as nobody has written a field).
        # Absence is not a forgery: it is a skipped check, which `strict`
        # refuses.
        record("outputs_block", None,
               "'outputs' block absent: no output is traced in this "
               "sidecar")
    elif output_paths is None:
        record("outputs_sha256", None,
               "output_paths not provided: outputs not re-hashed")
    else:
        for role in sorted(outputs):
            out_path = (output_paths.get(role)
                        if isinstance(output_paths, dict) else None)
            expected = (outputs[role] or {}).get("sha256")
            if out_path is None:
                record("outputs_sha256.{0}".format(role), None,
                       "output path {0!r} not provided".format(role))
            elif not expected:
                record("outputs_sha256.{0}".format(role), None,
                       "outputs.{0}.sha256 absent from the sidecar".format(role))
            else:
                try:
                    actual = sha256_file(out_path)
                    record("outputs_sha256.{0}".format(role),
                           actual == expected,
                           "{0} / expected {1}".format(actual, expected))
                except OSError as exc:
                    record("outputs_sha256.{0}".format(role), False, str(exc))

    checked = sum(1 for c in checks if c["ok"] is not None)
    skipped = sum(1 for c in checks if c["ok"] is None)
    failed = any(c["ok"] is False for c in checks)
    return {
        "ok": not failed and (not strict or skipped == 0),
        "checks": checks,
        "path": path,
        "checked": checked,
        "skipped": skipped,
    }


# --- field writing and its sidecar in a single pass ---------------------

def _write_h5_multi(arrays, path):
    import h5py

    with h5py.File(os.fspath(path), "w") as hf:
        for name, arr in arrays.items():
            hf.create_dataset(name, arr.shape, data=arr)


def write_orientation_field(path, x, y, z, scalars, metadata=None,
                            vector_dataset="vectors",
                            scalar_dataset="scalars", dtype=None,
                            suffixes=("-vectors", "-scalars")):
    """Write an orientation field **and** its sidecar in a single pass.

    `path` is the **base name** of the outputs. The sidecar naming rule
    applies as-is: `splitext(path)[0] + ".json"`.

    Two outputs, hence two conventions depending on the format:

    * `.h5` / `.hdf5`: **a single file**, two datasets (`vectors`
      ``(3, nx, ny, nz)`` and `scalars` ``(nx, ny, nz)``). That is
      the case where the sidecar is the most useful, since the base
      name no longer distinguishes anything.
    * `.vtk`, `.vti`, `.npy`: two files,
      ``<base>-vectors<ext>`` and ``<base>-scalars<ext>``, a
      `VECTORS` and a `SCALARS` as each format requires.

    `metadata`: the sidecar. `None` = **no sidecar** (the CLI's
    `--nometa` case). Otherwise it is completed with the real
    `outputs` -- path and SHA256 -- then written by
    :func:`write_run_metadata`.

    Returns ``{"vector": path, "scalar": path, "metadata": path or None}``.
    In hdf5, `vector` and `scalar` designate the same file.
    """
    ext = _extension(path)
    comps = _as_vector_triplet(x, y, z)
    scalar_arr = _as_scalar_array(np.asarray(scalars))
    if comps[0].shape != scalar_arr.shape:
        raise ValueError(
            "the vector field and the scalar field must have the same shape "
            "; received: vector {0}, scalar {1}".format(
                comps[0].shape, scalar_arr.shape)
        )
    if dtype is not None:
        comps = [_resolve_dtype(c, dtype) for c in comps]
        scalar_arr = _resolve_dtype(scalar_arr, dtype)

    base = os.path.splitext(os.fspath(path))[0]
    vector_suffix, scalar_suffix = suffixes

    if _is_hdf5(path):
        out_path = os.fspath(path)
        _write_h5_multi(
            {vector_dataset: np.stack(comps, axis=0),
             scalar_dataset: scalar_arr},
            out_path)
        vector_path = out_path
        scalar_path = out_path
    else:
        vector_path = base + vector_suffix + ext
        scalar_path = base + scalar_suffix + ext
        write_vector_field(comps[0], comps[1], comps[2], vector_path,
                           dataset=vector_dataset)
        write_image(scalar_arr, scalar_path, dataset=scalar_dataset)

    written = {"vector": vector_path, "scalar": scalar_path, "metadata": None}
    if metadata is None:
        return written

    meta = dict(_jsonable(metadata))
    meta["outputs"] = {
        "vector": {"path": os.fspath(vector_path),
                   "sha256": sha256_file(vector_path)},
        "scalar": {"path": os.fspath(scalar_path),
                   "sha256": sha256_file(scalar_path)},
    }
    meta.setdefault("schema", METADATA_SCHEMA)
    meta.setdefault("created_utc", _utc_now())
    meta.setdefault("environment", describe_environment())
    missing = [key for key in ("input", "parameters") if key not in meta]
    if missing:
        raise ValueError(
            "incomplete sidecar: missing block(s) {0}. Use "
            "build_run_metadata(parameters=..., input_array=...).".format(
                ", ".join(missing))
        )
    written["metadata"] = write_run_metadata(path, meta)
    return written


# ---------------------------------------------------------------------------
# Backward compatibility -- the thin wrappers
#
# Each one delegates to the API above. The only exceptions, documented in
# docs/API.md, are:
#   * `vtk_to_png`: `scipy.misc` removed, `PIL` alone;
#   * `numpy_to_vtk` / `numpy_vector_field_to_vtk`: `tvtk` -> `vtk`, so
#     the returned object without `filename` is a `vtk.vtkImageData`;
#   * `save_as_hdf5`: keeps the automatic `.h5` appending when the name has
#     none (called by `pymiam.analysis.granulo` with `splitext(output)[0]`);
#   * `load_hdf5`: `dataset=None` no longer means "the first in key order"
#     but "the unique dataset" (see `_h5_dataset_name`).
# ---------------------------------------------------------------------------

def vtk_to_png(vtkfile, filename=None, mult=1):
    """Save a vtk image as PNG, squeezing the 3rd dimension.

    `scipy.misc` is not imported anymore: it was removed from scipy
    (>= 1.12) and was not used here anyway -- only `vtk` and `PIL`
    were.
    """
    from PIL import Image

    array = vtk_file_to_numpy(vtkfile).squeeze()
    if array.ndim != 2:
        raise ValueError(
            "vtk_to_png expects a 2D image after squeeze; {0!r} gives "
            "shape {1} (use a sub-volume)".format(vtkfile, array.shape)
        )
    image = Image.fromarray(np.asarray(array * mult))

    if filename is None:
        filename = os.path.splitext(vtkfile)[0] + ".png"
    image.save(filename)
    return filename


def vtk_vectors_to_numpy(filename):
    """Historical wrapper: ``read_vector_field(filename)``."""
    return read_vector_field(filename)


def vtk_to_numpy(vtki):
    """Historical wrapper: SCALARS of a vtkImage -> 3D ndarray.

    The old code did `print("OK")` on every call; that printed hundreds
    of thousands of lines on a large volume.
    """
    return _vtk_scalar_to_numpy(vtki)


def vtk_file_to_numpy(filename):
    """Historical wrapper: ``read_image(filename)``."""
    return read_image(filename)


def load_hdf5(filename):
    """Historical wrapper: ``read_scalar_field(filename)``.

    The py2 returned "the first dataset in key order"; since hdf5 key
    order is not creation order, that was wrong as soon as a file had
    two. `dataset=None` now means "the unique dataset" and raises a
    `ValueError` otherwise.
    """
    return read_scalar_field(filename)


def save_as_hdf5(i, filename, datasetname="data"):
    """Historical wrapper: ``write_image(i, filename, datasetname)``.

    As in py2, a name without an hdf5 extension gets `.h5`: this is
    used by `pymiam.analysis.granulo`, which passes
    `os.path.splitext(output)[0]`.
    """
    if _is_hdf5(filename):
        outputname = filename
    else:
        outputname = os.fspath(filename) + ".h5"
    write_image(np.asarray(i), outputname, datasetname)
    return outputname


def save_ma_as_hdf5(array, filename):
    """Write a masked array into two datasets (`data` and `mask`)."""
    import h5py

    if not _is_hdf5(filename):
        filename = os.fspath(filename) + ".h5"

    with h5py.File(os.fspath(filename), "w") as hf:
        hf.create_dataset("data", np.shape(array), data=array.data)
        hf.create_dataset("mask", np.shape(array), data=array.mask)


def load_ma_from_hdf5(filename):
    """Read back a file written by :func:`save_ma_as_hdf5`.

    The file is now closed (py2 left the `h5py.File` open).
    """
    import h5py

    with h5py.File(os.fspath(filename), "r") as hf:
        _h5_dataset_name(hf, "data")
        _h5_dataset_name(hf, "mask")
        data = np.array(hf["data"])
        mask = np.array(hf["mask"])
    return np.ma.masked_array(data, mask)


def load_raw(filename, data_type, dims, byteswap=False):
    """Read a raw binary file and return an ``(nx, ny, nz)`` ndarray.

    dims : tuple/list/array of the image dimensions.
    data_type : a numpy `dtype` (`np.dtype(...)`, `"uint8"`, ...). The py2
        documented `np.sctypeDict`, removed in numpy 2; `np.dtype`
        replaces it and does the same job.

    ATTENTION to the order: the raw buffer is read **x-fastest**
    (``p = i + nx*j + nx*ny*k``), i.e. column-major of the numpy
    array and not C order. A file written by `np.save` is therefore
    **not** readable by this function; use
    `arr.transpose().ravel().tofile(...)`. This is the historical
    convention of this function, unchanged since py2.
    """
    with open(filename, "rb") as f:
        im = np.fromfile(f, dtype=np.dtype(data_type))

    if byteswap:
        im.byteswap(True)

    dims = list(dims)
    dims.reverse()
    # Reshape [nz,ny,nx]. Transposition gives [nx,ny,nz]
    return im.reshape(dims).T


def numpy_vector_field_to_vtk(x, y, z, filename=None, xml=True):
    """Write a vector field to a vtk file (historical wrapper).

    `tvtx` was no longer installed nor maintained: rewritten on `vtk`.
    Without `filename`, returns a **`vtk.vtkImageData`** where py2
    returned a `tvtk.StructuredPoints`. The extension takes precedence
    over `xml`, as in py2.
    """
    if filename is None:
        return _make_vector_image_data(x, y, z)

    fmt = _vtk_format(filename, xml)
    _write_vtk(_as_vector_triplet(x, y, z), filename, fmt, vectors=True,
               name="vectors")


def numpy_to_vtk(data, filename=None, xml=True):
    """Write a scalar to a vtk file (historical wrapper).

    Rewritten on `vtk` (`tvtk` no longer installed nor maintained).
    Without `filename`, returns a **`vtk.vtkImageData`**. The extension
    takes precedence over `xml`.
    """
    if filename is None:
        return _make_scalar_image_data(data)

    fmt = _vtk_format(filename, xml)
    _write_vtk(_as_scalar_array(np.asarray(data)), filename, fmt,
               vectors=False, name="scalars")


def _make_vector_image_data(x, y, z):
    """Build a vtkImageData carrying VECTORS, without writing the file."""
    import vtk
    import vtk.util.numpy_support as VN

    comps = _as_vector_triplet(x, y, z)
    stacked = np.stack(comps, axis=0)
    image = _new_image_data(comps[0].shape)
    flat = np.ascontiguousarray(stacked.transpose()).reshape(-1, 3)
    array = VN.numpy_to_vtk(flat, deep=1, array_type=_vtk_array_type(flat.dtype))
    array.SetName("vectors")
    image.GetPointData().SetVectors(array)
    return image


def _make_scalar_image_data(data):
    """Build a vtkImageData carrying SCALARS, without writing the file."""
    import vtk
    import vtk.util.numpy_support as VN

    arr = _as_scalar_array(np.asarray(data))
    image = _new_image_data(arr.shape)
    flat = np.ascontiguousarray(arr.transpose()).ravel()
    array = VN.numpy_to_vtk(flat, deep=1, array_type=_vtk_array_type(flat.dtype))
    array.SetName("scalars")
    image.GetPointData().SetScalars(array)
    return image


def open_image(filename):
    """Historical wrapper: ``read_image(filename)``."""
    return read_image(filename)


def save_image(image, filename):
    """Historical wrapper: ``write_image(image, filename)``.

    The old code's PIL path (`.png` and any unknown format) is gone:
    there is no more `print("Unrecognized file extension")` followed
    by an `UnboundLocalError`, there is a `ValueError` listing the
    accepted extensions. A 2D scalar is still promoted to 3D.
    """
    return write_image(np.asarray(image), filename, "data")


# ---------------------------------------------------------------------------
# itk -- kept as-is, the VTK -> itk conversion remains untested
# ---------------------------------------------------------------------------

#~ def itk_image_type(type, dims):
#~ import itk
#~ type_dict = {'UC': itk.UC, 'F': itk.F, 'UI': itk.UI, 'US': itk.US}
#~ return itk.Image[type_dict[type], dims]
#~
#~ def vtkf_to_itk(filename, type='UC', dims=3):
#~ """Open a vtk file and convert it to an itk image - default type: unsigned char, 3 dimensions"""
#~ import itk
#~ image_type = itk_image_type(type, dims)
#~ importer = itk.ImageFileReader[image_type].New()
#~ importer.SetFileName(filename)
#~ importer.Update()
#~ #output_array = itk.PyBuffer[image_type].GetArrayFromImage(reader.GetOutput()).transpose()
#~ #view_np(output_array)
#~ return importer