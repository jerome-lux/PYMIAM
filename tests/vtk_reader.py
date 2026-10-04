# -*- coding: utf-8 -*-
"""Strict reader / writer for *legacy* VTK files (VTK 4.0 ``STRUCTURED_POINTS``).

Why this module exists
----------------------
The reference outputs of the Python-2 version of PYMIAM were written by
``pymtools.io.numpy_to_vtk`` / ``numpy_vector_field_to_vtk``, which did::

    s = data.transpose().copy().ravel()          # <- Fortran order of `data`
    spoints.point_data.scalars = s               #    written verbatim by tvtk

so **the payload of those files is in Fortran (column-major) order of the numpy
array**, and the bytes are **big endian** (legacy VTK is always big endian).

Getting that wrong does *not* raise: you simply get a scrambled volume that
still "looks plausible" (a porous medium transposed is still a porous medium).
Every test in this suite therefore goes through this reader, and
``test_vtk_reader.py`` proves the ordering by round-tripping the real goldens
byte for byte.

Payload layout of the five reference files (measured, not guessed)
------------------------------------------------------------------
The payload offset is found by walking the ASCII lines from byte 0 and
stopping at the **first byte that is not text** -- a byte ``< 32`` that is
neither ``\\n`` nor ``\\r``.  It is *never* assumed to be "the last N bytes":
``SCALAR*`` carries **1056 trailing bytes** after the data, and the zero bytes
at the head of the payload are the **zero background voxels**, not padding.

===============  ========  ==========  =======  ==========================
file             offset    nbytes      trailer layout
===============  ========  ==========  =======  ==========================
``FILLED-…``     164       1 000 000   1056    ``COLOR_SCALARS scalars 1``
``SCALAR-R2-…``  188       4 000 000   1056    ``SCALARS scalars float``
``VEC-R2-…``     162      12 000 000      1    ``VECTORS vectors float``
===============  ========  ==========  =======  ==========================

The 1056 trailing bytes are ``b"\\nLOOKUP_TABLE lookup_table 256\\n"`` + a
1024-byte RGBA table + ``b"\\n"``; the ``VECTORS`` files carry a lone
``b"\\n"``.

``VECTORS`` on ``POINT_DATA`` is **interleaved per point** -- ``x0 y0 z0 x1 y1
z1 …`` -- *not* component-major.  Confirmed independently by vtk 9.7.1, which
hands back an array of shape ``(npoints, 3)``.  Read component-major, the mean
norm is 0.113 instead of 1.0; interleaved, it is exactly 1.0 to 4.8e-08
(float32 rounding).
"""

import os
import re

import numpy as np

__all__ = [
    "VTKFormatError",
    "VTKHeader",
    "read_vtk",
    "read_vtk_header",
    "read_vtk_bytes",
    "write_legacy_vtk",
    "vtk_type_to_dtype",
    "dtype_to_vtk_type",
    "LEGACY_TYPE_TO_DTYPE",
    "VTK_DTYPE_TO_TYPE",
]


# --------------------------------------------------------------------------
# type mapping
# --------------------------------------------------------------------------

#: legacy VTK type name -> numpy dtype *string* (always read big endian).
#: VTK's own ``long``/``unsigned long`` are 32 bit on the platforms that
#: produced these files, so they map onto int32/uint32.
LEGACY_TYPE_TO_DTYPE = {
    "char": "i1",
    "signed_char": "i1",
    "unsigned_char": "u1",
    "short": "i2",
    "unsigned_short": "u2",
    "int": "i4",
    "unsigned_int": "u4",
    "long": "i4",
    "unsigned_long": "u4",
    "float": "f4",
    "double": "f8",
}

VTK_DTYPE_TO_TYPE = {
    "i1": "char",
    "u1": "unsigned_char",
    "i2": "short",
    "u2": "unsigned_short",
    "i4": "int",
    "u4": "unsigned_int",
    "f4": "float",
    "f8": "double",
}

NATIVE = np.dtype("=f4").newbyteorder("=")  # only used for readability


def vtk_type_to_dtype(name):
    """Return the *big endian* numpy dtype matching a legacy VTK type name."""
    try:
        return np.dtype(">" + LEGACY_TYPE_TO_DTYPE[name])
    except KeyError:
        raise VTKFormatError("unsupported legacy VTK data type %r" % (name,))


def dtype_to_vtk_type(dtype):
    """Inverse of :func:`vtk_type_to_dtype` (byte order agnostic)."""
    try:
        return VTK_DTYPE_TO_TYPE[np.dtype(dtype).newbyteorder("=").str[1:]]
    except KeyError:
        raise VTKFormatError("dtype %r has no legacy VTK equivalent" % (dtype,))


def _fmt_vtk_number(value):
    """Format a SPACING/ORIGIN entry the way VTK's own writer does.

    ``%g``-like, 6 significant digits, no trailing zeros: ``1.0 -> '1'``,
    ``0.0 -> '0'``, ``0.5 -> '0.5'``.  Strings are passed through untouched so
    a caller can force an exact textual match.
    """
    if isinstance(value, str):
        return value
    return "%g" % float(value)


# --------------------------------------------------------------------------
# errors + header container
# --------------------------------------------------------------------------


class VTKFormatError(ValueError):
    """Raised with an explicit, actionable message on any malformed input."""


class VTKHeader(object):
    """Everything the reader learned from the ASCII header of a legacy file.

    ``payload_offset`` is the absolute byte offset of the first data byte, so
    ``header/payload`` can be separated for diagnostics without guessing.
    """

    __slots__ = (
        "path",
        "size",
        "version_line",
        "title",
        "binary",
        "dataset",
        "dimensions",
        "spacing",
        "origin",
        "point_data",
        "cell_data",
        "attribute",
        "kind",
        "name",
        "vtk_type",
        "ncomp",
        "dtype",
        "npoints",
        "nbytes_expected",
        "header_offset",
        "header_end",
        "payload_offset",
        "extra_newline",
        "lookup_table_name",
        "lookup_table",
        "trailing",
        "text",
    )

    def __repr__(self):  # pragma: no cover - debugging aid
        return (
            "VTKHeader(path=%r, kind=%s, name=%r, vtk_type=%r, ncomp=%d, "
            "dimensions=%r, point_data=%d, payload_offset=%d)"
            % (
                self.path,
                self.kind,
                self.name,
                self.vtk_type,
                self.ncomp,
                self.dimensions,
                self.point_data,
                self.payload_offset,
            )
        )

    @property
    def shape(self):
        """Shape of the returned array, in numpy ``(i, j, k)`` order."""
        dims = self.dimensions
        if dims is None:
            return None
        if self.kind == "vectors":
            return (self.ncomp,) + tuple(dims)
        if self.ncomp == 1:
            return tuple(dims)
        return (self.ncomp,) + tuple(dims)

    @property
    def payload_bytes(self):
        """Number of bytes covered by the data block."""
        return self.nbytes_expected


# --------------------------------------------------------------------------
# header parsing
# --------------------------------------------------------------------------

_RE_DIMENSIONS = re.compile(r"^DIMENSIONS\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
_RE_SPACING = re.compile(r"^SPACING\s+(\S+)\s+(\S+)\s+(\S+)\s*$")
_RE_ORIGIN = re.compile(r"^ORIGIN\s+(\S+)\s+(\S+)\s+(\S+)\s*$")
_RE_POINT_DATA = re.compile(r"^POINT_DATA\s+(\d+)\s*$")
_RE_CELL_DATA = re.compile(r"^CELL_DATA\s+(\d+)\s*$")
_RE_SCALARS = re.compile(r"^SCALARS\s+(\S+)\s+(\S+)(?:\s+(\d+))?\s*$")
_RE_VECTORS = re.compile(r"^VECTORS\s+(\S+)\s+(\S+)\s*$")
_RE_COLOR_SCALARS = re.compile(r"^COLOR_SCALARS\s+(\S+)\s+(\d+)\s*$")
_RE_LOOKUP_TABLE = re.compile(r"^LOOKUP_TABLE\s+(\S+)(?:\s+(\d+))?\s*$")


def _next_line(raw, pos):
    """Return ``(line_without_newline, pos_after_newline)`` or ``(None, pos)``."""
    nl = raw.find(b"\n", pos)
    if nl < 0:
        return None, pos
    return raw[pos:nl].decode("latin-1"), nl + 1


def _first_non_text_byte(raw, start):
    """Offset of the first byte that cannot belong to an ASCII header.

    A header byte is printable (``>= 32``) or is ``\\n`` / ``\\r``.  The first
    byte that is neither is the first byte of the binary payload.  Returns
    ``-1`` when the whole file is text (an ASCII VTK file -- refused earlier).
    """
    i = max(int(start), 0)
    n = len(raw)
    while i < n:
        b = raw[i]
        if b < 32 and b != 10 and b != 13:
            return i
        i += 1
    return -1


def _line_boundaries(raw, start, limit=64):
    """Offsets just after each of the next ``limit`` newlines from ``start``."""
    out = []
    i = max(int(start), 0)
    for _ in range(limit):
        nl = raw.find(b"\n", i)
        if nl < 0:
            break
        i = nl + 1
        out.append(i)
    return out


def _parse_trailing(rest, nbytes_expected):
    """Validate + split the bytes that follow the data block.

    ``rest`` must be either empty, a lone ``b"\\n"``, or
    ``b"\\nLOOKUP_TABLE <name> <N>\\n" + 4*N bytes + b"\\n"``.
    Returns ``(trailing, lookup_name, lookup_bytes)`` or ``None`` if invalid.
    """
    if len(rest) == 0:
        return b"", None, b""
    if len(rest) == 1 and rest == b"\n":
        return rest, None, b""
    if not rest.startswith(b"\n"):
        return None
    body = rest[1:]
    nl = body.find(b"\n")
    if nl < 0:
        return None
    m = _RE_LOOKUP_TABLE.match(body[:nl].decode("latin-1"))
    if m is None or m.group(2) is None:
        return None
    name = m.group(1)
    n = int(m.group(2))
    table = body[nl + 1 :]
    if len(table) != 4 * n + 1 or not table.endswith(b"\n"):
        return None
    return rest, name, table[: 4 * n]


def _parse_header(raw, path, size):
    """Parse ``raw`` (the whole file). Raises :class:`VTKFormatError` on garbage."""
    h = VTKHeader()
    h.path = str(path)
    h.size = size

    line, pos = _next_line(raw, 0)
    if line is None or not line.startswith("# vtk DataFile Version"):
        raise VTKFormatError(
            "%s: not a legacy VTK file (first line is %r)" % (h.path, line)
        )
    h.version_line = line

    line, pos = _next_line(raw, pos)
    if line is None:
        raise VTKFormatError("%s: truncated header, no title line" % h.path)
    h.title = line

    line, pos = _next_line(raw, pos)
    if line is None or line.upper() != "BINARY":
        raise VTKFormatError(
            "%s: expected a BINARY legacy file, got %r (this reader only "
            "handles the binary flavour)" % (h.path, line)
        )
    h.binary = True

    h.dataset = None
    h.dimensions = None
    h.spacing = None
    h.origin = None
    h.point_data = None
    h.cell_data = None
    h.attribute = None
    h.kind = None
    h.name = None
    h.vtk_type = None
    h.ncomp = 1
    h.lookup_table_name = None
    h.extra_newline = False
    h.header_end = pos

    while True:
        line, npos = _next_line(raw, pos)
        if line is None:
            raise VTKFormatError(
                "%s: header ended before the data declaration" % h.path
            )
        pos = npos
        m = _RE_DIMENSIONS.match(line)
        if m:
            h.dataset = "STRUCTURED_POINTS"
            h.dimensions = tuple(int(m.group(i)) for i in (1, 2, 3))
            continue
        if line.startswith("DATASET "):
            h.dataset = line.split(None, 1)[1].strip()
            continue
        m = _RE_SPACING.match(line)
        if m:
            h.spacing = tuple(float(m.group(i)) for i in (1, 2, 3))
            continue
        m = _RE_ORIGIN.match(line)
        if m:
            h.origin = tuple(float(m.group(i)) for i in (1, 2, 3))
            continue
        m = _RE_POINT_DATA.match(line)
        if m:
            h.point_data = int(m.group(1))
            continue
        m = _RE_CELL_DATA.match(line)
        if m:
            h.cell_data = int(m.group(1))
            continue
        m = _RE_SCALARS.match(line)
        if m:
            h.kind = "scalars"
            h.name = m.group(1)
            h.vtk_type = m.group(2)
            h.ncomp = int(m.group(3)) if m.group(3) else 1
            # optional LOOKUP_TABLE declaration line, then the data
            line, pos2 = _next_line(raw, pos)
            if line is not None and _RE_LOOKUP_TABLE.match(line):
                h.lookup_table_name = _RE_LOOKUP_TABLE.match(line).group(1)
                pos = pos2
            break
        m = _RE_VECTORS.match(line)
        if m:
            h.kind = "vectors"
            h.name = m.group(1)
            h.vtk_type = m.group(2)
            h.ncomp = 3
            break
        m = _RE_COLOR_SCALARS.match(line)
        if m:
            h.kind = "color_scalars"
            h.name = m.group(1)
            h.ncomp = int(m.group(2))
            h.vtk_type = "unsigned_char"
            break
        if line.strip() == "":
            continue
        raise VTKFormatError(
            "%s: unexpected header line %r at byte %d" % (h.path, line, pos)
        )

    if h.kind == "color_scalars":
        h.vtk_type = "unsigned_char"
    if h.dataset != "STRUCTURED_POINTS":
        raise VTKFormatError(
            "%s: this reader only handles STRUCTURED_POINTS, got %r"
            % (h.path, h.dataset)
        )
    if h.point_data is None or h.dimensions is None:
        raise VTKFormatError(
            "%s: missing POINT_DATA or DIMENSIONS (point_data=%r, dimensions=%r)"
            % (h.path, h.point_data, h.dimensions)
        )
    npoints = int(np.prod(h.dimensions))
    if npoints != h.point_data:
        raise VTKFormatError(
            "%s: POINT_DATA %d does not match DIMENSIONS %r (product = %d)"
            % (h.path, h.point_data, h.dimensions, npoints)
        )
    if h.kind == "vectors" and h.ncomp != 3:
        raise VTKFormatError("%s: VECTORS must have 3 components" % h.path)

    h.dtype = vtk_type_to_dtype(h.vtk_type)
    h.npoints = npoints
    h.nbytes_expected = npoints * h.ncomp * h.dtype.itemsize
    h.header_end = pos
    h.text = raw[:pos].decode("latin-1")

    # ---- locate the payload -------------------------------------------
    # RULE (measured on the five reference files, see the module docstring):
    # walk the ASCII lines from the start of the file and stop at the FIRST
    # byte that is not text -- a byte < 32 that is neither '\n' nor '\r'.
    # Never assume "the last N bytes": `SCALAR*` carries 1056 trailing bytes
    # after the data, and the zero bytes at the head of the payload are the
    # *background voxels*, not padding.
    #
    # Offsets measured this way: 164 for `COLOR_SCALARS`, 188 for `SCALARS`
    # (the LOOKUP_TABLE declaration line is text, so it is consumed), 162 for
    # `VECTORS`.
    candidates = []
    primary = _first_non_text_byte(raw, h.header_end)
    if primary >= 0:
        candidates.append(primary)
    # fallbacks, in case the first payload value happens to be entirely text
    # (possible in principle: a big-endian float 1.0f is 3f 80 00 00, whose
    # third byte is already a control character, but an all-printable payload
    # would defeat the scan above).  Every remaining line boundary is a legal
    # place for the payload to start.
    candidates.extend(_line_boundaries(raw, h.header_end))
    candidates.append(h.header_end)
    if raw[h.header_end : h.header_end + 1] == b"\n":
        candidates.append(h.header_end + 1)

    errors = []
    seen = set()
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        if c < 0:
            continue
        if c + h.nbytes_expected > len(raw):
            errors.append(
                "offset %d + %d payload bytes exceeds the %d bytes of the file "
                "(payload tronque)" % (c, h.nbytes_expected, len(raw))
            )
            continue
        rest = raw[c + h.nbytes_expected :]
        split = _parse_trailing(rest, h.nbytes_expected)
        if split is None:
            errors.append(
                "offset %d leaves %d trailing bytes which are not a valid "
                "VTK trailer" % (c, len(rest))
            )
            continue
        h.payload_offset = c
        h.extra_newline = c != h.header_end
        h.trailing, name, table = split
        h.lookup_table_name = h.lookup_table_name or name
        h.lookup_table = table
        return h
    raise VTKFormatError(
        "%s: cannot locate the %d-byte payload of a %s/%s block. %s. "
        "Header parsed as: dimensions=%r point_data=%d vtk_type=%r ncomp=%d. "
        "The payload of a legacy binary VTK file is big endian and in Fortran "
        "order; a plausible (finite, and unit-norm for VECTORS) reading must be "
        "obtainable."
        % (
            h.path,
            h.nbytes_expected,
            h.kind,
            h.vtk_type,
            " | ".join(errors) or "no candidate offset at all",
            h.dimensions,
            h.point_data,
            h.vtk_type,
            h.ncomp,
        )
    )


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------


def read_vtk_header(path):
    """Parse and return the :class:`VTKHeader` of ``path`` (no array built)."""
    path = os.fspath(path)
    with open(path, "rb") as fh:
        raw = fh.read()
    return _parse_header(raw, path, len(raw))


def read_vtk_bytes(path, header_only=False):
    """Return ``(header, payload_bytes)`` for ``path``.

    Exposing the two separately is what makes the Fortran-order / byte-order
    diagnosis possible: you can hash the payload alone, or diff two headers.
    """
    path = os.fspath(path)
    with open(path, "rb") as fh:
        raw = fh.read()
    h = _parse_header(raw, path, len(raw))
    if header_only:
        return h, None
    payload = raw[h.payload_offset : h.payload_offset + h.nbytes_expected]
    if len(payload) != h.nbytes_expected:  # pragma: no cover - parser guarantees
        raise VTKFormatError(
            "%s: expected %d payload bytes, got %d"
            % (h.path, h.nbytes_expected, len(payload))
        )
    return h, payload


def read_vtk(path, dtype=np.float64, order="C", check_plausibility=True):
    """Read a legacy VTK file and return a numpy array.

    Parameters
    ----------
    path : str or os.PathLike
    dtype : numpy dtype or None
        Native-endian output dtype.  ``None`` keeps the on-disk (big endian)
        dtype, which is handy to *see* the byte order in a repr.
    order : {'C', 'F'}
        Memory layout of the returned array.  ``'C'`` (default) is what the
        rest of PYMIAM expects; both layouts describe the same logical array.
    check_plausibility : bool
        Refuse a reading that is *physically* impossible, instead of returning
        it quietly.  Two independent screens:

        * every value must be finite -- reading big-endian float32 bytes as
          little-endian (or at the wrong offset) yields denormals, ``1e38`` and
          ``NaN``, so this catches a wrong byte order *and* a wrong offset;
        * a ``VECTORS`` block must carry **unit** vectors wherever it is
          non-null -- reading it component-major instead of interleaved gives a
          mean norm of 0.11 instead of 1.0 on the non-null points.

        A reader that silently returns garbage is worse than one that fails.

    Returns
    -------
    ndarray
        * scalars / color_scalars, ``ncomp == 1`` -> ``shape == dimensions``
        * scalars, ``ncomp > 1``          -> ``(ncomp,) + dimensions``
        * vectors                          -> ``(3,) + dimensions``

    The payload is stored **column-major (Fortran order) of the original numpy
    array**, so the flat buffer is reshaped with ``order='F'``; the big-endian
    bytes are then swapped to the native byte order.
    """
    h, payload = read_vtk_bytes(path)

    flat = np.frombuffer(payload, dtype=h.dtype)  # big endian, 1-D
    npoints, ncomp = h.npoints, h.ncomp
    dims = tuple(h.dimensions)  # (nx, ny, nz) as written in DIMENSIONS

    if h.kind == "vectors":
        # VTK INTERLEAVES the components on POINT_DATA: (x0, y0, z0, x1, ...).
        # Confirmed independently by vtk 9.7.1, which hands back (npoints, 3).
        # Reading it component-major gives a mean |v| of 0.11 instead of 1.0.
        table = flat.reshape((npoints, ncomp))  # C order, (point, component)
        arr = table.reshape(dims + (ncomp,), order="F")
        arr = np.moveaxis(arr, -1, 0)  # -> (3, nx, ny, nz)
    else:
        arr = flat.reshape(dims, order="F")

    if check_plausibility:
        _check_plausibility(h, arr)

    if dtype is not None:
        arr = arr.astype(np.dtype(dtype), copy=False)
    if order == "F":
        arr = np.asfortranarray(arr)
    elif order == "C":
        arr = np.ascontiguousarray(arr)
    else:
        raise ValueError("order must be 'C' or 'F', got %r" % (order,))
    return arr


def _check_plausibility(h, arr):
    """Raise :class:`VTKFormatError` when the decoded payload is impossible."""
    if h.dtype.kind == "f":
        flat = arr.reshape(-1)
        n_nan = int(np.count_nonzero(~np.isfinite(flat)))
        if n_nan:
            raise VTKFormatError(
                "%s: %d/%d values read from the payload at offset %d are not "
                "finite (NaN or Inf). Legacy VTK is BIG ENDIAN: the payload is "
                "therefore almost certainly byte-swapped or mis-offset. "
                "Header: kind=%s vtk_type=%r ncomp=%d dimensions=%r."
                % (h.path, n_nan, flat.size, h.payload_offset,
                   h.kind, h.vtk_type, h.ncomp, h.dimensions)
            )
    if h.kind == "vectors":
        norms = np.sqrt((arr * arr).sum(axis=0))
        nz = norms > 0
        if not nz.any():
            raise VTKFormatError(
                "%s: every VECTORS entry read at offset %d is null. The layout "
                "or the offset is wrong." % (h.path, h.payload_offset)
            )
        worst = float(np.abs(norms[nz] - 1.0).max())
        if worst > 1e-3:
            raise VTKFormatError(
                "%s: VECTORS read at offset %d are not unit vectors "
                "(max |‖v‖-1| = %.4g over %d non-null points, e.g. mean ‖v‖ = "
                "%.4g). VTK interleaves the components of a POINT_DATA VECTORS "
                "block per point; reading it component-major produces exactly "
                "this symptom." % (h.path, h.payload_offset, worst,
                                   int(nz.sum()), float(norms[nz].mean()))
            )


# --------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------


def write_legacy_vtk(
    path,
    data,
    kind="scalars",
    name="scalars",
    dimensions=None,
    spacing=(1.0, 1.0, 1.0),
    origin=(0.0, 0.0, 0.0),
    title="vtk output",
    version_line="# vtk DataFile Version 4.0",
    lookup_table=None,
    trailing_newline=True,
    declare_lookup_table=True,
):
    """Write ``data`` as a legacy binary ``STRUCTURED_POINTS`` file.

    The payload is written in **Fortran order**, exactly like
    ``pymtools.io.numpy_to_vtk`` did, so ``read_vtk(write_legacy_vtk(a)) == a``
    and, for the goldens, the file comes out byte for byte identical.

    Parameters
    ----------
    data : ndarray
        ``(nx, ny, nz)`` for scalars, ``(3, nx, ny, nz)`` for vectors.
    kind : {'scalars', 'vectors', 'color_scalars'}
    lookup_table : bytes or None
        Raw RGBA table (4 bytes per entry) appended after the data, as a
        ``LOOKUP_TABLE <name> <N>`` block.  Pass the table back in to
        reproduce a reference file byte for byte.
    """
    data = np.asarray(data)
    if kind == "vectors":
        if data.ndim != 4 or data.shape[0] != 3:
            raise VTKFormatError("vectors data must have shape (3, nx, ny, nz)")
        ncomp = 3
        dims = tuple(data.shape[1:])
    else:
        if data.ndim == 3:
            ncomp = 1
            dims = tuple(data.shape)
        elif data.ndim == 4:
            ncomp = int(data.shape[0])
            dims = tuple(data.shape[1:])
        else:
            raise VTKFormatError("scalar data must be 3-D or 4-D, got %r" % (data.shape,))
        if kind == "color_scalars":
            ncomp = 1
            if data.dtype != np.uint8:
                raise VTKFormatError("COLOR_SCALARS data must be uint8")

    if dimensions is not None:
        dims = tuple(int(d) for d in dimensions)
        if kind == "vectors":
            expected = (ncomp,) + dims
        else:
            expected = dims if ncomp == 1 else (ncomp,) + dims
        if tuple(data.shape) != expected:
            raise VTKFormatError(
                "explicit dimensions %r contradict data shape %r" % (dims, data.shape)
            )

    npoints = int(np.prod(dims))
    if npoints != dims[0] * dims[1] * dims[2]:
        raise VTKFormatError("unsupported dimensions %r" % (dims,))

    vtk_type = "unsigned_char" if kind == "color_scalars" else dtype_to_vtk_type(
        data.dtype
    )
    disk_dtype = vtk_type_to_dtype(vtk_type)

    # ---- header --------------------------------------------------------
    head = [
        version_line,
        title,
        "BINARY",
        "DATASET STRUCTURED_POINTS",
        "DIMENSIONS %d %d %d" % dims,
        "SPACING %s %s %s" % tuple(_fmt_vtk_number(s) for s in spacing),
        "ORIGIN %s %s %s" % tuple(_fmt_vtk_number(o) for o in origin),
        "POINT_DATA %d" % npoints,
    ]
    if kind == "vectors":
        head.append("VECTORS %s %s" % (name, vtk_type))
    elif kind == "color_scalars":
        head.append("COLOR_SCALARS %s %d" % (name, ncomp))
    else:
        # VTK omits the (redundant) component count when it is 1
        head.append(
            "SCALARS %s %s" % (name, vtk_type)
            if ncomp == 1
            else "SCALARS %s %s %d" % (name, vtk_type, ncomp)
        )
        if declare_lookup_table:
            head.append("LOOKUP_TABLE %s" % (name if lookup_table is None else "lookup_table"))

    blob = ("\n".join(head) + "\n").encode("latin-1")

    # ---- payload, Fortran order, big endian ----------------------------
    # For a (3, nx, ny, nz) vector field, an F-order ravel yields the index
    # ``c + 3 * (i + nx*j + nx*ny*k)``, i.e. exactly VTK's interleaved
    # ``x0 y0 z0 x1 y1 z1 ...`` layout.  Same expression for the scalar case.
    flat = np.ascontiguousarray(data).reshape(-1, order="F")
    if flat.size != npoints * ncomp:
        raise VTKFormatError(
            "payload size mismatch: %d values for %d points x %d comps"
            % (flat.size, npoints, ncomp)
        )
    payload = flat.astype(disk_dtype, copy=False).tobytes()

    # ---- trailer -------------------------------------------------------
    tail = b""
    if trailing_newline:
        tail += b"\n"
    if lookup_table:
        tail += ("LOOKUP_TABLE lookup_table %d\n" % (len(lookup_table) // 4)).encode(
            "latin-1"
        )
        tail += bytes(lookup_table)
        tail += b"\n"

    path = os.fspath(path)
    with open(path, "wb") as fh:
        fh.write(blob)
        fh.write(payload)
        fh.write(tail)
    return path
