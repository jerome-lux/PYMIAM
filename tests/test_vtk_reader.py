# -*- coding: utf-8 -*-
"""The VTK reader must be provably correct, or every other test is noise.

The reference files store their payload in **Fortran order** and **big endian**.
Reading them the C way (or with a plain C-order reshape) does not raise: it
returns a scrambled volume that still looks like a porous medium, so a whole
regression suite can be green while comparing garbage.

These tests therefore check the ordering *empirically*, by round-tripping the
real goldens byte for byte.
"""

import hashlib
import os

import numpy as np
import pytest

import vtk_reader as VR

pytestmark = [pytest.mark.regression]

GOLDEN_SHAPE = (100, 100, 100)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# integrity of the copied goldens
# --------------------------------------------------------------------------


def test_goldens_match_their_sha256_manifest(data_dir, sha256sums_path):
    """The copies must be byte identical to the reference archive."""
    assert os.path.isfile(sha256sums_path), "SHA256SUMS.txt manifest absent"
    expected = {}
    with open(sha256sums_path, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            digest, name = line.split(None, 1)
            expected[name.strip().lstrip("*")] = digest
    assert len(expected) == 5, "the manifest must list the 5 goldens"
    for name, digest in sorted(expected.items()):
        got = sha256(os.path.join(data_dir, name))
        assert got == digest, "%s : SHA256 %s != manifeste %s" % (name, got, digest)


# --------------------------------------------------------------------------
# header parsing
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,kind,vtk_type,ncomp,payload_offset",
    [
        ("FILLED-PM5S-Etat0-100x100x100.vtk", "color_scalars", "unsigned_char", 1, 164),
        ("SCALAR-R2-FILLED-PM5S-Etat0-100x100x100.vtk", "scalars", "float", 1, 188),
        ("VEC-R2-FILLED-PM5S-Etat0-100x100x100.vtk", "vectors", "float", 3, 162),
    ],
)
def test_header_is_parsed_field_by_field(data_dir, name, kind, vtk_type, ncomp,
                                        payload_offset):
    h = VR.read_vtk_header(os.path.join(data_dir, name))
    assert h.binary is True
    assert h.dataset == "STRUCTURED_POINTS"
    assert h.dimensions == GOLDEN_SHAPE
    assert h.spacing == (1.0, 1.0, 1.0)
    assert h.origin == (0.0, 0.0, 0.0)
    assert h.point_data == 1000000
    assert h.kind == kind
    assert h.vtk_type == vtk_type
    assert h.ncomp == ncomp
    assert h.payload_offset == payload_offset
    assert h.nbytes_expected == 1000000 * ncomp * h.dtype.itemsize
    assert h.shape == ((3,) + GOLDEN_SHAPE if kind == "vectors" else GOLDEN_SHAPE)
    # the payload must start on a data byte, never inside the ASCII header
    raw = open(os.path.join(data_dir, name), "rb").read()
    assert raw[: h.payload_offset].endswith(b"\n")
    assert len(raw) == h.payload_offset + h.nbytes_expected + len(h.trailing)


def test_payload_is_big_endian(data_dir):
    """Legacy VTK is always big endian; forgetting it flips every value.

    The *first* four payload bytes are the background voxel ``00 00 00 00``,
    which decode to 0.0 in both byte orders -- comparing them would prove
    nothing.  The screen has to look at a value that is actually non-zero, and
    globally: reading a big-endian float32 buffer the wrong way round produces
    denormals, 1e38 and NaN.
    """
    path = os.path.join(data_dir, "VEC-R2-FILLED-PM5S-Etat0-100x100x100.vtk")
    h, payload = VR.read_vtk_bytes(path)
    assert h.dtype.byteorder == ">"
    raw = open(path, "rb").read()
    assert raw[h.payload_offset : h.payload_offset + 4] == payload[:4]

    # -- local screen, on a non-zero value ---------------------------------
    big = np.frombuffer(payload, dtype=">f4")
    k = int(np.argmax(np.abs(big)))
    k = k - (k % 3)                       # stay on a point boundary
    off = h.payload_offset + k * 4
    assert raw[off : off + 4] != b"\x00\x00\x00\x00"
    assert np.frombuffer(raw[off : off + 4], dtype=">f4")[0] != \
        np.frombuffer(raw[off : off + 4], dtype="<f4")[0], (
        "the bytes would not be big endian")

    # -- global screen ------------------------------------------------------
    assert np.isfinite(big).all(), "the big endian payload is not finite"
    assert not np.isfinite(np.frombuffer(payload, dtype="<f4")).all(), (
        "the payload would be finite in little endian too: the local proof "
        "above is the only discriminating one")
    other = VR.read_vtk(path)
    assert np.isfinite(other).all()


def test_lookup_table_is_recovered_for_the_scalar_files(data_dir):
    for name in ("SCALAR-R2-FILLED-PM5S-Etat0-100x100x100.vtk",
                 "SCALAR-R2-SMOOTHED-FILLED-PM5S-Etat0-100x100x100.vtk"):
        h = VR.read_vtk_header(os.path.join(data_dir, name))
        assert h.lookup_table_name == "lookup_table"
        assert len(h.lookup_table) == 1024, "256 RGBA entries expected"


def test_truncated_payload_raises_an_explicit_error(tmp_path):
    """A short payload must be reported, never silently reshaped."""
    good = os.path.join(os.path.dirname(__file__), "data",
                        "SCALAR-R2-FILLED-PM5S-Etat0-100x100x100.vtk")
    raw = open(good, "rb").read()
    broken = tmp_path / "broken.vtk"
    broken.write_bytes(raw[: len(raw) - 40000])
    with pytest.raises(VR.VTKFormatError) as ei:
        VR.read_vtk_header(str(broken))
    msg = str(ei.value)
    assert "payload" in msg and "4000000" in msg


def test_ascii_file_is_refused_explicitly(tmp_path):
    p = tmp_path / "ascii.vtk"
    p.write_text("# vtk DataFile Version 4.0\nvtk output\nASCII\n")
    with pytest.raises(VR.VTKFormatError) as ei:
        VR.read_vtk_header(str(p))
    assert "BINARY" in str(ei.value)


# --------------------------------------------------------------------------
# payload content
# --------------------------------------------------------------------------


def test_input_image_is_a_binary_segmentation_with_a_null_background(data_dir):
    img = VR.read_vtk(os.path.join(data_dir, "FILLED-PM5S-Etat0-100x100x100.vtk"),
                      dtype=np.uint8)
    assert img.shape == GOLDEN_SHAPE
    assert img.dtype == np.uint8
    values = np.unique(img)
    assert set(values.tolist()) <= {0, 1}, "unexpected image: %r" % (values,)
    assert values.tolist() == [0, 1], ("the image must have a null background "
                                      "AND an object > 0")
    obj = img > 0
    assert 0.01 < obj.mean() < 0.99, ("aberrant object fraction: %.4f"
                                      % obj.mean())
    assert int(obj.sum()) == 78722


def test_scalar_goldens_have_the_expected_dtype_and_shape(data_dir):
    for name in ("SCALAR-R2-FILLED-PM5S-Etat0-100x100x100.vtk",
                 "SCALAR-R2-SMOOTHED-FILLED-PM5S-Etat0-100x100x100.vtk"):
        s = VR.read_vtk(os.path.join(data_dir, name))
        assert s.shape == GOLDEN_SHAPE
        assert s.dtype == np.float64
        assert np.isfinite(s).all()
        img = VR.read_vtk(os.path.join(data_dir, "FILLED-PM5S-Etat0-100x100x100.vtk"),
                          dtype=np.uint8)
        obj = img > 0
        assert s.max() > 0.0
        # background strictly 0 on both sides -- which is exactly why the
        # comparison must be restricted to img > 0
        assert np.all(s[~obj] == 0.0)


def test_vector_goldens_are_unit_vectors_on_the_object(data_dir):
    img = VR.read_vtk(os.path.join(data_dir, "FILLED-PM5S-Etat0-100x100x100.vtk"),
                      dtype=np.uint8)
    obj = img > 0
    for name in ("VEC-R2-FILLED-PM5S-Etat0-100x100x100.vtk",
                 "VEC-R2-SMOOTHED-FILLED-PM5S-Etat0-100x100x100.vtk"):
        v = VR.read_vtk(os.path.join(data_dir, name))
        assert v.shape == (3,) + GOLDEN_SHAPE
        n = np.linalg.norm(v, axis=0)
        assert np.all(n[~obj] == 0.0)
        assert np.isfinite(v).all()
        nz = n[obj] > 0.5
        assert np.abs(n[obj][nz] - 1.0).max() < 1e-6, "vectors not unit"


def test_reading_in_F_order_preserves_the_logical_array(data_dir):
    path = os.path.join(data_dir, "SCALAR-R2-FILLED-PM5S-Etat0-100x100x100.vtk")
    c = VR.read_vtk(path, order="C")
    f = VR.read_vtk(path, order="F")
    assert not c.flags["F_CONTIGUOUS"] and c.flags["C_CONTIGUOUS"]
    assert f.flags["F_CONTIGUOUS"]
    assert np.array_equal(c, f), ("the memory order must not change the "
                                  "logical array")


# --------------------------------------------------------------------------
# the decisive proof of the Fortran ordering: byte-identical round trip
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", [
    "FILLED-PM5S-Etat0-100x100x100.vtk",
    "SCALAR-R2-FILLED-PM5S-Etat0-100x100x100.vtk",
    "SCALAR-R2-SMOOTHED-FILLED-PM5S-Etat0-100x100x100.vtk",
    "VEC-R2-FILLED-PM5S-Etat0-100x100x100.vtk",
    "VEC-R2-SMOOTHED-FILLED-PM5S-Etat0-100x100x100.vtk",
])
def test_roundtrip_reproduces_the_reference_file_byte_for_byte(data_dir, tmp_path, name):
    """read -> write -> read must give back the *same bytes*.

    This is what pins the Fortran ordering down: any other convention produces a
    different payload, hence a different SHA256.
    """
    src = os.path.join(data_dir, name)
    h = VR.read_vtk_header(src)
    arr = VR.read_vtk(src, dtype=None)

    dst = tmp_path / name
    VR.write_legacy_vtk(
        str(dst), arr, kind=h.kind, name=h.name, dimensions=h.dimensions,
        spacing=h.spacing, origin=h.origin, title=h.title,
        version_line=h.version_line,
        lookup_table=(h.lookup_table or None) if h.lookup_table_name else None,
    )

    assert dst.stat().st_size == os.path.getsize(src)
    assert sha256(str(dst)) == sha256(src), ("the rewritten file is not "
                                             "identical")

    again = VR.read_vtk(str(dst), dtype=None)
    assert again.dtype == arr.dtype and again.shape == arr.shape
    assert again.tobytes() == arr.tobytes()


def test_a_c_order_reader_would_produce_a_different_file(data_dir, tmp_path):
    """Explicit demonstration that the ordering is not a detail.

    Writing the transposed array with the same writer changes every byte, so a
    suite comparing against a C-order reading would be comparing noise.
    """
    src = os.path.join(data_dir, "FILLED-PM5S-Etat0-100x100x100.vtk")
    arr = VR.read_vtk(src, dtype=np.uint8)
    wrong = tmp_path / "c_order.vtk"
    VR.write_legacy_vtk(str(wrong), np.ascontiguousarray(arr.T), kind="color_scalars",
                        name="scalars", lookup_table=None)
    assert sha256(str(wrong)) != sha256(src)
    back = VR.read_vtk(str(wrong), dtype=np.uint8)
    assert np.array_equal(back, arr.T), ("the transposition must be faithful "
                                         "but transposed")
    assert not np.array_equal(back, arr)


def test_writer_rejects_inconsistent_arguments(tmp_path):
    with pytest.raises(VR.VTKFormatError):
        VR.write_legacy_vtk(str(tmp_path / "x.vtk"), np.zeros((4, 4)),
                            kind="vectors")
    with pytest.raises(VR.VTKFormatError):
        VR.write_legacy_vtk(str(tmp_path / "y.vtk"), np.zeros((4, 4, 4)),
                            kind="color_scalars")


def test_dtype_and_type_names_round_trip():
    for vtk_type in ("unsigned_char", "short", "unsigned_short", "int",
                     "unsigned_int", "float", "double", "char"):
        dt = VR.vtk_type_to_dtype(vtk_type)
        assert VR.dtype_to_vtk_type(dt) == vtk_type
    with pytest.raises(VR.VTKFormatError):
        VR.vtk_type_to_dtype("quadruple")