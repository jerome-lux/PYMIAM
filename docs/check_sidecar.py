#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Numerical verification of the sidecar layer (`pymiam.run/1`).

This script is the proof that the feature does what it promises. It is
not in `tests/` (the suite is owned by the non-regression agent) and it
has no dependency on `pytest`: it runs as-is.

    python docs/check_sidecar.py

What it verifies, in order:

  1. round trip ``write_run_metadata`` -> ``read_run_metadata``: the
     re-read dict is **identical** to the JSON written on disk;
  2. ``verify_run_metadata`` **detects** a modified image (same shape,
     one single byte changed): different sha256, ``ok: false``. A check
     that cannot fail is worth nothing, so a byte of a copy is really
     modified, the failure is verified, then the byte is restored and
     re-verified;
  3. the same check **accepts** an unchanged image;
  4. end-to-end screen: field + sidecar written in a temporary folder,
     read back, then **replayed from the JSON alone**. If the sidecar's
     parameters were not enough to reconstruct the call, this test
     would prove it;
  5. ``import pymiam`` still OK (and the `local_orientations` module
     still has no optional dependency at module level);
  6. output of ``main()`` on a small volume, with sidecar written then
     read back, and verification of the three output formats +
     ``--nometa``.

The ``pytest`` suite is **not** run here: it is being rewritten by
another agent. Run it separately (see the milestone report).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

PYTHON = sys.executable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import pymiam                                                   # noqa: E402
from pymiam import io as pymio                                  # noqa: E402
from pymiam import local_orientations as lo                     # noqa: E402

_FAILURES = []


def _is_hdf5(ext):
    return ext.lower() in (".h5", ".hdf5")


def check(label, condition, detail=""):
    status = "OK  " if condition else "FAIL"
    print("  [{0}] {1}{2}".format(status, label,
                                  (" -- " + detail) if detail else ""))
    if not condition:
        _FAILURES.append(label)
    return bool(condition)


def synthetic_volume(n=41, radius=13.0, pad=0):
    """Cylinder along z, uint8 0/1, optionally surrounded by `pad` of
    background.

    `pad=0` by default: the raw volume is what the sidecar must
    describe, background border **before** compute included. It is
    `pad_before_compute=1` that adds the border, and that is the
    number we want to see in the JSON.
    """
    grid = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    xx, yy, zz = np.meshgrid(grid, grid, grid, indexing="ij")
    inside = (xx ** 2 + yy ** 2) <= radius ** 2
    vol = inside.astype(np.uint8)
    return pymio.pad_array(vol, pad, 0)


# ---------------------------------------------------------------------------
# 1. Round trip write -> read
# ---------------------------------------------------------------------------

def test_roundtrip(tmpdir):
    print("\n1. Round trip write_run_metadata -> read_run_metadata")
    path = os.path.join(tmpdir, "SCALAR-R2-toto.vtk")
    meta = pymio.build_run_metadata(
        parameters={"rank": 2, "mode": "length", "n_dir": 2,
                    "smooth": False, "smoothsize": 1,
                    "parallel": True, "smooth_iter": 1,
                    "dtype": "float32", "list_of_coords": None},
        input_path=os.path.join(tmpdir, "vol.npy"),
        input_array=synthetic_volume(), pad_before_compute=1)

    written = pymio.write_run_metadata(path, meta)
    check("the sidecar is written at the root of the base name",
          os.path.basename(written) == "SCALAR-R2-toto.json", written)

    with open(written, "r", encoding="utf-8") as handle:
        on_disk = json.load(handle)
    reread = pymio.read_run_metadata(written)
    check("read_run_metadata(written) == json read from disk",
          reread == on_disk)
    check("round trip without loss: written content == re-read content",
          reread == json.loads(json.dumps(meta)))
    check("read from the OUTPUT path (not the .json)",
          pymio.read_run_metadata(path) == on_disk)

    # The two secrets of the story are really there.
    info = reread["input"]
    check("input.sha256 present (64 hex)", len(info.get("sha256", "")) == 64)
    check("input.pad_before_compute == 1", info.get("pad_before_compute") == 1)
    check("input.shape (before border) != input.padded_shape (after border)",
          info["shape"] == [41, 41, 41] and info["padded_shape"] == [43] * 3,
          "shape={0} padded_shape={1}".format(info["shape"],
                                               info["padded_shape"]))
    check("environment.numba_threads measured and > 0",
          isinstance(reread["environment"]["numba_threads"], int)
          and reread["environment"]["numba_threads"] > 0,
          "numba_threads={0}".format(reread["environment"]["numba_threads"]))
    check("list_of_coords == 'auto', never a list of triplets",
          reread["parameters"]["list_of_coords"] == "auto")
    return written


# ---------------------------------------------------------------------------
# 2 + 3. verify_run_metadata: failure on modified image, success on intact one
# ---------------------------------------------------------------------------

def test_verify_detects_change(tmpdir):
    print("\n2/3. verify_run_metadata: failure on modified image, "
          "success on intact one")
    vol = synthetic_volume()
    src = os.path.join(tmpdir, "source.npy")
    work = os.path.join(tmpdir, "work.npy")           # temporary copy
    np.save(src, vol)
    shutil.copyfile(src, work)

    meta = pymio.build_run_metadata(parameters={"rank": 2,
                                                "mode": "length",
                                                "n_dir": 2,
                                                "list_of_coords": None},
                                    input_path=work, input_array=vol,
                                    pad_before_compute=1)
    sidecar = pymio.write_run_metadata(src, meta)   # sidecar next to `src`

    # --- unchanged image -----------------------------------------------------
    report = pymio.read_run_metadata(sidecar) and pymio.verify_run_metadata(
        sidecar, input_path=work)
    check("unchanged image -> ok: true", report["ok"],
          "checked={0} skipped={1}".format(report["checked"],
                                           report["skipped"]))
    names_ok = {c["name"] for c in report["checks"] if c["ok"] is True}
    check("sha256 of the image AND of the file re-checked",
          {"input_sha256", "input_file_sha256"} <= names_ok,
          ", ".join(sorted(names_ok)))

    # --- ONE byte changed, same shape -----------------------------------------
    tampered = np.load(work)
    index = (0, 0, 0)                                  # a background voxel
    original_byte = int(tampered[index])
    tampered[index] = 255 - original_byte if original_byte != 255 else 254
    np.save(work, tampered)

    bad = pymio.verify_run_metadata(sidecar, input_path=work)
    check("modified image (same shape, 1 byte) -> ok: false", not bad["ok"])
    digest = [c for c in bad["checks"] if c["name"] == "input_sha256"][0]
    check("input.sha256 reported as different", digest["ok"] is False,
          digest["detail"])
    filed = [c for c in bad["checks"] if c["name"] == "input_file_sha256"][0]
    check("input.file_sha256 reported as different", filed["ok"] is False,
          filed["detail"])
    shape = [c for c in bad["checks"] if c["name"] == "input_padded_shape"][0]
    check("the shape, on the other hand, is unchanged (it is the content "
          "that moved)",
          shape["ok"] is True, shape["detail"])
    strict = pymio.verify_run_metadata(sidecar, input_path=work, strict=True)
    check("strict=True also reports the failure", not strict["ok"],
          "checked={0} skipped={1}".format(strict["checked"],
                                           strict["skipped"]))

    # --- a change that normalization would erase -----------------------
    # 0-255 volume: passing 255 to 200 does not change the thresholded
    # image, so input.sha256 must stay identical -- which is exactly why
    # input.file_sha256 exists in addition.
    grey = (synthetic_volume() * 200).astype(np.uint8)
    grey[0, 0, 0] = 255
    grey_path = os.path.join(tmpdir, "grey.npy")
    np.save(grey_path, grey)
    grey_meta = pymio.build_run_metadata(
        parameters={"rank": 2, "mode": "length", "n_dir": 2,
                    "list_of_coords": None},
        input_path=grey_path, input_array=grey, pad_before_compute=1)
    grey_sidecar = pymio.write_run_metadata(grey_path, grey_meta)
    check("0-255 image -> 'threshold' normalization",
          grey_meta["input"]["normalization"] == "threshold",
          grey_meta["input"]["normalization"])
    before = pymio.verify_run_metadata(grey_sidecar, input_path=grey_path)
    noisy = grey.copy()
    noisy[0, 0, 0] = 200                       # invisible after thresholding
    noisy_path = os.path.join(tmpdir, "grey_modified.npy")
    np.save(noisy_path, noisy)
    still_same_array = pymio.rebuild_input(grey_meta, grey_path).tobytes() \
        == pymio.rebuild_input(grey_meta, noisy_path).tobytes()
    after = pymio.verify_run_metadata(grey_sidecar, input_path=noisy_path)
    check("255 -> 200 : input.sha256 sees nothing (the thresholded image "
          "is the same)", still_same_array)
    check("255 -> 200 : input.file_sha256 sees it, ok: false",
          not after["ok"] and before["ok"],
          "before ok={0}, after ok={1}".format(before["ok"], after["ok"]))

    # --- restore the clean state ---------------------------------------------
    shutil.copyfile(src, work)
    restored = pymio.verify_run_metadata(sidecar, input_path=work)
    check("after restoring the byte -> ok: true again", restored["ok"])
    return sidecar


# ---------------------------------------------------------------------------
# 4. End to end: sidecar -> exact reconstruction of the call
# ---------------------------------------------------------------------------

def call_from_metadata(meta, input_path):
    """Rebuild the `local_orientation_field` call from the sidecar alone.

    Only `list_of_coords` needs a translation: `"auto"` -> `None`
    (every voxel of the object). This is the direct consequence of the
    "never 78,722 triplets in the JSON" rule: the selection is
    described, not copied.
    """
    params = dict(meta["parameters"])
    if params.get("list_of_coords") == "auto":
        params["list_of_coords"] = None
    img = pymio.rebuild_input(meta, input_path)
    return lo.local_orientation_field(img=img, **params)


def test_end_to_end(tmpdir):
    print("\n4. End to end: field + sidecar, read back, replay from JSON")
    src = os.path.join(tmpdir, "input.npy")
    vol = synthetic_volume()
    np.save(src, vol)

    parameters = {"rank": 2, "mode": "length", "n_dir": 2, "smooth": False,
                  "smoothsize": 1, "parallel": True, "smooth_iter": 1,
                  "dtype": "float32", "list_of_coords": "auto"}
    meta = pymio.build_run_metadata(parameters=parameters, input_path=src,
                                    input_array=vol, pad_before_compute=1,
                                    pad_value=0)
    img = pymio.rebuild_input(meta, src)
    check("rebuild_input gives back the exact bordered image",
          np.array_equal(img, pymio.pad_array(vol, 1, 0))
          and img.shape == (43, 43, 43),
          "shape {0}".format(img.shape))

    x, y, z, scalars = lo.local_orientation_field(
        img=img, rank=2, mode="length", n_dir=2)

    for ext, label in ((".vtk", "vtk (2 files)"), (".h5", "hdf5 (1 file)")):
        out = os.path.join(tmpdir, "field" + ext)
        written = pymio.write_orientation_field(out, x, y, z, scalars, meta)
        sidecar = written["metadata"]
        check("{0} : sidecar at the base name of the output".format(label),
              sidecar == os.path.splitext(out)[0] + ".json",
              os.path.basename(sidecar))

        read_meta = pymio.read_run_metadata(sidecar)
        check("{0} : outputs.vector.sha256 recorded".format(label),
              len(read_meta["outputs"]["vector"]["sha256"]) == 64)

        # In hdf5 both fields are two datasets of the same file: they
        # must be named, `read_*_field` never guesses (cf. API.md 9.3).
        vec_ds = "vectors" if _is_hdf5(ext) else None
        sca_ds = "scalars" if _is_hdf5(ext) else None
        rx, ry, rz = pymio.read_vector_field(written["vector"], dataset=vec_ds)
        rs = pymio.read_scalar_field(written["scalar"], dataset=sca_ds)
        same = all(np.array_equal(a, b) for a, b in
                   ((rx, x), (ry, y), (rz, z), (rs, scalars)))
        check("{0} : read back of the field, identical bit for bit".format(label),
              same)

        # --- THE test that gives the feature its meaning -------------------------
        x2, y2, z2, s2 = call_from_metadata(read_meta, src)
        identical = (np.array_equal(x, x2) and np.array_equal(y, y2)
                     and np.array_equal(z, z2)
                     and np.array_equal(scalars, s2))
        delta = max(float(np.max(np.abs(a.astype(np.float64) - b)))
                    for a, b in ((x, x2), (y, y2), (z, z2), (scalars, s2)))
        check("{0} : replay from the JSON -> identical result".format(label),
              identical, "max gap = {0!r}".format(delta))

        report = pymio.verify_run_metadata(
            sidecar, input_path=src,
            output_paths={"vector": written["vector"],
                          "scalar": written["scalar"]})
        check("{0} : verify_run_metadata(strict=False) ok".format(label),
              report["ok"], "checked={0} skipped={1}".format(
                  report["checked"], report["skipped"]))
        strict = pymio.verify_run_metadata(
            sidecar, input_path=src,
            output_paths={"vector": written["vector"],
                          "scalar": written["scalar"]}, strict=True)
        check("{0} : verify_run_metadata(strict=True) ok, 0 skipped".format(label),
              strict["ok"], "checked={0} skipped={1}".format(
                  strict["checked"], strict["skipped"]))

        # A sidecar without the input file cannot check everything: it
        # must say so (skipped checks), not declare "ok" on nothing.
        partial = pymio.verify_run_metadata(sidecar)
        check("{0} : without input_path, the infeasible checks are "
              "reported".format(label),
              partial["skipped"] > 0
              and partial["checked"] < strict["checked"],
              "checked={0} skipped={1} ok={2}".format(
                  partial["checked"], partial["skipped"], partial["ok"]))
        check("{0} : strict=True refuses a partial check".format(label),
              not pymio.verify_run_metadata(sidecar, strict=True)["ok"])


# ---------------------------------------------------------------------------
# 5. import pymiam
# ---------------------------------------------------------------------------

def test_imports():
    print("\n5. Imports")
    result = subprocess.run(
        [PYTHON, "-c",
         "import pymiam; "
         "from pymiam import local_orientations as lo; "
         "print('ok', pymiam.__name__, lo.local_orientation_field.__name__)"],
        capture_output=True, text=True)
    check("import pymiam + local_orientations", result.returncode == 0,
          result.stdout.strip() or result.stderr.strip()[-200:])
    result = subprocess.run(
        [PYTHON, "-W", "error::RuntimeWarning", "-c",
         "import pymiam; print(pymiam.write_run_metadata.__name__)"],
        capture_output=True, text=True)
    check("import pymiam without RuntimeWarning (no missing optional "
          "dependency)",
          result.returncode == 0 and "write_run_metadata" in result.stdout,
          result.stdout.strip() or result.stderr.strip()[-200:])
    result = subprocess.run(
        [PYTHON, "-c",
         "import sys;"
         "from pymiam import local_orientations as lo;"
         "print([m for m in ('vtk','h5py','cupy','mayavi') if m in sys.modules])"],
        capture_output=True, text=True)
    check("local_orientations imports no optional dependency at "
          "module level", result.stdout.strip() == "[]",
          result.stdout.strip())


# ---------------------------------------------------------------------------
# 6. Output of main()
# ---------------------------------------------------------------------------

def test_cli(tmpdir):
    print("\n6. main() : writing + sidecar + read back")
    src = os.path.join(tmpdir, "volume-cli.npy")
    vol = synthetic_volume(n=33, radius=9.0, pad=0)
    np.save(src, vol)

    here = os.getcwd()
    os.chdir(tmpdir)
    try:
        for args, ext in ((["--output", "out.vtk"], ".vtk"),
                          (["--output", "out.h5"], ".h5")):
            label = "main() --output out{0}".format(ext)
            argv = ["--input", "volume-cli.npy", "--ndir", "2", "--rank", "2"] + args
            lo.main(argv)
            base = os.path.join(tmpdir, "FIELD-R2-out")
            # hdf5: a single file, two datasets. Otherwise: two files.
            if _is_hdf5(ext):
                written = {"vector": base + ext, "scalar": base + ext,
                           "metadata": base + ".json"}
            else:
                written = {"vector": base + "-vectors" + ext,
                           "scalar": base + "-scalars" + ext,
                           "metadata": base + ".json"}
            check("{0} : the three files exist".format(label),
                  all(os.path.isfile(p) for p in written.values()),
                  ", ".join(os.path.basename(p) for p in written.values()))
            meta = pymio.read_run_metadata(written["metadata"])
            check("{0} : sidecar read back, schema {1}".format(
                      label, meta["schema"]),
                meta["schema"] == pymio.METADATA_SCHEMA)
            check("{0} : parameters.n_dir == 2 (and not the argparse "
                  "default hiding n_dir)".format(label),
                  meta["parameters"]["n_dir"] == 2)
            check("{0} : input.pad_before_compute == 1".format(label),
                  meta["input"]["pad_before_compute"] == 1,
                  "padded_shape={0}".format(meta["input"]["padded_shape"]))
            check("{0} : input.sha256 = sha256 of the replayed image".format(label),
                  pymio.image_digest(pymio.rebuild_input(meta, "volume-cli.npy"))
                  == meta["input"]["sha256"])
            report = pymio.verify_run_metadata(written["metadata"],
                                               input_path="volume-cli.npy")
            check("{0} : verify ok".format(label), report["ok"],
                  "checked={0} skipped={1}".format(report["checked"],
                                                   report["skipped"]))
            scalars = pymio.read_scalar_field(
                written["scalar"],
                dataset="scalars" if _is_hdf5(ext) else None)
            check("{0} : scalar field read back, shape {1}".format(
                      label, scalars.shape),
                  scalars.shape == vol.shape and np.count_nonzero(scalars) > 0,
                  "non-zero = {0}".format(int(np.count_nonzero(scalars))))

        # --nometa : the field alone, no sidecar
        lo.main(["--input", "volume-cli.npy", "--output", "bare.h5", "--nometa"])
        check("--nometa : writes the field, no .json",
              os.path.isfile(os.path.join(tmpdir, "FIELD-R2-bare.h5"))
              and not os.path.isfile(os.path.join(tmpdir, "FIELD-R2-bare.json")))

        # --box : the sub-volume is replayable too
        lo.main(["--input", "volume-cli.npy", "--output", "box.vtk",
                 "--box", "4", "20", "4", "20", "4", "20"])
        # The historical `BOX[4:20x...]` tag is invalid under Windows
        # (`:` and `[]`): vtk failed silently, so the tag is sanitized.
        box_files = [name for name in os.listdir(tmpdir)
                     if name.startswith("FIELD-R2-BOX") and name.endswith(".json")]
        check("--box : the output name is sanitized (valid Windows name)",
              len(box_files) == 1
              and not any(c in box_files[0] for c in '<>:"/\\|?*'),
              ", ".join(box_files) or "(no .json)")
        box_meta = pymio.read_run_metadata(os.path.join(tmpdir, box_files[0]))
        check("--box recorded in input.box", box_meta["input"]["box"]
              == [4, 20, 4, 20, 4, 20], str(box_meta["input"]["box"]))
        rebuilt = pymio.rebuild_input(box_meta, "volume-cli.npy")
        check("--box : rebuild_input replays the sub-volume + the border",
              rebuilt.shape == (18, 18, 18), str(rebuilt.shape))

        # Validation: no more UnboundLocalError, an explicit message.
        # A `.txt` **present**: this is the case that triggered the
        # `print("Unrecognized file extension")` then the
        # UnboundLocalError.
        with open(os.path.join(tmpdir, "not-an-image.txt"), "w") as handle:
            handle.write("this is not an image\n")

        for bad_args, fragment in (
                (["--input", "missing.npy"], "not found"),
                (["--input", "not-an-image.txt"], "extension"),
                (["--input", "volume-cli.npy", "--ndir", "0"], "--ndir"),
                (["--input", "volume-cli.npy", "--rank", "5"], "--rank"),
                (["--input", "volume-cli.npy", "--output", "x.mhd"],
                 "extension"),
                (["--input", "volume-cli.npy", "--box", "10", "5", "0", "5",
                  "0", "5"], "--box"),
                (["--input", "volume-cli.npy", "--output", "a:b.vtk"],
                 "output name"),
                (["--input", "volume-cli.npy", "--output", "a<b.vtk"],
                 "forbidden"),
                (["--input", "volume-cli.npy", "--mode", "nope"],
                 "--mode")):
            proc = subprocess.run(
                [PYTHON, "-m", "pymiam.local_orientations"]
                + bad_args, capture_output=True, text=True, cwd=tmpdir,
                env=dict(os.environ, PYTHONPATH=PROJECT_ROOT))
            message = proc.stderr.strip().splitlines()[-1] if proc.stderr else ""
            check("CLI refuses cleanly : {0}".format(" ".join(bad_args)),
                  proc.returncode == 2 and fragment in message,
                  "code={0} | {1}".format(proc.returncode, message[-90:]))
    finally:
        os.chdir(here)


def main():
    print("Verification of the pymiam.run/1 sidecar layer")
    tmpdir = tempfile.mkdtemp(prefix="pymiam-sidecar-")
    print("temporary folder : {0}".format(tmpdir))
    try:
        test_roundtrip(tmpdir)
        test_verify_detects_change(tmpdir)
        test_end_to_end(tmpdir)
        test_imports()
        test_cli(tmpdir)
    finally:
        print("\nproduced files :")
        for name in sorted(os.listdir(tmpdir)):
            size = os.path.getsize(os.path.join(tmpdir, name))
            print("   {0:60s} {1:9d} B".format(name, size))
        shutil.rmtree(tmpdir, ignore_errors=True)

    print("\n" + "=" * 72)
    if _FAILURES:
        print("{0} CHECK(S) FAILED :".format(len(_FAILURES)))
        for name in _FAILURES:
            print("  - {0}".format(name))
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
