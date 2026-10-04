#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Verification numerique de la couche sidecar (`pymiam.run/1`).

Ce script est la preuve que la feature fait ce qu'elle promet. Il n'est pas
dans `tests/` (la suite est la propriete de l'agent non-regression) et il n'a
aucune dependance a `pytest` : il s'execute tel quel.

    C:\\Users\\jerom\\miniforge3\\envs\\pytorch\\python.exe docs\\check_sidecar.py

Ce qu'il verifie, dans l'ordre :

  1. aller-retour ``write_run_metadata`` -> ``read_run_metadata`` : le dict relu
     est **identique** au JSON ecrit sur le disque ;
  2. ``verify_run_metadata`` **detecte** une image modifiee (meme forme, un seul
     octet change) : sha256 different, ``ok: false``. Un controle qui ne peut pas
     echouer ne vaut rien, donc on modifie reellement un octet d'une copie, on
     verifie l'echec, puis on restaure l'octet et on reverifie ;
  3. le meme controle **accepte** une image inchangee ;
  4. ecran de bout en bout : champ + sidecar ecrits dans un dossier temporaire,
     relus, puis **rejoues depuis le seul JSON**. Si les parametres du sidecar ne
     suffisaient pas a reconstruire l'appel, ce test le prouverait ;
  5. ``import pymiam`` toujours OK (et le module `local_orientations` n'a toujours
     aucune dependance optionnelle au niveau module) ;
  6. sortie de ``main()`` sur un petit volume, avec sidecar ecrit puis relu, et
     verification des trois formats de sortie + ``--nometa``.

La suite ``pytest`` n'est **pas** lancee ici : elle est en cours de reecriture
par un autre agent. La lancer separement (cf. le rapport de jalon).
"""

from __future__ import division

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
from pymiam import io as pymio                                   # noqa: E402
from pymiam.TODOconvert_from27_to_3 import local_orientations as lo  # noqa: E402

_FAILURES = []


def _is_hdf5(ext):
    return ext.lower() in (".h5", ".hdf5")


def check(label, condition, detail=""):
    status = "OK  " if condition else "ECHEC"
    print("  [{0}] {1}{2}".format(status, label,
                                  (" -- " + detail) if detail else ""))
    if not condition:
        _FAILURES.append(label)
    return bool(condition)


def synthetic_volume(n=41, radius=13.0, pad=0):
    """Cylindre selon z, uint8 0/1, eventuellement entoure de `pad` de fond.

    `pad=0` par defaut : le volume brut est ce que le sidecar doit decrire,
    bord **avant** calcul compris. C'est `pad_before_compute=1` qui ajoute le
    bord, et c'est ce nombre qu'on veut voir dans le JSON.
    """
    grid = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    xx, yy, zz = np.meshgrid(grid, grid, grid, indexing="ij")
    inside = (xx ** 2 + yy ** 2) <= radius ** 2
    vol = inside.astype(np.uint8)
    return pymio.pad_array(vol, pad, 0)


# ---------------------------------------------------------------------------
# 1. Aller-retour write -> read
# ---------------------------------------------------------------------------

def test_roundtrip(tmpdir):
    print("\n1. Aller-retour write_run_metadata -> read_run_metadata")
    path = os.path.join(tmpdir, "SCALAR-R2-toto.vtk")
    meta = pymio.build_run_metadata(
        parameters={"rank": 2, "radius": "length", "n_dir": 2,
                    "smooth": False, "smoothsize": 1,
                    "smooth_radius_mode": "no", "parallel": True,
                    "smooth_iter": 1, "dtype": "float32",
                    "list_of_coords": None},
        input_path=os.path.join(tmpdir, "vol.npy"),
        input_array=synthetic_volume(), pad_before_compute=1)

    written = pymio.write_run_metadata(path, meta)
    check("le sidecar est ecrit a la racine du nom de base",
          os.path.basename(written) == "SCALAR-R2-toto.json", written)

    with open(written, "r", encoding="utf-8") as handle:
        on_disk = json.load(handle)
    reread = pymio.read_run_metadata(written)
    check("read_run_metadata(written) == json lu sur le disque",
          reread == on_disk)
    check("aller-retour sans perte : contenu ecrit == contenu relu",
          reread == json.loads(json.dumps(meta)))
    check("lecture a partir du chemin de SORTIE (pas du .json)",
          pymio.read_run_metadata(path) == on_disk)

    # Les deux secrets de l'histoire sont bien la.
    info = reread["input"]
    check("input.sha256 present (64 hex)", len(info.get("sha256", "")) == 64)
    check("input.pad_before_compute == 1", info.get("pad_before_compute") == 1)
    check("input.shape (avant bord) != input.padded_shape (apres bord)",
          info["shape"] == [41, 41, 41] and info["padded_shape"] == [43] * 3,
          "shape={0} padded_shape={1}".format(info["shape"],
                                               info["padded_shape"]))
    check("environment.numba_threads mesure et > 0",
          isinstance(reread["environment"]["numba_threads"], int)
          and reread["environment"]["numba_threads"] > 0,
          "numba_threads={0}".format(reread["environment"]["numba_threads"]))
    check("list_of_coords == 'auto', jamais une liste de triplets",
          reread["parameters"]["list_of_coords"] == "auto")
    return written


# ---------------------------------------------------------------------------
# 2 + 3. verify_run_metadata : echec sur image modifiee, succes sur image intacte
# ---------------------------------------------------------------------------

def test_verify_detects_change(tmpdir):
    print("\n2/3. verify_run_metadata : echec sur image modifiee, succes sur intacte")
    vol = synthetic_volume()
    src = os.path.join(tmpdir, "source.npy")
    work = os.path.join(tmpdir, "travail.npy")           # copie temporaire
    np.save(src, vol)
    shutil.copyfile(src, work)

    meta = pymio.build_run_metadata(parameters={"rank": 2, "radius": "length",
                                               "n_dir": 2,
                                               "list_of_coords": None},
                                    input_path=work, input_array=vol,
                                    pad_before_compute=1)
    sidecar = pymio.write_run_metadata(src, meta)   # sidecar a cote de `src`

    # --- image inchangee -----------------------------------------------------
    report = pymio.read_run_metadata(sidecar) and pymio.verify_run_metadata(
        sidecar, input_path=work)
    check("image inchangee -> ok: true", report["ok"],
          "checked={0} skipped={1}".format(report["checked"],
                                           report["skipped"]))
    names_ok = {c["name"] for c in report["checks"] if c["ok"] is True}
    check("sha256 de l'image ET du fichier recontroles",
          {"input_sha256", "input_file_sha256"} <= names_ok,
          ", ".join(sorted(names_ok)))

    # --- UN octet change, meme forme -----------------------------------------
    tampered = np.load(work)
    index = (0, 0, 0)                                  # un voxel de fond
    original_byte = int(tampered[index])
    tampered[index] = 255 - original_byte if original_byte != 255 else 254
    np.save(work, tampered)

    bad = pymio.verify_run_metadata(sidecar, input_path=work)
    check("image modifiee (meme forme, 1 octet) -> ok: false", not bad["ok"])
    digest = [c for c in bad["checks"] if c["name"] == "input_sha256"][0]
    check("input.sha256 signale comme different", digest["ok"] is False,
          digest["detail"])
    filed = [c for c in bad["checks"] if c["name"] == "input_file_sha256"][0]
    check("input.file_sha256 signale comme different", filed["ok"] is False,
          filed["detail"])
    shape = [c for c in bad["checks"] if c["name"] == "input_padded_shape"][0]
    check("la forme, elle, est inchangee (c'est bien le contenu qui a bouge)",
          shape["ok"] is True, shape["detail"])
    strict = pymio.verify_run_metadata(sidecar, input_path=work, strict=True)
    check("strict=True signale aussi l'echec", not strict["ok"],
          "checked={0} skipped={1}".format(strict["checked"],
                                            strict["skipped"]))

    # --- un changement que la normalisation effacerait -----------------------
    # Volume 0-255 : passer 255 en 200 ne change pas l'image seuilisee, donc
    # input.sha256 doit rester identique -- c'est exactement pourquoi
    # input.file_sha256 existe en plus.
    grey = (synthetic_volume() * 200).astype(np.uint8)
    grey[0, 0, 0] = 255
    grey_path = os.path.join(tmpdir, "gris.npy")
    np.save(grey_path, grey)
    grey_meta = pymio.build_run_metadata(
        parameters={"rank": 2, "radius": "length", "n_dir": 2,
                    "list_of_coords": None},
        input_path=grey_path, input_array=grey, pad_before_compute=1)
    grey_sidecar = pymio.write_run_metadata(grey_path, grey_meta)
    check("image 0-255 -> normalisation 'threshold'",
          grey_meta["input"]["normalization"] == "threshold",
          grey_meta["input"]["normalization"])
    before = pymio.verify_run_metadata(grey_sidecar, input_path=grey_path)
    noisy = grey.copy()
    noisy[0, 0, 0] = 200                       # invisible apres seuillage
    noisy_path = os.path.join(tmpdir, "gris_modifie.npy")
    np.save(noisy_path, noisy)
    still_same_array = pymio.rebuild_input(grey_meta, grey_path).tobytes() \
        == pymio.rebuild_input(grey_meta, noisy_path).tobytes()
    after = pymio.verify_run_metadata(grey_sidecar, input_path=noisy_path)
    check("255 -> 200 : input.sha256 ne voit rien (l'image seuilisee est la "
          "meme)", still_same_array)
    check("255 -> 200 : input.file_sha256 le voit, ok: false",
          not after["ok"] and before["ok"],
          "avant ok={0}, apres ok={1}".format(before["ok"], after["ok"]))

    # --- remise a l'etat propre ---------------------------------------------
    shutil.copyfile(src, work)
    restored = pymio.verify_run_metadata(sidecar, input_path=work)
    check("apres restauration de l'octet -> ok: true again", restored["ok"])
    return sidecar


# ---------------------------------------------------------------------------
# 4. Bout en bout : sidecar -> reconstruction exacte de l'appel
# ---------------------------------------------------------------------------

def call_from_metadata(meta, input_path):
    """Reconstruit l'appel de `local_orientation_field` depuis le seul sidecar.

    Seul `list_of_coords` a besoin d'une traduction : `"auto"` -> `None`
    (tous les voxels de l'objet). C'est la consequence directe de la regle
    « jamais 78 722 triplets dans le JSON » : la selection est decrite, pas
    copiee.
    """
    params = dict(meta["parameters"])
    if params.get("list_of_coords") == "auto":
        params["list_of_coords"] = None
    img = pymio.rebuild_input(meta, input_path)
    return lo.local_orientation_field(img=img, **params)


def test_end_to_end(tmpdir):
    print("\n4. Bout en bout : champ + sidecar, relecture, rejeu depuis le JSON")
    src = os.path.join(tmpdir, "entree.npy")
    vol = synthetic_volume()
    np.save(src, vol)

    parameters = {"rank": 2, "radius": "length", "n_dir": 2, "smooth": False,
                  "smoothsize": 1, "smooth_radius_mode": "no",
                  "parallel": True, "smooth_iter": 1, "dtype": "float32",
                  "list_of_coords": "auto"}
    meta = pymio.build_run_metadata(parameters=parameters, input_path=src,
                                    input_array=vol, pad_before_compute=1,
                                    pad_value=0)
    img = pymio.rebuild_input(meta, src)
    check("rebuild_input redonne l'image bordee exacte",
          np.array_equal(img, pymio.pad_array(vol, 1, 0))
          and img.shape == (43, 43, 43),
          "forme {0}".format(img.shape))

    x, y, z, scalars = lo.local_orientation_field(
        img=img, rank=2, radius="length", n_dir=2)

    for ext, label in ((".vtk", "vtk (2 fichiers)"), (".h5", "hdf5 (1 fichier)")):
        out = os.path.join(tmpdir, "champ" + ext)
        written = pymio.write_orientation_field(out, x, y, z, scalars, meta)
        sidecar = written["metadata"]
        check("{0} : sidecar au nom de base de la sortie".format(label),
              sidecar == os.path.splitext(out)[0] + ".json",
              os.path.basename(sidecar))

        read_meta = pymio.read_run_metadata(sidecar)
        check("{0} : outputs.vector.sha256 enregistre".format(label),
              len(read_meta["outputs"]["vector"]["sha256"]) == 64)

        # En hdf5 les deux champs sont deux datasets du meme fichier : il faut
        # les nommer, `read_*_field` ne devine jamais (cf. API.md 9.3).
        vec_ds = "vectors" if _is_hdf5(ext) else None
        sca_ds = "scalars" if _is_hdf5(ext) else None
        rx, ry, rz = pymio.read_vector_field(written["vector"], dataset=vec_ds)
        rs = pymio.read_scalar_field(written["scalar"], dataset=sca_ds)
        same = all(np.array_equal(a, b) for a, b in
                   ((rx, x), (ry, y), (rz, z), (rs, scalars)))
        check("{0} : relecture du champ identique bit a bit".format(label), same)

        # --- LE test qui donne son sens a la feature -------------------------
        x2, y2, z2, s2 = call_from_metadata(read_meta, src)
        identical = (np.array_equal(x, x2) and np.array_equal(y, y2)
                     and np.array_equal(z, z2)
                     and np.array_equal(scalars, s2))
        delta = max(float(np.max(np.abs(a.astype(np.float64) - b)))
                    for a, b in ((x, x2), (y, y2), (z, z2), (scalars, s2)))
        check("{0} : rejeu depuis le JSON -> resultat identique".format(label),
              identical, "ecart max = {0!r}".format(delta))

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
        check("{0} : verify_run_metadata(strict=True) ok, 0 skale".format(label),
              strict["ok"], "checked={0} skipped={1}".format(
                  strict["checked"], strict["skipped"]))

        # Un sidecar sans le fichier d'entree ne peut pas tout controler : il
        # doit le dire (controles skales), pas declarer "ok" sur du vide.
        partial = pymio.verify_run_metadata(sidecar)
        check("{0} : sans input_path, les controles non faisables sont "
              "signales".format(label),
              partial["skipped"] > 0
              and partial["checked"] < strict["checked"],
              "checked={0} skipped={1} ok={2}".format(
                  partial["checked"], partial["skipped"], partial["ok"]))
        check("{0} : strict=True refuse un controle partiel".format(label),
              not pymio.verify_run_metadata(sidecar, strict=True)["ok"])


# ---------------------------------------------------------------------------
# 5. import pymiam
# ---------------------------------------------------------------------------

def test_imports():
    print("\n5. Imports")
    result = subprocess.run(
        [PYTHON, "-c",
         "import pymiam; "
         "from pymiam.TODOconvert_from27_to_3 import local_orientations as lo; "
         "print('ok', pymiam.__name__, lo.NCPU)"],
        capture_output=True, text=True)
    check("import pymiam + local_orientations", result.returncode == 0,
          result.stdout.strip() or result.stderr.strip()[-200:])
    result = subprocess.run(
        [PYTHON, "-W", "error::RuntimeWarning", "-c",
         "import pymiam; print(pymiam.write_run_metadata.__name__)"],
        capture_output=True, text=True)
    check("import pymiam sans RuntimeWarning (aucune dependance optionnelle "
          "manquante)",
          result.returncode == 0 and "write_run_metadata" in result.stdout,
          result.stdout.strip() or result.stderr.strip()[-200:])
    result = subprocess.run(
        [PYTHON, "-c",
         "import sys;"
         "from pymiam.TODOconvert_from27_to_3 import local_orientations as lo;"
         "print([m for m in ('vtk','h5py','cupy','mayavi') if m in sys.modules])"],
        capture_output=True, text=True)
    check("local_orientations n'importe aucune dependance optionnelle au "
          "niveau module", result.stdout.strip() == "[]",
          result.stdout.strip())


# ---------------------------------------------------------------------------
# 6. Sortie de main()
# ---------------------------------------------------------------------------

def test_cli(tmpdir):
    print("\n6. main() : ecriture + sidecar + relecture")
    src = os.path.join(tmpdir, "volume-cli.npy")
    vol = synthetic_volume(n=33, radius=9.0, pad=0)
    np.save(src, vol)

    here = os.getcwd()
    os.chdir(tmpdir)
    try:
        for args, ext in ((["--output", "sortie.vtk"], ".vtk"),
                          (["--output", "sortie.h5"], ".h5")):
            label = "main() --output sortie{0}".format(ext)
            argv = ["--input", "volume-cli.npy", "--ndir", "2", "--rank", "2"] + args
            lo.main(argv)
            base = os.path.join(tmpdir, "FIELD-R2-sortie")
            # hdf5 : un seul fichier, deux datasets. Sinon : deux fichiers.
            if _is_hdf5(ext):
                written = {"vector": base + ext, "scalar": base + ext,
                           "metadata": base + ".json"}
            else:
                written = {"vector": base + "-vectors" + ext,
                           "scalar": base + "-scalars" + ext,
                           "metadata": base + ".json"}
            check("{0} : les trois fichiers existent".format(label),
                  all(os.path.isfile(p) for p in written.values()),
                  ", ".join(os.path.basename(p) for p in written.values()))
            meta = pymio.read_run_metadata(written["metadata"])
            check("{0} : sidecar relu, schema {1}".format(
                      label, meta["schema"]),
                meta["schema"] == pymio.METADATA_SCHEMA)
            check("{0} : parameters.n_dir == 2 (et non le defaut argparse "
                  "cachant n_dir)".format(label), meta["parameters"]["n_dir"] == 2)
            check("{0} : input.pad_before_compute == 1".format(label),
                  meta["input"]["pad_before_compute"] == 1,
                  "padded_shape={0}".format(meta["input"]["padded_shape"]))
            check("{0} : input.sha256 = sha256 de l'image rejouee".format(label),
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
            check("{0} : champ scalaire relu, forme {1}".format(
                      label, scalars.shape),
                  scalars.shape == vol.shape and np.count_nonzero(scalars) > 0,
                  "non nuls = {0}".format(int(np.count_nonzero(scalars))))

        # --nometa : le champ seul, aucun sidecar
        lo.main(["--input", "volume-cli.npy", "--output", "nu.h5", "--nometa"])
        check("--nometa : ecrit le champ, aucun .json",
              os.path.isfile(os.path.join(tmpdir, "FIELD-R2-nu.h5"))
              and not os.path.isfile(os.path.join(tmpdir, "FIELD-R2-nu.json")))

        # --box : le sous-volume est rejouable lui aussi
        lo.main(["--input", "volume-cli.npy", "--output", "boite.vtk",
                 "--box", "4", "20", "4", "20", "4", "20"])
        # Le nom historique `BOX[4:20x...]` est invalide sous Windows (`:` et
        # `[]`), vtk echouait en silence : le tag est donc assaini.
        box_files = [name for name in os.listdir(tmpdir)
                     if name.startswith("FIELD-R2-BOX") and name.endswith(".json")]
        check("--box : le nom de sortie est assaini (nom Windows valide)",
              len(box_files) == 1
              and not any(c in box_files[0] for c in '<>:"/\\|?*'),
              ", ".join(box_files) or "(aucun .json)")
        box_meta = pymio.read_run_metadata(os.path.join(tmpdir, box_files[0]))
        check("--box enregistre dans input.box", box_meta["input"]["box"]
              == [4, 20, 4, 20, 4, 20], str(box_meta["input"]["box"]))
        rebuilt = pymio.rebuild_input(box_meta, "volume-cli.npy")
        check("--box : rebuild_input rejoue le sous-volume + le bord",
              rebuilt.shape == (18, 18, 18), str(rebuilt.shape))

        # Validation : plus de UnboundLocalError, un message explicite.
        # Un `.txt` **present** : c'est le cas qui declenchait le
        # `print("Unrecognized file extension")` puis l'UnboundLocalError.
        with open(os.path.join(tmpdir, "pas-une-image.txt"), "w") as handle:
            handle.write("ceci n'est pas une image\n")

        for bad_args, fragment in (
                (["--input", "inexistant.npy"], "introuvable"),
                (["--input", "pas-une-image.txt"], "extension"),
                (["--input", "volume-cli.npy", "--ndir", "0"], "--ndir"),
                (["--input", "volume-cli.npy", "--rank", "5"], "--rank"),
                (["--input", "volume-cli.npy", "--output", "x.mhd"],
                 "extension"),
                (["--input", "volume-cli.npy", "--box", "10", "5", "0", "5",
                  "0", "5"], "--box"),
                (["--input", "volume-cli.npy", "--output", "a:b.vtk"],
                 "disque"),
                (["--input", "volume-cli.npy", "--output", "a<b.vtk"],
                 "interdit"),
                (["--input", "volume-cli.npy", "--smoothmode", "nimporte"],
                 "--smoothmode")):
            proc = subprocess.run(
                [PYTHON, "-m", "pymiam.TODOconvert_from27_to_3.local_orientations"]
                + bad_args, capture_output=True, text=True, cwd=tmpdir,
                env=dict(os.environ, PYTHONPATH=PROJECT_ROOT))
            message = proc.stderr.strip().splitlines()[-1] if proc.stderr else ""
            check("CLI refuse proprement : {0}".format(" ".join(bad_args)),
                  proc.returncode == 2 and fragment in message,
                  "code={0} | {1}".format(proc.returncode, message[-90:]))
    finally:
        os.chdir(here)


def main():
    print("Verification de la couche sidecar pymiam.run/1")
    tmpdir = tempfile.mkdtemp(prefix="pymiam-sidecar-")
    print("dossier temporaire : {0}".format(tmpdir))
    try:
        test_roundtrip(tmpdir)
        test_verify_detects_change(tmpdir)
        test_end_to_end(tmpdir)
        test_imports()
        test_cli(tmpdir)
    finally:
        print("\nfichiers produits :")
        for name in sorted(os.listdir(tmpdir)):
            size = os.path.getsize(os.path.join(tmpdir, name))
            print("   {0:60s} {1:9d} o".format(name, size))
        shutil.rmtree(tmpdir, ignore_errors=True)

    print("\n" + "=" * 72)
    if _FAILURES:
        print("{0} CONTROLE(S) EN ECHEC :".format(len(_FAILURES)))
        for name in _FAILURES:
            print("  - {0}".format(name))
        return 1
    print("TOUS LES CONTROLES SONT PASSES")
    return 0


if __name__ == "__main__":
    sys.exit(main())