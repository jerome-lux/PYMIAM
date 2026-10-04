# -*- coding: utf-8 -*-
"""Lecture / ecriture unifiee vtk / hdf5 / npy.

Remplace le fichier de 2015, dont la moitie des ecrivains etait **morte** :

* ``vtk_to_png`` faisait ``import scipy.misc`` -- retire de scipy a partir de
  1.12 (absent de scipy 1.17). L'import etait en outre inutilise : seuls
  ``vtk`` et ``PIL`` servaient. Le module n'est donc plus importe du tout, la
  fonction a ete reecrite sur ``PIL`` seul.
* ``load_raw`` documentait ``np.sctypeDict``, supprime dans numpy 2 ; le corps
  de la fonction utilisait deja ``np.dtype``, qui reste valide. Seule la
  docstring etait fausse.
* ``numpy_to_vtk`` et ``numpy_vector_field_to_vtk`` etaient ecrites avec
  ``tvtk``, qui n'est pas installe, n'a pas de Wheels pour Windows et n'est plus
  maintenu. Elles sont reecrites sur ``vtk`` + ``vtk.util.numpy_support`` et
  renvoient des objets ``vtk.vtkImageData`` la ou elles renvoyaient des objets
  ``tvtk.StructuredPoints``.
* ``load_hdf5`` / ``load_ma_from_hdf5`` laissaient le ``h5py.File`` ouvert
  (fuite de descripteur) et ``load_hdf5`` renvoyait « le premier dataset dans
  l'ordre des cles », ce qui est silentieusement faux des qu'un fichier en
  contient deux. Voir ``_h5_dataset_name``.

L'API principale est ``read_image`` / ``write_image`` / ``read_scalar_field`` /
``read_vector_field`` / ``write_vector_field``, qui dispatchent sur l'extension.
Les fonctions historiques sont conservees en enveloppes fines : voir la
section « compatibilite ascendante » de ``docs/API.md``.

Le piege d'ordre
----------------
VTK stocke **x-fastest** (``p = i + nx*j + nx*ny*k``), numpy stocke
**z-fastest**. La conversion canonique, utilisee partout dans ce module, est :

    lecture  ->  vtk_to_numpy(arr).reshape(dims[2], dims[1], dims[0]).transpose()
    ecriture ->  arr.transpose().ravel()

Un mauvais ordre ne leve rien : on obtient un volume transpose, c'est-a-dire une
image **plausible mais fausse**. Le test de round-trip
``write(read(f)) -> read == read(f)`` est donc obligatoire, pas optionnel.

Convention de champ vecteur
---------------------------
Un champ vecteur est **toujours** stocke sous la forme ``(3, nx, ny, nz)`` :

* hdf5 : un seul dataset de forme ``(3, nx, ny, nz)`` ;
* npy  : un seul tableau de forme ``(3, nx, ny, nz)`` ;
* vtk  : un ``VECTORS``, donc entrelace ``(x0, y0, z0, x1, y1, z1, ...)``,
  ce que ``vtk.util.numpy_support`` rend sous forme ``(npoints, 3)``.

Un scalaire est toujours ``(nx, ny, nz)`` (hdf5 / npy) ou un ``SCALARS``
(vtk). ``read_vector_field`` **n'invente rien** : sur hdf5/npy il exige un
tableau 4D dont la premiere dimension vaut 3, sur vtk il exige un tableau
``VECTORS`` a 3 composantes ; toute autre forme leve un ``ValueError`` nommant
la fonction a utiliser.

Fichier d'accompagnement (« sidecar »)
---------------------------------------
Un fichier de resultat sans les parametres qui l'ont produit n'est pas
interpretable. ``write_run_metadata`` / ``read_run_metadata`` /
``verify_run_metadata`` ecrivent, lisent et recontroient un JSON
d'accompagnement dont le nom de base est celui de la sortie **sans extension** :

    SCALAR-R2-toto.vtk  ->  SCALAR-R2-toto.json
    champ.h5            ->  champ.json

Le contenu est fige par ``METADATA_SCHEMA = "pymiam.run/1"`` : environnement
d'execution, empreinte de l'image d'entree **apres bord**, et parametres
d'appel. Voir la section « sidecar » plus bas dans ce fichier et `docs/API.md`.
"""

from __future__ import division

import datetime
import hashlib
import json
import os
import platform
import struct
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Dispatch par extension
# ---------------------------------------------------------------------------

#: Extensions acceptees par ``read_image`` / ``write_image`` et consorts.
SUPPORTED_EXTENSIONS = (".vtk", ".vti", ".h5", ".hdf5", ".npy")

_EXT_VTK = ".vtk"        # structured points legacy binaire
_EXT_VTI = ".vti"        # XML ImageData
_EXT_NPY = ".npy"
_EXT_HDF5 = (".h5", ".hdf5")

#: ``dtype`` numpy -> type VTK. Volontairement **ferme** : `numpy_support
#: .get_vtk_array_type` mappe silencieusement ``complex128`` sur ``VTK_DOUBLE``
#: (et ``bool`` / ``float16`` lèvent une ``TypeError`` sans message exploitable).
#: On refuse donc explicitement ce que VTK ne sait pas representer, plutot que
#: d'ecrire de la complexite en double.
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
    """Caste `arr` si `dtype` est demande. `None` = on ne touche a rien."""
    if dtype is None:
        return arr
    dtype = np.dtype(dtype)
    if arr.dtype == dtype:
        return arr
    return arr.astype(dtype)


def _extension(path):
    """Extension en minuscules, ou ``ValueError`` listant ce qui est accepte."""
    ext = os.path.splitext(os.fspath(path))[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "extension de fichier non reconnue : {0!r} (fichier {1!r}). "
            "Extensions acceptees : {2}".format(
                ext, os.fspath(path), ", ".join(SUPPORTED_EXTENSIONS))
        )
    return ext


def _is_hdf5(path):
    """Vrai si le chemin se termine par une extension hdf5."""
    return os.path.splitext(os.fspath(path))[1].lower() in _EXT_HDF5


# ---------------------------------------------------------------------------
# Vecteurs propres -- les deux primitives canoniques
# ---------------------------------------------------------------------------

def _vtk_scalar_to_numpy(vtki):
    """``SCALARS`` d'un vtkImageData -> ndarray ``(nx, ny, nz)``, vue transposee.

    Applique la conversion canonique (voir la docstring du module).
    """
    import vtk.util.numpy_support as VN

    array = vtki.GetPointData().GetScalars()
    if array is None:
        raise ValueError(
            "le fichier ne contient aucun tableau SCALARS/COLOR_SCALARS : "
            "c'est un champ vecteur ? utiliser read_vector_field()"
        )
    if array.GetNumberOfComponents() != 1:
        raise ValueError(
            "SCALARS a {0} composantes : ce n'est pas un champ scalaire. "
            "Utiliser read_vector_field().".format(array.GetNumberOfComponents())
        )

    dims = tuple(int(d) for d in vtki.GetDimensions())
    flat = VN.vtk_to_numpy(array)
    npoints = dims[0] * dims[1] * dims[2]
    if flat.size != npoints:
        raise ValueError(
            "le fichier annonce DIMENSIONS {0} ({1} points) mais contient "
            "{2} valeurs".format(dims, npoints, flat.size)
        )
    return flat.reshape(dims[2], dims[1], dims[0]).transpose()


def _vtk_vectors_to_numpy(vtki):
    """``VECTORS`` d'un vtkImageData -> triplet ``(x, y, z)`` de ndarray 3D.

    vtk rend un tableau **entrelace** ``(npoints, 3)`` : la ligne ``p`` est le
    vecteur du point ``p``, ce n'est **pas** du component-major. Decouper en
    colonnes puis appliquer la conversion canonique a chaque colonne donne le
    resultat correct ; traiter le tableau comme ``(3, npoints)`` donne un
    volume transpose (et un |v| moyen de 0.13 au lieu de 1.0 sur les goldens).
    """
    import vtk.util.numpy_support as VN

    array = vtki.GetPointData().GetVectors()
    if array is None:
        raise ValueError(
            "le fichier ne contient aucun tableau VECTORS : c'est un champ "
            "scalaire ? utiliser read_scalar_field()"
        )
    if array.GetNumberOfComponents() != 3:
        raise ValueError(
            "VECTORS a {0} composantes (3 attendues)".format(
                array.GetNumberOfComponents())
        )

    dims = tuple(int(d) for d in vtki.GetDimensions())
    npoints = dims[0] * dims[1] * dims[2]
    table = VN.vtk_to_numpy(array)          # (npoints, 3), entrelace
    if table.ndim != 2 or table.shape != (npoints, 3):
        raise ValueError(
            "VECTORS : forme {0} inattendue pour DIMENSIONS {1}".format(
                table.shape, dims)
        )

    out = []
    for comp in range(3):
        # `table[:, comp]` est une vue str idee, mais dont le pas correspond
        # exactement a p = i + nx*j + nx*ny*k : le reshape 3D reste une vue.
        out.append(table[:, comp].reshape(dims[2], dims[1], dims[0]).transpose())
    return out[0], out[1], out[2]


# ---------------------------------------------------------------------------
# Ecriture vtk
# ---------------------------------------------------------------------------

def _vtk_format(path, xml=True):
    """`'.vtk'` ou `'.vti'` pour un nom de fichier.

    L'extension prime sur le drapeau `xml`, comme dans le py2. Si l'extension
    n'est ni ``.vtk`` ni ``.vti`` mais valide pour un autre format, on refuse
    d'ecrire du vtk dedans ; si elle est absente, `xml` tranche.
    """
    ext = os.path.splitext(os.fspath(path))[1].lower()
    if ext == _EXT_VTK:
        return _EXT_VTK
    if ext == _EXT_VTI:
        return _EXT_VTI
    if ext in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "numpy_to_vtk ne peut ecrire que du vtk ; {0!r} est un format "
            "hdf5/npy. Utiliser write_image() ou write_vector_field().".format(ext)
        )
    return _EXT_VTI if xml else _EXT_VTK


def _vtk_array_type(dtype):
    dtype = np.dtype(dtype)
    try:
        return _VTK_ARRAY_TYPES[dtype]
    except KeyError:
        raise ValueError(
            "VTK ne sait pas representer le dtype {0}. Types acceptes : {1}. "
            "Convertir explicitement (par exemple .astype(np.float32)).".format(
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
    # pymiam raisonne en voxels unitaires : SPACING/ORIGIN du py2 valaient
    # toujours (1,1,1)/(0,0,0) et n'etaient jamais relus.
    image.SetSpacing(1.0, 1.0, 1.0)
    image.SetOrigin(0.0, 0.0, 0.0)
    return image


def _write_vtk(arr, path, fmt, vectors=False, name="scalars"):
    """Ecrit `arr` (3D) ou un triplet (x, y, z) dans un fichier vtk."""
    import vtk
    import vtk.util.numpy_support as VN

    if fmt == _EXT_VTK:
        writer = vtk.vtkStructuredPointsWriter()
    elif fmt == _EXT_VTI:
        writer = vtk.vtkXMLImageDataWriter()
    else:  # pragma: no cover - _vtk_format ne retourne que ces deux valeurs
        raise ValueError("format vtk inconnu : {0!r}".format(fmt))

    if vectors:
        x, y, z = arr
        stacked = np.stack([x, y, z], axis=0)       # (3, nx, ny, nz), C-order
        image = _new_image_data(x.shape)
        # `stacked.transpose()` est (nz, ny, nx, 3) : le ravel C-order donne
        # x-fastest puis composante, soit exactement l'entrelacement VTK.
        flat = np.ascontiguousarray(stacked.transpose()).reshape(-1, 3)
        array = VN.numpy_to_vtk(flat, deep=1, array_type=_vtk_array_type(flat.dtype))
        array.SetName(name)
        image.GetPointData().SetVectors(array)
    else:
        if arr.ndim != 3:
            raise ValueError(
                "write_image n'ecrit que des scalaires 3D en vtk ; forme "
                "recue : {0}. Utiliser write_vector_field() pour un "
                "champ vecteur.".format(arr.shape)
            )
        image = _new_image_data(arr.shape)
        # <- la conversion canonique ecriture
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
# Ecriture hdf5 / npy
# ---------------------------------------------------------------------------

def _write_h5(arr, path, dataset):
    import h5py

    with h5py.File(os.fspath(path), "w") as hf:
        hf.create_dataset(dataset, arr.shape, data=arr)


def _write_npy(arr, path):
    # `dataset` n'a pas de sens pour un .npy (un seul tableau par fichier) :
    # il est ignore, ce qui permet a l'appelant de passer le nom par defaut.
    np.save(os.fspath(path), np.ascontiguousarray(arr), allow_pickle=False)


# ---------------------------------------------------------------------------
# Resolution du dataset hdf5
# ---------------------------------------------------------------------------

def _h5_dataset_name(hf, dataset):
    """Nom du dataset a lire dans un ``h5py.File`` deja ouvert.

    Le py2 faisait ``list(f.keys())[0]``. C'est fragile : l'ordre des cles d'un
    fichier hdf5 n'est **pas** l'ordre de creation, et un fichier a deux
    datasets (par exemple ceux ecrits par ``save_ma_as_hdf5``) renvoyait
    silencieusement le mauvais. Ici ``dataset=None`` n'est accepte que si le
    fichier ne contient qu'un dataset ; sinon on leve, en listant les noms.
    """
    if dataset is not None:
        if dataset not in hf:
            raise ValueError(
                "dataset {0!r} absent de {1!r} ; datasets presents : {2}".format(
                    dataset, hf.filename, ", ".join(sorted(hf.keys())) or "(aucun)"
                )
            )
        return dataset

    keys = sorted(hf.keys())
    if len(keys) == 1:
        return keys[0]
    if not keys:
        raise ValueError("{0!r} ne contient aucun dataset".format(hf.filename))
    raise ValueError(
        "{0!r} contient {1} datasets ({2}) : il faut nommer celui a lire, "
        "ex. dataset={3!r}".format(hf.filename, len(keys), ", ".join(keys),
                                   keys[0])
    )


def _read_h5_array(path, dataset):
    """Lecture ndarray via hdf5 ou npy, sans interpretation.

    Un ``.npy`` portant exactement un tableau anonyme : lui passer un nom de
    dataset est une erreur d'appel, pas une requete.
    """
    if dataset is not None and not _is_hdf5(path):
        raise ValueError(
            "un fichier {0} contient exactement un tableau anonyme : "
            "`dataset` n'a pas de sens. Utiliser read_image({1!r}) "
            "directement.".format(_extension(path), os.fspath(path))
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
# Verifications de forme
# ---------------------------------------------------------------------------

def _as_scalar_array(arr):
    """Valide un scalaire 2D/3D et promeut 2D -> (nx, ny, 1)."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    if arr.ndim != 3:
        raise ValueError(
            "un champ scalaire doit etre 2D ou 3D, forme recue : {0}".format(
                arr.shape)
        )
    return arr


def _as_vector_triplet(x, y, z):
    """Valide (x, y, z) et renvoie un triplet de ndarray 3D de meme forme."""
    comps = [np.asarray(c) for c in (x, y, z)]
    shapes = {c.shape for c in comps}
    if len(shapes) != 1:
        raise ValueError(
            "x, y et z doivent avoir la meme forme ; recu : {0}".format(
                ", ".join(str(c.shape) for c in comps))
        )
    if comps[0].ndim == 2:
        comps = [c[:, :, np.newaxis] for c in comps]
    elif comps[0].ndim != 3:
        raise ValueError(
            "x, y et z doivent etre 2D ou 3D, forme recue : {0}".format(
                comps[0].shape)
        )
    return comps


def _check_scalar_shape(arr, path):
    if arr.ndim == 4 and arr.shape[0] == 3:
        raise ValueError(
            "{0!r} contient un tableau de forme {1} : c'est la convention "
            "vecteur (3, nx, ny, nz). Utiliser read_vector_field().".format(
                os.fspath(path), arr.shape)
        )
    if arr.ndim not in (2, 3):
        raise ValueError(
            "read_scalar_field attend un tableau 2D ou 3D dans {0!r}, "
            "forme lue : {1}".format(os.fspath(path), arr.shape)
        )
    return arr


def _check_vector_shape(arr, path):
    if arr.ndim != 4 or arr.shape[0] != 3:
        raise ValueError(
            "read_vector_field attend la convention (3, nx, ny, nz) ; "
            "{0!r} contient un tableau de forme {1}. "
            "Un scalaire se lit avec read_scalar_field().".format(
                os.fspath(path), arr.shape)
        )
    return arr


# ---------------------------------------------------------------------------
# API principale
# ---------------------------------------------------------------------------

def read_image(path, dataset=None, dtype=None):
    """Lit un volume et renvoie un ndarray tel quel, sans interpretation.

    Parameters
    ----------
    path : str or os.PathLike
        Extension supportee : ``.vtk``, ``.vti``, ``.h5``, ``.hdf5``, ``.npy``.
    dataset : str or None
        Nom du dataset hdf5. ``None`` = « l'unique dataset du fichier » ; si le
        fichier en contient plusieurs, une ``ValueError`` les liste. Sans effet
        sur ``.vtk``/``.vti``. Interdit sur ``.npy`` (un seul tableau anonyme).
    dtype : numpy dtype or None
        ``None`` (defaut) = on renvoie le dtype du fichier. Sinon conversion,
        typiquement ``np.float32`` pour economiser de la memoire sur un champ
        volumique. Les goldens sont deja en float32 : la conversion est donc
        sans perte pour eux.

    Returns
    -------
    ndarray
        ``(nx, ny, nz)`` pour un scalaire, ``(3, nx, ny, nz)`` pour un vecteur
        (convention de ce module, voir la docstring du module).

    Raises
    ------
    ValueError
        Extension inconnue, ou dataset absent / ambigu.

    Notes
    -----
    Le resultat vtk est une **vue transposee** (resultat de ``.transpose()``),
    donc non C-contigu : c'est la conversion canonique, sans copie. Utiliser
    ``np.ascontiguousarray`` si un calcul en aval l'exige.
    """
    ext = _extension(path)

    if ext in (_EXT_VTK, _EXT_VTI):
        import vtk

        reader = (vtk.vtkStructuredPointsReader() if ext == _EXT_VTK
                  else vtk.vtkXMLImageDataReader())
        reader.SetFileName(os.fspath(path))
        reader.Update()
        image = reader.GetOutput()
        # Un vtkImageData peut porter des SCALARS *et* des VECTORS ; l'API
        # historique de ce module lit toujours les SCALARS.
        return _resolve_dtype(_vtk_scalar_to_numpy(image), dtype)

    return _resolve_dtype(_read_h5_array(path, dataset), dtype)


def write_image(arr, path, dataset="data", dtype=None):
    """Ecrit un volume.

    ``.vtk``/``.vti`` : scalaire 3D uniquement (une composante `VECTORS` passe
    par ``write_vector_field``). ``.h5``/``.hdf5`` : un dataset de forme
    ``arr.shape``. ``.npy`` : ``np.save`` — `dataset` est alors ignore, un .npy
    portant un seul tableau anonyme.

    Un scalaire 2D est promu en ``(nx, ny, 1)``, comme le faisait
    l'ancien ``save_image``.

    `dtype` : ``None`` (defaut) = on ecrit le dtype de `arr`. Sinon conversion
    avant ecriture ; c'est le seul endroit ou une conversion **perte** est
    possible, donc c'est explicite et non automatique.
    """
    ext = _extension(path)
    arr = _resolve_dtype(np.asarray(arr), dtype)

    if arr.ndim == 4:
        if ext in (_EXT_VTK, _EXT_VTI):
            raise ValueError(
                "write_image n'ecrit que des scalaires 3D en vtk ; forme recue : "
                "{0}. Utiliser write_vector_field() pour un champ vecteur "
                "(3, nx, ny, nz).".format(arr.shape)
            )
        # h5 / npy : la forme (3, nx, ny, nz) est la convention vecteur de ce
        # module et se relit avec read_vector_field(). On l'accepte tel quel.

    if ext in (_EXT_VTK, _EXT_VTI):
        _write_vtk(_as_scalar_array(arr), path, ext, vectors=False,
                   name=dataset)
        return

    if _is_hdf5(path):
        _write_h5(np.asarray(arr), path, dataset)
        return

    _write_npy(arr, path)


def read_scalar_field(path, dataset=None, dtype=None):
    """Lit un champ **scalaire** et refuse explicitement un champ vecteur.

    Meme lecture que ``read_image``, plus une verification de forme : sur
    ``.h5``/``.npy``, un tableau de forme ``(3, nx, ny, nz)`` leve une
    ``ValueError`` qui nomme ``read_vector_field``. Rien n'est devine.
    """
    arr = read_image(path, dataset, dtype)
    return _check_scalar_shape(arr, path)


def read_vector_field(path, dataset=None, dtype=None):
    """Lit un champ **vecteur** et renvoie le triplet ``(x, y, z)``.

    ``.vtk``/``.vti`` : le tableau ``VECTORS`` (entrelace, ``(npoints, 3)``),
    decoupe en trois composantes puis converti par la regle canonique.
    ``.h5``/``.hdf5``/``.npy`` : un dataset/tableau de forme ``(3, nx, ny, nz)``
    (convention unique de ce module). Toute autre forme leve une ``ValueError``
    qui nomme ``read_scalar_field`` : la fonction ne devine pas.

    Les trois ndarray renvoyes sont des **vues** sur le tableau lu.

    `dtype` : ``None`` (defaut) = dtype du fichier. Sinon les trois composantes
    sont renvoyees dans ce dtype (une seule copie du tableau entrelace).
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
    """Ecrit un champ vecteur donne sous forme de trois composantes.

    ``.vtk``/``.vti`` : un tableau ``VECTORS`` entrelace.
    ``.h5``/``.hdf5`` : un dataset ``(3, nx, ny, nz)``.
    ``.npy`` : un tableau ``(3, nx, ny, nz)``.

    `dataset` sert de nom de dataset hdf5 et de nom de tableau VTK ; il est
    ignore pour ``.npy``. Un triplet 2D est promu en ``(nx, ny, 1)``.
    `dtype` : ``None`` (defaut) = dtype des composantes ; sinon conversion
    avant ecriture (conversion **perte** possible, donc explicite).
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
# Fichier d'accompagnement -- schema "pymiam.run/1"
# ---------------------------------------------------------------------------
#
# Pourquoi ce fichier existe
# --------------------------
# Un volume de directions locales, ou un champ d'orientations, ne dit rien de
# la configuration qui l'a produit. Or la configuration **change le resultat** :
# `n_dir` change l'echantillonnage angulaire, un voxel de bord change ce qui se
# passe sur les voxels qui touchent le bord (et il y en a toujours), le mode de
# rayon change le scalaire, `parallel` et le nombre de threads de numba
# apparaissent dans le contexte d'execution. Un fichier de reference sans ces
# informations demande un **balayage complet** pour etre interprete ; c'est
# exactement le temps perdu que ce sidecar fait economiser.
#
# Regle de nommage (une seule, sans exception)
# -------------------------------------------
# Le sidecar d'un fichier de sortie est le chemin de sortie **sans extension**,
# plus ``.json`` :
#
#     SCALAR-R2-toto.vtk  ->  SCALAR-R2-toto.json
#     SCALAR-R2-toto.vti  ->  SCALAR-R2-toto.json
#     SCALAR-R2-toto.h5   ->  SCALAR-R2-toto.json
#
# Donc, pour une sortie `.h5` qui contient plusieurs champs, le sidecar est
# d'autant plus utile : le nom de base est **le nom du fichier lui-meme**, et
# rien n'y distingue le champ vecteur du champ scalaire. C'est le bloc
# ``outputs`` du JSON qui dit lequel est lequel.
#
# Ce qui est ecrit, et pourquoi
# ----------------------------
# * ``input.sha256`` : empreinte du tableau tel qu'il a ete lu **apres** le
#   bord eventuel, donc l'image exactement envoyee au kernel. Sans elle, deux
#   images differentes -- typiquement la meme image stockee en ordre Fortran ou
#   en C, ou decalee d'un voxel -- sont indiscernables, et l'ecart de resultat
#   qui en decoule est inexplique.
# * ``input.pad_before_compute`` : nombre de voxels de fond ajoutes avant calcul.
#   Ce n'est pas un detail depresentation : `limit = 2 * max(img.shape)` dans le
#   kernel, donc le nombre de pas de marche -- et donc la demi-corde -- depend
#   directement de cette valeur. `1` est la valeur du pilote d'origine.
# * ``input.shape`` est la forme **avant** bord ; ``input.padded_shape`` celle du
#   tableau effectivement calcule. Les deux, parce que c'est precisement la
#   confusion que `pad_before_compute` est cense lever.
# * ``input.file_sha256`` : empreinte des **octets du fichier** tel qu'il est
#   sur le disque, avant toute normalisation. Elle detecte une modification que
#   la normalisation rendrait invisible (passer 255 en 200 ne change pas une
#   image seuilisee).
# * ``environment.numba_threads`` : le nombre de threads fait partie du contexte
#   d'execution, au meme titre que la version de numba.
# * ``parameters.list_of_coords`` : `"auto"` si tous les voxels de l'objet ont
#   ete traites, sinon une **description** de la selection (nombre, bornes,
#   empreinte). Jamais la liste : 78 722 triplets dans un JSON sont illisibles et
#   cela n'apporte rien a la reproductibilite.

#: Version du schema du JSON d'accompagnement.
METADATA_SCHEMA = "pymiam.run/1"

_METADATA_EXT = ".json"

#: Politiques de binarisation d'une image d'entree.
BINARY_POLICIES = ("auto", "already_binary", "threshold", "raw")


def metadata_path(output_path):
    """Chemin du sidecar associe a un fichier de sortie.

    Regle unique : **le chemin de sortie sans extension**, plus ``.json``.
    Fonctionne pour n'importe quelle extension, y compris une extension inconnue
    de ce module (``out.mhd`` -> ``out.json``) : la regle porte sur le nom de
    base, pas sur le format.

    >>> metadata_path("SCALAR-R2-toto.vtk")
    'SCALAR-R2-toto.json'
    """
    return _sidecar_path(output_path)


def _sidecar_path(path):
    base = os.path.splitext(os.fspath(path))[0]
    return base + _METADATA_EXT


# --- empreintes ------------------------------------------------------------

def sha256_file(path, chunk=1 << 20):
    """SHA256 des **octets** d'un fichier, lu par blocs de `chunk` octets.

    C'est l'empreinte du conteneur, pas de l'image : elle change des que le
    fichier change, y compris quand le contenu logique est identique
    (entete vtk, ordre des donnees, compression).
    """
    digest = hashlib.sha256()
    with open(os.fspath(path), "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def image_digest(arr):
    """SHA256 canonique d'un ndarray : **forme**, **dtype**, puis octets C-order.

    Le nom de la fonction est un piege volontaire : on ne hache pas un fichier
    mais le tableau de travail. La forme et le dtype entrent dans l'empreinte
    pour que deux tableaux de memes octets mais de forme differente (ou
    transposes) n'aient pas la meme empreinte -- ce qui est exactement le piege
    d'ordre VTK de ce module.

    Cout : une copie C-contigu du tableau si `arr` ne l'est pas, plus la
    serialisation de `arr.tobytes()` (soit 1 octet par voxel). A 512^3 en
    uint8 c'est 134 Mo -- c'est le prix d'une empreinte honnete, et il est
    evitable en ne calculant le SHA256 qu'une fois par ecriture.
    """
    arr = np.ascontiguousarray(arr)
    digest = hashlib.sha256()
    digest.update("shape={0};dtype={1};".format(tuple(arr.shape),
                                                arr.dtype.str).encode("utf-8"))
    digest.update(arr.tobytes())
    return digest.hexdigest()


def describe_environment():
    """Bloc ``environment`` : le contexte d'execution, mesure, pas declare.

    ``numba_threads`` est `numba.get_num_threads()`, donc le nombre de threads
    reellement utilise au moment de l'ecriture. Il fait partie du contexte
    d'execution : avec le lissage Gauss-Seidel d'origine (non reproductible)
    c'etait la source du probleme ; meme reproductible, il documente comment le
    run a ete fait.

    Aucune dependance optionnelle n'est importee au niveau module : `numba` est
    absent, on ecrit alors ``null`` plutot que de lever.
    """
    numba_version = None
    numba_threads = None
    try:
        import numba

        numba_version = numba.__version__
        numba_threads = int(numba.get_num_threads())
    except Exception:  # pragma: no cover - depend de l'environnement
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


# --- normalisation de l'image d'entree -------------------------------------

def resolve_binary_policy(img):
    """Choisit la politique de binarisation pour une image lue.

    ``"already_binary"`` si l'image ne contient que des 0 et des 1, sinon
    ``"threshold"``. C'est la seule politique qui fonctionne a la fois sur une
    image deja binaire (laisser sucher 0-1 sur du 0-1 donnerait du vide) et sur
    une image 0-255 (laisser passer donnerait `value < 1` faux partout, donc un
    fond solide).

    Le test est `0 <= min et max <= 1` et non `max <= 1` : une image entierement
    negative doit etre seuilisee, pas reinterpretée comme `uint8` (ce qui la
    convertirait en bruit par debordement).
    """
    arr = np.asarray(img)
    if arr.size == 0:
        return "already_binary"
    if arr.min() >= 0 and arr.max() <= 1:
        return "already_binary"
    return "threshold"


def binarize(img, policy="auto"):
    """Rend une image `uint8` 0/1 selon `policy`.

    ``"auto"`` : delegue a :func:`resolve_binary_policy` -- on prend l'image telle
    quelle si elle est deja binaire, sinon on seuilise a ``> 127``.
    ``"already_binary"`` : `astype(np.uint8)` sans test (l'appelant a verifie).
    ``"threshold"`` : ``(img > 127)``, le seuil d'origine de la segmentation.
    ``"raw"`` : aucune transformation, seulement le caste `uint8`.
    """
    if policy not in BINARY_POLICIES:
        raise ValueError(
            "politique de binarisation inconnue : {0!r} (attendu : {1})".format(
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
    """Borde `arr` de `pad` voxels de `value` sur les six faces.

    Octet pour octet equivalent a l'allocation historique
    ``np.zeros(shape + 2*pad)`` suivie de ``out[pad:-pad, pad:-pad, pad:-pad]
    = arr`` -- c'est donc bien la meme image que celle qui partait au kernel.
    """
    pad = int(pad)
    arr = np.ascontiguousarray(arr)
    if pad <= 0:
        return arr
    padded = np.pad(arr, pad, mode="constant", constant_values=int(value))
    return np.ascontiguousarray(padded)


def apply_box(arr, box):
    """Sous-volume `box = [i0, i1, j0, j1, k0, k1]` (bornes exclusives)."""
    if box is None:
        return np.asarray(arr)
    box = [int(v) for v in box]
    if len(box) != 6:
        raise ValueError(
            "box doit contenir 6 entiers (i0, i1, j0, j1, k0, k1) ; recu : "
            "{0!r}".format(box)
        )
    if arr.ndim != 3:
        raise ValueError(
            "--box / input.box ne s'applique qu'a une image 3D ; l'image lue "
            "est {0}D".format(arr.ndim)
        )
    if any(box[i] >= box[i + 1] for i in (0, 2, 4)):
        raise ValueError(
            "box mal ordonne : il faut i0 < i1, j0 < j1, k0 < k1 ; recu "
            "{0!r}".format(box)
        )
    return arr[box[0]:box[1], box[2]:box[3], box[4]:box[5]]


# --- description de la selection de voxels ---------------------------------

def summarize_list_of_coords(list_of_coords):
    """Decrit `list_of_coords` sans jamais dumper les triplets.

    ``None`` (ou ``"auto"``) -> la chaine ``"auto"``, c'est-a-dire « tous les
    voxels de l'objet ». Sinon un dict compact :

        {"kind": "explicit", "count": 78722,
         "bbox": [[0, 99], [0, 99], [0, 99]], "sha256": "..."}

    ``count`` + ``bbox`` + une empreinte des coordonnees suffisent a rejouer et
    a comparer deux selections ; 78 722 triplets n'y ajouteraient rien.
    Une description deja formee (dict avec une cle ``kind``) est acceptee telle
    quelle, ce qui laisse la main a l'appelant pour decrire une selection qui
    n'est pas une liste de triplets (masque, region, fichier...).
    """
    if list_of_coords is None:
        return "auto"
    if isinstance(list_of_coords, str):
        if list_of_coords != "auto":
            raise ValueError(
                "list_of_coords : seule la chaine \"auto\" est acceptee en "
                "chaine (recu : {0!r})".format(list_of_coords)
            )
        return "auto"
    if isinstance(list_of_coords, dict):
        kind = str(list_of_coords.get("kind", "")).lower()
        if kind not in ("auto", "explicit", "mask", "region", "file"):
            raise ValueError(
                "description de selection : 'kind' doit valoir auto / "
                "explicit / mask / region / file (recu : {0!r})".format(kind)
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


# --- construction du sidecar ------------------------------------------------

def describe_input(path=None, array=None, box=None, normalization="auto",
                   pad_before_compute=0, pad_value=0, dtype=np.uint8):
    """Bloc ``input`` : ou vient l'image, et dans quel etat exact.

    `array` est l'image **telle que lue du fichier** (avant binarisation et
    avant bord), 2D ou 3D. Si elle est fournie, la recurrence (box ->
    binarisation -> caste -> bord) est rejouee ici, et `input.sha256` est
    l'empreinte du tableau resultat : celle que le kernel a recu.

    Si `array` est absent, seul `path` et `file_sha256` sont connus :
    `input.sha256` est alors **absent** du sidecar, et `verify_run_metadata` le
    signale comme non verifiable plutot que de mentir.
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
            "normalisation inconnue : {0!r} (attendu : {1})".format(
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
    """Assemble un sidecar complet, pret a etre ecrit.

    Remplit ce qui est mesurable ici -- `schema`, `created_utc`,
    `environment`, le bloc `input` -- et ne fait qu recopier `parameters`, dont
    la cle `list_of_coords` est passee au compacteur
    :func:`summarize_list_of_coords`.

    `input_array` est l'image telle que lue (avant binarisation et avant bord) ;
    sans elle, `input.sha256` ne peut pas etre connu. Voir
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


# --- lecture / ecriture / verification --------------------------------------

def _jsonable(obj):
    """Recopie JSON-safe : numpy -> python, tuple -> liste, Path -> str.

    Le sidecar doit survivre a un aller-retour `json.dump` / `json.load` sans
    changer de type : c'est la condition pour que `read_run_metadata(f) == f`
    vaille. Un `np.int64` ou un `Path` dans les metadonnees leve ici une
    `TypeError` nommant le chemin fautif, au lieu de produire un fichier que
    personne ne peut relire.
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
        "metadonnee non serialisable en JSON : {0!r} ({1}). Utiliser un "
        "scalaire, une liste ou un dict de scalaires.".format(obj, type(obj))
    )


def write_run_metadata(output_path, metadata):
    """Ecrit le sidecar de `output_path` et retourne le chemin ecrit.

    Le nom du fichier est impose par la regle unique
    (``splitext(output_path)[0] + ".json"``) : passer un chemin de sortie plutot
    que le chemin du JSON evite de desynchroniser les deux.

    Sont ajoutes si absents : `schema`, `created_utc`, `environment`. Sont
    **exiges** : les blocs `input` et `parameters`. Les deux secrets de cette
    histoire (l'empreinte de l'image apres bord, et le nombre de voxels de bord)
    sont dans `input` ; accepter de les omettre rendrait le sidecar
    decoratif. `outputs` est facultatif : c'est l'appelant qui ecrit les
    fichiers et qui peut donc connaitre leurs empreintes.

    L'ecriture est atomique (fichier temporaire puis remplacement) : un
    processus qui lit le sidecar pendant qu'un autre l'ecrit ne voit jamais un
    JSON tronque.
    """
    info = _jsonable(metadata)
    if not isinstance(info, dict):
        raise ValueError(
            "metadata doit etre un dict, recu : {0}".format(type(metadata))
        )

    if "schema" in info and info["schema"] != METADATA_SCHEMA:
        raise ValueError(
            "schema {0!r} incompatible avec ce module ({1!r})".format(
                info["schema"], METADATA_SCHEMA)
        )
    info["schema"] = METADATA_SCHEMA
    info.setdefault("created_utc", _utc_now())
    info.setdefault("environment", describe_environment())

    missing = [key for key in ("input", "parameters") if key not in info]
    if missing:
        raise ValueError(
            "sidecar incomplet : bloc(s) {0} absent(s). Utiliser "
            "build_run_metadata(parameters=..., input_array=...) pour les "
            "construire.".format(", ".join(missing))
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
            "{0!r} ne contient pas un objet JSON mais {1}".format(
                os.fspath(path), type(raw).__name__)
        )
    return raw


def read_run_metadata(metadata_path):
    """Lit un sidecar et renvoie son contenu tel quel (dict).

    Accepte soit le chemin du JSON, soit **le chemin d'une sortie** : dans ce
    dernier cas la regle de nommage est appliquee (`SCALAR-R2-toto.vtk` ->
    `SCALAR-R2-toto.json`), ce qui evite d'avoir a choisir.

    Leve `ValueError` si le JSON n'est pas un objet, ou si son `schema` n'est pas
    celui de ce module : un sidecar qu'on ne sait pas interpreter doit le dire,
    pas etre rendu tel quel.
    """
    path = _sidecar_path(metadata_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "sidecar introuvable : {0!r}. Un fichier de sortie doit etre "
            "accompagne de son JSON (regle : chemin de sortie sans extension + "
            "{1!r}).".format(path, _METADATA_EXT)
        )
    raw = _load_json_object(path)
    schema = raw.get("schema")
    if schema != METADATA_SCHEMA:
        raise ValueError(
            "{0!r} : schema {1!r}, incompatible avec {2!r}".format(
                path, schema, METADATA_SCHEMA)
        )
    return raw


def rebuild_input(metadata, input_path=None):
    """Rejoue la recurrence d'entree decrite par un sidecar.

    Renvoie le tableau qui a ete (ou aurait ete) envoye au kernel : lecture du
    fichier, sous-volume `input.box`, binarisation `input.normalization`, caste
    `input.dtype`, bord de `input.pad_before_compute` voxels de `input.pad_value`.

    C'est la fonction qui donne son sens au sidecar : a partir du seul JSON et
    du fichier d'entree, on reconstruit l'image exacte, donc un appel identique
    est reproductible. `input_path` par defaut est `input.path` du sidecar.
    """
    meta = (read_run_metadata(metadata) if isinstance(metadata, (str, os.PathLike))
            else metadata)
    if not isinstance(meta, dict):
        raise ValueError("metadata doit etre un dict ou un chemin de sidecar")
    info = meta.get("input")
    if not isinstance(info, dict):
        raise ValueError(
            "le sidecar ne contient pas de bloc 'input' : l'image d'entree "
            "n'est pas reconstructible"
        )

    path = input_path if input_path is not None else info.get("path")
    if path is None:
        raise ValueError(
            "aucun chemin d'image d'entree : passer input_path=... "
            "explicitement"
        )
    arr = read_image(path)
    arr = apply_box(arr, info.get("box"))
    arr = binarize(arr, info.get("normalization", "auto")).astype(
        info.get("dtype", "uint8"))
    return pad_array(arr, info.get("pad_before_compute", 0),
                     info.get("pad_value", 0))


def verify_run_metadata(metadata_path, input_path=None, strict=False,
                        output_paths=None):
    """Recontrole un sidecar et renvoie un rapport.

    Parameters
    ----------
    metadata_path : str or os.PathLike
        Le sidecar, ou une sortie dont le sidecar est derive.
    input_path : str or os.PathLike or None
        Image d'entree a recontroler. Sans elle, seuls les controles qui ne
        demandent **aucun** fichier ne sont faits (schema, presence des blocs) :
        le rapport indique alors `skipped > 0` et `checked` tres faible, parce
        qu'un controle qui ne peut pas echouer ne vaut rien.
    strict : bool
        `False` (defaut) : un controle impossible est enregistre comme *skale*
        (`ok=None`) et ne fait pas tomber le rapport.
        `True` : tout controle doit avoir pu etre fait. Un controle skale fait
        `ok=False`, et un `schema` inconnu leve une `ValueError` au lieu d'etre
        seulement signale.
    output_paths : dict or None
        ``{"vector": chemin, "scalar": chemin}`` pour re-hasher les sorties et
        les comparer aux empreintes enregistrees. Les sorties ne sont relues que
        si on les demande : c'est le lecteur, gros, qui décide du cout.

    Returns
    -------
    dict
        ``{"ok": bool, "checks": [...], "path": str, "checked": int,
        "skipped": int}``, chaque controle etant
        ``{"name": str, "ok": True | False | None, "detail": str}``.
        ``ok`` du rapport vaut ``aucun controle en echec`` (et, si `strict`,
        ``aucun controle skale``).

    Raises
    ------
    ValueError
        Sidecar illisible, schema inconnu, ou recette d'entree inapplicable --
        uniquement si `strict=True`.
    """
    path = _sidecar_path(metadata_path)
    checks = []

    def record(name, ok, detail):
        checks.append({"name": name, "ok": ok, "detail": detail})

    try:
        meta = _load_json_object(path)
    except (OSError, ValueError) as exc:
        if strict:
            raise ValueError("sidecar illisible {0!r} : {1}".format(path, exc))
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
            "{0!r} : schema {1!r}, incompatible avec {2!r}".format(
                path, schema, METADATA_SCHEMA)
        )
    else:
        record("schema", False,
               "schema {0!r}, attendu {1!r}".format(schema, METADATA_SCHEMA))

    # --- blocs obligatoires -------------------------------------------------
    for block in ("input", "parameters"):
        record("{0}_block".format(block), isinstance(meta.get(block), dict),
               "present" if isinstance(meta.get(block), dict)
               else "bloc {0!r} absent ou mal type".format(block))

    info = meta.get("input") if isinstance(meta.get("input"), dict) else {}

    # --- empreinte de l'image d'entree --------------------------------------
    if input_path is None:
        record("input_file_sha256", None,
               "input_path non fourni : aucune empreinte d'entree recontrolee")
        record("input_sha256", None,
               "input_path non fourni : image d'entree non rejouee")
        record("input_padded_shape", None, "input_path non fourni")
    else:
        expected_file = info.get("file_sha256")
        if not expected_file:
            record("input_file_sha256", None,
                   "input.file_sha256 absent du sidecar")
        else:
            try:
                actual = sha256_file(input_path)
                record("input_file_sha256", actual == expected_file,
                       "{0} / attendu {1}".format(actual, expected_file))
            except OSError as exc:
                record("input_file_sha256", False, str(exc))

        expected = info.get("sha256")
        if not expected:
            record("input_sha256", None, "input.sha256 absent du sidecar")
            record("input_padded_shape", None, "input.sha256 absent du sidecar")
        else:
            try:
                rebuilt = rebuild_input(meta, input_path)
                actual = image_digest(rebuilt)
                record("input_sha256", actual == expected,
                       "{0} / attendu {1} (forme rejouee {2}, "
                       "pad_before_compute={3})".format(
                           actual, expected, tuple(rebuilt.shape),
                           info.get("pad_before_compute")))
                expected_shape = info.get("padded_shape") or info.get("shape")
                if expected_shape is None:
                    record("input_padded_shape", None,
                           "ni padded_shape ni shape dans le sidecar")
                else:
                    record("input_padded_shape",
                           list(rebuilt.shape) == [int(s) for s in expected_shape],
                           "{0} / attendu {1}".format(
                               list(rebuilt.shape),
                               [int(s) for s in expected_shape]))
            except Exception as exc:
                record("input_sha256", False,
                       "image d'entree non rejouable : {0}: {1}".format(
                           type(exc).__name__, exc))
                record("input_padded_shape", None, "image non rejouee")

    # --- sorties ------------------------------------------------------------
    outputs = meta.get("outputs")
    if not isinstance(outputs, dict):
        # Un sidecar peut legitimement ne tracer aucune sortie (c'est le cas de
        # `build_run_metadata` tant que personne n'a ecrit de champ). Absence
        # n'est pas une falsification : c'est un controle skale, que `strict`
        # refuse.
        record("outputs_block", None,
               "bloc 'outputs' absent : aucune sortie n'est tracee dans ce "
               "sidecar")
    elif output_paths is None:
        record("outputs_sha256", None,
               "output_paths non fourni : sorties non re-hashées")
    else:
        for role in sorted(outputs):
            out_path = (output_paths.get(role)
                        if isinstance(output_paths, dict) else None)
            expected = (outputs[role] or {}).get("sha256")
            if out_path is None:
                record("outputs_sha256.{0}".format(role), None,
                       "chemin de sortie {0!r} non fourni".format(role))
            elif not expected:
                record("outputs_sha256.{0}".format(role), None,
                       "outputs.{0}.sha256 absent du sidecar".format(role))
            else:
                try:
                    actual = sha256_file(out_path)
                    record("outputs_sha256.{0}".format(role),
                           actual == expected,
                           "{0} / attendu {1}".format(actual, expected))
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


# --- ecriture du champ et de son sidecar en une passe ---------------------

def _write_h5_multi(arrays, path):
    import h5py

    with h5py.File(os.fspath(path), "w") as hf:
        for name, arr in arrays.items():
            hf.create_dataset(name, arr.shape, data=arr)


def write_orientation_field(path, x, y, z, scalars, metadata=None,
                            vector_dataset="vectors",
                            scalar_dataset="scalars", dtype=None,
                            suffixes=("-vectors", "-scalars")):
    """Ecrit un champ d'orientations **et** son sidecar d'une seule passe.

    `path` est le **nom de base** des sorties. La regle de nommage du sidecar
    s'y applique telle quelle : `splitext(path)[0] + ".json"`.

    Deux sorties, donc deux conventions selon le format :

    * `.h5` / `.hdf5` : **un seul fichier**, deux datasets (`vectors`
      ``(3, nx, ny, nz)`` et `scalars` ``(nx, ny, nz)``). C'est le cas ou le
      sidecar est le plus utile, puisque le nom de base ne distingue plus rien.
    * `.vtk`, `.vti`, `.npy` : deux fichiers,
      ``<base>-vectors<ext>`` et ``<base>-scalars<ext>``, un `VECTORS` et un
      `SCALARS` comme le veut chaque format.

    `metadata` : le sidecar. `None` = **aucun sidecar** (le cas `--nometa` de la
    CLI). Sinon il est complete avec les `outputs` reels -- chemin et SHA256 --
    puis ecrit par :func:`write_run_metadata`.

    Renvoie ``{"vector": chemin, "scalar": chemin, "metadata": chemin ou None}``.
    En hdf5, `vector` et `scalar` designent le meme fichier.
    """
    ext = _extension(path)
    comps = _as_vector_triplet(x, y, z)
    scalar_arr = _as_scalar_array(np.asarray(scalars))
    if comps[0].shape != scalar_arr.shape:
        raise ValueError(
            "le champ vecteur et le champ scalaire doivent avoir la meme forme "
            "; recu : vecteur {0}, scalaire {1}".format(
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
            "sidecar incomplet : bloc(s) {0} absent(s). Utiliser "
            "build_run_metadata(parameters=..., input_array=...).".format(
                ", ".join(missing))
        )
    written["metadata"] = write_run_metadata(path, meta)
    return written


# ---------------------------------------------------------------------------
# Compatibilite ascendante -- les wrappers fins
#
# Chacune delegue a l'API ci-dessus. Les seules exceptions, documentees dans
# docs/API.md, sont :
#   * `vtk_to_png` : `scipy.misc` supprime, `PIL` seul ;
#   * `numpy_to_vtk` / `numpy_vector_field_to_vtk` : `tvtk` -> `vtk`, donc
#     l'objet renvoye sans `filename` est un `vtk.vtkImageData` ;
#   * `save_as_hdf5` : conserve l'ajout automatique de `.h5` quand le nom n'en
#     a pas (appele par `pymiam.analysis.granulo` avec `splitext(output)[0]`) ;
#   * `load_hdf5` : `dataset=None` ne veut plus dire « le premier dans l'ordre
#     des cles » mais « l'unique dataset » (voir `_h5_dataset_name`).
# ---------------------------------------------------------------------------

def vtk_to_png(vtkfile, filename=None, mult=1):
    """Sauvegarde une image vtk en PNG, en ecrasant la 3e dimension.

    `scipy.misc` n'est plus importe : il a ete retire de scipy (>= 1.12) et
    n'était de toute facon pas utilise ici -- seuls `vtk` et `PIL` l'etaient.
    """
    from PIL import Image

    array = vtk_file_to_numpy(vtkfile).squeeze()
    if array.ndim != 2:
        raise ValueError(
            "vtk_to_png attend une image 2D apres squeeze ; {0!r} donne la "
            "forme {1} (utiliser un sous-volume)".format(vtkfile, array.shape)
        )
    image = Image.fromarray(np.asarray(array * mult))

    if filename is None:
        filename = os.path.splitext(vtkfile)[0] + ".png"
    image.save(filename)
    return filename


def vtk_vectors_to_numpy(filename):
    """Enveloppe historique : ``read_vector_field(filename)``."""
    return read_vector_field(filename)


def vtk_to_numpy(vtki):
    """Enveloppe historique : SCALARS d'un objet vtkImage -> ndarray 3D.

    L'ancien code faisait `print("OK")` a chaque appel ; imprime des centaines
    de milliers de lignes sur un gros volume.
    """
    return _vtk_scalar_to_numpy(vtki)


def vtk_file_to_numpy(filename):
    """Enveloppe historique : ``read_image(filename)``."""
    return read_image(filename)


def load_hdf5(filename):
    """Enveloppe historique : ``read_scalar_field(filename)``.

    Le py2 renvoyait « le premier dataset dans l'ordre des cles » ; l'ordre des
    cles hdf5 n'etant pas l'ordre de creation, c'etait faux des qu'un fichier
    en avait deux. `dataset=None` signifie maintenant « l'unique dataset » et
    leve une `ValueError` sinon.
    """
    return read_scalar_field(filename)


def save_as_hdf5(i, filename, datasetname="data"):
    """Enveloppe historique : ``write_image(i, filename, datasetname)``.

    Comme le py2, un nom sans extension hdf5 recoit `.h5` : c'est utilise par
    `pymiam.analysis.granulo`, qui passe `os.path.splitext(output)[0]`.
    """
    if _is_hdf5(filename):
        outputname = filename
    else:
        outputname = os.fspath(filename) + ".h5"
    write_image(np.asarray(i), outputname, datasetname)
    return outputname


def save_ma_as_hdf5(array, filename):
    """Ecrit un masked array dans deux datasets (`data` et `mask`)."""
    import h5py

    if not _is_hdf5(filename):
        filename = os.fspath(filename) + ".h5"

    with h5py.File(os.fspath(filename), "w") as hf:
        hf.create_dataset("data", np.shape(array), data=array.data)
        hf.create_dataset("mask", np.shape(array), data=array.mask)


def load_ma_from_hdf5(filename):
    """Relit un fichier ecrit par :func:`save_ma_as_hdf5`.

    Le fichier est maintenant ferme (le py2 laissait le `h5py.File` ouvert).
    """
    import h5py

    with h5py.File(os.fspath(filename), "r") as hf:
        _h5_dataset_name(hf, "data")
        _h5_dataset_name(hf, "mask")
        data = np.array(hf["data"])
        mask = np.array(hf["mask"])
    return np.ma.masked_array(data, mask)


def load_raw(filename, data_type, dims, byteswap=False):
    """Lit un fichier binaire brut et renvoie un ndarray ``(nx, ny, nz)``.

    dims : tuple/list/array des dimensions de l'image.
    data_type : un `dtype` numpy (`np.dtype(...)`, `"uint8"`, ...). Le py2
        documentait `np.sctypeDict`, supprime dans numpy 2 ; `np.dtype` le
        remplace et fait le meme travail.

    ATTENTION a l'ordre : le tampon brut est lu en **x-fastest**
    (``p = i + nx*j + nx*ny*k``), c'est-a-dire en ordre column-major du tableau
    numpy et non en ordre C. Un fichier ecrit par `np.save` n'est donc **pas**
    lisible par cette fonction ; il faut `arr.transpose().ravel().tofile(...)`.
    C'est la convention historique de cette fonction, inchangee depuis le py2.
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
    """Ecrit un champ vecteur dans un fichier vtk (enveloppe historique).

    `tvtk` n'etait plus installe ni maintenu : reecrit sur `vtk`. Sans
    `filename`, renvoie un **`vtk.vtkImageData`** la ou le py2 renvoyait un
    `tvtk.StructuredPoints`. L'extension prime sur `xml`, comme dans le py2.
    """
    if filename is None:
        return _make_vector_image_data(x, y, z)

    fmt = _vtk_format(filename, xml)
    _write_vtk(_as_vector_triplet(x, y, z), filename, fmt, vectors=True,
               name="vectors")


def numpy_to_vtk(data, filename=None, xml=True):
    """Ecrit un scalaire dans un fichier vtk (enveloppe historique).

    Reecrit sur `vtk` (`tvtk` n'est plus installe ni maintenu). Sans
    `filename`, renvoie un **`vtk.vtkImageData`**. L'extension prime sur `xml`.
    """
    if filename is None:
        return _make_scalar_image_data(data)

    fmt = _vtk_format(filename, xml)
    _write_vtk(_as_scalar_array(np.asarray(data)), filename, fmt,
               vectors=False, name="scalars")


def _make_vector_image_data(x, y, z):
    """Construit un vtkImageData portant des VECTORS, sans ecrire le fichier."""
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
    """Construit un vtkImageData portant des SCALARS, sans ecrire le fichier."""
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
    """Enveloppe historique : ``read_image(filename)``."""
    return read_image(filename)


def save_image(image, filename):
    """Enveloppe historique : ``write_image(image, filename)``.

    Le chemin PIL de l'ancien code (`.png` et tout format inconnu) a disparu :
    il n'y a plus de `print("Unrecognized file extension")` suivi d'un
    `UnboundLocalError`, il y a une `ValueError` qui liste les extensions
    acceptees. Un scalaire 2D est toujours promu en 3D.
    """
    return write_image(np.asarray(image), filename, "data")


# ---------------------------------------------------------------------------
# itk -- conserve tel quel, la conversion VTK -> itk reste non testee
# ---------------------------------------------------------------------------

#~ def itk_image_type(type, dims):
#~ import itk
#~ type_dict = {'UC': itk.UC, 'F': itk.F, 'UI': itk.UI, 'US': itk.US}
#~ return itk.Image[type_dict[type], dims]
#~
#~ def vtkf_to_itk(filename, type='UC', dims=3):
#~ """Pour ouvrir un fichier vtk et le convertir en image itk - type par défaut : unsigned char, 3 dimensions"""
#~ import itk
#~ image_type = itk_image_type(type, dims)
#~ importer = itk.ImageFileReader[image_type].New()
#~ importer.SetFileName(filename)
#~ importer.Update()
#~ #output_array = itk.PyBuffer[image_type].GetArrayFromImage(reader.GetOutput()).transpose()
#~ #view_np(output_array)
#~ return importer