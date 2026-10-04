# -*- coding: utf-8 -*-
#
#       sans titre.py
#
#       Copyright 2011 jlux <jlux@tohubohus>
#
#       This program is free software; you can redistribute it and/or modify
#       it under the terms of the GNU General Public License as published by
#       the Free Software Foundation; either version 2 of the License, or
#       (at your option) any later version.
#
#       This program is distributed in the hope that it will be useful,
#       but WITHOUT ANY WARRANTY; without even the implied warranty of
#       MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#       GNU General Public License for more details.
#
#       You should have received a copy of the GNU General Public License
#       along with this program; if not, write to the Free Software
#       Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston,
#       MA 02110-1301, USA.

from __future__ import division

import numpy as np
import scipy.ndimage as nd
import skimage.morphology as skmorph
from skimage.util import apply_parallel
from . import io
import os

# cupy est une dependance optionnelle (`pip install pymiam[gpu]`). L'import est
# fait dans `_import_cupy()`, appele par `granulo_cupy`, et pas au niveau
# module : `pymiam/__init__.py` fait `import *` sur ce module, donc un import
# au niveau module faisait tomber le package entier sur une machine sans GPU.


def _import_cupy():
    """Importe cupy et ses outils morphologiques a la demande.

    Retourne (cp, binary_erosion, binary_dilation). Leve un `ImportError` au
    message explicite si cupy est absent -- uniquement au moment de l'appel,
    jamais a l'import du module.
    """
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import binary_erosion, binary_dilation
    except ImportError as exc:
        raise ImportError(
            "cupy requis pour cette fonction : installez-le avec "
            "`pip install pymiam[gpu]` (cupy est absent : %s)." % exc
        ) from exc
    return cp, binary_erosion, binary_dilation


def granulo_cupy(
    image, output=None, selem="ball", maxit=-1, invert=False, normalize=True, border_value=1, return_img=False
):
    """Calcule la granulométrie par ouverture d'une image 3D binaire sur GPU.

    Parameters:
    -----------
    image : np.ndarray
        Image binaire 3D d'entrée (CPU).
    output : str, optional
        Chemin du fichier CSV de sortie.
    selem : str
        Type d'élément structurant ('ball', 'cube', 'oct').
    maxit : int
        Nombre maximal d'itérations.
    invert : bool
        Si True, inverse les phases (0 et 1).
    normalize : bool
        Si True, normalise par les pixels supprimés, sinon par les pixels initiaux.
    border_value : int
        Valeur de gestion des bords pour la morphologie.
    """
    import csv

    cp, binary_erosion, binary_dilation = _import_cupy()

    # Transfert initial sur le GPU et inversion si nécessaire
    img_gpu = cp.array(image, dtype=cp.uint8)
    if invert:
        img_gpu = (img_gpu + 1) % 2
    else:
        img_gpu = img_gpu % 2

    nini = float(img_gpu.sum())
    npix = nini
    vol = []
    diameters = []
    i = 0
    im_dims = img_gpu.shape

    if maxit < 0:
        maxit = max(im_dims) // 2

    # Sélection de l'élément structurant (généré sur CPU puis envoyé sur GPU)
    se_func = {
        "ball": skmorph.ball,
        "cube": skmorph.cube,
        "oct": skmorph.octahedron,
    }.get(selem, skmorph.ball)

    print(f"Total pixels: {nini} - Dimensions: {im_dims}")

    # Préparation du fichier CSV
    writer = None
    outputfile = None
    if output:
        if not output.endswith(".csv"):
            output = os.path.splitext(output)[0] + ".csv"
        outputfile = open(output, "w", newline="")
        writer = csv.writer(outputfile, dialect="excel")
        writer.writerow(["Granulometry by opening (CuPy)"])
        writer.writerow(["Diameter", "pixel area", "probability", "cumulative"])

    def binary_opening(x, structure, iterations, border_value):
        x = binary_erosion(x, structure=structure, iterations=iterations, border_value=border_value)
        x = binary_erosion(x, structure=structure, iterations=iterations, border_value=0)
        return x

    # Boucle morphologique sur GPU
    while npix > 0 and i < maxit:
        i += 1
        print(f"Iteration {i:3d}: ", end="")

        # Génération de l'élément structurant et copie VRAM
        se_cpu = se_func(i) if selem == "ball" else se_func(1 if selem == "oct" else 3)
        se_gpu = cp.array(se_cpu, dtype=cp.uint8)

        # Ouverture morphologique parallélisée
        if selem == "ball":
            opened_gpu = binary_opening(img_gpu, structure=se_gpu, iterations=1, border_value=border_value)
        else:
            opened_gpu = binary_opening(img_gpu, structure=se_gpu, iterations=i, border_value=border_value)

        npixtemp = float(opened_gpu.sum())
        deleted = npix - npixtemp
        vol.append(deleted)
        diameters.append(2 * i)

        print(f"{deleted:10.0f} pixels deleted, {npixtemp:10.0f} left")
        npix = npixtemp

    # Calcul des statistiques (rapatriement des scalaires légers sur CPU)
    vol = np.array(vol)
    diameters = np.array(diameters)

    if len(vol) == 0 or vol.sum() == 0:
        print("Aucun pixel n'a été supprimé. Vérifiez vos seuils ou votre taille d'image.")
        return [], []

    prob = vol / vol.sum() if normalize else vol / nini
    avg = np.average(diameters, weights=prob)
    stdev = np.sqrt(np.average((diameters - avg) ** 2, weights=prob))

    # Écriture finale
    if writer:
        for idx, size in enumerate(diameters):
            writer.writerow([size, vol[idx], prob[idx], prob[: idx + 1].sum()])
        writer.writerow(["AVG:", avg])
        writer.writerow(["STDEV:", stdev])
        outputfile.close()

    if return_img:
        return vol, prob, opened_gpu
    else:
        return vol, prob


def granulo(
    image,
    output=None,
    selem="ball",
    maxit=-1,
    invert=False,
    save_image=True,
    maxsesize=6,
    parallel=True,
    normalize=True,
    border_value=1,
):

    import csv

    """Perform a granulometric analysis on 3D binary image
    maxsesize: for sizes > maxsesize, replaces the erosion of size S by several erosion of size S//np.ceil(S/maxsesize)
    if normalize is True, we normalize the probabilites by the total sum of deleted pixels and not by the total sum of pixels in the image
    """

    if invert:
        image = (image + 1) % 2
    else:
        image = image % 2

    nini = float(image.sum())
    npix = nini
    vol = []
    diameters = []
    i = 0
    im_dims = image.shape
    # np.product a ete supprime par numpy 2 (c'etait un alias de np.prod,
    # meme implementation, resultat identique au bit).
    im_vol = np.prod(im_dims)

    se = {"ball": skmorph.ball, "cube": skmorph.cube, "oct": skmorph.octahedron}.get(selem, skmorph.ball)
    print("Granulometry by opening using {} structuring element".format(se))

    if maxit < 0:
        maxit = max(im_dims) // 2

    print("Total number of pixels:", nini, "- Dimensions: ", image.shape)

    opening = nd.morphology.binary_opening
    erosion = nd.morphology.binary_erosion
    dilation = nd.morphology.binary_dilation

    if output:

        if not output.endswith("csv"):
            output = os.path.splitext(output)[0] + ".csv"

        outputfile = open(output, "w")
        writer = csv.writer(outputfile, dialect="excel")
        writer.writerow(["Granulometry by opening"])
        writer.writerow(["Inversion", str(invert)])
        if not invert:
            writer.writerow(["Fraction of pixels >0", str(float(nini) / float(im_vol))])
            writer.writerow(["Number of pixels >0", str(int(nini))])
        else:
            writer.writerow(["Fraction of pixels = 0", str(float(nini) / float(im_vol))])
            writer.writerow(["Number of pixels = 0", str(int(nini))])

        writer.writerow(["Diameter", "pixel area", " probability", "cumulative"])

    mode = None

    #  Performs openings with se of increasing size until image is totally empty (i.e. black)
    while npix > 0 and i < maxit:
        i += 1
        depth = i + 1
        print("itération {:3d}: ".format(i), end="")
        if selem == "ball":
            if i <= maxsesize:
                if parallel:
                    image = apply_parallel(
                        opening,
                        image,
                        chunks=None,
                        depth=depth,
                        mode=mode,
                        extra_keywords={"structure": se(i), "border_value": border_value},
                        compute=True,
                    )
                else:
                    image = nd.morphology.binary_opening(
                        image, structure=se(i), iterations=1, border_value=border_value
                    ).astype(np.uint8)
            else:
                n = int(np.ceil(i / maxsesize))
                p = i % n
                d = i // n
                if p == 0:
                    if parallel:
                        image = apply_parallel(
                            opening,
                            image,
                            chunks=None,
                            depth=depth,
                            mode=mode,
                            extra_keywords={"structure": se(d), "iterations": n, "border_value": border_value},
                            compute=True,
                        )
                    else:
                        image = opening(image, structure=se(d), iterations=n, border_value=border_value).astype(
                            np.uint8
                        )
                else:
                    if parallel:
                        image = apply_parallel(
                            erosion,
                            image,
                            chunks=None,
                            depth=depth,
                            mode=mode,
                            extra_keywords={"structure": se(d), "iterations": n - 1, "border_value": border_value},
                            compute=True,
                        )
                        image = apply_parallel(
                            erosion,
                            image,
                            chunks=None,
                            depth=depth,
                            mode=mode,
                            extra_keywords={"structure": se(d + p), "iterations": 1, "border_value": border_value},
                            compute=True,
                        )
                        image = apply_parallel(
                            dilation,
                            image,
                            chunks=None,
                            depth=depth,
                            mode=mode,
                            extra_keywords={"structure": se(d), "iterations": n - 1, "border_value": border_value},
                            compute=True,
                        )
                        image = apply_parallel(
                            dilation,
                            image,
                            chunks=None,
                            depth=depth,
                            mode=mode,
                            extra_keywords={"structure": se(d + p), "iterations": 1, "border_value": border_value},
                            compute=True,
                        ).astype(np.uint8)
                    else:
                        image = erosion(image, structure=se(d), iterations=n - 1, border_value=border_value).astype(
                            np.uint8
                        )
                        image = erosion(image, structure=se(d + p), border_value=border_value).astype(np.uint8)
                        image = dilation(image, structure=se(d), iterations=n - 1, border_value=border_value).astype(
                            np.uint8
                        )
                        image = dilation(image, structure=se(d + p), border_value=border_value).astype(np.uint8)

        else:
            # Cube or octahedron
            size = 1 if selem == "oct" else 3

            if parallel:
                image = apply_parallel(
                    opening,
                    image,
                    chunks=None,
                    depth=depth,
                    mode=mode,
                    extra_keywords={"structure": se(size), "iterations": i, "border_value": border_value},
                    compute=True,
                )
            else:
                image = opening(image, structure=se(size), iterations=i, border_value=border_value).astype(np.uint8)

        npixtemp = image.sum()
        vol.append(npix - npixtemp)

        print(npix - npixtemp, " pixels deleted, ", npixtemp, " pixels left")

        npix = npixtemp
        diameters.append(2 * i)

    vol = np.array(vol)

    if normalize:
        prob = vol / vol.sum()
    else:
        prob = vol / nini

    avg = np.average(np.array(diameters), weights=prob)
    stdev = np.sqrt(np.average((np.array(diameters) - avg) ** 2, weights=prob))

    if output:
        for i, size in enumerate(diameters):
            writer.writerow([size, vol[i], prob[i], prob[: i + 1].sum()])
            outputfile.flush()

        writer.writerow(["AVG:", avg])
        writer.writerow(["STDEV:", stdev])

    if save_image:
        if output is None:
            output_img_name = "granulo_img.h5"
        else:
            output_img_name = os.path.splitext(output)[0]
        io.save_as_hdf5(image.astype(np.uint8), output_img_name)

    return vol, prob


def histogram(array, n=256):
    """Retourne une visualisation de l'histogramme d'une image array"""
    # histo=nd.measurements.histogram(array,bins=n)
    import matplotlib.pyplot as plt

    plt.hist(array.ravel(), n)
    plt.grid(True)
    plt.show()


def fraction(array, threshold):
    """Renvoie la proportion de pixelsd de valeur inférieure à threshold"""
    return np.where(array < threshold, 1.0, 0.0).sum() / array.size


def granulomap1(input, se=None):
    """Renvoie dans output la carte granulo par ouverture selon l'élément se de l'image input"""

    i = 0
    if se is None:
        se = nd.generate_binary_structure(input.ndim, 1).astype(input.dtype)
    output = np.copy(input)
    # eroded=np.copy(input)
    while input.max() > 0 and i < max(input.shape) / 2:
        i += 1
        input = nd.morphology.binary_opening(input, structure=se, iterations=i)
        # eroded=nd.morphology.binary_erosion(eroded, structure=se,border_value=0)
        # input=nd.morphology.binary_dilation(eroded,structure=se,iterations=i)
        output += input
    return output


def granulomap2(extf, se=None):
    """retourne la reconstruction de l'image à partir de la fonction d'extinction -> égale strictement la fonction granulomap...
    si se est le même que celui utilisé pour le calcul de la fonction d'extinction"""

    if se is None:
        se = nd.generate_binary_structure(extf.ndim, 1).astype(extf.dtype)
    gmap = np.where(extf == 1, 1, 0)
    for i in range(extf.max(), 1, -1):
        gmap = np.maximum(
            gmap,
            i
            * nd.morphology.binary_dilation(np.where(extf == i, 1, 0), structure=se, iterations=i - 1, border_value=0),
        )
    return gmap


def extinction_function(array, se=None):
    """Renvoie une image avec les centres de boules maximum (labélisés par rang d'obtention)==fonction d'extinction"""
    print("--- Calcul des centres des boules maximales ---")

    # output=np.zeros(shape=array.shape).astype(array.dtype)
    dim = array.ndim

    if se is None:
        se = nd.generate_binary_structure(dim, 1).astype(array.dtype)

    output = array - nd.morphology.binary_opening(array, structure=se)
    i = 0

    while array.max() != 0:
        i += 1
        array = nd.morphology.binary_erosion(array, structure=se)
        output += (i + 1) * (array - nd.morphology.binary_opening(array, structure=se))
        # iu.view(output)
        # print output.max()
        # iu.view(output)

    return output


def pREV(array, n=1, nstep=10):

    import random as rd
    import time

    """Compute the porosity in volumes of increasing sizes centered at n random locations
    return dict of dict res[key1][key2][value]
    key1: (i,j,k) center of volume,
    key2: volume size
    value: porosity """

    rd.seed(time.time())
    if nstep <= 0:
        nstep = 10

    step = int(np.rint(np.max(array.shape) / (nstep)))

    nx, ny, nz = array.shape
    res = {}

    for _ in range(n):

        i = rd.randint(0, nx - 1)
        j = rd.randint(0, ny - 1)
        k = rd.randint(0, nz - 1)
        incr = 0
        counter = 0
        key = "{0},{1},{2}".format(i, j, k)
        res[key] = {}

        while counter < nstep:
            incr += step
            counter += 1
            a = array[
                max(0, i - incr) : min(nx, i + incr + 1),
                max(0, j - incr) : min(ny, j + incr + 1),
                max(0, k - incr) : min(nz, k + incr + 1),
            ]
            res[key][a.shape] = 1.0 - a.sum() / np.prod(a.shape)

    return res


def extract_percolating_pixels(im, face="x", connectivity="cityblock"):
    """im is a binary image where porosity value is 0
    Close the porosity which is not connected to the given opposite faces ('x', 'y' or 'z')"""

    if face not in ["x", "y", "z"]:
        print("face (str) must be 'x', 'y' or 'z'. Aborting")
        return im

    if connectivity == "cityblock":
        struct = nd.generate_binary_structure(im.ndim, 1)
    elif connectivity == "chessboard":
        struct = nd.generate_binary_structure(im.ndim, im.ndim)

    temp = np.pad(im, pad_width=1, mode="constant", constant_values=1)

    # First pass
    if face == "x":
        temp[0, :, :] = 0
    elif face == "y":
        temp[:, 0, :] = 0
    elif face == "z":
        temp[:, :, 0] = 0

    temp = nd.binary_fill_holes(temp, structure=struct)

    # Second pass
    if face == "x":
        temp[0, :, :] = 1
        temp[-1, :, :] = 0
    elif face == "y":
        temp[:, 0, :] = 1
        temp[:, -1, :] = 0
    elif face == "z":
        temp[:, :, 0] = 1
        temp[:, :, -1] = 0

    temp = nd.binary_fill_holes(temp, structure=struct)

    return temp[1:-1, 1:-1, 1:-1]


def pslices(array, direction):
    """Compute frcation of non zero voxel in slices in given direction (either 0,1 or 2)"""

    ax = [0, 1, 2]
    ax.remove(direction)
    surf = np.prod([array.shape[i] for i in ax])

    return array.sum(tuple(ax)) / surf
