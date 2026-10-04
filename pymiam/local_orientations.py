#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
#       local_orientations.py
#
#       Copyright 2011 jlux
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

"""
Champ d'orientations locales -- port Python 3 + numba du fichier Python 2 +
weave `directional_analysis_shared_array_1.0.py` (identique octet pour octet au
fichier migre, sha256 91d71566...5353).

JALON A = port fidele + `prange`. Le solveur symetrique 3x3 analytique qui
remplacera l'appel a `eigh` par voxel est le jalon B, pas fait ici.

weave est mort (0.53.11, aucun support py3.12+/Windows) : les trois blocs
`inline()` ont ete reecrits a la main en numba. Le `multiprocessing.Pool` et le
tableau partage `ctypes` ont ete supprimes : en `spawn` (Windows) les globales
du parent n'etaient pas heritees dans les workers, donc le code etait cassé.

Choix structurant : `fastmath=False` sur tous les decorateurs. `fastmath` autorise
LLVM a reordonner les operations flottantes et casse la reproductibilite, ce qui
est inacceptable ici (le but est l'identite numerique avec le py2).

Lissage : le py2 faisait UNE passe de Gauss-Seidel (lecture et ecriture de x/y/z
dans le meme champ), donc non reproductible d'un `parallel=True` a l'autre. La
passe est ici decoupee en deux etages separes par une barrier implicite : un
Jacobi a double tampon (reproductible par construction) puis un calcul de
`scalars` qui ne fait aucune lecture croisee. Le parametre `smooth_iter` permet
de repasser plusieurs fois le premier etage en ping-pong.

Vocabulaire du scalaire : `radius` ne dit plus que **quelle grandeur**
(`length`, `average`, `eigenval`, `anisotropy`) ; `rank` est le **seul**
bouton « quel axe », et tous les modes le respectent. L'ancien
`smooth_radius_mode` est supprime : c'est `radius` qui s'applique aux deux
passes. Les anciens `radius='min'` / `'max'` etait `length` avec un axe code
en dur ; ils lèvent une `ValueError` qui propose `rank=0` / `rank=1`. Avec
`rank=2`, `length` et `average` sont **identiques bit a bit** a ce qu'ils
etaient avant le refactor. Voir `docs/API.md` §3 et §4.7.

Stockage float32, arithmetique float64 : `x/y/z/scalars` et le snapshot
`x1/y1/z1` sont alloues en `dtype` (float32 par defaut), mais toute la
geometrie (pas de marche, tenseur, `eigh`, alignement par signe) reste float64
et n'est castee qu'a l'ecriture, explicitement (`np.float64(...)` au site
d'ecriture). Le pic memoire passe de 56 a 28 octets/voxel, soit 7.5 Go -> 3.75
Go en 512^3, pour une quantisation de ~6e-8 en relatif -- deja presente dans
les goldens, qui sont stockes en float32. Voir `docs/API.md` sections 4 et 8.

Le contrat d'API public est fige et documente dans `docs/API.md`.
"""

from __future__ import division

import argparse
import os
import time
import warnings

import numpy as np
from numba import njit, prange

pi = np.pi

# multiprocessing.cpu_count() -> os.cpu_count() : le Pool a disparu, mais le
# nom est garde pour compatibilite avec le code appelant.
NCPU = os.cpu_count()

# Modes numeriques -> codes entiers. numba n'accepte pas les chaines en
# nopython ; la conversion est faite ici, hors du code compile.
#
# Le mode ne dit plus QUE la grandeur calculee. L'axe est toujours choisi par
# `rank`, y compris pour les modes geometriques : c'est le point du refactor.
RADIUS_CODES = {
    "length": 0,       # demi-distance moyenne le long de u_rank
    "average": 1,      # rayon moyen d'Altendorf dans le plan ⟂ u_rank
    "eigenval": 2,     # lambda_rank
    "anisotropy": 3,   # (lambda2 - lambda1) / (lambda2 + lambda1)
}

#: Modes de `radius` supprimes, et le `rank` qui les remplace exactement.
#:
#: `min`, `max` et `length` etaient **le meme algorithme** applique a un axe
#: different : `_march_half_chords` puis `(l+ + l-)/2`, avec des indices codes
#: en dur qui ignoraient `rank` (`min` -> `eigenvec[:, 0]`, `max` ->
#: `eigenvec[:, 1]`, `length` -> `eigenvec[:, 2]`). Ce sont trois valeurs de
#: `rank` deguisees en trois modes.
#:
#: Ils sont supprimes, et le silent est pire que l'erreur : un utilisateur qui
#: ecrivait `radius='max'` croirait avoir change d'axe alors qu'il aurait
#: obtenu exactement le meme champ.
REMOVED_RADIUS_AXES = {
    "min": 0,
    "max": 1,
}

#: Modes de l'ancien `smooth_radius_mode` supprimes **sans equivalent**.
#:
#: `maxlength` / `minlength` prenaient le plus long / le plus court des deux
#: **COTES** de la corde, c'est-a-dire des longueurs de segment -- pas un axe,
#: pas une valeur propre. Aucun mode de `radius` ne les produit, et `rank` ne
#: peut pas les exprimer. Les mapper sur `min` / `max` serait un contresens :
#: dans un volume anisotrope, « le plus petit axe » et « le cote le plus
#: court » n'ont aucun rapport. Ils sont donc refuses explicitement.
REMOVED_CHORD_SIDE_MODES = ("maxlength", "minlength")


def _removed_axis_message(radius, rank_replacement):
    """Message d'erreur pour `radius='min'` / `radius='max'`."""
    return (
        "radius={0!r} est supprime. Ce mode etait la demi-distance moyenne le "
        "long de eigenvec[:, {1}] -- c'est-a-dire exactement l'algorithme de "
        "radius='length', applique a un axe code en dur, `rank` etant ignore. "
        "Utiliser radius='length', rank={1}. Le mode `radius` ne dit plus "
        "*quel axe* : c'est `rank`, et lui seul.".format(
            radius, rank_replacement)
    )


def _removed_chord_side_message(value):
    """Message d'erreur pour `radius='maxlength'` / `'minlength'`.

    Ces noms venaient de `smooth_radius_mode`, ou ils designate le plus long /
    le plus court des deux **cotes** de la corde. C'est une longueur de
    segment, pas une direction : le dire explicitement evite qu'on les
    traduise par `rank=0` / `rank=1`, qui est un contresens.
    """
    return (
        "radius={0!r} n'est pas un mode de rayon : c'etait une valeur de "
        "l'ancien `smooth_radius_mode`, et il prenait le {1} des deux COTES de "
        "la corde (les deux demi-cordes, pas un axe propre). Ce n'est pas une "
        "direction, donc pas un rang de vecteur propre : aucun mode de "
        "`radius` ne le produit, et `rank` ne peut pas l'exprimer. Si "
        "l'intention etait un axe, utiliser radius='length' avec rank=0 "
        "(plus petite valeur propre) ou rank=1 (intermediaire) -- mais le "
        "resultat sera different de {0!r}, qui portait sur un segment.".format(
            value, "plus long" if value == "maxlength" else "plus court")
    )


#: Message de la `TypeError` levee si `smooth_radius_mode` est fourni. Ecrit
#: noir sur blanc parce que ce parametre avait une faute de vocabulaire :
#: `smooth_radius_mode='maxlength'` etait le plus long des deux COTES, quand
#: `radius='max'` etait l'axe de valeur propre intermediaire -- le meme mot
#: ne voulait pas dire la meme chose. C'est le pire genre de piege, et c'est
#: une des raisons de la suppression.
_SMOOTH_RADIUS_MODE_REMOVED = (
    "le parametre `smooth_radius_mode` n'existe plus : le mode `radius` "
    "s'applique aux DEUX passes, avant et apres lissage. Regle : un mode "
    "geometrique est recalcule sur la direction lissee, un mode de tenseur "
    "garde la valeur de la premiere passe (voir docs/API.md §4.7). "
    "Correspondances : ancien 'length' -> radius='length' ; ancien 'radius' -> "
    "radius='average' ; ancien 'no' -> radius='eigenval' ou 'anisotropy'. Les "
    "anciens 'maxlength' / 'minlength' (le plus long / le plus court des deux "
    "COTES de la corde) n'ont AUCUN equivalent : ce sont des longueurs de "
    "segment, pas des axes. Si l'intention etait un axe, utiliser "
    "radius='length' avec rank=0 ou rank=1."
)


def _check_radius(radius):
    """Valide `radius` et renvoie son code, ou leve avec le bon message.

    Les modes supprimes ont chacun leur message : un message generique
    "valeur inconnue" obligerait l'utilisateur a deviner que 'min' etait un
    axe, alors que l'information est dans le code.
    """
    if radius in RADIUS_CODES:
        return RADIUS_CODES[radius]
    if radius in REMOVED_RADIUS_AXES:
        raise ValueError(_removed_axis_message(radius,
                                               REMOVED_RADIUS_AXES[radius]))
    if radius in REMOVED_CHORD_SIDE_MODES:
        raise ValueError(_removed_chord_side_message(radius))
    raise ValueError("radius inconnu: {0!r} (attendu: {1})".format(
        radius, sorted(RADIUS_CODES)))


#: Modes de `radius` qui sont des grandeurs de **TENSEUR**. Leur scalaire est
#: donc conserve tel quel par le lissage (cf. la regle de recalcul), ce qui
#: doit etre dit a l'utilisateur plutot que laisse a deviner.
TENSOR_RADIUS_MODES = ("eigenval", "anisotropy")

#: Ce qu'est reellement chaque mode de tenseur, pour adapter le message
#: d'avertissement : 'eigenval' et 'anisotropy' ne sont pas deux Variations du
#: meme mot, et dire "ce n'est pas une longueur" pour les deux serait
#: approximatif.
_TENSOR_RADIUS_WHAT = {
    "eigenval": "une valeur propre du tenseur d'orientation, pas une longueur",
    "anisotropy": "un rapport de valeurs propres du tenseur d'orientation, "
                  "pas une longueur",
}


def _tensor_radius_warning(radius):
    """Message du `RuntimeWarning` emis pour un mode de tenseur + lissage.

    Le mode est nomme, la raison est donnee, et les modes geometriques sont
    proposes : c'est exactement l'information qui manque a l'utilisateur pour
    choisir.
    """
    return (
        "radius={0!r} est {1} : le lissage lisse le champ de DIRECTIONS, pas "
        "le tenseur d'orientation, donc il ne peut pas recalculer ce scalaire. "
        "La valeur de la premiere passe est conservee telle quelle, et "
        "smooth=True n'agit alors que sur le champ vecteur x/y/z. Utilisez "
        "radius='length' ou radius='average' pour que le lissage agisse aussi "
        "sur le champ scalaire.".format(radius, _TENSOR_RADIUS_WHAT[radius])
    )


# ---------------------------------------------------------------------------
# Jeu de directions
# ---------------------------------------------------------------------------

def directions_endpoints(n):
    """Retourne les vecteurs directeurs correspondant a une discretisation
    homogene de l'espace selon 2*n+1 directions selon les 3 axes.

    n=1 -> 13 directions, n=2 -> 49 directions (defaut).
    """
    endpoints = []

    for i in range(0, 2 * n + 1):
        for j in range(0, 2 * n + 1):
            xi = round(angle_projection(i, n), 2)
            xj = round(angle_projection(j, n), 2)

            # Face z=1
            endpoints.append((xi, xj, 1))
            # Moitie du contour de la face z=0
            if i == 2 * n:
                endpoints.append((xi, xj, 0))
            if j == 2 * n and i > 0 and i < 2 * n:
                endpoints.append((xi, xj, 0))
            # Faces x=+/-1 & y=+/-1
            if j > n and j < 2 * n:
                endpoints.append((1, xi, xj))
                endpoints.append((-1, xi, xj))
                if i > 0 and i < 2 * n:
                    endpoints.append((xi, 1, xj))
                    endpoints.append((xi, -1, xj))

    endpoints = [tuple(np.asarray(e) / np.sqrt(np.dot(np.asarray(e), np.asarray(e))))
                 for e in endpoints]

    return endpoints


def angle_projection(i, n):
    """Projection angulaire de l'indice i sur [-1, 1] pour une decoupe en 2n+1
    points."""
    from numpy import tan, pi
    if i >= n:
        return tan((i - n) * pi / float(4 * n))
    else:
        return -tan((n - i) * pi / float(4 * n))


# ---------------------------------------------------------------------------
# Tenseur d'orientation (version NumPy, utilisee hors du kernel)
# ---------------------------------------------------------------------------

def orientation_tensor(data):
    """Compute the local orientation tensor from the N vectors contained in data (shape Nx3)
    The local orientation tensor is defined by (1/N)sum(v_i x v_j), where x means the outer product between each vectors v_i i=1, N

    Input:
        list of 3-tuples or array of shape Nx3
    Returns:
        eigenvalues : array of shape (3)
        eigenvectors :array of shape (3,3)
        (sorted in increasing order)

    NOTE: le py2 d'origine appelait `np.linalg.eig`, le solveur general, qui
    renvoie des vecteurs propres *complexes* pour une matrice symetrique ; le
    `astype(np.float64)` qui suivait tronquait silencieusement la partie
    imaginaire. On utilise `eigh`, qui est le solveur prevu pour les matrices
    symetriques : resultat correct, plus rapide, et reellement reel.
    """
    data = np.array(data)
    I11 = (data[:, 0] ** 2).sum()
    I22 = (data[:, 1] ** 2).sum()
    I33 = (data[:, 2] ** 2).sum()
    I12 = (data[:, 0] * data[:, 1]).sum()
    I13 = (data[:, 0] * data[:, 2]).sum()
    I23 = (data[:, 1] * data[:, 2]).sum()

    M = np.array([[I11, I12, I13], [I12, I22, I23], [I13, I23, I33]]) / float(data.shape[0])

    eigenval, eigenvec = np.linalg.eigh(M)
    idx = eigenval.argsort()
    return eigenval[idx], eigenvec[:, idx]


# ---------------------------------------------------------------------------
# Marche des demi-cordes -- SEUL kernel de marche du module
# ---------------------------------------------------------------------------

@njit(inline="always", cache=True, error_model="numpy")
def _march_half_chords(img, ox, oy, oz, vx, vy, vz, limit):
    """Marche pas a pas le long de +v puis de -v depuis le voxel (ox, oy, oz)
    et retourne le couple (demi-corde dans +v, demi-corde dans -v).

    C'est l'unique primitive de marche du module : `compute_half_chords` (n
    directions) et `compute_segment_length` (un vecteur) ne sont que deux
    appels a cette fonction -- le second est le cas n=1 du premier.

    Parametres
    ----------
    img : ndarray 3D
        fond = 0, objet > 0.
    ox, oy, oz : float
        position de depart (le voxel lui-meme).
    vx, vy, vz : float
        direction unitaire.
    limit : float
        demi-distance maximale de parcours. Si 0, remplacé par
        max(img.shape), comme dans le C++ d'origine (`if (limit==0.)`).

    ecart assume par rapport au C++ d'origine :
      * les calculs geometriques sont en float64, pas en float32 (le C++ usarit
        `std::valarray<float>`). Non verifiable de toute facon -- le py2 ne
        tourne plus -- et incoherent avec la sortie float64 de l'API.
      * une lecture hors de l'image vaut 0 (fond). Le C++ d'origine indexait
        `img` sans controle de bornes, donc hors volume il lisaient de la
        memoire non initialisee. On applique ici l'intention de `main()`, qui
        borde l'image de deux voxels de zeros.
    """
    nx = img.shape[0]
    ny = img.shape[1]
    nz = img.shape[2]

    if limit == 0.0:
        limit = float(nx)
        if ny > limit:
            limit = float(ny)
        if nz > limit:
            limit = float(nz)

    dx = vx * limit
    dy = vy * limit
    dz = vz * limit

    amax = abs(dx)
    if abs(dy) > amax:
        amax = abs(dy)
    if abs(dz) > amax:
        amax = abs(dz)

    # std::round() du C++ : arrondi au plus proche, 0.5 s'ecartant de zero.
    # round() de Python est banker's rounding : numeriquement different.
    nstep = int(np.floor(amax + 0.5))
    if nstep < 1:
        # Inatteignable pour un vecteur normalise et limit >= 1
        # (max|composante| >= 1/sqrt(3) > 0.5). Garde purely defensive contre
        # une division par zero.
        nstep = 1

    dist0 = 0.0
    dist1 = 0.0

    for l in range(2):
        sign = 1.0 if l == 0 else -1.0
        stx = dx * sign / nstep
        sty = dy * sign / nstep
        stz = dz * sign / nstep

        p0 = ox
        p1 = oy
        p2 = oz
        t0 = ox
        t1 = oy
        t2 = oz
        end = 0
        dist = 0.0
        bc = 0

        for s in range(nstep):
            p0 += stx
            p1 += sty
            p2 += stz

            ii = int(p0)
            jj = int(p1)
            kk = int(p2)
            if ii < 0 or ii >= nx or jj < 0 or jj >= ny or kk < 0 or kk >= nz:
                value = 0  # hors image => fond
            else:
                value = img[ii, jj, kk]

            if value < 1:
                end = 1
                a0 = t0 - ox
                a1 = t1 - oy
                a2 = t2 - oz
                b0 = p0 - t0
                b1 = p1 - t1
                b2 = p2 - t2
                dist = np.sqrt(a0 * a0 + a1 * a1 + a2 * a2) \
                    + np.sqrt(b0 * b0 + b1 * b1 + b2 * b2) / 2.0

                # BUG connu non corrige (herite du py2, ligne 139/467) : la
                # condition sur p[1] a ete remplacee par une seconde condition
                # sur p[0]. Sans effet : `bc` n'est lu nulle part (le bloc
                # correctif associe est commente depuis le py2 d'origine).
                if ii == 0 or ii == nx - 1 or ii == 0 or jj == ny - 1 or kk == 0 or kk == nz - 1:
                    bc = 1
                break

            t0 = p0
            t1 = p1
            t2 = p2

        # Si on atteint la limite avant de sortir de l'objet
        if end == 0:
            a0 = t0 - ox
            a1 = t1 - oy
            a2 = t2 - oz
            dist = np.sqrt(a0 * a0 + a1 * a1 + a2 * a2)

        if l == 0:
            dist0 = dist
        else:
            dist1 = dist

    return dist0, dist1


@njit(cache=True, error_model="numpy")
def _half_chords_at(img, ox, oy, oz, vectors, limit):
    """Demi-cordes pour les `n` directions de `vectors`.

    Les lignes n..2n-1 sont les opposes des lignes 0..n-1 : c'est
    l'antisymetrie `half_chords[len(vectors):] = -half_chords[:len(vectors)]`
    du py2, conservee telle quelle. Le tableau est une variable locale du
    thread (plus de global ecrit puis relu par du Python).
    """
    n = vectors.shape[0]
    hc = np.zeros((2 * n, 3), dtype=np.float64)

    for k in range(n):
        d0, d1 = _march_half_chords(img, ox, oy, oz,
                                    vectors[k, 0], vectors[k, 1], vectors[k, 2],
                                    limit)
        half = (d0 + d1) / 2.0
        vx = vectors[k, 0]
        vy = vectors[k, 1]
        vz = vectors[k, 2]
        hc[k, 0] = vx * half
        hc[k, 1] = vy * half
        hc[k, 2] = vz * half
        hc[n + k, 0] = -vx * half
        hc[n + k, 1] = -vy * half
        hc[n + k, 2] = -vz * half

    return hc


@njit(cache=True, error_model="numpy")
def _tensor_and_eigh(hc):
    """Tenseur d'orientation puis diagonalisation.

    `np.linalg.eigh` est supporte en mode nopython par numba 0.68 (verifie) :
    aucun repli NumPy pur n'est necessaire. Le jalon B supprimera cet appel
    par voxel au profit d'un solveur symetrique 3x3 analytique.
    """
    n2 = hc.shape[0]
    I11 = np.sum(hc[:, 0] * hc[:, 0])
    I22 = np.sum(hc[:, 1] * hc[:, 1])
    I33 = np.sum(hc[:, 2] * hc[:, 2])
    I12 = np.sum(hc[:, 0] * hc[:, 1])
    I13 = np.sum(hc[:, 0] * hc[:, 2])
    I23 = np.sum(hc[:, 1] * hc[:, 2])

    # division vraie (pas 1.0/n2 * Iij : ce n'est pas le meme flottant)
    M = np.empty((3, 3), dtype=np.float64)
    M[0, 0] = I11 / n2
    M[1, 1] = I22 / n2
    M[2, 2] = I33 / n2
    M[0, 1] = I12 / n2
    M[1, 0] = I12 / n2
    M[0, 2] = I13 / n2
    M[2, 0] = I13 / n2
    M[1, 2] = I23 / n2
    M[2, 1] = I23 / n2

    # eigh renvoie deja les valeurs propres en ordre croissant.
    return np.linalg.eigh(M)


@njit(cache=True, error_model="numpy")
def _window_mean(r, lo, hi):
    """Moyenne de r[lo:hi]. Pour avg=1 (seul cas atteignable via l'API) la
    fenetre fait 2 elements et le resultat est identique a np.mean."""
    s = 0.0
    n = 0
    for i in range(lo, hi):
        s += r[i]
        n += 1
    if n == 0:
        return 0.0
    return s / n


@njit(cache=True, error_model="numpy")
def _average_radius(hc, vectors, vx, vy, vz, avg):
    """Rayon moyen d'Altendorf et al. : demi-corde projetee sur le plan
    perpendiculaire a v, trie, puis moyenne d'une fenetre centrale.

    `avg <= 0` reproduit le `avg is None` du py2 (mean trimme, avg = n//4).
    """
    n = vectors.shape[0]
    r = np.zeros(n, dtype=np.float64)

    for i in range(n):
        hx = hc[i, 0]
        hy = hc[i, 1]
        hz = hc[i, 2]
        nrm = np.sqrt(hx * hx + hy * hy + hz * hz)
        c = abs(vx * vectors[i, 0] + vy * vectors[i, 1] + vz * vectors[i, 2])
        # py2 : min(|dot|, 1) -- un `min` laissait passer 1+eps vers arccos,
        # donc NaN. np.clip(..., 0, 1) est la correction correcte.
        if c > 1.0:
            c = 1.0
        r[i] = nrm * abs(np.sin(np.arccos(c)))

    r.sort()

    a = avg
    if a <= 0:
        a = n // 4
    midpoint = n // 2
    hi = midpoint + a
    if hi > n:
        hi = n
    lo = midpoint - a
    if lo < 0:
        lo = 0
    d = _window_mean(r, lo, hi)

    # py2 : `while d == 0: midpoint += 1` sans borne -- le slice videait
    # silencieusement la liste et numpy renvoyait nan. On borne la boucle.
    while d == 0.0 and hi < n:
        midpoint += 1
        hi = midpoint + a
        if hi > n:
            hi = n
        lo = midpoint - a
        if lo < 0:
            lo = 0
        d = _window_mean(r, lo, hi)

    return d


# ---------------------------------------------------------------------------
# Kernel 1 : champ d'orientations, un voxel par iteration de prange
# ---------------------------------------------------------------------------

@njit(inline="always", cache=True, error_model="numpy")
def _orientation_impl(img, vectors, coords, rank, radius_code, limit_hc,
                      limit_seg, x, y, z, scalars):
    """marche des endpoints -> tenseur -> diagonalisation -> vecteur de rang
    `rank` -> scalaire -> ecriture de x/y/z/scalars, sans aucun tableau
    intermediaire alloue par Python.

    Les quatre modes de `radius` **respectent tous `rank`**. Les modes
    geometriques (`length`, `average`) partent du vecteur de rang `rank`
    lui-meme -- celui qui vient d'etre ecrit dans x/y/z -- donc la coordonnee
    du champ et la grandeur du scalaire ne peuvent plus diverger. Les modes de
    tenseur (`eigenval`, `anisotropy`) sont des fonctions des valeurs propres.

    Avec `rank=2`, `length` et `average` donnent exactement ce que donnaient
    les anciens modes homonymes, qui utilisaient `eigenvec[:, 2]` code en dur :
    c'est l'invariant numerique verifie octet pour octet (docs/API.md §3).

    `limit_hc` est le `limit` passe a compute_half_chords (2*max(shape)), et
    `limit_seg` celui passe a compute_segment_length (0. -> max(img.shape)).
    Les deux etaient differents dans le py2 d'origine.
    """
    ncoords = coords.shape[0]

    for c in prange(ncoords):
        ci = coords[c, 0]
        cj = coords[c, 1]
        ck = coords[c, 2]
        ox = float(ci)
        oy = float(cj)
        oz = float(ck)

        hc = _half_chords_at(img, ox, oy, oz, vectors, limit_hc)
        eigenval, eigenvec = _tensor_and_eigh(hc)

        vx = eigenvec[0, rank]
        vy = eigenvec[1, rank]
        vz = eigenvec[2, rank]

        d = 0.0
        if radius_code == 0:      # 'length' : demi-distance le long de u_rank
            l1, l2 = _march_half_chords(img, ox, oy, oz, vx, vy, vz, limit_seg)
            d = (l1 + l2) / 2.0
        elif radius_code == 2:    # 'eigenval' -> lambda_rank
            d = eigenval[rank]
        elif radius_code == 3:    # 'anisotropy' -> sans dimension, donc
            #                              independant de `rank`
            d = (eigenval[2] - eigenval[1]) / (eigenval[2] + eigenval[1])
        else:                     # 'average' : rayon d'Altendorf dans le
            #                              plan perpendiculaire a u_rank
            d = _average_radius(hc, vectors, vx, vy, vz, 1)

        # Ecriture : le calcul est float64 (eigenvec vient de `eigh` sur une
        # matrice float64), le tableau de stockage peut etre float32. Le
        # `np.float64(...)` rend le caste explicite plutot que laisse
        # propager le type du tableau ; l'arithmetique, elle, ne depend
        # jamais du dtype de stockage.
        x[ci, cj, ck] = np.float64(vx)
        y[ci, cj, ck] = np.float64(vy)
        z[ci, cj, ck] = np.float64(vz)
        scalars[ci, cj, ck] = np.float64(d)


def _orientation_kernel_parallel(img, vectors, coords, rank, radius_code,
                                limit_hc, limit_seg, x, y, z, scalars):
    _orientation_impl(img, vectors, coords, rank, radius_code, limit_hc,
                      limit_seg, x, y, z, scalars)


def _orientation_kernel_serial(img, vectors, coords, rank, radius_code,
                              limit_hc, limit_seg, x, y, z, scalars):
    _orientation_impl(img, vectors, coords, rank, radius_code, limit_hc,
                      limit_seg, x, y, z, scalars)


# Deux fonctions Python distinctes, et non un simple drapeau `parallel` passe
# a njit() : la cle d'index de numba ne contient pas les options de
# compilation, et c'est le nom de la fonction qui les tient separes. Mesure :
# parallel 0.0886 s / serial 0.7716 s sur 100^3 a n_dir=2, soit 8.71x.
_orientation_parallel = njit(parallel=True, cache=True, fastmath=False,
                             nogil=True)(_orientation_kernel_parallel)
_orientation_serial = njit(parallel=False, cache=True, fastmath=False,
                           nogil=True)(_orientation_kernel_serial)

del _orientation_kernel_parallel
del _orientation_kernel_serial


# ---------------------------------------------------------------------------
# Kernel 2 : lissage du champ -- Jacobi par double buffer
# ---------------------------------------------------------------------------
#
# Le py2 faisait UNE passe de Gauss-Seidel : `local_smooth` lisait x/y/z chez les
# voisins *pendant* qu'il les reecrivait, donc le resultat dependait de l'ordre
# de parcours (et, en py2, de l'ordre des tranches du `multiprocessing.Pool`).
# Consequence mesuree : VEC-R2 et VEC-R2-SMOOTHED different, et le resultat
# change d'un `parallel=True` a l'autre.
#
# On decoupe la passe en deux etages *séparés par une barrier implicite* (fin
# d'un prange = fin de l'ecriture de tous les voxels) :
#
#   etage 1 (`_smooth_field_impl`)  : lit un instantane gele x0/y0/z0, ecrit
#                                    x1/y1/z1. Lecture et ecriture ne se
#                                    recouvrent jamais -> l'ordre de traitement
#                                    est IMPOSSIBLE d'influencer le resultat.
#   etage 2 (`_smooth_scalar_impl`) : lit son PROPRE vecteur lisse x[ci,cj,ck],
#                                    l'image, et ecrit scalars[ci,cj,ck]. Aucune
#                                    lecture croisee entre voxels : deja
#                                    deterministe avant correction.
#
# Cout : +3 volumes float64 (x1/y1/z1), soit 24 Mo en 100^3 mais 3 Go en 512^3.
# C'est le prix de la reproductibilite. Voir docs/API.md section 4.

@njit(inline="always", cache=True, error_model="numpy")
def _smooth_field_impl(img, coords, smoothsize, x0, y0, z0, x1, y1, z1):
    """Etape 1 du lissage : moyenne des vecteurs alignes par le signe.

    Pour chaque voxel de `coords`, accumule les vecteurs x0/y0/z0 des voisins
    non nuls de la boite (2*smoothsize+1)^3, en **opposant** chaque voisin si
    son produit scalaire avec la moyenne courante est negatif (regle du py2,
# conservee telle quelle), normalise, et ecrit dans x1/y1/z1.

    Le champ lu (x0/y0/z0) et le champ ecrit (x1/y1/z1) sont **deux tableaux
    distincts** : c'est ce qui rend le resultat independant de l'ordre de
    parcours, par construction, sans rien serialiser.

    On ne divise pas par zero si nrm == 0 (le py2 ne le faisait pas non plus) :
    un voxel dont toute la fenetre est a zero produit donc un NaN. Corriger
    serait un changement de sortie, donc un chantier separe.
    """
    ncoords = coords.shape[0]
    nx = img.shape[0]
    ny = img.shape[1]
    nz = img.shape[2]

    for c in prange(ncoords):
        ci = coords[c, 0]
        cj = coords[c, 1]
        ck = coords[c, 2]

        avx = 0.0
        avy = 0.0
        avz = 0.0

        for i in range(ci - smoothsize, ci + smoothsize + 1):
            for j in range(cj - smoothsize, cj + smoothsize + 1):
                for k in range(ck - smoothsize, ck + smoothsize + 1):
                    if i >= 0 and j >= 0 and k >= 0 and i < nx and j < ny and k < nz:
                        if img[i, j, k] != 0:
                            # Lecture explicitee en float64 : le tampon peut
                            # etre float32, l'accumulation ne doit pas l'etre.
                            ux = np.float64(x0[i, j, k])
                            uy = np.float64(y0[i, j, k])
                            uz = np.float64(z0[i, j, k])
                            # On prend l oppose du vecteur si le produit
                            # scalaire est negatif.
                            nrm = np.sqrt(avx * avx + avy * avy + avz * avz)
                            if nrm > 0:
                                if ux * avx + uy * avy + uz * avz >= 0:
                                    avx += ux
                                    avy += uy
                                    avz += uz
                                else:
                                    avx -= ux
                                    avy -= uy
                                    avz -= uz
                            else:
                                avx += ux
                                avy += uy
                                avz += uz

        nrm = np.sqrt(avx * avx + avy * avy + avz * avz)
        x1[ci, cj, ck] = np.float64(avx / nrm)
        y1[ci, cj, ck] = np.float64(avy / nrm)
        z1[ci, cj, ck] = np.float64(avz / nrm)


@njit(inline="always", cache=True, error_model="numpy")
def _smooth_scalar_impl(img, vectors, coords, radius_code, limit_hc,
                        limit_seg, x, y, z, scalars):
    """Etape 2 du lissage : scalaire du mode `radius_code`, sur le vecteur lisse.

    Ne lit que son PROPRE voxel (`x[ci,cj,ck]`, `scalars[ci,cj,ck]`) et
    l'image, qui n'est jamais ecrite : aucune lecture croisee entre voxels,
    donc aucune dependance a l'ordre de parcours. C'etait deja vrai dans la
    passe unique du py2 ; c'est l'etage 1 qui etait en cause.

    x/y/z sont ici le champ **lisse** (sortie de l'etage 1).

    REGLE DE RECALCUL, ecrite noir sur blanc (docs/API.md §4.7) :

    * mode **geometrique** (`length`, `average`) : le scalaire est RECALCULE
      apres lissage, sur la direction lissee -- c'est la seule chose
      recurrente ;
    * mode de **tenseur** (`eigenval`, `anisotropy`) : le scalaire de la
      premiere passe est **conserve**, parce qu'il est fonction des valeurs
      propres et que le lissage lisse un *champ de directions*, pas un tenseur.
      Le recalculer supposerait un tenseur lisse, qui n'existe pas ici.
    """
    ncoords = coords.shape[0]

    for c in prange(ncoords):
        ci = coords[c, 0]
        cj = coords[c, 1]
        ck = coords[c, 2]

        vx = np.float64(x[ci, cj, ck])
        vy = np.float64(y[ci, cj, ck])
        vz = np.float64(z[ci, cj, ck])

        if radius_code == 0:      # 'length'
            l1, l2 = _march_half_chords(img, float(ci), float(cj), float(ck),
                                        vx, vy, vz, limit_seg)
            dist = (l1 + l2) / 2.0
        elif radius_code == 1:    # 'average'
            hc = _half_chords_at(img, float(ci), float(cj), float(ck),
                                 vectors, limit_hc)
            dist = _average_radius(hc, vectors, vx, vy, vz, 1)
        else:                     # 'eigenval' / 'anisotropy' : tenseur,
            #                              valeur de la premiere passe
            dist = np.float64(scalars[ci, cj, ck])

        scalars[ci, cj, ck] = np.float64(dist)


# Quatre entrees compilees distinctes : deux etages x (parallel, serial).
#
# Pourquoi deux fonctions Python distinctes plutot qu'un drapeau `parallel`
# passe a njit() : la cle d'index de numba
# (caching._index_key = (sig, magic_tuple(), sha256(co_code), sha256(cvars)))
# ne contient **pas** les options de compilation, et le `disambiguator` du
# fichier de cache est le sha256 des **deux premieres lignes** de la fonction.
# Un `njit(parallel=flag)` sur une seule pyfunc donnerait donc deux runs qui
# partagent le meme fichier de cache, et le second relirait la version deja
# compilee par le premier.
#
# Mesure (numba 0.68, 100^3, n_dir=2, 78 722 voxels) : parallel 0.0886 s /
# serial 0.7716 s, soit 8.71x a 20 threads. Si le serial relisait le cache du
# parallel, il serait aussi rapide. A noter que les deux wrappers ont un
# bytecode **identique** (le corps est une seule parenthese autour d'un appel) :
# ce qui les distingue est le nom de la fonction, qui entre dans le
# `disambiguator`. Les noms doivent donc rester distincts -- c'est la seule
# chose qui les tient separes.
def _smooth_field_parallel(img, coords, smoothsize, x0, y0, z0, x1, y1, z1):
    _smooth_field_impl(img, coords, smoothsize, x0, y0, z0, x1, y1, z1)


def _smooth_field_serial(img, coords, smoothsize, x0, y0, z0, x1, y1, z1):
    _smooth_field_impl(img, coords, smoothsize, x0, y0, z0, x1, y1, z1)


def _smooth_scalar_parallel(img, vectors, coords, radius_code, limit_hc,
                            limit_seg, x, y, z, scalars):
    _smooth_scalar_impl(img, vectors, coords, radius_code, limit_hc,
                        limit_seg, x, y, z, scalars)


def _smooth_scalar_serial(img, vectors, coords, radius_code, limit_hc,
                          limit_seg, x, y, z, scalars):
    _smooth_scalar_impl(img, vectors, coords, radius_code, limit_hc,
                        limit_seg, x, y, z, scalars)


_smooth_field_par = njit(parallel=True, cache=True, fastmath=False,
                         nogil=True)(_smooth_field_parallel)
_smooth_field_ser = njit(parallel=False, cache=True, fastmath=False,
                         nogil=True)(_smooth_field_serial)
_smooth_scalar_par = njit(parallel=True, cache=True, fastmath=False,
                          nogil=True)(_smooth_scalar_parallel)
_smooth_scalar_ser = njit(parallel=False, cache=True, fastmath=False,
                          nogil=True)(_smooth_scalar_serial)

del _smooth_field_parallel
del _smooth_field_serial
del _smooth_scalar_parallel
del _smooth_scalar_serial


# ---------------------------------------------------------------------------
# Aides publiques (hors API figee, mais stables et documentées)
# ---------------------------------------------------------------------------

def compute_half_chords(coords, img, vectors, limit=0.0):
    """Demi-cordes pour un voxel et un jeu de directions.

    Retourne un tableau (2*len(vectors), 3) *neuf* (ligne n+k = -ligne k).
    Le py2 ecrivait dans un tableau fourni par l'appelant, parce que le champ
    `multiprocessing` devait le partager entre workers ; ce n'est plus necessaire.

    coords : triplet (i, j, k)
    img : ndarray 3D, fond = 0
    vectors : ndarray (n, 3) de directions unitaires
    limit : 0. -> max(img.shape)
    """
    c = np.asarray(coords, dtype=np.int64).reshape(3)
    return _half_chords_at(np.ascontiguousarray(img),
                           float(c[0]), float(c[1]), float(c[2]),
                           np.ascontiguousarray(vectors, dtype=np.float64),
                           float(limit))


def compute_segment_length(img, vector, coords, limit=0.0):
    """Les deux longueurs incluses dans l'objet passant par `coords` et de
    direction `vector`.

    C'est le cas n=1 de `compute_half_chords`.
    """
    c = np.asarray(coords, dtype=np.int64).reshape(3)
    v = np.ascontiguousarray(vector, dtype=np.float64).reshape(3)
    return _march_half_chords(np.ascontiguousarray(img),
                              float(c[0]), float(c[1]), float(c[2]),
                              float(v[0]), float(v[1]), float(v[2]),
                              float(limit))


# ---------------------------------------------------------------------------
# API publique
# ---------------------------------------------------------------------------

def local_orientation_field(img, list_of_coords=None, rank=2, radius="length",
                            n_dir=2, smooth=False, smoothsize=1,
                            parallel=True, smooth_iter=1, dtype=np.float32,
                            **kwargs):
    """Champ d'orientations locales.

    Pour chaque voxel de `list_of_coords`, on marche le long de `n_dir`
    directions, on construit la matrice d'inertie du nuage d'endpoints, on la
    diagonalise, et on ecrit le vecteur propre de rang `rank` dans x/y/z et le
    scalaire du mode `radius` dans `scalars`.

    ENTREES
        img : ndarray uint8 3D. fond = 0, objet > 0.
        list_of_coords : iterable de (i, j, k). None -> tous les voxels img>0.
            Les voxels absents de cette liste restent a 0.
        rank : rang du vecteur propre retourne -- 0 = plus petite valeur
            propre, 1 = intermediaire, 2 = plus grande (defaut).
            **C'est le seul bouton « quel axe »**, y compris pour les modes de
            rayon.
        radius : 'length' | 'average' | 'eigenval' | 'anisotropy'.
            Le mode ne dit plus que **quelle grandeur** :

            | mode | calcul, en u_rank |
            |---|---|
            | 'length'     | demi-distance moyenne le long de u_rank : |
            |              | marche u_rank, `d = (l+ + l-)/2` |
            | 'average'    | rayon d'Altendorf : demi-corde projetee sur |
            |              | le plan **perpendiculaire a u_rank** |
            | 'eigenval'   | `lambda_rank` |
            | 'anisotropy' | `(lambda2 - lambda1)/(lambda2 + lambda1)`, |
            |              | sans dimension et independant de `rank` |

            Les anciens 'min' et 'max' sont **supprimes** : c'etait le meme
            algorithme que 'length' avec un axe code en dur, donc exactement
            `rank=0` et `rank=1`. Ils lèvent une `ValueError` qui le dit.
        n_dir : decoupe de chaque axe en 2*n+1 points, soit
            [(2n+1)^3 - (2n-1)^3]/2 directions. n=1: 13, n=2: 49 (defaut).
        smooth : si True, lisse le champ vectoriel et applique la regle de
            recalcul ci-dessous.
        smoothsize : rayon du filtre de lissage. 1 -> 3x3x3.
        parallel : parallelisme par prange (memoire partagee, aucun process).
            Le resultat est **identique** a parallel=False, smoothing compris.
        smooth_iter : nombre de passes du lissage du champ vectoriel. 1 (defaut)
            = une seule passe, comme le py2. >1 = ping-pong entre deux tampons
            pour approximer la portee du Gauss-Seidel du py2 (voir ci-dessous).
            Ignore si smooth=False ; doit alors valoir >= 1.
        dtype : dtype de **stockage** des quatre ndarray renvoyes et du
            snapshot de double tampon. `np.float32` (defaut) ou `np.float64`.
            L'arithmetique interne reste float64 dans les deux cas (marche,
            tenseur, `eigh`, alignement par signe) : seule l'ecriture dans les
            tableaux caste. Voir `docs/API.md` section 8.

    REGLE DE RECALCUL APRES LISSAGE

        Le lissage lisse le **champ de directions**, pas le tenseur
        d'orientation. Donc :

        * mode **geometrique** (`length`, `average`) : le scalaire est
          **recalcule** apres lissage, sur la direction lissee ;
        * mode de **tenseur** (`eigenval`, `anisotropy`) : le scalaire de la
          premiere passe est **conserve**. Il est fonction des valeurs
          propres, et il n'existe aucun tenseur lisse dans ce pipeline ;
          le recalculer serait inventer une grandeur qui n'a pas de sens.

        Cette regle remplace l'ancien `smooth_radius_mode` : elle est
        inscrite dans le mode lui-meme, donc il n'y a plus de second bouton
        qui puisse en contredire un.

        AVERTISSEMENT. Comme un mode de tenseur n'est pas recalcule, le
        combiner avec `smooth=True` laisse le champ scalaire **exactement
        inchange** : `smooth` n'agit plus que sur x/y/z. C'est une demande
        valide, mais presque toujours un contresens, donc un `RuntimeWarning`
        est emis **une fois par appel** (jamais une fois par voxel : le
        warning est emis en Python, hors du kernel) nommant le mode et
        proposant `radius='length'` ou `radius='average'`. `stacklevel=2` :
        il pointe vers la ligne de l'appelant. Le warning est absent si
        `smooth=False`, et absent pour les modes geometriques.

    SUR LE LISSAGE
        Le lissage est un **Jacobi a double tampon**, donc reproductible : la
        passe de champ lit un instantane gele et ecrit dans un autre tableau.
        `scalars` est ensuite recalcule dans une seconde passe, qui ne lit que
        son propre voxel.

        `smooth_iter` existe parce que le Gauss-Seidel du py2 propageait
        l'information a travers tout le domaine en une seule passe, alors
        qu'une passe de Jacobi ne voit que les valeurs **non** lissees des
        voisins. Avec `smoothsize=1` l'ecart est negligeable ; si la portee
        large du Gauss-Seidel compte, `smooth_iter` est le reglage honnete.
        On n'itere pas jusqu'a convergence : le py2 faisait une seule passe, ce
        n'est pas une resolution d'equation.

    SORTIES
        (x, y, z, scalars) : quatre ndarray C-order de forme img.shape,
        initialises a 0, de dtype `dtype`.

    LEVE
        ValueError : rank hors {0,1,2}, `radius` inconnu, mode supprime
            ('min', 'max', 'maxlength', 'minlength'), `img.ndim != 3`,
            `dtype` invalide, `smooth=True` et `smooth_iter < 1`.
        TypeError : `smooth_radius_mode` fourni.
    """
    t0 = time.time()

    if "smooth_radius_mode" in kwargs:
        raise TypeError(_SMOOTH_RADIUS_MODE_REMOVED)
    if kwargs:
        raise TypeError(
            "local_orientation_field() a recu un argument inattendu : {0}. "
            "Parametres acceptes : img, list_of_coords, rank, radius, n_dir, "
            "smooth, smoothsize, parallel, smooth_iter, dtype.".format(
                ", ".join(sorted(repr(k) for k in kwargs)))
        )

    radius_code = _check_radius(radius)
    if rank not in (0, 1, 2):
        raise ValueError("rank doit valoir 0, 1 ou 2 (recu: {0!r})".format(rank))
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(
            "dtype doit valoir np.float32 (defaut) ou np.float64 (recu: "
            "{0!r})".format(dtype)
        )
    if smooth:
        smooth_iter = int(smooth_iter)
        if smooth_iter < 1:
            raise ValueError("smooth_iter doit valoir >= 1 (recu: {0!r})".format(
                smooth_iter))

    img = np.ascontiguousarray(img)
    if img.ndim != 3:
        raise ValueError("img doit etre 3D (recu {0}D)".format(img.ndim))

    # Avertissement UNIQUE PAR APPEL, emis ici en Python et pas dans le kernel :
    # dans `_smooth_scalar_impl` il serait declenche une fois par voxel, donc
    # 78 722 fois sur le volume de reference. Placé apres `_check_radius`
    # (une valeur invalide reste une ValueError, jamais un warning) et apres
    # les autres controles (on n'avertit pas d'un appel qui va echouer), mais
    # avant le calcul, pour que l'utilisateur l'ait lu sans attendre.
    #
    # `stacklevel=2` : le warning doit pointer vers la ligne qui APPELLE
    # `local_orientation_field`, pas vers l'interieur de la fonction.
    if smooth and radius in TENSOR_RADIUS_MODES:
        warnings.warn(_tensor_radius_warning(radius), RuntimeWarning,
                      stacklevel=2)

    if n_dir > 2:
        print("High number of tested directions to compute the directed distance "
              "transform. It may take a long time to run!!")

    vectors = np.ascontiguousarray(
        np.asarray(directions_endpoints(n_dir), dtype=np.float64))

    # `"auto"` est le vocabulaire du sidecar (cf. pymiam.io
    # `summarize_list_of_coords`), et c'est ce que contient
    # `parameters.list_of_coords`. L'accepter ici rend la recette de rejeu
    # `local_orientation_field(**meta["parameters"])` litteralement
    # executable, sans que l'appelant ait a connaitre une convention. Sans
    # cela, la chaine "auto" etait iteree caractere par caractere et levait
    # `invalid literal for int() with base 10: 'a'`. La normalisation se fait
    # AVANT le dispatch sur None, sinon `"auto"` redevenait un iterable et
    # tombait dans `list(...)`.
    if isinstance(list_of_coords, str):
        if list_of_coords != "auto":
            raise ValueError(
                "list_of_coords : seule la chaine \"auto\" est acceptee en "
                "chaine, elle signifie « tous les voxels de l'objet » "
                "(recu : {0!r})".format(list_of_coords)
            )
        list_of_coords = None

    if list_of_coords is None:
        coords = np.ascontiguousarray(
            np.array(np.where(img > 0), dtype=np.int64).T)
    else:
        if not isinstance(list_of_coords, np.ndarray):
            list_of_coords = list(list_of_coords)  # accepte les generateurs
        coords = np.ascontiguousarray(
            np.asarray(list_of_coords, dtype=np.int64).reshape(-1, 3))

    print("{0} pixels à traiter".format(coords.shape[0]))

    x = np.zeros(img.shape, dtype=dtype)
    y = np.zeros(img.shape, dtype=dtype)
    z = np.zeros(img.shape, dtype=dtype)
    scalars = np.zeros(img.shape, dtype=dtype)

    # compute_half_chords recoit 2*max(shape) ; compute_segment_length est
    # appele sans argument `limit` dans le py2, donc avec 0 (-> max(shape)).
    limit_hc = float(2 * max(img.shape))
    limit_seg = 0.0

    field = _orientation_parallel if parallel else _orientation_serial
    field(img, vectors, coords, rank, radius_code, limit_hc, limit_seg,
          x, y, z, scalars)

    name = {0: "minor axis", 1: "major axis", 2: "local orientation"}
    print(radius, " and ", name[rank], "field computed in ", time.time() - t0, "s",
          "(stockage", np.dtype(dtype).name, ", arithmetique float64)")

    if smooth:
        t1 = time.time()
        print("Smoothing")
        if radius_code in (2, 3):
            print("  mode de tenseur (", radius,
                  ") : scalaire de la premiere passe conserve")
        else:
            print("  mode geometrique (", radius,
                  ") : scalaire recalcule sur la direction lissee")

        # Cout assume : +3 volumes de stockage. float64 -> 56 octets/voxel au
        # pic, float32 -> 28. A 512^3 : 7.5 Go -> 3.75 Go.
        x1 = np.zeros(img.shape, dtype=dtype)
        y1 = np.zeros(img.shape, dtype=dtype)
        z1 = np.zeros(img.shape, dtype=dtype)
        # Les voxels absents de `coords` ne sont jamais ecrits par l'etage 1 :
        # on recopie donc l'etat initial pour que le ping-pong les conserve.
        np.copyto(x1, x)
        np.copyto(y1, y)
        np.copyto(z1, z)

        field_fn = _smooth_field_par if parallel else _smooth_field_ser
        scalar_fn = _smooth_scalar_par if parallel else _smooth_scalar_ser

        src_x, src_y, src_z = x, y, z
        dst_x, dst_y, dst_z = x1, y1, z1
        for it in range(smooth_iter):
            if it % 2 == 1:
                src_x, src_y, src_z, dst_x, dst_y, dst_z = (
                    dst_x, dst_y, dst_z, src_x, src_y, src_z)
            field_fn(img, coords, smoothsize, src_x, src_y, src_z,
                     dst_x, dst_y, dst_z)

        # Apres la boucle, le champ lisse est dans `dst_*` quel que soit le
        # nombre de tours (la parite decide du tampon, pas du resultat).
        scalar_fn(img, vectors, coords, radius_code, limit_hc, limit_seg,
                  dst_x, dst_y, dst_z, scalars)
        x, y, z = dst_x, dst_y, dst_z

        print(" finished in ", time.time() - t1, "s (", smooth_iter,
              "passe(s) de champ)")

    print("Total computation time :", time.time() - t0)
    return x, y, z, scalars


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    """Construit le parseur d'arguments. Appele par `main()` seulement : au
    niveau module, `parse_args()` rendait le fichier non importable."""
    parser = argparse.ArgumentParser(description="Compute Local Directions",
                                     fromfile_prefix_chars="@")
    parser.add_argument("-i", "--input", dest="input", default=None,
                        help="input binary filename (.vtk, .vti, .h5, .hdf5, .npy)")
    parser.add_argument("-o", "--output", dest="output", default=None,
                        help="output filename (.vtk, .vti, .h5, .hdf5, .npy). "
                             "Defaut : l'entree avec l'extension .vtk")
    parser.add_argument("--rank", dest="rank", default=2, type=int,
                        help="rank of the eigenvalue/eigenvector (0: minor axis, 1: major axis, 2: main orientation)")
    parser.add_argument("-n", "--ndir", dest="ndir", type=int, default=2,
                        help="number of directions is [(2*n+1)^3-(2*n-1)^3]/2. Ex: n=1: 13 directions, n=2: 49 directions (default)")
    parser.add_argument("-v", "--view", dest="view", action="store_true",
                        help="view the vector image")
    parser.add_argument("--box", dest="box", nargs=6, type=int,
                        help="6 coordonnées du sous-volume")
    parser.add_argument("--mode", dest="mode", default="length",
                        choices=["average", "eigenval", "length", "anisotropy"],
                        help=("Grandeur scalaire écrite dans `scalars` ; l'axe "
                              "est choisi par --rank, pour les quatre modes :"
                              "\n-'length': demi-distance moyenne le long du "
                              "vecteur propre de rang --rank"
                              "\n-'average': rayon moyen d'Altendorf et al. 2009, "
                              "demi-corde projetée sur le plan perpendiculaire "
                              "à ce même vecteur"
                              "\n-'eigenval': valeur propre de rang --rank"
                              "\n-'anisotropy': ratio "
                              "(eigenval[2]-eigenval[1])/(eigenval[2]+eigenval[1])"
                              ", sans dimension (seul mode 3D)"))
    parser.add_argument("--smooth", dest="smooth", action="store_true",
                        help="smooth the vector field")
    parser.add_argument("--smoothsize", dest="smoothsize", default=1, type=int,
                        help="size of the smoothing filter radius. Default 1 (i.e 3x3x3)")
    parser.add_argument("--smoothmode", dest="smoothmode", default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--nometa", dest="nometa", action="store_true",
                        help="ne pas ecrire le fichier d'accompagnement .json "
                             "(par defaut il est ecrit, et il est ce qui rend le "
                             "resultat interpretable)")
    return parser


def _require(condition, message):
    """`ValueError` si `condition` est faux. Message destine a la CLI."""
    if not condition:
        raise ValueError(message)


#: Caracteres interdits dans un nom de fichier Windows. `:` en particulier est
#: reserve au flux d'adresse (`C:`), et `[` `]` sont reserves aux noms courts
#: 8.3. Le nom historique `BOX[4:20x4:20x4:20]-` du py2 est donc **invalide**
#: sous Windows : vtk y repondait `Unable to open file` sans lever, et l'echec
#: n'apparait qu'a la relecture, apres le calcul.
_ILLEGAL_FILENAME_CHARS = '<>:"/\\|?*'

_FILENAME_TRANSLATION = {ord(char): "_" for char in _ILLEGAL_FILENAME_CHARS}
_FILENAME_TRANSLATION.update({ord("["): "_", ord("]"): "_"})


def safe_filename(text):
    """Remplace par `_` tout caractere interdit dans un nom de fichier.

    Le contenu reste lisible (`BOX_4_20x4_20x4_20_-`), la transformation est
    deterministe et sans perte d'information sur les coordonnees du
    sous-volume, qui restent dans le sidecar en toutes lettres.
    """
    return str(text).translate(_FILENAME_TRANSLATION)


def illegal_output_chars(path):
    """Caracteres interdits dans un chemin de sortie, et disque demande.

    Deux pieges Windows que `os.path.basename` ne revele pas :

    * `os.path.basename("a:b.vtk")` vaut `"b.vtk"` -- `splitdrive` a lu le `:`
      comme la lettre du disque `a:`. Un controle porte sur le seul basename
      laisse donc passer un chemin invalide.
    * `os.path.join(cwd, "a:b.vtk")` **ignore** le disque demande et ecrit dans
      le repertoire courant : un disque etrange passe silencieusement ailleurs.

    On controle donc le chemin **entier**, separateurs et lettre de lecteur
    exclus, et on rend la lettre de lecteur pour qu'elle puisse etre refusee.
    """
    drive, body = os.path.splitdrive(os.fspath(path))
    body = body.replace(os.sep, "")
    if os.altsep:
        body = body.replace(os.altsep, "")
    return sorted({c for c in body if c in _ILLEGAL_FILENAME_CHARS}), drive


def check_options(options):
    """Valide les options **avant** toute lecture de fichier.

    Le py2 ne validait rien : une extension non reconnue produisait un
    `print("Unrecognized file extension")` puis un `UnboundLocalError`, et
    `--ndir 0` divisait par zero dans `angle_projection` (`4*n` = 0). Ici chaque
    erreur a un message et un code de sortie.

    Ne touche pas au numerique : seules les entrees impossibles sont refusees.
    """
    # Import differe : `pymiam.io` est un module de la maison, mais l'importer
    # execute `pymiam/__init__.py`, donc tout le package. Ce module doit rester
    # importable avec seulement numpy + numba (cf. docs/API.md section 1).
    from pymiam import io as _io

    _require(options.input is not None, "--input/-i est obligatoire")
    _require(os.path.isfile(options.input),
             "fichier d'entree introuvable : {0!r}".format(options.input))
    ext_in = os.path.splitext(options.input)[1].lower()
    _require(ext_in in _io.SUPPORTED_EXTENSIONS,
             "extension d'entree non reconnue : {0!r} (fichier {1!r}). "
             "Extensions acceptees : {2}".format(
                 ext_in, options.input,
                 ", ".join(_io.SUPPORTED_EXTENSIONS)))
    if options.output is not None:
        ext_out = os.path.splitext(options.output)[1].lower()
        _require(ext_out in _io.SUPPORTED_EXTENSIONS,
                 "extension de sortie non reconnue : {0!r}. Extensions "
                 "acceptees : {1}".format(
                     ext_out, ", ".join(_io.SUPPORTED_EXTENSIONS)))
        # Le nom vient de l'utilisateur, donc vtk peut echouer en silence
        # (`Unable to open file`) sur un caractere interdit. On le dit
        # maintenant plutot qu'a la relecture, apres le calcul.
        illegal, drive = illegal_output_chars(options.output)
        _require(not illegal,
                 "nom de sortie {0!r} : caractere(s) interdit(s) sous "
                 "Windows {1}. Utiliser des '_'.".format(options.output, illegal))
        here = os.path.splitdrive(os.getcwd())[0].rstrip(":").upper()
        _require(not drive or drive.rstrip(":").upper() == here,
                 "nom de sortie {0!r} : chemin relatif au disque {1!r} non "
                 "supporte, la sortie est ecrite sur le disque {2!r}".format(
                     options.output, drive, here))
    _require(options.rank in (0, 1, 2),
             "--rank doit valoir 0, 1 ou 2 (recu : {0!r})".format(options.rank))
    _require(options.ndir >= 1,
             "--ndir doit valoir >= 1 (recu : {0!r})".format(options.ndir))
    _require(options.smoothsize >= 0,
             "--smoothsize doit valoir >= 0 (recu : {0!r})".format(
                 options.smoothsize))
    # `--smoothmode` est enregistre avec `default=None` uniquement pour pouvoir
    # nommer le parametre dans le message d'erreur : argparse se contente sinon
    # de "unrecognized arguments", ce qui ne dit rien du remplacement.
    _require(options.smoothmode is None,
             "--smoothmode n'existe plus. C'est --mode qui s'applique aux deux "
             "passes, avant et après lissage : un mode géométrique ('length', "
             "'average') est recalculé sur la direction lissée, un mode de "
             "tenseur ('eigenval', 'anisotropy') conserve la valeur de la "
             "première passe. Ancienne valeur -> nouveau --mode : 'length' -> "
             "--mode length, 'radius' -> --mode average, 'no' -> --mode "
             "eigenval (ou anisotropy). 'maxlength' et 'minlength' (le plus "
             "long / le plus court des deux côtés de la corde) n'ont aucun "
             "équivalent : utilisez --rank 0 ou --rank 1 si l'intention était "
             "un axe.")
    if options.box is not None:
        _require(all(options.box[i] < options.box[i + 1]
                     for i in (0, 2, 4)),
                 "--box mal ordonne : il faut i0 < i1, j0 < j1, k0 < k1 "
                 "(recu : {0})".format(options.box))


def output_base_name(options, ofilename):
    """Nom de base commun aux deux fichiers de sortie.

    Le py2 produisait `VEC-R2-...vtk` et `SCALAR-R2-...vtk`, donc **deux** noms
    pour un seul calcul. Un sidecar par nom de base aurait alors produit deux
    JSON identiques, ou pire un seul JSON mal nomme : on garde donc un seul nom
    de base, `FIELD-R<rank>-`, suivi des memes prefixes qu'avant
    (`SMOOTHED-`, `BOX[..]-`), et `write_orientation_field` en derive
    `-vectors` / `-scalars` + `FIELD-R<rank>-....json`.

    Le tag `BOX[..]` passe par :func:`safe_filename` : les crochets et le
    deux-points du nom historique sont interdits sous Windows (mesure : vtk
    repondait `Unable to open file` et l'echec n'apparait qu'a la relecture).
    Le nom de sortie fourni par l'utilisateur n'est, lui, **pas** assaini :
    `check_options` l'a deja refuse s'il contient un caractere interdit, donc
    le renommer ici serait une surprise.
    """
    name = ("SMOOTHED-" if options.smooth else "") + ofilename
    if options.box is not None:
        tag = safe_filename(
            "BOX[{0}:{1}x{2}:{3}x{4}:{5}]-".format(*options.box))
        name = tag + name
    return "FIELD-R{0}-{1}".format(options.rank, name)


def run(options):
    """Execute un run complet : lecture, calcul, ecriture, sidecar.

    Recette d'entree, dans cet ordre -- c'est celle que le sidecar enregistre et
    que `pymiam.io.rebuild_input` rejoue :

        lire -> sous-volume `--box` -> binariser -> border de 1 voxel de fond

    Le bord vaut **1** voxel, comme dans le pilote d'origine, et il n'est pas
    cosmetique : `limit = 2 * max(img.shape)` dans le kernel, donc le nombre de
    pas de marche -- donc la demi-corde -- en depend.

    Binarisation : le py2 ecrivait `input_image % 2`, c'est-a-dire un **modulo**,
    pas une normalisation. `255 % 2 == 1` et `254 % 2 == 0`, et surtout
    `128 % 2 == 0` : sur une image 0-255 cela ne conserve que la parite des
    niveaux de gris, ce qui est un bruit, pas une segmentation. La politique
    retenue est celle qui fonctionne sur les deux cas :
    `0 <= min et max <= 1` -> l'image est **deja binaire**, on la prend telle
    quelle ; sinon on seuilise a `> 127`. C'est un changement de sortie de la
    CLI par rapport au py2 -- mais la sortie du py2 n'etait pas un resultat, et
    `local_orientation_field` n'est pas touche.
    """
    from pymiam import io as _io          # pymiam.io, pas `pymtools` (absent)

    check_options(options)

    raw = _io.read_image(options.input)
    if raw.ndim == 2:
        # Le py2 avait une branche 2D (`image[1:-1, 1:-1] = input_image`) qui
        # produisait un volume 2D, rejete ensuite par le calcul
        # ("img doit etre 3D") : la branche etait morte. On promeut en (nx, ny, 1).
        raw = raw[:, :, np.newaxis]
    _require(raw.ndim == 3,
             "l'image d'entree doit etre 2D ou 3D ; lu : {0}D".format(raw.ndim))

    if options.box is not None:
        shape = raw.shape
        _require(all(0 <= options.box[i] < options.box[i + 1] <= shape[i // 2]
                     for i in (0, 2, 4)),
                 "--box {0} hors des bornes de l'image de forme {1}".format(
                     options.box, shape))
        cropped = _io.apply_box(raw, options.box)
    else:
        cropped = raw

    normalization = _io.resolve_binary_policy(cropped)
    binary = _io.binarize(cropped, normalization)
    # 1 voxel de fond de chaque cote : sans lui, la detection de sortie de la
    # marche tronque les demie-cordes des voxels qui touchent le bord du volume.
    image = np.zeros(tuple(int(s) + 2 for s in binary.shape), dtype=np.uint8)
    image[1:-1, 1:-1, 1:-1] = binary

    # `radius` est le mode des DEUX passes : plus aucune correction silencieuse
    # n'est appliquee, donc le sidecar decrit exactement ce qui a ete calcule.
    radius = options.mode

    parameters = {
        "rank": int(options.rank),
        "radius": radius,
        "n_dir": int(options.ndir),
        "smooth": bool(options.smooth),
        "smoothsize": int(options.smoothsize),
        # Valeurs effectives de l'API figee : la CLI ne les expose pas, donc
        # elles sont reprises de ses defauts. Ecrites explicitement pour que la
        # reconstruction depuis le JSON soit exacte sans connaitre les defauts.
        "parallel": True,
        "smooth_iter": 1,
        "dtype": "float32",
        # `None` -> tous les voxels de l'objet. Jamais la liste.
        "list_of_coords": "auto",
    }

    metadata = None
    if not options.nometa:
        metadata = _io.build_run_metadata(
            parameters=parameters, input_path=options.input, input_array=raw,
            input_box=options.box, input_normalization=normalization,
            pad_before_compute=1, pad_value=0, input_dtype=np.uint8)

    x, y, z, scalars = local_orientation_field(
        img=image, rank=options.rank, radius=radius, n_dir=options.ndir,
        smooth=options.smooth, smoothsize=options.smoothsize)

    print("Saving files...")

    if options.output is not None:
        ofilename = options.output
    else:
        ofilename = os.path.splitext(options.input)[0] + ".vtk"
    out_path = os.path.join(os.getcwd(),
                            output_base_name(options, ofilename))
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)

    # On rend au volume d'origine : le bord de calcul n'est pas un resultat.
    crop = (slice(1, -1), slice(1, -1), slice(1, -1))
    written = _io.write_orientation_field(
        out_path, x[crop], y[crop], z[crop], scalars[crop], metadata)

    print("  vecteur  :", written["vector"])
    print("  scalaire :", written["scalar"])
    if written["metadata"] is not None:
        print("  metadonnees :", written["metadata"])
        report = _io.verify_run_metadata(written["metadata"],
                                        input_path=options.input)
        print("  verification de l'entree :", report["path"],
              "ok =", report["ok"], "(", report["checked"], "controles, ",
              report["skipped"], "skales)")
    else:
        print("  metadonnees : --nometa, aucun sidecar ecrit")

    if options.view:
        from mayavi import mlab
        mlab.figure(bgcolor=(1, 1, 1), size=(600, 600))
        vec = mlab.pipeline.vector_scatter(x, y, z)
        vectors = mlab.pipeline.glyph(vec, mode="2ddash", scale_mode="vector",
                                      scale_factor=5, line_width=2)
        vectors.glyph.color_mode = "color_by_vector"

        mlab.outline(color=(0, 0, 0))
        mlab.show()


def main(argv=None):
    """Point d'entree CLI. `argv` injectable pour l'appeler depuis un test."""
    parser = build_parser()
    options = parser.parse_args(argv)
    print(options)

    try:
        run(options)
    except (ValueError, OSError) as exc:
        # `parser.error` = usage + message sur stderr + sortie 2. Le py2 laissait
        # remonter un `UnboundLocalError` ou une `ZeroDivisionError` selon la
        # faute ; ici il n'y a pas de chemin qui echoue silencieusement.
        parser.error(str(exc))


if __name__ == "__main__":
    main()