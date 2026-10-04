#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reference Python pure + banc de mesure du port numba de local_orientations.

weave ne tourne pas sous Python 3.13 : il n'existe AUCUNE baseline executable
du code d'origine. La seule baseline honnete est donc une reimplementation
independante du meme algorithme de marche, ecrite ici en Python/NumPy pur
(sans numba). Elle sert a la fois de reference de vitesse et de reference
numerique.

Usage :
    python docs/bench_local_orientations.py --all

Ne fait PAS partie de `pymiam` : c'est un outil de developpement.
"""
from __future__ import division

import argparse
import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from pymiam.TODOconvert_from27_to_3 import local_orientations as lo  # noqa: E402


# ---------------------------------------------------------------------------
# Lecture du volume de reference
# ---------------------------------------------------------------------------

DEFAULT_VTK = r"C:\Users\jerom\Nextcloud\Codes\python27\local-directions\FILLED-PM5S-Etat0-100x100x100.vtk"


def read_vtk_uint8(path):
    """Lecteur minimal de VTK legacy BINARY STRUCTURED_POINTS, uint8.

    Les donnees sont stockees en ordre Fortran (l'axe X varie le plus vite),
    d'ou le reshape(order='F').

    Priorite a `tests/data/FILLED-PM5S-Etat0-100x100x100.vtk` si l'equipe de
    tests l'a deposee la, sinon on retombe sur le chemin de l'archive py2.
    """
    raw = open(path, "rb").read()
    head = raw[:4096]
    marker = head.find(b"COLOR_SCALARS")
    if marker < 0:
        marker = head.find(b"SCALARS")
    if marker < 0:
        raise ValueError("SCALARS/COLOR_SCALARS introuvable : %s" % path)
    eol = head.find(b"\n", marker)
    dims = None
    for line in head[:marker].split(b"\n"):
        parts = line.split()
        if len(parts) == 4 and parts[0] == b"DIMENSIONS":
            dims = [int(p) for p in parts[1:4]]
            break
    if dims is None:
        raise ValueError("DIMENSIONS introuvable : %s" % path)
    n = int(np.prod(dims))
    # L'entete est completee par des octets de remplissage : le jeu de donnees
    # commence a (taille_fichier - n) octets.
    arr = np.frombuffer(raw, dtype=np.uint8, count=n, offset=len(raw) - n)
    return np.ascontiguousarray(arr.reshape(dims, order="F")), dims


# ---------------------------------------------------------------------------
# Reference Python pur -- meme algorithme que le kernel numba
# ---------------------------------------------------------------------------

def ref_walk_pair(img, origin, v, limit):
    """Marche le long de +v puis de -v. Retourne (demi-corde +v, demi-corde -v).

    Traduction directe du bloc `inline()` du py2 (avec les corrections listees
    dans le rapport de jalon A : dist en flottant, hors-image = fond).
    """
    nx, ny, nz = img.shape
    if limit == 0.0:
        limit = float(nx)
        if ny > limit:
            limit = float(ny)
        if nz > limit:
            limit = float(nz)

    d = [v[0] * limit, v[1] * limit, v[2] * limit]
    nstep = int(math.floor(max(abs(d[0]), abs(d[1]), abs(d[2])) + 0.5))
    if nstep < 1:
        nstep = 1

    out = []
    for l in range(2):
        sign = 1.0 if l == 0 else -1.0
        st = [d[0] * sign / nstep, d[1] * sign / nstep, d[2] * sign / nstep]
        p = [origin[0], origin[1], origin[2]]
        t = [origin[0], origin[1], origin[2]]
        dist = 0.0
        end = 0
        for _ in range(nstep):
            p[0] += st[0]
            p[1] += st[1]
            p[2] += st[2]
            ii = int(p[0])
            jj = int(p[1])
            kk = int(p[2])
            if ii < 0 or ii >= nx or jj < 0 or jj >= ny or kk < 0 or kk >= nz:
                value = 0
            else:
                value = img[ii, jj, kk]
            if value < 1:
                l1 = math.sqrt((t[0] - origin[0]) ** 2 + (t[1] - origin[1]) ** 2
                               + (t[2] - origin[2]) ** 2)
                l2 = math.sqrt((p[0] - t[0]) ** 2 + (p[1] - t[1]) ** 2
                               + (p[2] - t[2]) ** 2)
                dist = l1 + l2 / 2.0
                end = 1
                break
            t[0] = p[0]
            t[1] = p[1]
            t[2] = p[2]
        if end == 0:
            dist = math.sqrt((t[0] - origin[0]) ** 2 + (t[1] - origin[1]) ** 2
                             + (t[2] - origin[2]) ** 2)
        out.append(dist)
    return out[0], out[1]


def ref_half_chords(img, origin, vectors, limit):
    """(2n, 3) avec les lignes n..2n-1 opposees aux lignes 0..n-1."""
    n = vectors.shape[0]
    hc = np.empty((2 * n, 3), dtype=np.float64)
    for k in range(n):
        d0, d1 = ref_walk_pair(img, origin, vectors[k], limit)
        half = (d0 + d1) / 2.0
        hc[k] = vectors[k] * half
        hc[n + k] = -vectors[k] * half
    return hc


def ref_average_radius(hc, vectors, v, avg=1):
    n = vectors.shape[0]
    r = []
    for i in range(n):
        nrm = math.sqrt(float(np.dot(hc[i], hc[i])))
        c = abs(float(np.dot(v, vectors[i])))
        c = min(max(c, 0.0), 1.0)
        r.append(nrm * abs(math.sin(math.acos(c))))
    r.sort()
    a = avg
    if a is None:
        a = n // 4
    midpoint = n // 2
    hi = min(midpoint + a, n)
    lo = max(midpoint - a, 0)
    d = float(np.mean(r[lo:hi]))
    while d == 0.0 and hi < n:
        midpoint += 1
        hi = min(midpoint + a, n)
        lo = max(midpoint - a, 0)
        d = float(np.mean(r[lo:hi]))
    return d


def ref_voxel(img, origin, vectors, rank, radius, limit_hc, limit_seg):
    """(vx, vy, vz, d) pour un voxel, en Python pur."""
    hc = ref_half_chords(img, origin, vectors, limit_hc)
    eigenval, eigenvec = lo.orientation_tensor(hc)

    v = eigenvec[:, rank].astype(np.float64)
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])

    if radius == "max":
        idx = 1
    elif radius == "min":
        idx = 0
    elif radius == "length":
        idx = 2
    else:
        idx = None

    if idx is not None:
        l1, l2 = ref_walk_pair(img, origin, eigenvec[:, idx], limit_seg)
        d = (l1 + l2) / 2.0
    elif radius == "eigenval":
        d = float(eigenval[rank])
    elif radius == "anisotropy":
        d = float((eigenval[2] - eigenval[1]) / (eigenval[2] + eigenval[1]))
    elif radius == "average":
        d = ref_average_radius(hc, vectors, eigenvec[:, 2].astype(np.float64), 1)
    else:
        raise ValueError(radius)

    return float(v[0]), float(v[1]), float(v[2]), float(d)


def ref_field(img, coords, vectors, rank=2, radius="length",
              limit_hc=None, limit_seg=0.0):
    """Champ complet (x, y, z, scalars) par la reference Python pure."""
    if limit_hc is None:
        limit_hc = float(2 * max(img.shape))
    shape = img.shape
    x = np.zeros(shape)
    y = np.zeros(shape)
    z = np.zeros(shape)
    s = np.zeros(shape)
    for c in coords:
        c = (int(c[0]), int(c[1]), int(c[2]))
        vx, vy, vz, d = ref_voxel(img, c, vectors, rank, radius, limit_hc, limit_seg)
        x[c] = vx
        y[c] = vy
        z[c] = vz
        s[c] = d
    return x, y, z, s


# ---------------------------------------------------------------------------
# Verification croisee
# ---------------------------------------------------------------------------

def cross_check(img, n_samples=200, seed=0, modes=None):
    """Compare le kernel numba a la reference Python sur un echantillon de
    voxels, pour tous les modes de rayon et tous les rangs.

    Comparaison des vecteurs par |produit scalaire| : le signe d'un vecteur
    propre est indetermine, et, dans un sous-espace degenere, sa direction
    elle-meme n'est pas determinee par les donnees.
    """
    modes = modes or ["length", "average", "min", "max", "eigenval", "anisotropy"]
    obj = np.array(np.where(img > 0), dtype=np.int64).T
    rng = np.random.default_rng(seed)
    if obj.shape[0] > n_samples:
        obj = obj[rng.choice(obj.shape[0], size=n_samples, replace=False)]
    vectors = np.asarray(lo.directions_endpoints(2), dtype=np.float64)
    limit_hc = float(2 * max(img.shape))

    # ecart relatif entre les deux plus petites valeurs propres : quantifie la
    # degenerescence qui rend le rang 0/1 indetermine.
    gaps = []
    for c in obj:
        ct = (int(c[0]), int(c[1]), int(c[2]))
        hc = ref_half_chords(img, ct, vectors, limit_hc)
        w, _ = lo.orientation_tensor(hc)
        gaps.append((w[1] - w[0]) / max(w[2], 1e-30))
    gaps = np.asarray(gaps)
    print("cross-check : %d voxels, modes=%s" % (obj.shape[0], modes))
    print("   ecart relatif (lam1-lam0)/lam2 : median=%.3e max=%.3e"
          % (np.median(gaps), gaps.max()))

    ok = True
    for rank in (0, 1, 2):
        for mode in modes:
            x, y, z, s = lo.local_orientation_field(
                img, list_of_coords=obj, rank=rank, radius=mode, parallel=True)
            dots = []
            ds = 0.0
            for c in obj:
                ct = (int(c[0]), int(c[1]), int(c[2]))
                rx, ry, rz, rd = ref_voxel(img, ct, vectors, rank, mode,
                                           limit_hc, 0.0)
                dots.append(rx * x[ct] + ry * y[ct] + rz * z[ct])
                ds = max(ds, abs(rd - s[ct]))
            dots = np.asarray(dots)
            # signe exact oppose dans tous les cas -> donnees valides
            vec_ok = bool(np.abs(np.abs(dots) - 1.0).max() < 1e-9)
            flips = int(np.count_nonzero(dots < 0))
            # Le scalaire des modes 'min'/'max'/'length' est invariant par
            # rotation dans le sous-espace degenere uniquement si la
            # degenerescence est nulle ; on tolere 1e-9 quand les deux
            # vecteurs sont colineaires, sinon on signale.
            scal_ok = ds < 1e-9
            print("   rank=%d radius=%-10s  |1-|dot||max=%.3e  opposes=%2d/%d"
                  "  |ds|max=%.3e  %s"
                  % (rank, mode, np.abs(np.abs(dots) - 1.0).max(), flips,
                     dots.size, ds, "OK" if (vec_ok and scal_ok) else "ECART"))
            ok = ok and vec_ok and scal_ok
    return ok


# ---------------------------------------------------------------------------
# Banc de mesure
# ---------------------------------------------------------------------------

def bench_field(img, radius="length", parallel=True, repeat=3, label=""):
    coords = np.array(np.where(img > 0), dtype=np.int64).T
    t = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        lo.local_orientation_field(img, list_of_coords=coords, radius=radius,
                                   parallel=parallel)
        t.append(time.perf_counter() - t0)
    dt = min(t)
    print("   %-46s %9.4f s  (%d voxels, parallel=%s, min de %d)"
          % (label or radius, dt, coords.shape[0], parallel, repeat))
    return dt


def bench_reference(img, radius="length", label=""):
    coords = np.array(np.where(img > 0), dtype=np.int64).T
    vectors = np.asarray(lo.directions_endpoints(2), dtype=np.float64)
    t0 = time.perf_counter()
    ref_field(img, coords, vectors, rank=2, radius=radius)
    dt = time.perf_counter() - t0
    print("   %-46s %9.4f s  (%d voxels, Python pur)"
          % (label or ("reference " + radius), dt, coords.shape[0]))
    return dt


def bench_walk_only(img, parallel=True):
    """Temps de la seule marche (49 directions), sans tenseur ni eigh.

    Sert a isoler le cout du ray-casting dans le bilan par etape.

    Deux fonctions Python distinctes, et non un drapeau `parallel` passe a
    njit() : la cle de cache de numba (caching._index_key) ne contient pas les
    options de compilation, donc un seul code objet partage entre
    parallel=True et parallel=False recharge depuis le disque la version deja
    compilee par l'autre, et le chrono "seriel" mesurerait en realite le code
    parallele.
    """
    coords = np.ascontiguousarray(
        np.array(np.where(img > 0), dtype=np.int64).T)
    vectors = np.ascontiguousarray(np.asarray(lo.directions_endpoints(2),
                                              dtype=np.float64))
    limit = float(2 * max(img.shape))
    out = np.zeros(coords.shape[0])

    # Les arguments sont passes explicitement : une fermeture numba capture
    # les tableaux en constantes en lecture seule, on ne pourrait pas ecrire
    # dedans.
    def walk_kernel_parallel(img, vectors, coords, limit, out):
        for c in lo.prange(coords.shape[0]):
            hc = lo._half_chords_at(img, float(coords[c, 0]), float(coords[c, 1]),
                                    float(coords[c, 2]), vectors, limit)
            s = 0.0
            for i in range(hc.shape[0]):
                s += hc[i, 0] + hc[i, 1] + hc[i, 2]
            out[c] = s

    def walk_kernel_serial(img, vectors, coords, limit, out):
        for c in lo.prange(coords.shape[0]):
            hc = lo._half_chords_at(img, float(coords[c, 0]), float(coords[c, 1]),
                                    float(coords[c, 2]), vectors, limit)
            s = 0.0
            for i in range(hc.shape[0]):
                s += hc[i, 0] + hc[i, 1] + hc[i, 2]
            out[c] = s

    kernel = lo.njit(cache=True, parallel=True, nogil=True)(walk_kernel_parallel)
    if not parallel:
        kernel = lo.njit(cache=True, parallel=False, nogil=True)(walk_kernel_serial)

    kernel(img, vectors, coords, limit, out)  # compilation / chargement cache
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        kernel(img, vectors, coords, limit, out)
        times.append(time.perf_counter() - t0)
    dt = min(times)
    print("   %-46s %9.4f s  (marche seule, parallel=%s, min de 3)"
          % ("walk 49 directions", dt, parallel))
    return dt


def center_crop(vol, n):
    """Sous-volume central n^3, pour que la comparaison a volume egal porte sur
    un volume avec une densite d'objet representative (une coupe d'angle ne
    contient que quelques voxels d'objet)."""
    s = vol.shape[0]
    a = (s - n) // 2
    return np.ascontiguousarray(vol[a:a + n, a:a + n, a:a + n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="tout lancer")
    ap.add_argument("--vtk", default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true")
    args = ap.parse_args()

    vtk = args.vtk
    if vtk is None:
        cand = os.path.join(_ROOT, "tests", "data",
                            "FILLED-PM5S-Etat0-100x100x100.vtk")
        vtk = cand if os.path.exists(cand) else DEFAULT_VTK

    print("volume :", vtk)
    full, dims = read_vtk_uint8(vtk)
    print("shape  :", full.shape, " voxels > 0 :", int((full > 0).sum()),
          " NCPU :", lo.NCPU)

    if args.check or args.all:
        cross_check(full, n_samples=120)

    if args.bench or args.all:
        for n in (32, 64):
            sub = center_crop(full, n)
            print("\n--- sous-volume central %d^3 (%d voxels d'objet) ---"
                  % (n, int((sub > 0).sum())))
            tn = bench_field(sub, radius="length", parallel=True,
                             label="numba radius=length parallel")
            tr = bench_reference(sub, radius="length")
            print("   %-46s %9.2fx" % ("RAPPORT numba / Python pur", tr / tn))
            if n == 32:
                tw = bench_walk_only(sub, parallel=True)
                bench_walk_only(sub, parallel=False)
                tns = bench_field(sub, radius="length", parallel=False,
                                  label="numba radius=length SERIEL")

        print("\n--- volume complet %s (%d voxels d'objet) ---"
              % ("x".join(str(d) for d in dims), int((full > 0).sum())))
        res = {}
        for mode in ("eigenval", "length", "average"):
            res[mode] = bench_field(full, radius=mode, parallel=True,
                                    label="numba radius=%s parallel" % mode)
        res["serial"] = bench_field(full, radius="length", parallel=False,
                                    label="numba radius=length SERIEL")
        print("   %-46s %9.4f s" % ("marche seule (49 dirs), parallel",
                                    bench_walk_only(full, parallel=True)))
        print("   %-46s %9.4f s" % ("marche seule (49 dirs), SERIEL",
                                    bench_walk_only(full, parallel=False)))
        print("\n   BILAN PAR ETAPE (100^3, parallel) :")
        print("      walk+tenseur+eigh seul (radius=eigenval) : %8.4f s" % res["eigenval"])
        print("      + 1 marche le long d'un vecteur propre      : %8.4f s" % res["length"])
        print("      + tri + rayon moyen (radius=average)       : %8.4f s" % res["average"])
        print("      gain prange (length, parallel vs serial)    : %8.2fx"
              % (res["serial"] / res["length"]))


if __name__ == "__main__":
    main()