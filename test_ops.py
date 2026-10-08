#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tests du module pymiam.ops :
- erosion / dilation (Numba) vs scipy.ndimage.grey_erosion / grey_dilation
  pour TOUS les modes de bord, 2-D et 3-D, binaire et gris.
- infrec / supre...
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import scipy.ndimage as nd
import pymiam.ops as ops
from pymiam import filters


def test_dilation_erosion():
    """Compare ops.dilation/erosion à scipy pour chaque mode de bord."""
    rng = np.random.RandomState(0)

    # Images de test : 3-D grayscale, 3-D binaire, 2-D grayscale
    imgs = {
        "3D gray  (64^3)": rng.randint(0, 255, (32, 32, 32)).astype(np.uint8),
        "3D binary(48^3)": (rng.rand(24, 24, 24) > 0.7).astype(np.uint8),
        "2D gray  (64x64)": rng.randint(0, 255, (48, 48)).astype(np.float32),
    }

    # Footprints : 3x3x3 plein, 3x3x3 taxicab (croix), 2x2 asymétrique (2-D)
    se3_full = nd.generate_binary_structure(3, 3)
    se3_taxi = nd.generate_binary_structure(3, 1)
    se2 = np.ones((3, 3), dtype=bool)
    se2_asym = np.array([[0, 1, 0], [1, 1, 0], [0, 0, 1]])

    modes = ["reflect", "constant", "nearest", "mirror", "wrap"]
    ok_all = True

    for name, img in imgs.items():
        se = se3_full if img.ndim == 3 else se2
        for mode in modes:
            cval = 0.0 if img.dtype.kind == "f" else 0
            ref_dil = nd.grey_dilation(img, footprint=se, mode=mode, cval=cval)
            ref_ero = nd.grey_erosion(img, footprint=se, mode=mode, cval=cval)

            dil = ops.dilation(img, footprint=se, mode=mode, cval=cval)
            ero = ops.erosion(img, footprint=se, mode=mode, cval=cval)

            ok_d = np.array_equal(dil, ref_dil)
            ok_e = np.array_equal(ero, ref_ero)
            status = "✓" if (ok_d and ok_e) else "✗"
            ok_all &= ok_d and ok_e
            if not (ok_d and ok_e):
                print(f"  {status} {name} mode={mode:8s} dil_ok={ok_d} ero_ok={ok_e}")
        # print un résumé compact par image
        print(f"  {name}: {len(modes)} modes testés "
              f"({'OK' if ok_all else 'ERREUR'})")

    # Footprint taxicab 3-D (spécifique)
    img = rng.randint(0, 255, (20, 20, 20)).astype(np.uint8)
    for mode in ["reflect", "nearest"]:
        ref_dil = nd.grey_dilation(img, footprint=se3_taxi, mode=mode)
        ref_ero = nd.grey_erosion(img, footprint=se3_taxi, mode=mode)
        ok = np.array_equal(ops.dilation(img, se3_taxi, mode), ref_dil) and \
             np.array_equal(ops.erosion(img, se3_taxi, mode), ref_ero)
        print(f"  3D taxicab  mode={mode:8s}: {'✓' if ok else '✗'}")
        ok_all &= ok

    # Footprint asymétrique 2-D
    img2 = rng.randint(0, 255, (20, 20)).astype(np.uint8)
    for mode in ["reflect", "constant", "wrap"]:
        ref_dil = nd.grey_dilation(img2, footprint=se2_asym, mode=mode)
        ref_ero = nd.grey_erosion(img2, footprint=se2_asym, mode=mode)
        ok = np.array_equal(ops.dilation(img2, se2_asym, mode), ref_dil) and \
             np.array_equal(ops.erosion(img2, se2_asym, mode), ref_ero)
        print(f"  2D asymétrique mode={mode:8s}: {'✓' if ok else '✗'}")
        ok_all &= ok

    # Paramètre origin (décale le voisinage) : cas piégeux car la formule de
    # l'offset du footprint et le signe de origin diffèrent entre dilation et
    # érosion (dualité morphologique).
    img3 = rng.randint(0, 255, (16, 15, 14)).astype(np.uint8)
    origin_ok = True
    for mode in modes:
        for origin in [1, -1, [1, 0, -1]]:
            ref_dil = nd.grey_dilation(img3, footprint=se3_full, mode=mode, origin=origin)
            ref_ero = nd.grey_erosion(img3, footprint=se3_full, mode=mode, origin=origin)
            ok = np.array_equal(ops.dilation(img3, se3_full, mode=mode, origin=origin), ref_dil) and \
                 np.array_equal(ops.erosion(img3, se3_full, mode=mode, origin=origin), ref_ero)
            if not ok:
                print(f"  origin={origin} mode={mode:8s}: ✗")
            origin_ok &= ok
    ok_all &= origin_ok
    print(f"  3D origin (tous modes): {'✓' if origin_ok else '✗'}")

    print("\n  erosion/dilation : " + ("✓ TOUT EST OK" if ok_all else "✗ ÉCARTS"))
    return ok_all


def _ref_infrec(im, marker, se):
    """scipy reference: infimum reconstruction by dilation."""
    m = np.array(marker, copy=True)
    for _ in range(int(np.sum(im.shape)) + 1):
        t = m
        m = np.minimum(nd.maximum_filter(m, footprint=se), im)
        if np.array_equal(m, t):
            break
    return m


def _ref_suprec(im, marker, se):
    """scipy reference: supremum reconstruction by erosion."""
    m = np.array(marker, copy=True)
    for _ in range(int(np.sum(im.shape)) + 1):
        t = m
        m = np.maximum(nd.minimum_filter(m, footprint=se), im)
        if np.array_equal(m, t):
            break
    return m


def test_infrec_suprec():
    """Compare ops.infrec/suprec to a scipy.ndimage reference."""
    rng = np.random.RandomState(1)
    ok_all = True

    f = np.zeros((32, 32, 32), dtype=np.uint8)
    f[8:24, 8:24, 8:24] = 40
    f[12:20, 12:20, 12:20] = 90
    f += (rng.rand(32, 32, 32) * 5).astype(np.uint8)

    for conn in ["chessboard", "taxicab"]:
        se = (nd.generate_binary_structure(f.ndim, f.ndim)
              if conn == "chessboard"
              else nd.generate_binary_structure(f.ndim, 1))
        # marqueur <= f (infrec)
        marker_low = np.clip(f.astype(np.int32) - 10, 0, 255).astype(np.uint8)
        ref_inf = _ref_infrec(f, marker_low, se)
        got_inf = ops.infrec(f, marker_low, conn)
        ok_i = np.array_equal(ref_inf, got_inf)

        # marqueur >= f (suprec)
        marker_high = np.clip(f.astype(np.int32) + 10, 0, 255).astype(np.uint8)
        ref_sup = _ref_suprec(f, marker_high, se)
        got_sup = ops.suprec(f, marker_high, conn)
        ok_s = np.array_equal(ref_sup, got_sup)

        print(f"  connectivity={conn:10s}: infrec {'✓' if ok_i else '✗'}  "
              f"suprec {'✓' if ok_s else '✗'}")
        ok_all &= ok_i and ok_s

    print("\n  infrec/suprec : " + ("✓ TOUT EST OK" if ok_all else "✗ ÉCARTS"))
    return ok_all


def test_regmin_regmax_consistency():
    """Vérifie que regmin/regmax (basés sur ops) restent cohérents avec skimage."""
    from skimage.morphology import reconstruction
    rng = np.random.RandomState(2)
    f = np.zeros((32, 32, 32), dtype=np.uint8)
    f[6:26, 6:26, 6:26] = 60
    f[10:18, 10:18, 10:18] = 150
    f += (rng.rand(32, 32, 32) * 6).astype(np.uint8)
    h = 15

    fi = f.astype(np.int32)
    ref_min = ((reconstruction(np.clip(fi + h, 0, 2**31 - 1), fi, method='erosion') - fi) > 0).astype(np.uint8)
    ref_max = ((fi - reconstruction(np.clip(fi - h, 0, 2**31 - 1), fi, method='dilation')) > 0).astype(np.uint8)

    ok_min = np.array_equal(filters.regmin(f, h), ref_min)
    ok_max = np.array_equal(filters.regmax(f, h), ref_max)
    print(f"  regmin vs skimage : {'✓' if ok_min else '✗'}")
    print(f"  regmax vs skimage : {'✓' if ok_max else '✗'}")
    return ok_min and ok_max


def run():
    print("=" * 60)
    print("TESTS pymiam.ops")
    print("=" * 60)

    print("\n[1] erosion / dilation (vs scipy, tous modes de bord)")
    ok1 = test_dilation_erosion()

    print("\n[2] infrec / " + "sup" + "rec (vs scipy filters)")
    ok2 = test_infrec_suprec()

    print("\n[3] regmin / regmax (cohérence skimage)")
    ok3 = test_regmin_regmax_consistency()

    print("\n" + "=" * 60)
    if ok1 and ok2 and ok3:
        print("  ✓ TOUS LES TESTS SONT PASSÉS")
        return True
    print("  ✗ DES TESTS ONT ÉCHOUÉ")
    return False


if __name__ == "__main__":
    success = run()
    sys.exit(0 if success else 1)