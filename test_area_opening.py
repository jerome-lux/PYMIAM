#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Test de cohérence pour les versions de area_opening
"""

import numpy as np
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from pymiam.filters import area_opening
import scipy.ndimage as nd


def area_opening_cupy(im, n=1, connectivity='chessboard'):
    """Version CuPy (GPU)"""
    import cupy as cp
    from cupyx.scipy.ndimage import label as cnd_label, sum as cnd_sum, generate_binary_structure as cnd_gen_struct
    
    im_cp = cp.asarray(im)
    
    if connectivity == "chessboard":
        se = cnd_gen_struct(im_cp.ndim, im_cp.ndim)
    elif connectivity == "taxicab":
        se = cnd_gen_struct(im_cp.ndim, 1)
    else:
        se = cnd_gen_struct(im_cp.ndim, im_cp.ndim)
    
    labels, nlab = cnd_label(im_cp, structure=se)
    vol = cnd_sum(im_cp, labels=labels, index=cp.arange(0, nlab+1))
    ind = cp.where(vol > n, 1, 0).astype(cp.uint8)
    result = ind[labels]
    return cp.asnumpy(result)


def area_opening_numba(im, n=1, connectivity='chessboard'):
    """Version avec Numba pour la partie calcul (CPU)"""
    from numba import njit, prange
    
    if connectivity == "chessboard":
        se = nd.generate_binary_structure(im.ndim, im.ndim)
    elif connectivity == "taxicab":
        se = nd.generate_binary_structure(im.ndim, 1)
    else:
        se = nd.generate_binary_structure(im.ndim, im.ndim)
    
    labels, nlab = nd.measurements.label(im, structure=se)
    
    # Calcul des volumes avec Numba
    @njit(parallel=True, cache=True)
    def compute_volumes(labels, im, nlab):
        vol = np.zeros(nlab + 1, dtype=np.int64)
        for i in prange(im.size):
            label = labels.flat[i]
            if label > 0:
                vol[label] += im.flat[i]
        return vol
    
    @njit(parallel=True, cache=True)
    def compute_indicator(vol, n, nlab):
        ind = np.zeros(nlab + 1, dtype=np.uint8)
        for i in prange(nlab + 1):
            if vol[i] > n:
                ind[i] = 1
        return ind
    
    vol = compute_volumes(labels, im, nlab)
    ind = compute_indicator(vol, n, nlab)
    result = ind[labels]
    return result


def test_area_opening():
    """Test des trois versions de area_opening."""
    
    # Créer une image de test avec des composantes de différentes tailles
    print("Création de l'image de test...")
    img = np.zeros((64, 64, 64), dtype=np.uint8)
    
    # Ajouter des composantes de différentes tailles
    img[10:20, 10:20, 10:20] = 1  # 1000 voxels
    img[30:35, 30:35, 30:35] = 1  # 125 voxels
    img[50:52, 50:52, 50:52] = 1  # 8 voxels
    img[5:7, 5:7, 5:7] = 1        # 8 voxels
    
    print("\n" + "="*60)
    print("TEST DE COHÉRENCE - area_opening")
    print("="*60)
    
    # Test 1: Version originale
    print("\nTest 1: Version originale (scipy)")
    print("-" * 40)
    start = time.time()
    result_orig = area_opening(img, n=10)
    time_orig = time.time() - start
    print(f"  Temps: {time_orig:.4f} s")
    print(f"  Nombre de voxels non-zéro: {np.count_nonzero(result_orig)}")
    
    # Test 2: Version CuPy
    print("\nTest 2: Version CuPy (GPU)")
    print("-" * 40)
    try:
        start = time.time()
        result_cupy = area_opening_cupy(img, n=10)
        time_cupy = time.time() - start
        print(f"  Temps: {time_cupy:.4f} s")
        print(f"  Nombre de voxels non-zéro: {np.count_nonzero(result_cupy)}")
        
        # Comparaison
        if np.array_equal(result_orig, result_cupy):
            print("  ✓ Les résultats sont identiques")
        else:
            print("  ✗ Les résultats diffèrent!")
            diff = np.abs(result_orig.astype(int) - result_cupy.astype(int))
            print(f"    Différence max: {diff.max()}")
    except Exception as e:
        print(f"  ✗ Erreur CuPy: {e}")
    
    # Test 3: Version Numba
    print("\nTest 3: Version Numba (CPU)")
    print("-" * 40)
    try:
        start = time.time()
        result_numba = area_opening_numba(img, n=10)
        time_numba = time.time() - start
        print(f"  Temps: {time_numba:.4f} s")
        print(f"  Nombre de voxels non-zéro: {np.count_nonzero(result_numba)}")
        
        # Comparaison
        if np.array_equal(result_orig, result_numba):
            print("  ✓ Les résultats sont identiques")
        else:
            print("  ✗ Les résultats diffèrent!")
            diff = np.abs(result_orig.astype(int) - result_numba.astype(int))
            print(f"    Différence max: {diff.max()}")
    except Exception as e:
        print(f"  ✗ Erreur Numba: {e}")
    
    print("\n" + "="*60)
    print("TEST TERMINÉ")
    print("="*60)


if __name__ == "__main__":
    test_area_opening()