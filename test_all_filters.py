#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Test de cohérence complet pour toutes les fonctions de filters.py
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from pymiam.filters import (
    normalize, sharpen, contrast, area_opening, 
    fill_holes, fill_noisy_holes,
    openrec, closerec
)
# infrec / suprec now live in pymiam.ops
from pymiam.ops import infrec, suprec
import scipy.ndimage as nd


def test_all_functions():
    """Test de cohérence pour toutes les fonctions."""
    
    # Créer une image de test
    print("Création de l'image de test...")
    img = np.random.randint(0, 255, size=(32, 32, 32), dtype=np.uint8)
    
    print("\n" + "="*60)
    print("TEST DE COHÉRENCE - FILTERS.PY")
    print("="*60)
    
    # Test 1: normalize
    print("\n1. normalize")
    print("-" * 40)
    try:
        result = normalize(img)
        print(f"  ✓ Shape: {result.shape}, dtype: {result.dtype}")
        print(f"    Min: {result.min():.3f}, Max: {result.max():.3f}")
    except Exception as e:
        print(f"  ✗ Erreur: {e}")
    
    # Test 2: sharpen
    print("\n2. sharpen")
    print("-" * 40)
    try:
        result = sharpen(img)
        print(f"  ✓ Shape: {result.shape}, dtype: {result.dtype}")
        print(f"    Min: {result.min()}, Max: {result.max()}")
    except Exception as e:
        print(f"  ✗ Erreur: {e}")
    
    # Test 3: contrast
    print("\n3. contrast")
    print("-" * 40)
    try:
        result = contrast(img)
        print(f"  ✓ Shape: {result.shape}, dtype: {result.dtype}")
    except Exception as e:
        print(f"  ✗ Erreur: {e}")
    
    # Test 4: area_opening
    print("\n4. area_opening")
    print("-" * 40)
    try:
        result = area_opening(img, n=10)
        print(f"  ✓ Shape: {result.shape}, dtype: {result.dtype}")
        print(f"    Nombre de voxels non-zéro: {np.count_nonzero(result)}")
    except Exception as e:
        print(f"  ✗ Erreur: {e}")
    
    # Test 5: fill_holes
    print("\n5. fill_holes")
    print("-" * 40)
    try:
        binary_img = (img > 128).astype(np.uint8)
        result = fill_holes(binary_img)
        print(f"  ✓ Shape: {result.shape}, dtype: {result.dtype}")
        print(f"    Nombre de voxels non-zéro: {np.count_nonzero(result)}")
    except Exception as e:
        print(f"  ✗ Erreur: {e}")
    
    # Test 6: fill_noisy_holes
    print("\n6. fill_noisy_holes")
    print("-" * 40)
    try:
        binary_img = (img > 128).astype(np.uint8)
        result = fill_noisy_holes(binary_img)
        print(f"  ✓ Shape: {result.shape}, dtype: {result.dtype}")
        print(f"    Nombre de voxels non-zéro: {np.count_nonzero(result)}")
    except Exception as e:
        print(f"  ✗ Erreur: {e}")
    
    # Test 7: infrec
    print("\n7. infrec")
    print("-" * 40)
    try:
        marker = np.zeros_like(img)
        marker[8:24, 8:24, 8:24] = 1
        result = infrec(img, marker)
        print(f"  ✓ Shape: {result.shape}, dtype: {result.dtype}")
    except Exception as e:
        print(f"  ✗ Erreur: {e}")
    
    # Test 8: suprec
    print("\n8. suprec")
    print("-" * 40)
    try:
        marker = np.zeros_like(img)
        marker[8:24, 8:24, 8:24] = 1
        result = suprec(img, marker)
        print(f"  ✓ Shape: {result.shape}, dtype: {result.dtype}")
    except Exception as e:
        print(f"  ✗ Erreur: {e}")
    
    # Test 9: openrec
    print("\n9. openrec")
    print("-" * 40)
    try:
        se = nd.generate_binary_structure(3, 3)
        result = openrec(img, se)
        print(f"  ✓ Shape: {result.shape}, dtype: {result.dtype}")
    except Exception as e:
        print(f"  ✗ Erreur: {e}")
    
    # Test 10: closerec
    print("\n10. closerec")
    print("-" * 40)
    try:
        se = nd.generate_binary_structure(3, 3)
        result = closerec(img, se)
        print(f"  ✓ Shape: {result.shape}, dtype: {result.dtype}")
    except Exception as e:
        print(f"  ✗ Erreur: {e}")
    
    print("\n" + "="*60)
    print("TEST TERMINÉ")
    print("="*60)


if __name__ == "__main__":
    test_all_functions()