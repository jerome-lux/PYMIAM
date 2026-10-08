#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tests de performance pour les fonctions de pymiam/filters.py
"""

import numpy as np
import timeit
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from pymiam.filters import (
    normalize,
    sharpen,
    contrast,
    area_opening,
    fill_holes,
    fill_noisy_holes,
    openrec,
    closerec,
    anisotropic_diffusion,
)
# infrec / suprec now live in pymiam.ops
from pymiam.ops import infrec, suprec
import scipy.ndimage as nd


def create_test_image(size=256):
    """Crée une image de test aléatoire."""
    return np.random.randint(0, 255, size=(size, size, size), dtype=np.uint8)


def run_tests():
    """Exécute les tests de performance pour toutes les fonctions."""
    
    # Créer une image de test
    print("Création de l'image de test...")
    img = create_test_image(128)
    
    print("\n" + "="*60)
    print("TESTS DE PERFORMANCE - FILTERS.PY")
    print("="*60)
    
    # Test 1: normalize
    print("\nTest 1: normalize")
    print("-" * 40)
    
    def test_normalize():
        return normalize(img)
    
    time_taken = timeit.timeit(test_normalize, number=10)
    print(f"  Temps: {time_taken:.4f} s")
    
    # Test 2: sharpen
    print("\nTest 2: sharpen")
    print("-" * 40)
    
    def test_sharpen():
        return sharpen(img)
    
    time_taken = timeit.timeit(test_sharpen, number=10)
    print(f"  Temps: {time_taken:.4f} s")
    
    # Test 3: contrast
    print("\nTest 3: contrast")
    print("-" * 40)
    
    def test_contrast():
        return contrast(img)
    
    time_taken = timeit.timeit(test_contrast, number=10)
    print(f"  Temps: {time_taken:.4f} s")
    
    # Test 4: area_opening
    print("\nTest 4: area_opening")
    print("-" * 40)
    
    def test_area_opening():
        return area_opening(img, n=5)
    
    time_taken = timeit.timeit(test_area_opening, number=10)
    print(f"  Temps: {time_taken:.4f} s")
    
    # Test 5: fill_holes
    print("\nTest 5: fill_holes")
    print("-" * 40)
    
    def test_fill_holes():
        return fill_holes(img)
    
    time_taken = timeit.timeit(test_fill_holes, number=10)
    print(f"  Temps: {time_taken:.4f} s")
    
    # Test 6: fill_noisy_holes
    print("\nTest 6: fill_noisy_holes")
    print("-" * 40)
    
    def test_fill_noisy_holes():
        binary_img = (img > 128).astype(np.uint8)
        return fill_noisy_holes(binary_img)
    
    time_taken = timeit.timeit(test_fill_noisy_holes, number=10)
    print(f"  Temps: {time_taken:.4f} s")
    
    # Test 7: infrec
    print("\nTest 7: infrec")
    print("-" * 40)
    
    def test_infrec():
        marker = np.zeros_like(img)
        marker[64:192, 64:192, 64:192] = 1
        return infrec(img, marker)
    
    time_taken = timeit.timeit(test_infrec, number=5)
    print(f"  Temps: {time_taken:.4f} s")
    
    # Test 8: suprec
    print("\nTest 8: suprec")
    print("-" * 40)
    
    def test_suprec():
        marker = np.zeros_like(img)
        marker[64:192, 64:192, 64:192] = 1
        return suprec(img, marker)
    
    time_taken = timeit.timeit(test_suprec, number=5)
    print(f"  Temps: {time_taken:.4f} s")
    
    # Test 9: openrec
    print("\nTest 9: openrec")
    print("-" * 40)
    
    def test_openrec():
        se = nd.generate_binary_structure(3, 3)
        return openrec(img, se)
    
    time_taken = timeit.timeit(test_openrec, number=5)
    print(f"  Temps: {time_taken:.4f} s")
    
    # Test 10: closerec
    print("\nTest 10: closerec")
    print("-" * 40)
    
    def test_closerec():
        se = nd.generate_binary_structure(3, 3)
        return closerec(img, se)
    
    time_taken = timeit.timeit(test_closerec, number=5)
    print(f"  Temps: {time_taken:.4f} s")
    
    # Test 11: anisotropic_diffusion
    print("\nTest 11: anisotropic_diffusion")
    print("-" * 40)
    
    def test_anisotropic_diffusion():
        return anisotropic_diffusion(img.astype(np.float32), dt=0.0625, it=10)
    
    time_taken = timeit.timeit(test_anisotropic_diffusion, number=5)
    print(f"  Temps: {time_taken:.4f} s")
    
    print("\n" + "="*60)
    print("TESTS TERMINÉS")
    print("="*60)


if __name__ == "__main__":
    run_tests()