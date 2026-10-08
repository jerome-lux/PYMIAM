#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Test de la fonction sharpen
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from pymiam.filters import sharpen
import time


def test_sharpen():
    """Test de la fonction sharpen."""
    
    # Créer une image de test
    print("Création de l'image de test...")
    img = np.random.randint(0, 255, size=(128, 128, 128), dtype=np.uint8)
    
    print("\n" + "="*60)
    print("TEST DE LA FONCTION SHARPEN")
    print("="*60)
    
    # Test avec alpha par défaut (1.0)
    print("\nTest 1: sharpen avec alpha=1.0 (défaut)")
    print("-" * 40)
    
    start = time.time()
    result = sharpen(img)
    elapsed = time.time() - start
    print(f"  Temps: {elapsed:.4f} s")
    print(f"  Shape: {result.shape}, dtype: {result.dtype}")
    print(f"  Min: {result.min()}, Max: {result.max()}")
    
    # Test avec alpha=2.0
    print("\nTest 2: sharpen avec alpha=2.0")
    print("-" * 40)
    
    start = time.time()
    result = sharpen(img, alpha=2.0)
    elapsed = time.time() - start
    print(f"  Temps: {elapsed:.4f} s")
    print(f"  Shape: {result.shape}, dtype: {result.dtype}")
    print(f"  Min: {result.min()}, Max: {result.max()}")
    
    # Test avec alpha=0.5
    print("\nTest 3: sharpen avec alpha=0.5")
    print("-" * 40)
    
    start = time.time()
    result = sharpen(img, alpha=0.5)
    elapsed = time.time() - start
    print(f"  Temps: {elapsed:.4f} s")
    print(f"  Shape: {result.shape}, dtype: {result.dtype}")
    print(f"  Min: {result.min()}, Max: {result.max()}")
    
    # Vérifier que l'image n'est pas saturée
    print("\nVérification de la saturation :")
    for alpha in [0.5, 1.0, 2.0]:
        result = sharpen(img, alpha=alpha)
        n_sat_min = (result == 0).sum()
        n_sat_max = (result == 255).sum()
        total = result.size
        print(f"  alpha={alpha}: {n_sat_min} min saturés ({n_sat_min/total*100:.1f}%), "
              f"{n_sat_max} max saturés ({n_sat_max/total*100:.1f}%)")
    
    print("\n" + "="*60)
    print("TEST TERMINÉ")
    print("="*60)


if __name__ == "__main__":
    test_sharpen()