#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Test spécifique pour vérifier l'utilisation de CuPy
"""

import numpy as np
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from pymiam.filters import sharpen, contrast, area_opening, fill_holes


def test_cupy_usage():
    """Vérifier si CuPy est utilisé."""
    
    print("Vérification de la disponibilité de CuPy...")
    try:
        import cupy as cp
        print(f"  CuPy disponible: {cp.__version__}")
        print(f"  CUDA disponible: {cp.cuda.is_available()}")
    except ImportError:
        print("  CuPy non disponible")
        return
    
    # Créer une image de test
    img = np.random.randint(0, 255, size=(64, 64, 64), dtype=np.uint8)
    
    print("\n" + "="*60)
    print("TEST D'UTILISATION DE CUPY")
    print("="*60)
    
    # Test sharpen
    print("\nTest sharpen:")
    print("-" * 40)
    
    # Forcer l'utilisation de CuPy
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import gaussian_filter as cnd_gf
        
        if cp.cuda.is_available():
            im_cp = cp.asarray(img)
            start = time.time()
            blurred = cnd_gf(im_cp, 1).astype(cp.float32)
            sharpened = im_cp.astype(cp.float32) + 1.0 * (im_cp.astype(cp.float32) - blurred)
            result = cp.clip(sharpened, 0, 255).astype(cp.uint8)
            result = cp.asnumpy(result)
            elapsed = time.time() - start
            print(f"  Version CuPy directe: {elapsed:.4f} s")
    except Exception as e:
        print(f"  Erreur CuPy: {e}")
    
    # Test via la fonction
    start = time.time()
    result = sharpen(img)
    elapsed = time.time() - start
    print(f"  Via fonction sharpen: {elapsed:.4f} s")
    
    # Test contrast
    print("\nTest contrast:")
    print("-" * 40)
    
    # Forcer l'utilisation de CuPy
    try:
        import cupy as cp
        from cupyx.scipy.ndimage import grey_dilation as cnd_gd, grey_erosion as cnd_ge, generate_binary_structure as cnd_gbs
        
        if cp.cuda.is_available():
            im_cp = cp.asarray(img)
            se_cp = cnd_gbs(im_cp.ndim, im_cp.ndim)
            
            start = time.time()
            dil = cnd_gd(im_cp, footprint=se_cp)
            ero = cnd_ge(im_cp, footprint=se_cp)
            a = dil - im_cp
            b = im_cp - ero
            result = cp.where(a < b, dil, cp.where(a > b, ero, im_cp))
            result = cp.asnumpy(result.astype(img.dtype))
            elapsed = time.time() - start
            print(f"  Version CuPy directe: {elapsed:.4f} s")
    except Exception as e:
        print(f"  Erreur CuPy: {e}")
    
    # Test via la fonction
    start = time.time()
    result = contrast(img)
    elapsed = time.time() - start
    print(f"  Via fonction contrast: {elapsed:.4f} s")
    
    print("\n" + "="*60)
    print("TEST TERMINÉ")
    print("="*60)


if __name__ == "__main__":
    test_cupy_usage()