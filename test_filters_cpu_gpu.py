#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Test de cohérence pour toutes les fonctions de filters.py
Vérifie que les versions CPU et GPU donnent les mêmes résultats.
"""

import numpy as np
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import scipy.ndimage as nd

from pymiam.filters import (
    normalize,
    sharpen, sharpen_cupy,
    contrast, contrast_cupy,
    area_opening, area_opening_cupy,
    fill_holes, fill_holes_cupy,
    fill_noisy_holes, fill_noisy_holes_cupy,
    openrec, openrec_cupy,
    closerec, closerec_cupy,
)
# infrec / suprec (CPU + GPU) now live in pymiam.ops
from pymiam.ops import infrec, infrec_cupy, suprec, suprec_cupy


def check(name, cpu_func, gpu_func, *args, tol=1e-6, max_diff=0, **kwargs):
    """Compare les résultats CPU et GPU.

    tol      : tolérance absolue pour np.allclose (valeurs continues)
    max_diff : nombre max de niveaux (uint8) de différence toléré
    """
    try:
        start = time.time()
        res_cpu = cpu_func(*args, **kwargs)
        t_cpu = time.time() - start
    except Exception as e:
        print(f"  ✗ CPU Erreur: {e}")
        return False

    try:
        start = time.time()
        res_gpu = gpu_func(*args, **kwargs)
        t_gpu = time.time() - start
    except Exception as e:
        print(f"  ✗ GPU Erreur: {e}")
        return False

    # Normaliser les types pour la comparaison
    res_cpu = np.asarray(res_cpu, dtype=np.float64)
    res_gpu = np.asarray(res_gpu, dtype=np.float64)

    if res_cpu.shape != res_gpu.shape:
        print(f"  ✗ Shapes différents: CPU={res_cpu.shape}, GPU={res_gpu.shape}")
        return False

    diff = np.abs(res_cpu - res_gpu)
    n_diff = int((diff > max(1e-6, tol)).sum())
    max_d = float(diff.max()) if diff.size else 0.0

    if max_diff > 0:
        # Mode tolérant : chaque pixel doit rester dans la tolérance d'arrondi
        ok = max_d <= max_diff
    else:
        # Mode strict : aucune différence tolérée
        ok = n_diff == 0

    if ok:
        note = f" (écart d'arrondi: max {max_d:g}, {n_diff} px)" if n_diff > 0 else ""
        print(f"  ✓ Cohérent{note} | CPU: {t_cpu:.4f}s, GPU: {t_gpu:.4f}s")
        return True
    else:
        print(f"  ✗ Différents! Max diff: {max_d}, N pixels diff: {n_diff}")
        print(f"    CPU: {t_cpu:.4f}s, GPU: {t_gpu:.4f}s")
        return False


def create_test_images():
    """Crée les images de test."""
    print("Création des images de test...")
    
    # Image gray-scale (pour sharpen, contrast, normalize)
    gray = np.random.randint(0, 255, size=(64, 64, 64), dtype=np.uint8)
    
    # Image binaire (pour area_opening, fill_holes, fill_noisy_holes)
    binary = np.zeros((64, 64, 64), dtype=np.uint8)
    # Gros objet (30x30x30)
    binary[10:40, 10:40, 10:40] = 1
    # Petit objet (3x3x3)
    binary[50:53, 50:53, 50:53] = 1
    # Objet avec un trou
    binary[5:25, 5:25, 5:25] = 1
    binary[12:18, 12:18, 12:18] = 0  # trou
    
    # Image pour reconstruction (valeurs continues)
    recon = np.random.randint(0, 100, size=(32, 32, 32), dtype=np.uint8)
    # Créer un marqueur (bordure)
    marker = np.zeros((32, 32, 32), dtype=np.uint8)
    marker[0, :, :] = 200
    marker[-1, :, :] = 200
    marker[:, 0, :] = 200
    marker[:, -1, :] = 200
    
    return gray, binary, recon, marker


def run_tests():
    """Exécute tous les tests de cohérence."""
    
    gray, binary, recon, marker = create_test_images()
    
    print("\n" + "="*70)
    print("TESTS DE COHÉRENCE CPU vs GPU - FILTERS.PY")
    print("="*70)
    
    results = []
    
    # 1. sharpen (tolérance d'arrondi : 1 niveau uint8)
    print("\n1. sharpen")
    print("-" * 50)
    results.append(check("sharpen", sharpen, sharpen_cupy, gray, alpha=1.0, max_diff=1))
    
    # 2. contrast
    print("\n2. contrast")
    print("-" * 50)
    results.append(check("contrast", contrast, contrast_cupy, gray))
    
    # 3. area_opening
    print("\n3. area_opening")
    print("-" * 50)
    results.append(check("area_opening", area_opening, area_opening_cupy, binary, n=10))
    
    # 4. fill_holes
    print("\n4. fill_holes")
    print("-" * 50)
    results.append(check("fill_holes", fill_holes, fill_holes_cupy, binary))
    
    # 5. fill_noisy_holes
    print("\n5. fill_noisy_holes")
    print("-" * 50)
    results.append(check("fill_noisy_holes", fill_noisy_holes, fill_noisy_holes_cupy, binary))
    
    # 6. infrec
    print("\n6. infrec")
    print("-" * 50)
    results.append(check("infrec", infrec, infrec_cupy, recon, marker))
    
    # 7. suprec
    print("\n7. suprec")
    print("-" * 50)
    results.append(check("suprec", suprec, suprec_cupy, recon, marker))
    
    # 8. openrec
    print("\n8. openrec")
    print("-" * 50)
    se = nd.generate_binary_structure(3, 3)
    results.append(check("openrec", openrec, openrec_cupy, recon, se))
    
    # 9. closerec
    print("\n9. closerec")
    print("-" * 50)
    results.append(check("closerec", closerec, closerec_cupy, recon, se))
    
    # Résumé
    print("\n" + "="*70)
    print("RÉSULTATS")
    print("="*70)
    
    passed = sum(results)
    total = len(results)
    print(f"\n  {passed}/{total} tests réussis\n")
    
    if passed == total:
        print("  ✓ TOUS LES TESTS SONT PASSÉS")
    else:
        print(f"  ✗ {total - passed} test(s) ont échoué")
    
    return passed == total


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)