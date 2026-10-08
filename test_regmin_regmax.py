#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Test et benchmark de regmin / regmax.

- Cohérence : versions scipy, Numba et CuPy vs référence skimage
- Performance : comparaison scipy vs Numba vs CuPy
"""

import numpy as np
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import scipy.ndimage as nd
from skimage.morphology import reconstruction

from pymiam.filters import (
    regmin, regmax,
    regmin_numba, regmax_numba,
    regmin_cupy, regmax_cupy,
)


def reference_regmin(f, h):
    """Référence skimage : reconstruction(f+h, f, erosion) - f > 0"""
    return _ref_min(f, h)


def reference_regmax(f, h):
    """Référence skimage : f - reconstruction(f-h, f, dilation) > 0"""
    # Clipper le seed pour éviter le sous-découpage uint8 (seed <= mask requis)
    f_i = f.astype(np.int32)
    seed = np.clip(f_i - h, np.iinfo(np.int32).min, np.iinfo(np.int32).max)
    dilated = reconstruction(seed, f_i, method='dilation')
    return ((f_i - dilated) > 0).astype(np.uint8)


def _ref_min(f, h):
    f_i = f.astype(np.int32)
    seed = np.clip(f_i + h, np.iinfo(np.int32).min, np.iinfo(np.int32).max)
    eroded = reconstruction(seed, f_i, method='erosion')
    return ((eroded - f_i) > 0).astype(np.uint8)


def make_test_image(size=64):
    """Image 3D avec des structures de différentes hauteurs."""
    rng = np.random.RandomState(42)
    f = np.zeros((size, size, size), dtype=np.uint8)
    # Quelques "domes" (maxima) de hauteurs différentes
    f[10:25, 10:25, 10:25] = 50
    f[15:20, 15:20, 15:20] = 120
    f[40:55, 40:55, 40:55] = 80
    f[44:51, 44:51, 44:51] = 200
    # Un peu de bruit de fond
    f += (rng.rand(size, size, size) * 8).astype(np.uint8)
    return f


def check_consistency(f, h, name, func):
    """Compare une implémentation à la référence skimage."""
    ref = reference_regmin(f, h) if 'regmin' in name else reference_regmax(f, h)
    res = func(f, h=h)
    if np.array_equal(ref, res):
        print(f"  ✓ {name}: identique à skimage")
        return True
    else:
        diff = np.sum(ref != res)
        print(f"  ✗ {name}: {diff} voxels différents de skimage")
        return False


def benchmark(f):
    """Benchmarks regmin et regmax pour chaque implémentation."""
    results = []
    h = 20

    for name, func in [
        ("regmin  scipy ", regmin),
        ("regmin  numba ", regmin_numba),
        ("regmin  cupy  ", regmin_cupy),
        ("regmax  scipy ", regmax),
        ("regmax  numba ", regmax_numba),
        ("regmax  cupy  ", regmax_cupy),
    ]:
        try:
            # échauffement (compilation numba / chargement cupy)
            func(f, h=h)
            start = time.time()
            n = 3
            for _ in range(n):
                func(f, h=h)
            t = (time.time() - start) / n
            results.append((name, t))
        except Exception as e:
            results.append((name, None))
            print(f"  {name}: ERREUR {e}")

    print("\n" + "="*50)
    print(f"BENCHMARK (image {f.shape}, h={h})")
    print("="*50)
    for name, t in results:
        if t is not None:
            print(f"  {name}: {t*1000:10.2f} ms")
        else:
            print(f"  {name}:      N/A")
    return results


def run():
    f = make_test_image(64)

    print("="*60)
    print("TESTS DE COHÉRENCE (vs skimage)")
    print("="*60)
    ok = True
    for h in [1, 20]:
        print(f"\nh = {h}")
        ok &= check_consistency(f, h, "regmin scipy", regmin)
        ok &= check_consistency(f, h, "regmin numba", regmin_numba)
        ok &= check_consistency(f, h, "regmin cupy ", regmin_cupy)
        ok &= check_consistency(f, h, "regmax scipy", regmax)
        ok &= check_consistency(f, h, "regmax numba", regmax_numba)
        ok &= check_consistency(f, h, "regmax cupy ", regmax_cupy)

    # Benchmark
    benchmark(f)

    print("\n" + "="*60)
    if ok:
        print("  ✓ TOUTES LES COHÉRENCES SONT OK")
    else:
        print("  ✗ DES ÉCARTS AVEC SKIMAGE SONT PRÉSENTS")
    return ok


if __name__ == "__main__":
    success = run()
    sys.exit(0 if success else 1)