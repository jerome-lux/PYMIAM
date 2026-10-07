#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script de test pour mesurer les performances de extract_vol_from_raw
avec différentes configurations et tailles de fichiers.
"""

import numpy as np
import timeit
import os
import sys
from pathlib import Path

# Ajouter le chemin du projet
sys.path.insert(0, str(Path(__file__).parent))

from pymiam.utils import extract_vol_from_raw


def create_test_file(filename, size_mb=512):
    """Crée un fichier RAW de test de taille spécifiée."""
    print(f"Création du fichier de test {filename} ({size_mb} Mo)...")
    chunk_size = 1024 * 1024  # 1 Mo
    total_bytes = size_mb * 1024 * 1024
    
    with open(filename, 'wb') as f:
        for i in range(total_bytes // chunk_size):
            f.write(os.urandom(chunk_size))
        # Écrire le reste
        remaining = total_bytes % chunk_size
        if remaining > 0:
            f.write(os.urandom(remaining))
    
    print(f"Fichier {filename} créé avec succès ({os.path.getsize(filename)} bytes)")


def run_performance_tests():
    """Exécute les tests de performance."""
    
    # Configuration des tests
    test_file = "test_volume.raw"
    data_type = np.float32
    nx, ny, nz = 256, 256, 256  # Volume 256^3 (512 Mo pour float32)
    
    # Créer le fichier de test s'il n'existe pas
    if not os.path.exists(test_file):
        create_test_file(test_file, size_mb=512)
    
    print("\n" + "="*60)
    print("TESTS DE PERFORMANCE")
    print("="*60)
    
    # Test 1: Extraction du volume complet (sans sous-volume)
    print("\nTest 1: Extraction du volume complet (256x256x256)")
    print("-" * 40)
    
    def test_full_volume():
        return extract_vol_from_raw(
            test_file, data_type, nx, ny, nz,
            xmin=0, xmax=nx, ymin=0, ymax=ny, zmin=0, zmax=nz
        )
    
    # Test 2: Extraction d'un sous-volume
    print("\nTest 2: Extraction d'un sous-volume (128x128x128)")
    print("-" * 40)
    
    def test_subvolume():
        return extract_vol_from_raw(
            test_file, data_type, nx, ny, nz,
            xmin=64, xmax=192, ymin=64, ymax=192, zmin=64, zmax=192
        )
    
    # Test 3: Extraction avec endianess little
    print("\nTest 3: Extraction avec endianess='little'")
    print("-" * 40)
    
    def test_little_endian():
        return extract_vol_from_raw(
            test_file, data_type, nx, ny, nz,
            xmin=64, xmax=192, ymin=64, ymax=192, zmin=64, zmax=192,
            endianess='little'
        )
    
    # Test 4: Extraction avec lowmem=True
    print("\nTest 4: Extraction avec lowmem=True")
    print("-" * 40)
    
    def test_lowmem():
        return extract_vol_from_raw(
            test_file, data_type, nx, ny, nz,
            xmin=64, xmax=192, ymin=64, ymax=192, zmin=64, zmax=192,
            lowmem=True
        )
    
    # Exécuter les tests
    tests = [
        ("Volume complet", test_full_volume),
        ("Sous-volume", test_subvolume),
        ("Endian little", test_little_endian),
        ("Lowmem", test_lowmem),
    ]
    
    results = []
    for name, test_func in tests:
        print(f"Exécution de {name}...")
        # Échauffement
        test_func()
        # Mesure
        time_taken = timeit.timeit(test_func, number=3)
        avg_time = time_taken / 3
        results.append((name, avg_time))
        print(f"  Temps moyen: {avg_time:.4f} secondes")
    
    # Afficher les résultats
    print("\n" + "="*60)
    print("RÉSULTATS")
    print("="*60)
    for name, time_taken in results:
        print(f"{name:20s}: {time_taken:.4f} s")
    
    # Nettoyage
    if os.path.exists(test_file):
        os.remove(test_file)
        print(f"\nFichier de test {test_file} supprimé.")


if __name__ == "__main__":
    run_performance_tests()