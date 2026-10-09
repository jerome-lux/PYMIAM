# -*- coding: utf-8 -*-
"""Validate granulometry against an exact analytical answer, using structured
shapes with known radii.

For each metric the "shapes" are the matching L-p balls:
  - chessboard -> cubes
  - taxicab    -> octahedra
  - euclidean  -> spheres

A shape of radius r survives opening with radius rho iff rho <= r, and its
volume is the number of voxels in the shape. Shapes are well separated so the
remaining volume of the union = sum of the individual remaining volumes.
Expected:  V(rho) = sum_{shapes: r_i >= rho}  vol(shape_i).
"""

import numpy as np

from pymiam.analysis import granulometry

SHAPE = (64, 64, 64)
RADII = [5, 3, 8, 2]
CENTERS = [(16, 16, 16), (16, 40, 16), (40, 16, 16), (40, 40, 40)]
N_RADI = max(RADII) + 3
ZZ, YY, XX = np.mgrid[0:SHAPE[0], 0:SHAPE[1], 0:SHAPE[2]]


def make_cubes():
    img = np.zeros(SHAPE, dtype=bool)
    for r, (cz, cy, cx) in zip(RADII, CENTERS):
        img[(np.abs(ZZ - cz) <= r) & (np.abs(YY - cy) <= r) & (np.abs(XX - cx) <= r)] = True
    return img


def make_octahedra():
    img = np.zeros(SHAPE, dtype=bool)
    for r, (cz, cy, cx) in zip(RADII, CENTERS):
        img[(np.abs(ZZ - cz) + np.abs(YY - cy) + np.abs(XX - cx)) <= r] = True
    return img


def make_spheres():
    img = np.zeros(SHAPE, dtype=bool)
    for r, (cz, cy, cx) in zip(RADII, CENTERS):
        img[(ZZ - cz) ** 2 + (YY - cy) ** 2 + (XX - cx) ** 2 <= r * r] = True
    return img


def expected_at(img, rho, shape_volumes):
    # shape_volumes: list of (radius, volume); surviving shapes have radius >= rho
    return sum(v for (r, v) in shape_volumes if r >= rho)


def shape_volumes(img_maker, kind):
    # measure each shape's radius and volume by isolating it (flood from center)
    vols = []
    for r, (cz, cy, cx) in zip(RADII, CENTERS):
        if kind == "cube":
            m = (np.abs(ZZ - cz) <= r) & (np.abs(YY - cy) <= r) & (np.abs(XX - cx) <= r)
        elif kind == "oct":
            m = (np.abs(ZZ - cz) + np.abs(YY - cy) + np.abs(XX - cx)) <= r
        else:
            m = (ZZ - cz) ** 2 + (YY - cy) ** 2 + (XX - cx) ** 2 <= r * r
        vols.append((r, int(m.sum())))
    return vols


def run_case(name, img, metric, selem):
    radii_eval = np.arange(1, N_RADI + 1, dtype=float)
    fast = [int(x) for x in granulometry(img, radii_eval, metric=metric)]
    sv = shape_volumes(None, {"cube": "cube", "oct": "oct", "ball": "sphere"}[selem])

    print(f"\n### {name}   (total voxels: {int(img.sum())})")
    print(f"  shapes (radius, volume): {sv}")
    print(f"  rho | expected | granulometry")
    all_ok = True
    for i, rho in enumerate(radii_eval):
        e = expected_at(img, int(rho), sv)
        f = fast[i]
        ok = (e == f)
        all_ok &= ok
        print(f"  {int(rho):3d} | {e:6d} | {f:6d}   {'OK' if ok else 'MISMATCH'}")
    return all_ok


def main():
    results = {}
    results["chessboard/cube"] = run_case(
        "chessboard vs cube", make_cubes(), "chessboard", "cube")
    results["taxicab/oct"] = run_case(
        "taxicab vs oct", make_octahedra(), "taxicab", "oct")
    results["euclidean/ball"] = run_case(
        "euclidean vs ball", make_spheres(), "euclidean", "ball")

    print("\n" + "=" * 60)
    for k, v in results.items():
        print(f"  {k:20s} : {'PASS' if v else 'FAIL'}")
    print("ALL PASS:", all(results.values()))


if __name__ == "__main__":
    main()
