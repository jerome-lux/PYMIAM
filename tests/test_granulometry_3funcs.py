# -*- coding: utf-8 -*-
"""Test the three granulometry functions on small images.

- image 1: non-overlapping spheres of known radii
- image 2: diverse shapes with overlap (spheres, box, ellipsoid, slab)

For each image: cumulative-volume granulometry curves for the three
functions (granulometry CPU, granulometry_cupy GPU, granulo_by_opening_cupy)
plus median timing over several runs.

Outputs:
- stdout: timing table and consistency checks
- tests/granulometry_test_results.png: the two granulometry graphs
- tests/granulometry_test_result.json: timings + consistency metrics
"""
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pymiam.analysis import granulo_by_opening_cupy, granulometry, granulometry_cupy

N = 128
N_ITER = 5

# ---------------------------------------------------------------- images
ZZ, YY, XX = np.mgrid[0:N, 0:N, 0:N]


def sphere_mask(center, radius):
    cz, cy, cx = center
    return (ZZ - cz) ** 2 + (YY - cy) ** 2 + (XX - cx) ** 2 <= radius * radius


SPHERE_RADII = [24, 12, 8, 6]  # radii of the spheres in img_spheres
img_spheres = (
    sphere_mask((64, 64, 64), SPHERE_RADII[0])
    | sphere_mask((32, 32, 32), SPHERE_RADII[1])
    | sphere_mask((96, 96, 32), SPHERE_RADII[2])
    | sphere_mask((32, 96, 96), SPHERE_RADII[3])
)

SHAPES = ["sphere r=22", "box 28x28x28", "ellipsoid (15,8,8)", "slab 12x40x40"]
img_shapes = (
    sphere_mask((50, 60, 70), 22)
    | ((np.abs(ZZ - 70) <= 14) & (np.abs(YY - 70) <= 14) & (np.abs(XX - 40) <= 14))  # box
    | ((((ZZ - 80) / 15) ** 2 + ((YY - 50) / 8) ** 2 + ((XX - 80) / 8) ** 2) <= 1)  # ellipsoid
    | ((np.abs(ZZ - 40) <= 6) & (YY > 30) & (YY < 70) & (XX > 30) & (XX < 70))  # slab
)

# ---------------------------------------------------------------- helpers
MAXR = 40
radii = np.arange(1, MAXR + 1, dtype=float)


def time_fn(fn, *args, **kwargs):
    ts = []
    for _ in range(N_ITER):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), out


def main():
    # warm-up (Numba JIT + CuPy kernel loading)
    small = np.zeros((16, 16, 16), dtype=bool)
    small[4:12, 4:12, 4:12] = True
    granulometry(small, np.arange(1, 4, dtype=float), metric="euclidean")
    granulometry_cupy(small, np.arange(1, 4, dtype=float), metric="euclidean")
    granulo_by_opening_cupy(small, selem="ball", maxit=4)

    results = {}
    total_vox = {"spheres": int(img_spheres.sum()), "shapes_overlap": int(img_shapes.sum())}
    for name, img in [("spheres", img_spheres), ("shapes_overlap", img_shapes)]:
        print(f"\n=== {name} ===  voxels={total_vox[name]}")

        t_cpu, res_cpu = time_fn(granulometry, img, radii, metric="euclidean")
        print(f"granulometry           (CPU, DT): {t_cpu:8.3f} s")

        t_cupy, res_cupy = time_fn(granulometry_cupy, img, radii, metric="euclidean")
        print(f"granulometry_cupy      (GPU, DT): {t_cupy:8.3f} s  (speedup {t_cpu / t_cupy:.2f}x)")

        t_open, (vol, prob) = time_fn(granulo_by_opening_cupy, img, selem="ball")
        # granulo_by_opening_cupy returns the deleted volume per radius;
        # convert it to the cumulative "remaining" volume so it can be
        # plotted against the distance-transform functions. It stops once
        # everything is removed, so pad the tail with zeros up to MAXR.
        remaining = np.zeros(len(radii), dtype=float)
        running = float(total_vox[name])
        for i, d in enumerate(vol[: len(radii)]):
            running -= d
            remaining[i] = running
        res_open = remaining
        print(f"granulo_by_opening_cupy(GPU, open): {t_open:8.3f} s  (speedup {t_cpu / t_open:.2f}x)")

        # consistency: DT CPU vs DT GPU should be identical (euclidean)
        diff_dt = float(np.abs(res_cpu - res_cupy).max())
        print(f"max |CPU_DT - GPU_DT| = {diff_dt}")

        # prepend the radius-0 point (the full initial volume) so the plot
        # shows how much is removed by the very first opening
        plot_radii = np.concatenate([[0.0], radii])
        plot_cpu = np.concatenate([[float(total_vox[name])], res_cpu])
        plot_cupy = np.concatenate([[float(total_vox[name])], res_cupy])
        plot_open = np.concatenate([[float(total_vox[name])], res_open])

        entry = {
            "voxels": total_vox[name],
            "radii": plot_radii.tolist(),
            "remaining_cpu": plot_cpu.tolist(),
            "remaining_cupy": plot_cupy.tolist(),
            "remaining_opening": plot_open.tolist(),
            "timing_s": {
                "granulometry_cpu": t_cpu,
                "granulometry_cupy": t_cupy,
                "granulo_by_opening_cupy": t_open,
            },
            "max_diff_cpu_vs_cupy": diff_dt,
        }
        if name == "spheres":
            entry["sphere_radii"] = SPHERE_RADII
        else:
            entry["shapes"] = SHAPES
        results[name] = entry

    # ---------------------------------------------------------------- graph
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    captions = {
        "spheres": f"spheres  (radii {SPHERE_RADII})",
        "shapes_overlap": "diverse shapes with overlap",
    }
    for ax, name in zip(axes, ["spheres", "shapes_overlap"]):
        r = results[name]
        ax.plot(r["radii"], r["remaining_cpu"], label="granulometry (CPU, DT)")
        ax.plot(
            r["radii"],
            r["remaining_cupy"],
            label="granulometry_cupy (GPU, DT)",
            linestyle="--",
        )
        ax.plot(
            r["radii"],
            r["remaining_opening"],
            label="granulo_by_opening_cupy (GPU, opening)",
            linestyle=":",
        )
        ax.set_title(captions[name])
        ax.set_xlabel("opening radius")
        ax.set_ylabel("remaining voxels (cumulative)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Granulometry — 3 functions, 128³", y=1.02)
    fig.tight_layout()
    fig.savefig("tests/granulometry_test_results.png", dpi=150, bbox_inches="tight")
    print("\ngraph -> tests/granulometry_test_results.png")

    with open("tests/granulometry_test_result.json", "w") as f:
        json.dump(results, f, indent=2)
    print("json  -> tests/granulometry_test_result.json")


if __name__ == "__main__":
    main()
