# -*- coding: utf-8 -*-
"""Benchmark granulometry (CPU) and granulometry_cupy (GPU) on 256^3 with
well-separated spheres of varied radii (64, 32, 15, 5), radii 1..64.

Writes results to stdout and to a JSON file.
"""
import json
import time

import numpy as np

from pymiam.analysis import granulometry, granulometry_cupy

N = 256
CENTERS = {64: (128, 128, 128), 32: (50, 50, 50), 15: (206, 206, 206), 5: (50, 206, 50)}
ZZ, YY, XX = np.mgrid[0:N, 0:N, 0:N]
img = np.zeros((N, N, N), dtype=bool)
for r, (cz, cy, cx) in CENTERS.items():
    img[(ZZ - cz) ** 2 + (YY - cy) ** 2 + (XX - cx) ** 2 <= r * r] = True

MAXR = 64
radii = np.arange(1, MAXR + 1, dtype=float)


def bench_cpu(n=3):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        granulometry(img, radii, metric="euclidean")
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def bench_cupy(n=3):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        granulometry_cupy(img, radii, metric="euclidean")
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    # warm up JIT
    small = np.zeros((16, 16, 16), dtype=bool)
    small[4:12, 4:12, 4:12] = True
    granulometry(small, np.arange(1, 4, dtype=float), metric="euclidean")

    print("Benchmark 256^3, spheres radii [64,32,15,5], radii 1..64", flush=True)
    tf = bench_cpu()
    print(f"cpu     : {tf:9.3f} s", flush=True)

    result = {"cpu_s": tf}
    try:
        tg = bench_cupy()
    except ImportError as exc:
        print(f"cupy    : unavailable ({exc})", flush=True)
    else:
        print(f"cupy    : {tg:9.3f} s", flush=True)
        print(f"speedup : {tf / tg:8.2f} x", flush=True)
        result.update({"cupy_s": tg, "speedup": tf / tg})

    with open("tests/benchmark_granulometry_result.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
