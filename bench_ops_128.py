# -*- coding: utf-8 -*-
"""Benchmark scipy.ndimage vs pymiam.ops (Numba) erosion/dilation on 128^3."""
import time
import numpy as np
import scipy.ndimage as nd
import pymiam.ops as ops

N = 128
rng = np.random.RandomState(42)
# 128^3 image, ~60% of voxels > 0 (satisfies the >=50% requirement).
img = (rng.rand(N, N, N) > 0.4) * rng.rand(N, N, N) * 255.0
img = img.astype(np.float64)
frac = float((img > 0).mean())
print(f"image {img.shape}  dtype={img.dtype}  fraction>0 = {frac:.3f}  "
      f"({(img>0).sum()} voxels)")

fp = np.ones((3, 3, 3), dtype=bool)   # default scipy footprint
mode = "reflect"

def bench(fn, *a, **k):
    # warm-up (JIT) then timed runs
    fn(*a, **k)
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        out = fn(*a, **k)
        ts.append(time.perf_counter() - t0)
    return min(ts), out

sc_t_e, sc_e = bench(nd.grey_erosion, img, footprint=fp, mode=mode)
sc_t_d, sc_d = bench(nd.grey_dilation, img, footprint=fp, mode=mode)
op_t_e, op_e = bench(ops.erosion, img, footprint=fp, mode=mode)
op_t_d, op_d = bench(ops.dilation, img, footprint=fp, mode=mode)

print("\n--- correctness on the benchmark image ---")
print("erosion  match:", np.array_equal(sc_e, op_e))
print("dilation match:", np.array_equal(sc_d, op_d))

print("\n--- timing (best of 5, ms) ---")
def line(name, t):
    print(f"  {name:28s} {t*1000:10.1f} ms")
print("erosion :")
line("scipy.ndimage", sc_t_e)
line("pymiam.ops (numba)", op_t_e)
print(f"  speedup = {sc_t_e/op_t_e:.2f}x")
print("dilation:")
line("scipy.ndimage", sc_t_d)
line("pymiam.ops (numba)", op_t_d)
print(f"  speedup = {sc_t_d/op_t_d:.2f}x")

print("\n--- all boundary modes (erosion, 128^3) ---")
for m in ["reflect", "constant", "nearest", "mirror", "wrap"]:
    te, _ = bench(nd.grey_erosion, img, footprint=fp, mode=m)
    to, _ = bench(ops.erosion, img, footprint=fp, mode=m)
    ok = np.array_equal(nd.grey_erosion(img, footprint=fp, mode=m),
                        ops.erosion(img, footprint=fp, mode=m))
    print(f"  {m:10s} scipy {te*1000:8.1f} ms | numba {to*1000:8.1f} ms | "
          f"{te/to:5.2f}x | match={ok}")
