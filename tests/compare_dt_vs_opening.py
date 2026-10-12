#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare the distance-transform (local-thickness) granulometry with the
sequential-opening granulometry.

Two definitions of the granulometry by opening are compared:

  * **DT / local-thickness** -- ``granulometry_dt_cupy`` (GPU) and its
    CPU counterpart ``granulometry_dt_numba`` (same result, verified by
    ``tests/compare_dt_numba_vs_cupy.py`` and by the parity check below):
    a pixel survives the opening of radius ``r`` iff it lies in a
    disk/sphere of radius ``>= r`` inscribed in the foreground
    (inscribed-ball definition, computed from the Euclidean distance
    transform).
  * **sequential opening** -- ``granulo_by_opening_cupy`` (3-D) and its 2-D
    disk analog: the opening at radius ``i`` is applied to the *previous*
    result (each step anti-extensive).

The DT definition is computed on GPU (CuPy), with a quick parity check
against its CPU (Numba) counterpart.  The script produces:

  * **2-D** -- a side-by-side peeling video (DT vs opening) and the spectrum
    plot.  The two definitions generally **differ** (the inscribed-ball one
    gives a coarse spectrum for ideal shapes, the sequential one erodes
    gradually), which is the point of the visualization.
  * **3-D** -- a timing comparison on a 128^3 image (several shapes + overlaps)
    and the spectrum of each.

Outputs (in ``--outdir``, default ``./granulo_compare``):
  * ``compare_2d_video.mp4``    -- 2-D peeling, DT | sequential opening.
  * ``compare_2d_spectrum.png`` -- 2-D spectra (both definitions).
  * ``compare_3d_spectrum.png`` -- 3-D spectra (both definitions).
  * ``compare_result.json``     -- timings + spectra + summary.

Run (conda ``vtk`` env: cupy + cv2 + matplotlib)::

    python tests/compare_dt_vs_opening.py [--size2d 256] [--N3d 128]
                                          [--outdir DIR] [--fps 2]
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time

import numpy as np
import cv2
import skimage.morphology as sk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pymiam.analysis as A  # noqa: E402


# ---------------------------------------------------------------------------
# Test images
# ---------------------------------------------------------------------------
def make_2d(S):
    img = np.zeros((S, S), dtype=bool)
    yy, xx = np.indices((S, S))
    img |= (xx - S // 2) ** 2 + (yy - S // 2) ** 2 <= (0.20 * S) ** 2
    img |= (xx - 0.30 * S) ** 2 + (yy - 0.30 * S) ** 2 <= (0.13 * S) ** 2
    img |= (xx - 0.41 * S) ** 2 + (yy - 0.37 * S) ** 2 <= (0.10 * S) ** 2
    s = int(0.16 * S)
    z0 = int(0.62 * S)
    img[z0:z0 + s, z0:z0 + s] = True
    return img


def make_3d(N):
    img = np.zeros((N, N, N), dtype=bool)
    c = N // 2
    zz, yy, xx = np.indices((N, N, N))
    img |= (xx - c) ** 2 + (yy - c) ** 2 + (zz - c) ** 2 <= (0.16 * N) ** 2
    img |= (xx - 0.30 * N) ** 2 + (yy - 0.30 * N) ** 2 + (zz - 0.30 * N) ** 2 \
        <= (0.12 * N) ** 2
    img |= (xx - 0.40 * N) ** 2 + (yy - 0.36 * N) ** 2 + (zz - 0.37 * N) ** 2 \
        <= (0.09 * N) ** 2
    s = int(0.16 * N)
    z0 = int(0.62 * N)
    img[z0:z0 + s, z0:z0 + s, z0:z0 + s] = True
    return img


# ---------------------------------------------------------------------------
# 2-D sequential opening (disk, CuPy) with per-pixel removal radius
# ---------------------------------------------------------------------------
def opening_2d(I, maxit):
    cp, be, bd, _ = A._import_cupy()
    img = cp.array(np.array(I, dtype=np.uint8) % 2)
    R = np.zeros(I.shape, dtype=np.int32)
    vol = []
    prev = img
    npix = int(cp.asnumpy(prev).sum())
    i = 0
    while npix > 0 and i < maxit:
        i += 1
        se = cp.array(sk.disk(i), dtype=np.uint8)
        x = be(prev, structure=se, iterations=1, border_value=1)
        x = bd(x, structure=se, iterations=1, border_value=0)
        x_np = np.asarray(cp.asnumpy(x))
        removed = (cp.asnumpy(prev) > 0) & ~(x_np > 0)
        R[removed] = i
        vol.append(int(removed.sum()))
        npix = int(x_np.sum())
        prev = x
    if npix > 0:
        R[cp.asnumpy(prev) > 0] = maxit + 1
    return R, np.array(vol, dtype=np.int64)


# ---------------------------------------------------------------------------
# 2-D rendering (per-pixel removal radius)
# ---------------------------------------------------------------------------
RED, GRAY, ALIVE, BG = (0, 0, 255), (110, 110, 110), (245, 245, 245), (0, 0, 0)


def panel(rr, r, scale=1):
    """One 2-D panel at radius r from a per-pixel removal-radius map ``rr``.

    removed now (rr==r) -> red, removed earlier (1<=rr<r) -> gray,
    alive (rr>r) -> white, background (rr==0) -> black.
    """
    H, W = rr.shape
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    frame[:] = BG
    frame[(rr >= 1) & (rr < r)] = GRAY
    frame[rr == r] = RED
    frame[rr > r] = ALIVE
    if scale > 1:
        frame = cv2.resize(frame, (W * scale, H * scale),
                           interpolation=cv2.INTER_NEAREST)
    return frame


def compose(ra, rb, r, max_r, la, lb, name, scale=2):
    pa, pb = panel(ra, r, scale), panel(rb, r, scale)
    H, W, _ = pa.shape
    mg, gap = 14, 22
    title_h, label_h = 40, 24
    TW = mg * 2 + W * 2 + gap
    TH = title_h + 4 + label_h + 8 + H + mg
    img = np.full((TH, TW, 3), 18, dtype=np.uint8)
    title = "%s   |   radius t = %d / %d" % (name, r, max_r)
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.putText(img, title, (max(10, (TW - tw) // 2), 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    y0 = title_h + 4
    cv2.putText(img, la, (mg, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (170, 200, 255), 1)
    cv2.putText(img, lb, (mg * 2 + W + gap, y0 + 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 255, 200), 1)
    py = y0 + label_h + 8
    img[py:py + H, mg:mg + W] = pa
    img[py:py + H, mg * 2 + W + gap:mg * 2 + W + gap + W] = pb
    return img


# ---------------------------------------------------------------------------
# Spectrum plot
# ---------------------------------------------------------------------------
def plot_spectrum(vol_dt, vol_op, outpath, title, name=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = max(len(vol_dt), len(vol_op))
    vdt = np.zeros(m)
    vop = np.zeros(m)
    vdt[:len(vol_dt)] = vol_dt
    vop[:len(vol_op)] = vol_op
    rad = np.arange(1, m + 1)
    diam = 2 * rad
    cum_dt = np.cumsum(vdt)
    total = max(int(vdt.sum()), 1)

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    ax = axes[0]
    x = np.arange(m)
    ax.bar(x - 0.2, vdt, width=0.4, color="#4c72b0", alpha=0.85,
           label="granulometry_dt_cupy (DT / local thickness)")
    ax.bar(x + 0.2, vop, width=0.4, color="#c44e52", alpha=0.85,
           label="granulo_by_opening (sequential opening)")
    ax.set_xticks(x[::2])
    ax.set_xticklabels([int(d) for d in diam[::2]], rotation=0, fontsize=7)
    ax.set_ylabel("pixels deleted at this radius")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(diam, cum_dt / total * 100, "-", color="#4c72b0", lw=2,
            label="DT cumulative deleted (%)")
    tot_op = max(int(vop.sum()), 1)
    ax.plot(diam, np.cumsum(vop) / tot_op * 100, "-", color="#c44e52", lw=2,
            label="opening cumulative deleted (%)")
    ax.set_xlabel("diameter (2 x radius)")
    ax.set_ylabel("% of deleted pixels")
    ax.legend(loc="center right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
def _time(fn, *args, n=1, **kw):
    best, out = None, None
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(n):
            t0 = time.perf_counter()
            out = fn(*args, **kw)
            dt = time.perf_counter() - t0
            if best is None or dt < best:
                best = dt
    return best, out


def check_dt_parity(I, **kw):
    """Check that granulometry_dt_numba (CPU) matches
    granulometry_dt_cupy (GPU) on the same image (same spectrum)."""
    with contextlib.redirect_stdout(io.StringIO()):
        vn, _ = A.granulometry_dt_numba(I, **kw)
        vc, _ = A.granulometry_dt_cupy(I, **kw)
    vn = np.asarray(vn, dtype=np.float64)
    vc = np.asarray(vc, dtype=np.float64)
    max_diff = int(np.abs(vn - vc).max()) if vn.size else 0
    ok = bool(len(vn) == len(vc) and max_diff <= max(2, 0.01 * vn.sum()))
    print("  DT parity   : %s (granulometry_dt_numba vs _cupy, "
          "|diff|max=%d)" % ("OK" if ok else "FAIL", max_diff))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size2d", type=int, default=256)
    ap.add_argument("--N3d", type=int, default=128)
    ap.add_argument("--outdir", default=os.path.join(os.getcwd(), "granulo_compare"))
    ap.add_argument("--fps", type=int, default=2)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    report = {}

    # ============================ 2-D =====================================
    print("=" * 72)
    print("2-D comparison  (size %d)" % args.size2d)
    I2 = make_2d(args.size2d).astype(np.uint8)
    fg2 = I2 > 0
    print("  foreground pixels = %d" % int(fg2.sum()))

    # DT definition (its own auto max radius)
    t_dt2, (vol_dt2, prob_dt2, lt2) = _time(
        A.granulometry_dt_cupy, I2, return_img=True, n=1)
    vol_dt2 = np.asarray(vol_dt2, dtype=np.float64)
    M2 = len(vol_dt2)
    rr_dt = np.where(fg2, np.asarray(lt2.get()).astype(np.int32) + 1, 0)

    # CPU (Numba) DT counterpart must give the same spectrum
    parity2_ok = check_dt_parity(I2)

    # sequential opening, same number of radii
    t_op2, (R_op2, vol_op2) = _time(opening_2d, I2, M2, n=3)
    vol_op2 = np.asarray(vol_op2, dtype=np.float64)
    if len(vol_op2) < M2:
        pad = np.zeros(M2 - len(vol_op2))
        vol_op2 = np.concatenate([vol_op2, pad])
    print("  DT          : %8.4f s   radii=%d  deleted=%d"
          % (t_dt2, M2, int(vol_dt2.sum())))
    print("  opening     : %8.4f s   radii=%d  deleted=%d"
          % (t_op2, M2, int(vol_op2.sum())))
    print("  speedup DT/opening: %.2f x" % (t_op2 / t_dt2 if t_dt2 > 0 else float("nan")))
    diff2 = int(np.abs(vol_dt2 - vol_op2).sum())
    print("  spectra |diff| (sum) = %d  (definitions differ: expected)" % diff2)

    p2 = os.path.join(args.outdir, "compare_2d_spectrum.png")
    plot_spectrum(vol_dt2, vol_op2, p2,
                  "Granulometry by opening (2-D) -- DT vs sequential opening")
    print("  plot  : %s" % p2)

    if not args.no_video:
        v2 = os.path.join(args.outdir, "compare_2d_video.mp4")
        max_r = int(max(rr_dt.max(), R_op2.max()))
        first = compose(rr_dt, R_op2, 0, max_r,
                        "granulometry_dt_cupy (DT)",
                        "granulo_by_opening (sequential)",
                        "2-D comparison", scale=2)
        vw = cv2.VideoWriter(v2, cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (first.shape[1], first.shape[0]))
        vw.write(first)
        for r in range(1, max_r + 1):
            vw.write(compose(rr_dt, R_op2, r, max_r,
                             "granulometry_dt_cupy (DT)",
                             "granulo_by_opening (sequential)",
                             "2-D comparison", scale=2))
        vw.release()
        print("  video : %s  (%d frames)" % (v2, max_r + 1))
        report["video_2d"] = v2

    report["2d"] = {
        "size": args.size2d,
        "dt_s": round(t_dt2, 5), "opening_s": round(t_op2, 5),
        "speedup": round(t_op2 / t_dt2, 3) if t_dt2 else None,
        "dt_deleted": int(vol_dt2.sum()), "opening_deleted": int(vol_op2.sum()),
        "dt_parity_ok": parity2_ok,
        "dt_spectrum": [int(v) for v in vol_dt2.tolist()],
        "opening_spectrum": [int(v) for v in vol_op2.tolist()],
    }

    # ============================ 3-D =====================================
    print("=" * 72)
    print("3-D comparison  (N %d)" % args.N3d)
    I3 = make_3d(args.N3d).astype(np.uint8)
    fg3 = I3 > 0
    print("  foreground voxels = %d" % int(fg3.sum()))

    # DT definition (3-D)
    t_dt3, (vol_dt3, prob_dt3) = _time(A.granulometry_dt_cupy, I3, n=1)
    vol_dt3 = np.asarray(vol_dt3, dtype=np.float64)

    # CPU (Numba) DT counterpart must give the same spectrum
    parity3_ok = check_dt_parity(I3)

    # sequential opening (granulo_by_opening_cupy)
    t_op3, (vol_op3, prob_op3) = _time(A.granulo_by_opening_cupy, I3, n=3)
    vol_op3 = np.asarray(vol_op3, dtype=np.float64)

    m3 = max(len(vol_dt3), len(vol_op3))
    vdt3 = np.zeros(m3)
    vop3 = np.zeros(m3)
    vdt3[:len(vol_dt3)] = vol_dt3
    vop3[:len(vol_op3)] = vol_op3

    print("  DT          : %8.4f s   radii=%d  deleted=%d"
          % (t_dt3, len(vol_dt3), int(vol_dt3.sum())))
    print("  opening     : %8.4f s   radii=%d  deleted=%d"
          % (t_op3, len(vol_op3), int(vol_op3.sum())))
    print("  speedup DT/opening: %.2f x" % (t_op3 / t_dt3 if t_dt3 > 0 else float("nan")))
    diff3 = int(np.abs(vdt3 - vop3).sum())
    print("  spectra |diff| (sum) = %d  (definitions differ: expected)" % diff3)

    p3 = os.path.join(args.outdir, "compare_3d_spectrum.png")
    plot_spectrum(vdt3, vop3, p3,
                  "Granulometry by opening (3-D) -- DT vs sequential opening")
    print("  plot  : %s" % p3)

    report["3d"] = {
        "N": args.N3d,
        "dt_s": round(t_dt3, 5), "opening_s": round(t_op3, 5),
        "speedup": round(t_op3 / t_dt3, 3) if t_dt3 else None,
        "dt_deleted": int(vol_dt3.sum()), "opening_deleted": int(vol_op3.sum()),
        "dt_parity_ok": parity3_ok,
        "dt_spectrum": [int(v) for v in vdt3.tolist()],
        "opening_spectrum": [int(v) for v in vop3.tolist()],
    }

    jout = os.path.join(args.outdir, "compare_result.json")
    with open(jout, "w") as f:
        json.dump(report, f, indent=2)
    print("  json  : %s" % jout)

    print("=" * 72)
    print("SUMMARY")
    print("  2-D : DT %.3f s   opening %.3f s   speedup %.2f x   DT parity %s"
          % (t_dt2, t_op2, t_op2 / t_dt2 if t_dt2 else float("nan"),
             "OK" if parity2_ok else "FAIL"))
    print("  3-D : DT %.3f s   opening %.3f s   speedup %.2f x   DT parity %s"
          % (t_dt3, t_op3, t_op3 / t_dt3 if t_dt3 else float("nan"),
             "OK" if parity3_ok else "FAIL"))
    print("outputs in:", args.outdir)


if __name__ == "__main__":
    main()
