#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2-D visualization of the granulometry by opening: Numba (CPU) vs CuPy (GPU).

The two implementations of the **same** sequential-opening granulometry are
tested on a 2-D image:

  * ``granulometry_by_opening``  -- Numba kernels of :mod:`pymiam.ops`
    (``erosion``/``dilation``), the CPU backend;
  * ``granulo_by_opening_cupy``  -- CuPy / ``cupyx.scipy.ndimage`` (GPU) backend.

Both run the exact same sequential openings -- at radius ``i`` an opening is
applied to the *previous* result, each step anti-extensive, so the spectrum
(deleted pixels per radius) is monotone and the two backends must agree
**exactly**.  The 3-D functions use a ``skimage.morphology.ball``; on a 2-D
image we use the faithful 2-D disk analog (``dilation(erosion(prev, disk(i),
border_value=1), disk(i), border_value=0)``) -- the identical operations with a
disk instead of a ball.

For every foreground pixel we record the **radius at which it is deleted**,
then render a clear 2-D animation:
  * pixels removed **at this** radius -> bright red,
  * pixels removed **earlier**        -> gray,
  * pixels still **alive**            -> white,
  * background                        -> black.

The Numba and CuPy panels are shown side by side (they are identical).

Outputs (in ``--outdir``, default ``./granulo_viz_2d``):
  * ``<name>_video.mp4``    -- the 2-D peeling animation (both backends).
  * ``<name>_spectrum.png`` -- granulometry spectrum (both backends + cumulative).
  * ``<name>_initial.png``  -- the original 2-D shape.
  * ``<name>_result.json``  -- timings + spectrum + equivalence flag.

Run (conda ``vtk`` env: numba + cupy + cv2 + matplotlib)::

    python tests/visualize_granulometry_2d.py [--size 256] [--maxit N]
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
import pymiam.ops as ops          # noqa: E402
import pymiam.analysis as A       # noqa: E402


# ---------------------------------------------------------------------------
# Test image (2-D, several shapes + overlaps)
# ---------------------------------------------------------------------------
def _add_disk(img, cy, cx, r):
    yy, xx = np.indices(img.shape)
    img |= (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    return img


def _add_square(img, y0, y1, x0, x1):
    img[y0:y1, x0:x1] = True
    return img


def make_image(S):
    """2-D boolean volume (foreground = solid) with several shapes + overlaps."""
    img = np.zeros((S, S), dtype=bool)
    c = S // 2
    # large central disk
    _add_disk(img, c, c, int(0.20 * S))
    # two overlapping disks (top-left)
    _add_disk(img, int(0.30 * S), int(0.30 * S), int(0.13 * S))
    _add_disk(img, int(0.41 * S), int(0.37 * S), int(0.10 * S))
    # a square (bottom-right)
    s = int(0.16 * S)
    z0 = int(0.62 * S)
    _add_square(img, z0, z0 + s, z0, z0 + s)
    return img


# ---------------------------------------------------------------------------
# Per-pixel deletion radius for each backend (2-D disk, sequential openings)
# ---------------------------------------------------------------------------
def run_numba(I, maxit):
    """Numba backend (pymiam.ops). Returns (R, vol, states)."""
    img = np.array(I, dtype=np.uint8) % 2
    maxit = maxit if (maxit is not None and maxit > 0) else max(I.shape) // 2
    R = np.zeros(I.shape, dtype=np.int32)
    states, vol = [], []
    prev = img
    npix = int(prev.sum())
    i = 0
    while npix > 0 and i < maxit:
        i += 1
        se = sk.disk(i)
        x = ops.erosion(prev, footprint=se, mode="constant", cval=1)
        x = ops.dilation(x, footprint=se, mode="constant", cval=0)
        removed = prev.astype(bool) & ~x.astype(bool)
        R[removed] = i
        vol.append(int(removed.sum()))
        states.append(x)
        npix = int(x.sum())
        prev = x
    if npix > 0:  # survived every iteration -> revealed last
        R[prev.astype(bool)] = maxit + 1
    return R, np.array(vol, dtype=np.int64), states


def run_cupy(I, maxit):
    """CuPy backend (cupyx.scipy.ndimage). Returns (R, vol, states)."""
    cp, be, bd, _ = A._import_cupy()
    maxit = maxit if (maxit is not None and maxit > 0) else max(I.shape) // 2
    R = np.zeros(I.shape, dtype=np.int32)
    states, vol = [], []
    prev = cp.array(np.array(I, dtype=np.uint8) % 2)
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
        states.append(x_np)
        npix = int(x_np.sum())
        prev = x
    if npix > 0:
        R[cp.asnumpy(prev) > 0] = maxit + 1
    return R, np.array(vol, dtype=np.int64), states


# ---------------------------------------------------------------------------
# 2-D rendering
# ---------------------------------------------------------------------------
RED, GRAY, ALIVE, BG = (0, 0, 255), (110, 110, 110), (245, 245, 245), (0, 0, 0)


def panel(R, t, scale=1):
    """One 2-D panel (HxWx3 BGR) at radius t.

    removed now (R==t) -> red, removed earlier (1<=R<t) -> gray,
    alive (R>t) -> white, background (R==0) -> black.  ``scale`` upsamples
    the panel for a larger, easier-to-read video.
    """
    H, W = R.shape
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    frame[:] = BG
    frame[(R >= 1) & (R < t)] = GRAY
    frame[R == t] = RED
    frame[R > t] = ALIVE
    if scale > 1:
        frame = cv2.resize(frame, (W * scale, H * scale),
                           interpolation=cv2.INTER_NEAREST)
    return frame


def compose(Rn, Rc, t, niter, name, removed_now, scale=2):
    pn = panel(Rn, t, scale)
    pc = panel(Rc, t, scale)
    H, W, _ = pn.shape
    mg, gap = 14, 22
    title_h, label_h = 40, 24
    TW = mg * 2 + W * 2 + gap
    TH = title_h + 4 + label_h + 8 + H + mg
    img = np.full((TH, TW, 3), 18, dtype=np.uint8)
    title = "%s   |   radius t = %d / %d   |   removed now = %d" \
            % (name, t, niter, removed_now)
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.putText(img, title, (max(10, (TW - tw) // 2), 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    y0 = title_h + 4
    cv2.putText(img, "granulometry_by_opening (Numba, CPU)",
                (mg, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 200, 255), 1)
    cv2.putText(img, "granulo_by_opening_cupy (CuPy, GPU)",
                (mg * 2 + W + gap, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (170, 255, 200), 1)
    py = y0 + label_h + 8
    img[py:py + H, mg:mg + W] = pn
    img[py:py + H, mg * 2 + W + gap:mg * 2 + W + gap + W] = pc
    return img


# ---------------------------------------------------------------------------
# Spectrum plot
# ---------------------------------------------------------------------------
def plot_spectrum(vol_numba, vol_cupy, outpath, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rad = np.arange(1, len(vol_numba) + 1)
    diam = 2 * rad
    cum = np.cumsum(vol_numba)
    total = int(vol_numba.sum())
    remaining = total - cum

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    ax = axes[0]
    ax.bar(diam, vol_numba, width=1.0, color="#4c72b0", alpha=0.85,
           label="granulometry_by_opening (Numba)")
    ax.plot(diam, vol_cupy, "o-", ms=4, color="#c44e52", lw=1.5,
            label="granulo_by_opening_cupy (CuPy)")
    ax.set_ylabel("pixels deleted at this radius")
    ax.set_title("Granulometry by opening (2-D disk) -- deleted volume per radius")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(diam, cum / total * 100, "-", color="#4c72b0", lw=2,
            label="cumulative deleted (%)")
    ax.plot(diam, remaining / total * 100, "--", color="#55a868", lw=2,
            label="remaining (% of initial)")
    ax.set_xlabel("diameter (2 x radius)")
    ax.set_ylabel("% of initial foreground")
    ax.legend(loc="center right", fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 105)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", type=int, default=256, help="image side (default 256)")
    ap.add_argument("--maxit", type=int, default=None,
                    help="max iterations (default: auto = size//2)")
    ap.add_argument("--outdir", default=os.path.join(os.getcwd(), "granulo_viz_2d"))
    ap.add_argument("--fps", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    name = "granulo_opening_2d_%d" % args.size

    I = make_image(args.size)
    print("=" * 72)
    print("image : %dx%d, foreground pixels = %d" % (args.size, args.size, int(I.sum())))

    HAVE_CUPY = True
    try:
        A._import_cupy()
    except Exception as exc:
        HAVE_CUPY = False
        print("cupy unavailable: %s" % exc)

    # ---- time both backends -------------------------------------------------
    t_numba, (Rn, vol_numba, states_n) = _time(run_numba, I, args.maxit, n=1)
    print("\nNUMBA (CPU) : %8.4f s   n_iters=%d" % (t_numba, len(vol_numba)))

    t_cupy = None
    vol_cupy = Rc = None
    if HAVE_CUPY:
        t_cupy, (Rc, vol_cupy, states_c) = _time(run_cupy, I, args.maxit, n=3)
        print("CUPY  (GPU) : %8.4f s   n_iters=%d" % (t_cupy, len(vol_cupy)))
        identical = bool(np.array_equal(vol_numba, vol_cupy)
                         and np.array_equal(Rn, Rc))
        maxdiff = int(np.abs(vol_numba - np.asarray(vol_cupy)).max())
        print("spectra identical (vol + per-pixel radius): %s (max |diff|=%d)"
              % (identical, maxdiff))
        if t_cupy > 0:
            print("speedup (Numba/CuPy): %.1f x" % (t_numba / t_cupy))

    niter = int(Rn.max()) if Rn.max() > 0 else len(vol_numba)

    # ---- initial still ------------------------------------------------------
    cv2.imwrite(os.path.join(args.outdir, name + "_initial.png"),
                (I.astype(np.uint8) * 255))

    # ---- video --------------------------------------------------------------
    vout = os.path.join(args.outdir, name + "_video.mp4")
    if HAVE_CUPY and Rc is not None:
        other = Rc
    else:
        other = Rn
    first = compose(Rn, other, 0, niter, name, 0)
    vw = cv2.VideoWriter(vout, cv2.VideoWriter_fourcc(*"mp4v"),
                         args.fps, (first.shape[1], first.shape[0]))
    vw.write(first)
    for t in range(1, niter + 1):
        removed_now = int((Rn == t).sum())
        vw.write(compose(Rn, other, t, niter, name, removed_now))
    vw.release()
    print("  video : %s  (%d frames)" % (vout, niter + 1))

    # ---- plot ---------------------------------------------------------------
    pout = os.path.join(args.outdir, name + "_spectrum.png")
    plot_spectrum(vol_numba,
                  vol_cupy if vol_cupy is not None else vol_numba, pout, name)
    print("  plot  : %s" % pout)

    # ---- report -------------------------------------------------------------
    report = {
        "size": args.size, "maxit": args.maxit,
        "foreground_pixels": int(I.sum()),
        "numba_s": round(t_numba, 5),
        "cupy_s": (round(t_cupy, 5) if t_cupy is not None else None),
        "speedup": (round(t_numba / t_cupy, 3) if t_cupy else None),
        "n_iterations": int(len(vol_numba)),
        "spectra_identical": (identical if HAVE_CUPY else None),
        "deleted_per_radius": [int(v) for v in vol_numba.tolist()],
    }
    jout = os.path.join(args.outdir, name + "_result.json")
    with open(jout, "w") as f:
        json.dump(report, f, indent=2)
    print("  json  : %s" % jout)

    print("=" * 72)
    print("SUMMARY  size=%d  Numba=%s  CuPy=%s  speedup=%s  identical=%s"
          % (args.size, ("%.3f s" % t_numba),
             ("%.3f s" % t_cupy) if t_cupy else "n/a",
             ("%.1f x" % (t_numba / t_cupy)) if t_cupy else "n/a",
             identical if HAVE_CUPY else "n/a"))
    print("outputs in:", args.outdir)


if __name__ == "__main__":
    main()
