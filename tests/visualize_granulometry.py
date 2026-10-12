#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3-D granulometry by opening: Numba (CPU) vs CuPy (GPU).

This script tests the **two implementations of the same algorithm** -- the
sequential-opening granulometry of :mod:`pymiam.analysis`:

  * ``granulometry_by_opening``  -- Numba kernels from :mod:`pymiam.ops` (CPU)
  * ``granulo_by_opening_cupy``  -- CuPy / ``cupyx.scipy.ndimage`` (GPU)

Both run the exact same sequential openings (the result of the opening at
radius ``i-1`` is the input of the opening at radius ``i``), so their spectra
must be **identical**.  The script:

  1. builds a 128^3 test image with several shapes **and overlaps**,
  2. times both implementations and checks that the spectra match,
  3. renders a 3-D video of the shape being peeled layer by layer (the pixels
     removed at each iteration are shown in red on top of the remaining solid),
  4. plots the granulometry spectrum (deleted volume per radius, cumulative),
  5. writes a JSON report (timings + spectrum).

Run (conda ``vtk`` env: numba + cupy + pyvista + cv2 + matplotlib)::

    python tests/visualize_granulometry.py [--N 128] [--maxit N]
                                           [--selem ball] [--outdir DIR]
                                           [--fps 2] [--no-video]

Outputs (in ``--outdir``, default ``./granulo_viz_3d``):
  * ``<name>_video.mp4``      -- 3-D peeling animation (removed px in red).
  * ``<name>_spectrum.png``   -- granulometry spectrum (both backends).
  * ``<name>_initial.png``    -- 3-D render of the original shape.
  * ``<name>_result.json``    -- timings + spectrum + equivalence flag.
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
import skimage.morphology as skmorph

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pymiam.analysis as A  # noqa: E402
import pymiam.ops as ops     # noqa: E402


# ---------------------------------------------------------------------------
# Test image (3-D, several shapes + overlaps)
# ---------------------------------------------------------------------------
def add_sphere(img, cz, cy, cx, r):
    z, y, x = np.indices(img.shape)
    img |= (z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= r * r
    return img


def add_cube(img, z0, z1, y0, y1, x0, x1):
    img[z0:z1, y0:y1, x0:x1] = True
    return img


def make_image(N):
    """3-D boolean volume (foreground = solid) with several shapes + overlaps.

    Shape sizes are kept modest (max inscribed radius ~0.16*N) so that the
    CPU (Numba) sequential openings stay tractable at 128^3 while still
    exercising several shapes and overlaps.
    """
    img = np.zeros((N, N, N), dtype=bool)
    c = N // 2
    # large central sphere
    add_sphere(img, c, c, c, int(0.16 * N))
    # two overlapping spheres (top-left region)
    add_sphere(img, int(0.30 * N), int(0.30 * N), int(0.30 * N), int(0.12 * N))
    add_sphere(img, int(0.40 * N), int(0.36 * N), int(0.37 * N), int(0.09 * N))
    # a cube (bottom-right, well clear of the central sphere)
    s = int(0.16 * N)
    z0 = int(0.62 * N)
    add_cube(img, z0, z0 + s, z0, z0 + s, z0, z0 + s)
    return img


# ---------------------------------------------------------------------------
# Faithful sequential-opening loop, capturing the state after every radius.
# `er`/`di` are the morphology primitives (border_value / 0 convention), so
# the same loop drives the Numba and the CuPy backends identically.
# ---------------------------------------------------------------------------
def _se_func(selem):
    return {"ball": skmorph.ball, "cube": skmorph.cube,
            "oct": skmorph.octahedron}.get(selem, skmorph.ball)


def capture(image, selem, maxit, er, di, to_numpy):
    """Run the sequential openings and capture the volume after each radius.

    Returns ``(states, vol)`` where ``states[t]`` is the (NumPy) binary volume
    after the opening at radius ``t+1`` and ``vol[t]`` the number of pixels
    removed at that radius.
    """
    se_func = _se_func(selem)
    maxit = maxit if (maxit is not None and maxit > 0) else max(image.shape) // 2
    img = np.array(image, dtype=np.uint8) % 2
    prev = to_numpy(img)
    npix = int(prev.sum())
    states, vol = [], []
    i = 0
    while npix > 0 and i < maxit:
        i += 1
        se = se_func(i) if selem == "ball" else se_func(1 if selem == "oct" else 3)
        iters = 1 if selem == "ball" else i
        x = prev
        for _ in range(iters):
            x = er(x, se, 1)
        for _ in range(iters):
            x = di(x, se, 0)
        x = to_numpy(x)
        states.append(x)
        vol.append(int(prev.sum()) - int(x.sum()))
        npix = int(x.sum())
        prev = x
    return states, np.array(vol, dtype=np.int64)


def _numba_er(x, se, b):
    return ops.erosion(x, footprint=se, mode="constant", cval=b)


def _numba_di(x, se, b):
    return ops.dilation(x, footprint=se, mode="constant", cval=b)


def _cupy_prims():
    from cupyx.scipy.ndimage import binary_erosion, binary_dilation
    import cupy as cp
    er = lambda x, se, b: binary_erosion(x, structure=se, iterations=1, border_value=b)  # noqa: E731
    di = lambda x, se, b: binary_dilation(x, structure=se, iterations=1, border_value=b)  # noqa: E731
    to_np = lambda a: np.asarray(cp.asnumpy(a)) if hasattr(a, "get") else a
    to_cp = lambda a: cp.array(a, dtype=np.uint8)
    return er, di, to_cp, to_np


def run_cupy_capture(image, selem, maxit):
    import cupy as cp
    er, di, to_cp, to_np = _cupy_prims()
    cp_img = to_cp(image)
    se_func = _se_func(selem)
    maxit = maxit if (maxit is not None and maxit > 0) else max(image.shape) // 2
    prev = cp_img
    npix = int(np.asarray(cp.asnumpy(prev)).sum())
    states, vol = [], []
    i = 0
    while npix > 0 and i < maxit:
        i += 1
        se = to_cp(se_func(i) if selem == "ball" else se_func(1 if selem == "oct" else 3))
        iters = 1 if selem == "ball" else i
        x = prev
        for _ in range(iters):
            x = er(x, se, 1)
        for _ in range(iters):
            x = di(x, se, 0)
        x_np = np.asarray(cp.asnumpy(x))
        states.append(x_np)
        vol.append(int(np.asarray(cp.asnumpy(prev)).sum()) - int(x_np.sum()))
        npix = int(x_np.sum())
        prev = x
    return states, np.array(vol, dtype=np.int64)


# ---------------------------------------------------------------------------
# 3-D rendering (pyvista off-screen) -> mp4 (cv2)
# ---------------------------------------------------------------------------
def _volume_to_mesh(vol, shape_scale=1.0):
    import pyvista as pv
    grid = pv.ImageData()
    grid.dimensions = (vol.shape[2], vol.shape[1], vol.shape[0])
    grid.point_data["v"] = vol.T.astype(np.float32).ravel()
    return grid.contour(0.5)


def render_video(original, states, vol, outpath, name, N, fps=2, n_angles=6,
                 size=512):
    """Render the peeling animation.

    ``states[t]`` is the remaining solid after the opening at radius ``t+1``.
    For radius ``t+1`` the removed set is ``base & ~states[t]`` where
    ``base = original`` (t=0) or ``states[t-1]``.  The remaining solid is
    drawn steel-blue and the freshly removed shell in red.
    """
    import pyvista as pv
    c = N / 2
    r = N * 1.55
    elev = np.radians(25)
    angles = [360.0 * k / n_angles for k in range(n_angles)]
    total_deleted = int(vol.sum())

    def cam(a_deg):
        a = np.radians(a_deg)
        return (c + r * np.cos(elev) * np.cos(a),
                c + r * np.cos(elev) * np.sin(a),
                c + r * np.sin(elev)), (c, c, c)

    def overlay(frame_bgr, radius, removed, total):
        out = frame_bgr.copy()
        cv2.rectangle(out, (0, 0), (out.shape[1], 30), (15, 15, 15), -1)
        cv2.putText(out, "%s   radius=%d   removed now=%d   cumulative=%d/%d"
                    % (name, radius, int(removed), int(total), total_deleted),
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return out

    pl = pv.Plotter(off_screen=True, window_size=(size, size))
    vw = cv2.VideoWriter(outpath, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                         (size, size))
    niter = len(states)
    for t in range(niter):
        current = states[t]
        base = original if t == 0 else states[t - 1]
        removed_now = base.astype(bool) & ~current.astype(bool)
        total_removed = int(vol[:t + 1].sum())
        for a in angles:
            pos, focal = cam(a)
            pl.clear_actors()
            if current.any():
                pl.add_mesh(_volume_to_mesh(current), color="steelblue",
                            opacity=0.95, show_edges=False)
            if removed_now.any():
                pl.add_mesh(_volume_to_mesh(removed_now), color="red",
                            opacity=0.85, show_edges=False)
            pl.camera.position = pos
            pl.camera.focal_point = focal
            img_rgb = np.asarray(pl.screenshot(return_img=True))
            frame_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            vw.write(overlay(frame_bgr, t + 1, int(removed_now.sum()),
                             total_removed))
    pl.close()
    vw.release()
    return niter * n_angles


# ---------------------------------------------------------------------------
# Spectrum plot (matplotlib)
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
    ax.set_title("Granulometry by opening -- deleted volume per radius (%s)" % name)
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
    best = None
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(n):
            t0 = time.perf_counter()
            out = fn(*args, **kw)
            dt = time.perf_counter() - t0
            if best is None or dt < best:
                best = dt
    return best, out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, default=128, help="cube side (default 128)")
    ap.add_argument("--maxit", type=int, default=None,
                    help="max iterations (default: auto = N//2)")
    ap.add_argument("--selem", default="ball", choices=["ball", "cube", "oct"])
    ap.add_argument("--outdir", default=os.path.join(os.getcwd(), "granulo_viz_3d"))
    ap.add_argument("--fps", type=int, default=2)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    name = "granulo_opening_%d" % args.N
    # public functions use maxit < 0 to mean "auto (N//2)"
    maxit_arg = args.maxit if args.maxit is not None else -1

    print("=" * 72)
    img = make_image(args.N)
    print("image : %dx%dx%d, foreground pixels = %d (selem=%s)"
          % (args.N, args.N, args.N, int(img.sum()), args.selem))

    # ---- warm-up (JIT / kernel compile) on a tiny image --------------------
    small = np.zeros((16, 16, 16), dtype=bool)
    small[4:12, 4:12, 4:12] = True
    with contextlib.redirect_stdout(io.StringIO()):
        A.granulometry_by_opening(small, selem=args.selem, maxit=4)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            A.granulo_by_opening_cupy(small, selem=args.selem, maxit=4)
        HAVE_CUPY = True
    except Exception as exc:
        HAVE_CUPY = False
        print("cupy unavailable: %s" % exc)

    # ---- benchmark the two public implementations --------------------------
    t_numba, (vol_numba, _prob_n) = _time(
        A.granulometry_by_opening, img, selem=args.selem, maxit=maxit_arg, n=1)
    vol_numba = np.asarray(vol_numba, dtype=np.int64)
    print("\nNUMBA (CPU) : %8.3f s   n_iters=%d" % (t_numba, len(vol_numba)))

    t_cupy = None
    vol_cupy = None
    if HAVE_CUPY:
        t_cupy, (vol_cupy, _prob_c) = _time(
            A.granulo_by_opening_cupy, img, selem=args.selem, maxit=maxit_arg, n=3)
        vol_cupy = np.asarray(vol_cupy, dtype=np.int64)
        print("CUPY  (GPU) : %8.3f s   n_iters=%d" % (t_cupy, len(vol_cupy)))
        if len(vol_numba) == len(vol_cupy):
            identical = bool(np.array_equal(vol_numba, vol_cupy))
            maxdiff = int(np.abs(vol_numba - vol_cupy).max())
        else:
            identical, maxdiff = False, -1
        print("spectra identical: %s   (max |diff|=%d)" % (identical, maxdiff))
        if t_cupy > 0:
            print("speedup (Numba/CuPy): %.1f x" % (t_numba / t_cupy))

    # ---- capture per-iteration states (fast CuPy backend) ------------------
    print("\ncapturing per-iteration states for the video ...")
    if HAVE_CUPY:
        states, cap_vol = run_cupy_capture(img, args.selem, args.maxit)
    else:
        states, cap_vol = capture(img, args.selem, args.maxit,
                                  _numba_er, _numba_di, lambda a: a)
    # sanity: captured spectrum must match the Numba spectrum
    same_cap = bool(np.array_equal(np.asarray(cap_vol, dtype=np.int64), vol_numba))
    print("  captured iterations=%d  matches Numba spectrum: %s"
          % (len(states), same_cap))

    # ---- outputs -----------------------------------------------------------
    report = {
        "N": args.N, "selem": args.selem, "maxit": args.maxit,
        "foreground_pixels": int(img.sum()),
        "numba_s": round(t_numba, 4),
        "cupy_s": (round(t_cupy, 4) if t_cupy is not None else None),
        "speedup": (round(t_numba / t_cupy, 3) if t_cupy else None),
        "n_iterations": int(len(vol_numba)),
        "spectra_identical": identical if HAVE_CUPY else None,
        "deleted_per_radius": [int(v) for v in vol_numba.tolist()],
    }

    if not args.no_video:
        vout = os.path.join(args.outdir, name + "_video.mp4")
        nframes = render_video(img, states, vol_numba, vout, name, args.N,
                               fps=args.fps)
        print("  video : %s  (%d frames)" % (vout, nframes))
        report["video"] = vout

    pout = os.path.join(args.outdir, name + "_spectrum.png")
    if HAVE_CUPY and vol_cupy is not None:
        plot_spectrum(vol_numba, vol_cupy, pout, name)
    else:
        plot_spectrum(vol_numba, vol_numba, pout, name)
    print("  plot  : %s" % pout)

    # initial 3-D still
    try:
        import pyvista as pv
        iout = os.path.join(args.outdir, name + "_initial.png")
        pl = pv.Plotter(off_screen=True, window_size=(512, 512))
        pl.add_mesh(_volume_to_mesh(img), color="steelblue")
        pl.camera.position = (args.N * 1.55, 0, args.N * 0.9)
        pl.camera.focal_point = (args.N / 2, args.N / 2, args.N / 2)
        pl.screenshot(iout)
        pl.close()
        print("  still : %s" % iout)
    except Exception as exc:
        print("  (initial still skipped: %s)" % exc)

    jout = os.path.join(args.outdir, name + "_result.json")
    with open(jout, "w") as f:
        json.dump(report, f, indent=2)
    print("  json  : %s" % jout)

    print("=" * 72)
    print("SUMMARY  N=%d selem=%s  Numba=%s  CuPy=%s  speedup=%s  identical=%s"
          % (args.N, args.selem,
             ("%.2f s" % t_numba),
             ("%.2f s" % t_cupy) if t_cupy else "n/a",
             ("%.1f x" % (t_numba / t_cupy)) if t_cupy else "n/a",
             identical if HAVE_CUPY else "n/a"))
    print("outputs in:", args.outdir)


if __name__ == "__main__":
    main()
