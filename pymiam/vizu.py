# -*- coding: utf-8 -*-
#
#       untitled.py
#
#       Copyright 2011 jlux <jlux@tohubohus>
#
#       This program is free software; you can redistribute it and/or modify
#       it under the terms of the GNU General Public License as published by
#       the Free Software Foundation; either version 2 of the License, or
#       (at your option) any later version.
#
#       This program is distributed in the hope that it will be useful,
#       but WITHOUT ANY WARRANTY; without even the implied warranty of
#       MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#       GNU General Public License for more details.
#
#       You should have received a copy of the GNU General Public License
#       along with this program; if not, write to the Free Software
#       Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston,
#       MA 02110-1301, USA.


import numpy as np
import ipywidgets as ipyw
import matplotlib.pyplot as plt

# Local import
from .io import vtk_file_to_numpy

"""Collection of functions for visualizing, converting and
filtering VTK and ITK images, and numpy arrays.

The visualization back-end is PyVista (which wraps VTK).
PyVista is imported lazily inside each function so that the
rest of the package keeps working when it is not installed.
"""


# -- scalar-field visualization -------------------------------------------------


def view_scalar_field(data, mode="plane", low_t=1, high_t=None, colormap="gray", interactive=False):
    """Visualize a 2-D or 3-D scalar field with PyVista.

    Parameters
    ----------
    data : ndarray
        2-D ``(nx, ny)`` or 3-D ``(nx, ny, nz)`` array of scalar
        values.  Axis ordering follows the pymiam convention: axis 0 is
        *x*, axis 1 is *y*, axis 2 is *z* (see ``pymiam.io``).
    mode : str, optional
        Visualization mode:

        * ``'plane'`` -- orthogonal image-plane slices for 3-D data,
          or a plain surface for 2-D data.
        * ``'volume'`` -- semi-transparent volumetric rendering with a
          piecewise-linear opacity ramp.
        * ``'cube'`` -- cube-shaped glyphs placed at grid points whose
          scalar value lies above *low_t*.
        * ``'cube2'`` -- like ``'cube'`` but only surface voxels (those
          touching the background) are rendered, using a fast
          binary-erosion rather than a full distance transform.
        * ``'iso'`` -- isosurface at *high_t* (or the mid-range value
          when *high_t* is ``None``).
    low_t : float, optional
        Lower threshold for ``'cube'`` / ``'cube2'`` modes.
    high_t : float or None, optional
        Upper threshold for ``'cube'`` / ``'cube2'``, or iso-level for
        ``'iso'`` (defaults to ``data.max() / 2``).
    colormap : str, optional
        Matplotlib / PyVista colormap name.  Default ``'gray'``
        (equivalent to the historical Mayavi ``'black-white'``).
    interactive : bool, optional
        If ``True``, force an interactive window (``Plotter(notebook=False,
        off_screen=False)``).  Default ``False`` (uses PyVista's
        auto-detection; typically inline in notebooks, windowed otherwise).

    Notes
    -----
    Requires the optional dependency *pyvista* (provided by the ``vizu``
    extras).
    """
    import pyvista as pv

    data = np.asarray(data)
    ndim = data.ndim

    # pymiam stores arrays as (nx, ny, nz).  VTK ImageData expects
    # point data in x-fastest (Fortran) order, which matches
    # data.ravel(order='F') directly.
    if ndim == 3:
        nx, ny, nz = data.shape
        grid = pv.ImageData(dimensions=(nx, ny, nz))
        grid.point_data["scalars"] = data.ravel(order="F")
    elif ndim == 2:
        nx, ny = data.shape
        grid = pv.ImageData(dimensions=(nx, ny, 1))
        grid.point_data["scalars"] = data.ravel(order="F")
    else:
        raise ValueError("data must be 2-D or 3-D " "(got {} dimensions)".format(ndim))

    # Normalise the historical 'black-white' alias to a PyVista colormap.
    cmap = "gray" if colormap == "black-white" else colormap

    vmin, vmax = float(data.min()), float(data.max())

    if interactive:
        plotter = pv.Plotter(notebook=False, off_screen=False)
    else:
        plotter = pv.Plotter()
    plotter.add_bounding_box(color="black")

    if mode == "plane":
        if ndim == 3:
            for axis in ("x", "y", "z"):
                sl = grid.slice(normal=axis)
                plotter.add_mesh(sl, cmap=cmap, clim=(vmin, vmax))
        else:
            plotter.add_mesh(grid, cmap=cmap, clim=(vmin, vmax))

    elif mode == "volume":
        if ndim == 3:
            plotter.add_volume(grid, cmap=cmap, opacity="linear")
        else:
            plotter.add_mesh(grid, cmap=cmap, clim=(vmin, vmax))

    elif mode == "cube":
        # Manual filtering: threshold filter is broken in PyVista 0.49
        scalars_flat = data.ravel(order="F")
        mask = scalars_flat >= low_t
        if np.any(mask):
            pts = grid.points[mask]
            scalars_sel = scalars_flat[mask]
            pd = pv.PolyData(pts)
            pd.point_data["scalars"] = scalars_sel
            cubes = pd.glyph(geom=pv.Cube(), orient=False, scale=False, factor=0.9)
            plotter.add_mesh(cubes, cmap=cmap, clim=(vmin, vmax))
        else:
            print("Warning: no voxels above low_t; nothing to draw.")

    elif mode == "cube2":
        import scipy.ndimage as nd

        # Surface voxels only: foreground voxels that touch the
        # background.  Using binary_erosion is cheaper than a full
        # distance transform and avoids the border false-positives
        # that the old Mayavi path introduced by sealing borders.
        binary = data > 0
        interior = nd.binary_erosion(binary)
        surface = binary & ~interior
        # Manual filtering instead of broken threshold filter
        scalars_flat = data.ravel(order="F")
        surface_flat = surface.ravel(order="F")
        # Keep surface voxels that are also above low_t
        mask = surface_flat & (scalars_flat >= low_t)
        if np.any(mask):
            pts = grid.points[mask]
            scalars_sel = np.where(surface_flat[mask], scalars_flat[mask], 0)
            pd = pv.PolyData(pts)
            pd.point_data["scalars"] = scalars_sel
            cubes = pd.glyph(geom=pv.Cube(), orient=False, scale=False, factor=0.9)
            plotter.add_mesh(cubes, cmap=cmap, clim=(vmin, vmax))
        else:
            print("Warning: no surface voxels above low_t; nothing to draw.")

    elif mode == "iso":
        level = float(data.max()) / 2.0 if high_t is None else float(high_t)
        iso = grid.contour([level])
        plotter.add_mesh(iso, cmap=cmap, clim=(vmin, vmax))

    else:
        raise ValueError("unknown mode {!r} " "(expected: 'plane', 'volume', 'cube', 'cube2', 'iso')".format(mode))

    plotter.show()


# -- convenience wrappers ------------------------------------------------------


def view_file(vtkfile, mode="plane", low_t=1, high_t=None, colormap="gray"):
    """Load a VTK image file and pass its scalar data to *view_scalar_field*."""
    view_scalar_field(vtk_file_to_numpy(vtkfile).squeeze(), mode, low_t, high_t, colormap)


# -- vector-field visualization ------------------------------------------------


def direction_to_rgb(directions):
    """Map vector directions to antipodal-invariant RGB colours.

    This is the colour map used by the ``'direction'`` coloring mode of
    :func:`view_vector_field`.  Every direction is normalised and its
    components are taken in absolute value, so that antipodal vectors
    (``v`` and ``-v``) share the same colour.  The mapping is
    X -> red, Y -> green, Z -> blue.

    Parameters
    ----------
    directions : array_like
        A ``(..., 3)`` array of direction vectors (the last axis holds
        the vector components).  Zero-length vectors map to black.

    Returns
    -------
    np.ndarray
        RGB colours in ``[0, 1]`` with shape ``(..., 3)``.
    """
    directions = np.asarray(directions, dtype=np.float64)
    norms = np.linalg.norm(directions, axis=-1, keepdims=True)
    norms = np.where(norms == 0.0, 1e-10, norms)
    return np.abs(directions / norms)


def orientation_legend_sphere(theta_resolution=48, phi_resolution=48):
    """Build a unit sphere coloured by the ``'direction'`` colour map.

    Every vertex is coloured with :func:`direction_to_rgb` of its own
    (unit) position, so the sphere displays the full antipodal
    orientation colour mapping.  It is intended as a legend for a vector
    field rendered with ``coloring='direction'``.

    The colour array is named ``direction_rgb`` on purpose: a scalars
    name ending in ``_rgb``/``_rgba`` makes PyVista render the values as
    true per-vertex RGB instead of mapping them through a colour map.

    Parameters
    ----------
    theta_resolution, phi_resolution : int, optional
        Number of divisions of the sphere mesh (default ``48``).

    Returns
    -------
    pyvista.PolyData
        A unit sphere with a ``direction_rgb`` point-data array.
    """
    import pyvista as pv

    sphere = pv.Sphere(
        radius=1.0, theta_resolution=theta_resolution, phi_resolution=phi_resolution
    )
    sphere.point_data["direction_rgb"] = direction_to_rgb(sphere.points)
    return sphere


def _add_orientation_legend(plotter, bounds, screen_fraction=0.12):
    """Add a 3-D orientation legend sphere to the left of the data.

    The legend sphere (coloured by the ``'direction'`` colour map, see
    :func:`orientation_legend_sphere`) is added to the scene with
    ``add_mesh`` as a regular 3-D object: it shares the scene camera and
    the mouse interaction, and is positioned to the left of the data's
    bounding box.

    Its radius is computed from the current camera so that its diameter
    always occupies ``screen_fraction`` of the viewport height, and a
    render observer keeps it that size as the camera zooms -- i.e. the
    sphere has a constant on-screen size regardless of the zoom level.

    Parameters
    ----------
    plotter : pyvista.Plotter
        The plotter the legend is added to.
    bounds : tuple
        ``(xmin, xmax, ymin, ymax, zmin, zmax)`` bounds of the data.
    screen_fraction : float, optional
        Sphere diameter as a fraction of the viewport height (default
        ``0.12``, i.e. 12 %).  Keep in the 0.10-0.15 range.

    Returns
    -------
    pyvista.PolyData
        The legend sphere that was added to the scene.
    """
    import math

    sphere = orientation_legend_sphere(theta_resolution=48, phi_resolution=48)
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    extent = min(xmax - xmin, ymax - ymin, zmax - zmin)
    # Placed on the +x side, which appears on the left in the default
    # view (mirrors the historical legend that sat at +nx * 1.5).
    centre = np.array(
        [
            xmax + 0.5 * extent if extent > 0 else xmax,
            0.5 * (ymin + ymax),
            0.5 * (zmin + zmax),
        ]
    )

    # Keep the mesh a unit sphere at the origin; the actor transform
    # places it at ``centre`` and sets its radius, so resizing never
    # moves it about the wrong point.
    actor = plotter.add_mesh(sphere, scalars="direction_rgb", show_scalar_bar=False)
    actor.position = tuple(centre)

    def _resize(_obj=None, _event=None):
        camera = plotter.camera
        if camera.parallel_projection:
            radius = screen_fraction * camera.parallel_scale
        else:
            dist = float(np.linalg.norm(np.asarray(camera.position) - centre))
            half_fov = 0.5 * math.radians(camera.view_angle)
            radius = screen_fraction * dist * math.tan(half_fov)
        if not np.isfinite(radius) or radius <= 0:
            return
        actor.scale = (radius, radius, radius)

    plotter.render_window.AddObserver("EndEvent", _resize)
    _resize()  # apply an initial size before the first render
    return sphere


def view_vector_field(
    x,
    y,
    z,
    scalar=None,
    representation="arrow",
    coloring="auto",
    scale_factor=1.0,
    autoscale=False,
    decimation=1,
    overlay=None,
    overlay_mode="iso",
    overlay_level=None,
    colormap="viridis",
    orientation_legend=False,
    interactive=False,
):
    """Visualize a 3-D vector field with PyVista.

    Parameters
    ----------
    x, y, z : ndarray
        3-D arrays of vector components, each of shape ``(nx, ny, nz)``
        following the pymiam convention (axis 0 = *x*, axis 1 = *y*,
        axis 2 = *z*).
    scalar : ndarray or None, optional
        Optional scalar field, same shape as *x*.  When provided the
        vectors are multiplied point-wise by this field and the field
        is used for coloring (if *coloring* is ``'auto'`` or
        ``'scalar'``).
    representation : {'arrow', 'line'}, optional
        Glyph representation: oriented 3-D arrows (``'arrow'``) or
        simple line segments (``'line'``).  For ``'line'``, only
        non-zero vectors are drawn.
    coloring : {'auto', 'scalar', 'direction', 'magnitude'}, optional
        How to colour the glyphs:

        * ``'scalar'`` -- colour by the *scalar* field (requires
          *scalar* to be non-``None``).
        * ``'direction'`` -- colour by orientation using a **single
          hemisphere mapping**: vectors are projected onto the upper
          hemisphere and the azimuthal angle is mapped to a cyclic
          colour wheel (HSV).  Antipodal vectors share the same colour.
        * ``'magnitude'`` -- colour by vector magnitude.
        * ``'auto'`` -- equivalent to ``'scalar'`` when *scalar* is
          given, otherwise ``'direction'``.
    scale_factor : float, optional
        Overall scale applied to glyph size / line length.
    autoscale : bool, optional
        If True, automatically scale vectors so the mean magnitude
        corresponds to a length of 1 (before scale_factor is applied).
        Useful for line representation to make vectors visible regardless
        of scalar field magnitude. Default False.
    decimation : int, optional
        Subsampling factor for visualization. ``1`` means no decimation,
        ``2`` means keep every 2nd point in each dimension, etc.
        Reduces rendering time and memory usage. Default is ``1``.
    overlay : ndarray or None, optional
        Optional scalar field (same shape as *x*) rendered on top of the
        vector field to reveal underlying structure.
    overlay_mode : {'iso', 'volume'}, optional
        How to render the *overlay*:

        * ``'iso'`` -- isosurface at *overlay_level* (default:
          ``overlay.max() / 2``).
        * ``'volume'`` -- semi-transparent volumetric rendering.
    overlay_level : float or None, optional
        Contour level for ``overlay_mode='iso'``.  Defaults to the
        mid-range of the overlay data.
    colormap : str, optional
        Matplotlib / PyVista colormap for ``'scalar'`` and
        ``'magnitude'`` coloring modes (default ``'viridis'``).
    orientation_legend : bool, optional
        If ``True``, add a 3-D legend sphere to the left of the data.
        The sphere is coloured by the ``'direction'`` colour map
        (:func:`direction_to_rgb`), so it matches the colours used when
        ``coloring='direction'``.  It is a regular scene object added
        with ``add_mesh``, and its radius tracks the camera so that it
        keeps a constant on-screen size (about 12 % of the viewport
        height) as you zoom.  Default ``False``.
    interactive : bool, optional
        If ``True``, force an interactive window (``Plotter(notebook=False,
        off_screen=False)``).  Default ``False`` (uses PyVista's
        auto-detection; typically inline in notebooks, windowed otherwise).

    Notes
    -----
    Requires the optional dependency *pyvista* (provided by the ``vizu``
    extras).
    """
    import pyvista as pv

    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)

    if x.shape != y.shape or x.shape != z.shape:
        raise ValueError("x, y, z must have the same shape")
    if x.ndim != 3:
        raise ValueError("x, y, z must be 3-D arrays " "(got {} dimensions)".format(x.ndim))

    # Apply decimation if requested
    if decimation > 1:
        x = x[::decimation, ::decimation, ::decimation]
        y = y[::decimation, ::decimation, ::decimation]
        z = z[::decimation, ::decimation, ::decimation]
        if scalar is not None:
            scalar = scalar[::decimation, ::decimation, ::decimation]
        if overlay is not None:
            overlay = overlay[::decimation, ::decimation, ::decimation]

    nx, ny, nz = x.shape
    n_pts = nx * ny * nz

    # -- build the grid + vector array ----------------------------------
    grid = pv.ImageData(dimensions=(nx, ny, nz))
    vectors = np.stack(
        [
            x.ravel(order="F"),
            y.ravel(order="F"),
            z.ravel(order="F"),
        ],
        axis=1,
    ).astype(np.float64)

    # Scale vectors by the scalar field when provided.
    if scalar is not None:
        scalar_flat = np.asarray(scalar).ravel(order="F").astype(np.float64)
        if scalar_flat.shape != (n_pts,):
            raise ValueError("scalar must have the same shape as x, y, z")
        vectors = vectors * scalar_flat[:, np.newaxis]
        grid.point_data["scalars"] = scalar_flat

    grid.point_data["vectors"] = vectors

    # Pre-compute magnitudes (used for glyph scaling and 'magnitude'
    # coloring).
    mags = np.linalg.norm(vectors, axis=1)
    mags_safe = np.where(mags == 0, 1e-10, mags)

    # Autoscale vectors if requested (for line representation)
    if autoscale:
        mean_mag = np.mean(mags_safe[mags_safe > 1e-10])
        if mean_mag > 0:
            scale = 1.0 / mean_mag
            vectors *= scale
            grid.point_data["vectors"] = vectors
            # Recompute magnitudes after scaling
            mags = np.linalg.norm(vectors, axis=1)
            mags_safe = np.where(mags == 0, 1e-10, mags)

    grid.point_data["magnitudes"] = mags_safe

    # -- resolve coloring mode ------------------------------------------
    if coloring == "auto":
        coloring = "scalar" if scalar is not None else "direction"

    if coloring == "scalar":
        if scalar is None:
            raise ValueError("coloring='scalar' requires a non-None scalar field")
        color_array = "scalars"
        cmap = colormap
    elif coloring == "magnitude":
        color_array = "magnitudes"
        cmap = colormap
    elif coloring == "direction":
        # Antipodal-invariant |d| colour map (see direction_to_rgb).
        grid.point_data["direction_rgb"] = direction_to_rgb(vectors)
        color_array = "direction_rgb"
        cmap = None
    else:
        raise ValueError(
            "unknown coloring {!r} " "(expected: 'auto', 'scalar', 'direction', 'magnitude')".format(coloring)
        )

    # -- plotter ----------------------------------------------------------
    if interactive:
        plotter = pv.Plotter(notebook=False, off_screen=False)
    else:
        plotter = pv.Plotter()
    plotter.add_bounding_box(color="black")

    # -- glyphs / lines -------------------------------------------------
    if representation == "arrow":
        glyph = grid.glyph(orient="vectors", scale="magnitudes", factor=scale_factor, geom=pv.Arrow())
        # Hide colorbar for direction coloring (cyclic, no meaningful scale)
        show_bar = coloring != "direction"
        plotter.add_mesh(glyph, scalars=color_array, cmap=cmap, show_scalar_bar=show_bar)

        # Add legend sphere for direction coloring
        # if coloring == 'direction':
        #     # Create a small sphere to show color mapping
        #     sphere = pv.Sphere(radius=1.0, theta_resolution=30, phi_resolution=30)
        #     points = sphere.points
        #     directions = points / np.linalg.norm(points, axis=1)[:, np.newaxis]
        #     dirs = directions.copy()
        #     dirs[dirs[:, 2] < 0] *= -1
        #     azimuth = np.arctan2(dirs[:, 1], dirs[:, 0])
        #     sphere_direction = (azimuth + np.pi) / (2 * np.pi)
        #     sphere.point_data['direction'] = sphere_direction

        #     # Position sphere to the right of the data
        #     sphere.translate((nx * 1.5, 0, 0), inplace=True)
        #     plotter.add_mesh(sphere, scalars='direction', cmap='hsv', show_scalar_bar=False)

    elif representation == "line":
        # Use glyph with Line geometry for consistency with arrow mode
        # Only draw non-zero vectors to avoid degenerate line segments.
        mags = np.linalg.norm(vectors, axis=1)
        nz = mags > 1e-10
        if np.any(nz):
            # Create a filtered grid with only non-zero vectors
            # Workaround for PyVista extract_points bug with ImageData
            points = grid.points[nz]
            grid_filtered = pv.PolyData(points)
            # Copy point data from original grid to filtered grid
            for key in grid.point_data.keys():
                if key != "vectors":
                    grid_filtered.point_data[key] = grid.point_data[key][nz]
            # Copy vectors (already scaled by scalar if provided, and autoscaled if requested)
            grid_filtered.point_data["vectors"] = grid.point_data["vectors"][nz]
            # Use magnitudes for scaling to preserve vector length information
            grid_filtered.point_data["magnitudes"] = grid.point_data["magnitudes"][nz]

            glyph = grid_filtered.glyph(orient="vectors", scale="magnitudes", factor=scale_factor, geom=pv.Line())
            # Hide colorbar for direction coloring (cyclic, no meaningful scale)
            show_bar = coloring != "direction"
            plotter.add_mesh(
                glyph,
                scalars=color_array,
                cmap=cmap,
                render_lines_as_tubes=True,
                line_width=2,
                show_scalar_bar=show_bar,
            )

        else:
            print("Warning: all vectors have zero magnitude; nothing to draw.")

    else:
        raise ValueError("unknown representation {!r} " "(expected: 'arrow' or 'line')".format(representation))

    # -- optional scalar overlay ---------------------------------------
    if overlay is not None:
        ov = np.asarray(overlay)
        if ov.shape != x.shape:
            raise ValueError("overlay must have the same shape as x, y, z")
        og = pv.ImageData(dimensions=ov.shape)
        og.point_data["scalars"] = ov.ravel(order="F")

        if overlay_mode == "iso":
            level = float(ov.max()) / 2.0 if overlay_level is None else float(overlay_level)
            iso = og.contour([level])
            plotter.add_mesh(iso, color="white", opacity=0.5, style="wireframe")
        elif overlay_mode == "volume":
            plotter.add_volume(og, cmap="viridis", opacity=[0.0, 0.1, 0.3, 0.5])
        else:
            raise ValueError("unknown overlay_mode {!r} " "(expected: 'iso' or 'volume')".format(overlay_mode))

    # -- optional orientation legend (sphere to the left of the data) --
    if orientation_legend:
        _add_orientation_legend(plotter, grid.bounds)

    plotter.show()


# -- combined scalar + vector visualization ----------------------------------


def view_field(
    data,
    x,
    y,
    z,
    mode="iso",
    scalar=None,
    representation="arrow",
    coloring="auto",
    scale_factor=1.0,
    autoscale=False,
    decimation=1,
    low_t=1,
    high_t=None,
    colormap="gray",
    vector_colormap="viridis",
    interactive=False,
):
    """Overlay a 3-D vector field onto a 3-D scalar field.

    Combines the rendering of *view_scalar_field* and
    *view_vector_field* into a single PyVista scene: the scalar field
    is rendered first (background) and the vector field is drawn on
    top (foreground).

    Parameters
    ----------
    data : ndarray
        3-D ``(nx, ny, nz)`` scalar field defining the object
        structure (same convention as *x*, *y*, *z*).
    x, y, z : ndarray
        3-D vector-component arrays (see *view_vector_field*).
    mode : str, optional
        Scalar rendering mode -- same options as
        *view_scalar_field* (``'plane'``, ``'volume'``, ``'cube'``,
        ``'cube2'``, ``'iso'``).  Default ``'iso'`` which draws an
        isosurface that is transparent enough to show vectors behind it.
    scalar : ndarray or None, optional
        Optional per-point scale for the vectors (same semantics as
        *view_vector_field*).
    representation : {'arrow', 'line'}, optional
        Vector representation (see *view_vector_field*).  For
        ``'line'``, only non-zero vectors are drawn.
    coloring : {'auto', 'scalar', 'direction', 'magnitude'}, optional
        Vector colouring mode (see *view_vector_field*).
    scale_factor : float, optional
        Glyph / line scale.
    autoscale : bool, optional
        If True, automatically scale vectors so the mean magnitude
        corresponds to a length of 1 (before scale_factor is applied).
        Useful for line representation. Default False.
    decimation : int, optional
        Subsampling factor for visualization. ``1`` means no decimation,
        ``2`` means keep every 2nd point in each dimension, etc.
        Reduces rendering time and memory usage. Default is ``1``.
    low_t, high_t : float or None, optional
        Threshold / iso-level for the scalar field (see
        *view_scalar_field*).
    colormap : str, optional
        Colormap for the scalar field (default ``'gray'``).
    vector_colormap : str, optional
        Colormap for ``'scalar'`` / ``'magnitude'`` vector colouring
        (default ``'viridis'``).  Ignored for ``'direction'`` colouring,
        which uses ``'hsv'``.
    interactive : bool, optional
        If ``True``, force an interactive window (``Plotter(notebook=False,
        off_screen=False)``).  Default ``False`` (uses PyVista's
        auto-detection; typically inline in notebooks, windowed otherwise).

    Notes
    -----
    Requires the optional dependency *pyvista* (provided by the ``vizu``
    extras).
    """
    import pyvista as pv

    data = np.asarray(data)
    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)

    if x.shape != y.shape or x.shape != z.shape:
        raise ValueError("x, y, z must have the same shape")
    if x.shape != data.shape:
        raise ValueError("data must have the same shape as x, y, z")
    if x.ndim != 3:
        raise ValueError("data and x, y, z must be 3-D arrays " "(got {} dimensions)".format(x.ndim))

    # Apply decimation if requested
    if decimation > 1:
        data = data[::decimation, ::decimation, ::decimation]
        x = x[::decimation, ::decimation, ::decimation]
        y = y[::decimation, ::decimation, ::decimation]
        z = z[::decimation, ::decimation, ::decimation]
        if scalar is not None:
            scalar = scalar[::decimation, ::decimation, ::decimation]

    nx, ny, nz = x.shape
    n_pts = nx * ny * nz

    # -- shared grid -----------------------------------------------------
    grid = pv.ImageData(dimensions=(nx, ny, nz))
    grid.point_data["scalars"] = data.ravel(order="F")

    # -- vector data -----------------------------------------------------
    vectors = np.stack(
        [
            x.ravel(order="F"),
            y.ravel(order="F"),
            z.ravel(order="F"),
        ],
        axis=1,
    ).astype(np.float64)

    if scalar is not None:
        scalar_flat = np.asarray(scalar).ravel(order="F").astype(np.float64)
        if scalar_flat.shape != (n_pts,):
            raise ValueError("scalar must have the same shape as x, y, z")
        vectors = vectors * scalar_flat[:, np.newaxis]
        grid.point_data["vec_scalars"] = scalar_flat

    grid.point_data["vectors"] = vectors

    mags = np.linalg.norm(vectors, axis=1)
    mags_safe = np.where(mags == 0, 1e-10, mags)

    # Autoscale vectors if requested (for line representation)
    if autoscale:
        mean_mag = np.mean(mags_safe[mags_safe > 1e-10])
        if mean_mag > 0:
            scale = 1.0 / mean_mag
            vectors *= scale
            grid.point_data["vectors"] = vectors
            # Recompute magnitudes after scaling
            mags = np.linalg.norm(vectors, axis=1)
            mags_safe = np.where(mags == 0, 1e-10, mags)

    grid.point_data["magnitudes"] = mags_safe

    # -- resolve vector coloring ----------------------------------------
    if coloring == "auto":
        coloring = "scalar" if scalar is not None else "direction"

    if coloring == "scalar":
        if scalar is None:
            raise ValueError("coloring='scalar' requires a non-None scalar field")
        color_array = "vec_scalars"
        v_cmap = vector_colormap
    elif coloring == "magnitude":
        color_array = "magnitudes"
        v_cmap = vector_colormap
    elif coloring == "direction":
        dirs = vectors / mags_safe[:, np.newaxis]
        dirs[dirs[:, 2] < 0] *= -1
        # Map normalized directions to RGB for continuous color space
        # (dirs + 1) / 2 maps [-1, 1] to [0, 1]
        rgb = (dirs + 1) / 2
        grid.point_data["direction_rgb"] = rgb
        color_array = "direction_rgb"
        v_cmap = None  # Use RGB directly, no colormap
    else:
        raise ValueError(
            "unknown coloring {!r} " "(expected: 'auto', 'scalar', 'direction', 'magnitude')".format(coloring)
        )

    # -- colormap alias --------------------------------------------------
    cmap = "gray" if colormap == "black-white" else colormap
    vmin, vmax = float(data.min()), float(data.max())

    # -- plotter ----------------------------------------------------------
    if interactive:
        plotter = pv.Plotter(notebook=False, off_screen=False)
    else:
        plotter = pv.Plotter()
    plotter.add_bounding_box(color="black")

    # -- scalar background (same logic as view_scalar_field) -------------
    if mode == "plane":
        for axis in ("x", "y", "z"):
            sl = grid.slice(normal=axis)
            plotter.add_mesh(sl, cmap=cmap, clim=(vmin, vmax), opacity=0.6)

    elif mode == "volume":
        plotter.add_volume(grid, cmap=cmap, opacity=[0.0, 0.1, 0.3, 0.5])

    elif mode == "cube":
        # Manual filtering: threshold filter is broken in PyVista 0.49
        scalars_flat = data.ravel(order="F")
        mask = scalars_flat >= low_t
        if np.any(mask):
            pts = grid.points[mask]
            scalars_sel = scalars_flat[mask]
            pd = pv.PolyData(pts)
            pd.point_data["scalars"] = scalars_sel
            cubes = pd.glyph(geom=pv.Cube(), orient=False, scale=False, factor=0.9)
            plotter.add_mesh(cubes, cmap=cmap, clim=(vmin, vmax), opacity=0.5)
        else:
            print("Warning: no voxels above low_t; nothing to draw.")

    elif mode == "cube2":
        import scipy.ndimage as nd

        binary = data > 0
        interior = nd.binary_erosion(binary)
        surface = binary & ~interior
        # Manual filtering instead of broken threshold filter
        scalars_flat = data.ravel(order="F")
        surface_flat = surface.ravel(order="F")
        mask = surface_flat & (scalars_flat >= low_t)
        if np.any(mask):
            pts = grid.points[mask]
            scalars_sel = np.where(surface_flat[mask], scalars_flat[mask], 0)
            pd = pv.PolyData(pts)
            pd.point_data["scalars"] = scalars_sel
            cubes = pd.glyph(geom=pv.Cube(), orient=False, scale=False, factor=0.9)
            plotter.add_mesh(cubes, cmap=cmap, clim=(vmin, vmax), opacity=0.5)
        else:
            print("Warning: no surface voxels above low_t; nothing to draw.")

    elif mode == "iso":
        level = float(data.max()) / 2.0 if high_t is None else float(high_t)
        iso = grid.contour([level])
        plotter.add_mesh(iso, cmap=cmap, clim=(vmin, vmax), opacity=0.4)

    else:
        raise ValueError("unknown mode {!r} " "(expected: 'plane', 'volume', 'cube', 'cube2', 'iso')".format(mode))

    # -- vector foreground (same logic as view_vector_field) -----------
    if representation == "arrow":
        glyph = grid.glyph(orient="vectors", scale="magnitudes", factor=scale_factor, geom=pv.Arrow())
        # Hide colorbar for direction coloring (cyclic, no meaningful scale)
        show_bar = coloring != "direction"
        plotter.add_mesh(glyph, scalars=color_array, cmap=v_cmap, show_scalar_bar=show_bar)

        # Add legend sphere for direction coloring
        if coloring == "direction":
            # Create a small sphere to show color mapping
            sphere = pv.Sphere(radius=1.0, theta_resolution=30, phi_resolution=30)
            points = sphere.points
            directions = points / np.linalg.norm(points, axis=1)[:, np.newaxis]
            dirs = directions.copy()
            dirs[dirs[:, 2] < 0] *= -1
            # Map to RGB for continuous color
            rgb = (dirs + 1) / 2
            sphere.point_data["direction_rgb"] = rgb

            # Position sphere to the right of the data
            sphere.translate((nx * 1.5, 0, 0), inplace=True)
            plotter.add_mesh(sphere, scalars="direction_rgb", show_scalar_bar=False)

    elif representation == "line":
        # Use glyph with Line geometry for consistency with arrow mode
        # Only draw non-zero vectors to avoid degenerate line segments.
        mags = np.linalg.norm(vectors, axis=1)
        nz = mags > 1e-10
        if np.any(nz):
            # Create a filtered grid with only non-zero vectors
            # Workaround for PyVista extract_points bug with ImageData
            points = grid.points[nz]
            grid_filtered = pv.PolyData(points)
            # Copy point data from original grid to filtered grid
            for key in grid.point_data.keys():
                if key != "vectors":
                    grid_filtered.point_data[key] = grid.point_data[key][nz]
            # Copy vectors (already scaled by scalar if provided, and autoscaled if requested)
            grid_filtered.point_data["vectors"] = grid.point_data["vectors"][nz]
            # Use magnitudes for scaling to preserve vector length information
            grid_filtered.point_data["magnitudes"] = grid.point_data["magnitudes"][nz]

            glyph = grid_filtered.glyph(orient="vectors", scale="magnitudes", factor=scale_factor, geom=pv.Line())
            # Hide colorbar for direction coloring (cyclic, no meaningful scale)
            show_bar = coloring != "direction"
            plotter.add_mesh(
                glyph,
                scalars=color_array,
                cmap=v_cmap,
                render_lines_as_tubes=True,
                line_width=2,
                show_scalar_bar=show_bar,
            )

            # Add legend sphere for direction coloring
            if coloring == "direction":
                # Create a small sphere to show color mapping
                sphere = pv.Sphere(radius=1.0, theta_resolution=30, phi_resolution=30)
                points = sphere.points
                directions = points / np.linalg.norm(points, axis=1)[:, np.newaxis]
                dirs = directions.copy()
                dirs[dirs[:, 2] < 0] *= -1
                azimuth = np.arctan2(dirs[:, 1], dirs[:, 0])
                sphere_direction = (azimuth + np.pi) / (2 * np.pi)
                sphere.point_data["direction"] = sphere_direction

                # Position sphere to the right of the data
                sphere.translate((nx * 1.5, 0, 0), inplace=True)
                plotter.add_mesh(sphere, scalars="direction", cmap="hsv", show_scalar_bar=False)
        else:
            print("Warning: all vectors have zero magnitude; nothing to draw.")

    else:
        raise ValueError("unknown representation {!r} " "(expected: 'arrow' or 'line')".format(representation))

    plotter.show()


class ImageSliceViewer3D:
    """
    ImageSliceViewer3D is for viewing volumetric image slices in jupyter or
    ipython notebooks.

    User can interactively change the slice plane selection for the image and
    the slice plane being viewed.

    Argumentss:
    Volume = 3D input image
    figsize = default(8,8), to set the size of the figure
    cmap = default('plasma'), string for the matplotlib colormap. You can find
    more matplotlib colormaps on the following link:
    https://matplotlib.org/users/colormaps.html

    """

    def __init__(self, volume, figsize=(8, 8), cmap="plasma", vmin=None, vmax=None):
        self.volume = volume
        self.figsize = figsize
        self.cmap = cmap
        self.v = [np.min(volume), np.max(volume)]
        if vmin is not None:
            self.v[0] = vmin
        if vmax is not None:
            self.v[1] = vmax

        # Call to select slice plane
        ipyw.interact(
            self.view_selection,
            view=ipyw.RadioButtons(
                options=["x-y", "y-z", "z-x"],
                value="x-y",
                description="Slice plane selection:",
                disabled=False,
                style={"description_width": "initial"},
            ),
        )

    def view_selection(self, view):
        # Transpose the volume to orient according to the slice plane selection
        orient = {"y-z": [1, 2, 0], "z-x": [2, 0, 1], "x-y": [0, 1, 2]}
        self.vol = np.transpose(self.volume, orient[view])
        maxZ = self.vol.shape[2] - 1

        # Call to view a slice within the selected slice plane
        ipyw.interact(
            self.plot_slice,
            z=ipyw.IntSlider(min=0, max=maxZ, step=1, continuous_update=False, description="Image Slice:"),
        )

    def plot_slice(self, z):
        # Plot slice for the given plane and slice
        self.fig = plt.figure(figsize=self.figsize)
        plt.imshow(self.vol[:, :, z], cmap=plt.get_cmap(self.cmap), vmin=self.v[0], vmax=self.v[1])
