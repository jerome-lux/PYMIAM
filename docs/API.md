# `pymiam` — API reference

`pymiam` is a library for the analysis of porous-medium images (3-D
binary or grayscale volumes). It provides morphological operators,
filters, granulometry, local-orientation fields, and a unified
image/vector read-write layer.

This document is the **function reference**: signatures, parameters,
return values, and the few behavioural notes that are needed to use
and interpret the results. It is not a porting or debugging log.

## How the package is organised

| module | purpose |
|---|---|
| `pymiam.analysis` | granulometry (opening based and distance-transform based), distance transform, percolation, porosity |
| `pymiam.ops` | low-level morphological primitives (dilation, erosion, opening, closing, reconstruction, labeling, Gaussian) |
| `pymiam.filters` | higher-level filters built on `ops` (holes, regional extrema, sharpening, anisotropic diffusion, …) |
| `pymiam.local_orientations` | local orientation / anisotropy vector fields + CLI |
| `pymiam.io` | unified VTK / HDF5 / NumPy read-write, raw binary, run-metadata sidecar |
| `pymiam.vizu` | optional interactive visualisation (VTK / Mayavi / pyvista) |

### CPU vs GPU variants

Many functions come in a pair: a default **CPU** implementation
(Numba kernels, falling back to `scipy` where noted) and an explicit
**`_cupy`** GPU implementation. The GPU variants require the optional
`cupy` dependency (`pip install pymiam[gpu]`) and raise `ImportError`
if it is missing. Where they exist the CPU and GPU paths are intended
to return the **same result** (see [Behaviour notes](#behaviour-notes));
the GPU variant is a speed path, not a different algorithm. This holds
for `granulometry_dt_numba` / `granulometry_dt_cupy` as well, although
they implement a *different* definition (distance-transform / local
thickness) from the opening-based `granulometry_by_opening` /
`granulo_by_opening_cupy` pair (see below).

### Optional dependencies

The core (`io`, `ops`, `filters`, `analysis`) imports without `cupy`,
`vtk`, `mayavi`, `h5py` or `SimpleITK`. Optional backends are imported
inside the functions that use them, so a missing optional dependency
only disables the functions that need it (a `RuntimeWarning` is emitted
on import).

---

## `pymiam.analysis`

### `granulometry_by_opening`

```python
granulometry_by_opening(image, output=None, selem="ball", maxit=-1,
                        invert=False, normalize=True, border_value=1,
                        return_img=False) -> (vol, prob)
```

Granulometry of a 3-D binary image by **sequential opening**, on CPU
(Numba kernels of `pymiam.ops`). CPU counterpart of
`granulo_by_opening_cupy`: the exact same algorithm, with Numba
erosions/dilations instead of CuPy. Openings are applied sequentially:
the result of the opening at radius `i-1` is the input of the opening
at radius `i`, so each voxel is attributed to the first (smallest)
radius that removes it. The spectrum (deleted voxels per radius) is
therefore guaranteed non-negative and monotone.

- `image` — 3-D binary image (CPU array).
- `selem` — structuring element: `'ball'` (default), `'cube'`, `'oct'`.
- `maxit` — maximum number of iterations; `-1` (default) runs until the
  image is empty or `max(dims)//2`.
- `invert` — invert the phases first.
- `normalize` — if `True`, `prob` is normalised by the total deleted
  volume; otherwise by the initial volume.
- `return_img` — if `True`, also returns the last opened image.

Returns `(vol, prob)`: `vol` is the **deleted** volume per radius (not
cumulative remaining), `prob` the corresponding probability.

### `granulo_by_opening_cupy`

```python
granulo_by_opening_cupy(image, output=None, selem="ball", maxit=-1,
                        invert=False, normalize=True, border_value=1,
                        return_img=False) -> (vol, prob)
```

Granulometry by **sequential opening**, on GPU. Openings are applied
sequentially: the result of the opening at radius `i-1` is the input of
the opening at radius `i`, so each voxel is attributed to the first
(smallest) radius that removes it. The spectrum (deleted voxels per
radius) is therefore guaranteed non-negative and monotone, since each
step is an anti-extensive opening of the previous result.

- `image` — 3-D binary image (CPU array).
- `selem` — structuring element: `'ball'` (default), `'cube'`, `'oct'`.
- `maxit` — maximum number of iterations; `-1` (default) runs until the
  image is empty or `max(dims)//2`.
- `invert` — invert the phases first.
- `normalize` — if `True`, `prob` is normalised by the total deleted
  volume; otherwise by the initial volume.
- `return_img` — if `True`, also returns the last opened (GPU) image.

Returns `(vol, prob)`: `vol` is the **deleted** volume per radius (not
cumulative remaining), `prob` the corresponding probability.

> **This function does not give the same results as
> `granulometry_dt_cupy`.** It implements the classic *granulometry by
> opening* definition, whereas `granulometry_dt_cupy` uses the
> distance-transform (inscribed-balls / local-thickness) definition.
> For general sets the opening is a subset of the inscribed balls, and
> in the discrete (voxelised) case the lattice discretisation produces a
> systematic difference (a progressive "shoulder erosion") that is not
> present in the distance-transform approach. They coincide only for
> ideal shapes (spheres for the Euclidean ball, cubes for the chessboard
> structuring element, octahedra for the octahedron). Use
> `granulometry_dt_numba` / `granulometry_dt_cupy` when you want the
> size reference faithful to the continuous limit; use
> `granulo_by_opening_cupy` when you specifically want the
> sequential-opening spectrum.

### `granulometry_dt_numba`

```python
granulometry_dt_numba(image, output=None, maxit=-1, invert=False,
                      normalize=True, border_value=1, return_img=False)
    -> (vol, prob)
```

Granulometry of a 2-D or 3-D binary image by **distance transform**
(local thickness), on CPU (Numba kernels of `pymiam.analysis`). CPU
counterpart of `granulometry_dt_cupy`: the exact same algorithm, with the
Numba Euclidean distance transforms (`_edt_2d` / `_edt_3d`) and NumPy
boolean bookkeeping instead of CuPy. Intended to return the same result
as the GPU version (both work in float32). A voxel survives the opening
at radius `r` iff it lies in a disk (2-D) / sphere (3-D) of radius `>= r`
inscribed in the foreground; its local thickness is the largest such
radius. The spectrum is derived from the local-thickness map: a voxel
with local thickness `L` is deleted at radius `L + 1`, so `vol[k]` is
the number of voxels deleted at radius `k + 1`.

- `image` — 2-D or 3-D binary image (CPU array).
- `maxit` — maximum radius (number of iterations); `-1` (default) uses
  `floor(max(DT)) + 1`.
- `invert` — invert the phases first.
- `normalize` — if `True`, `prob` is normalised by the total deleted
  volume; otherwise by the initial volume.
- `border_value` — `1` (default) treats the image border as
  transparent (lenient, as in `scipy`'s EDT); `0` treats it as
  background (objects touching the border are eroded on that side too).
- `return_img` — if `True`, also returns the local-thickness map (CPU
  array).

Returns `(vol, prob)`: `vol` is the **deleted** volume per radius (not
cumulative remaining), `prob` the corresponding probability. Unlike the
two opening-based functions there is no `selem` parameter: the inscribed
shape is always the Euclidean disk/sphere.

### `granulometry_dt_cupy`

```python
granulometry_dt_cupy(image, output=None, maxit=-1, invert=False,
                     normalize=True, border_value=1, return_img=False)
    -> (vol, prob)
```

Granulometry of a 2-D or 3-D binary image by **distance transform**
(local thickness), on GPU (CuPy). GPU counterpart of
`granulometry_dt_numba`: the exact same algorithm, with CuPy
distance transforms instead of the Numba kernels. Intended to return
the same result as the CPU version (both work in float32). A voxel
survives the opening at radius `r` iff it lies in a disk (2-D) / sphere
(3-D) of radius `>= r` inscribed in the foreground; its local thickness
is the largest such radius. The spectrum is derived from the local-
thickness map: a voxel with local thickness `L` is deleted at radius
`L + 1`, so `vol[k]` is the number of voxels deleted at radius `k + 1`.

- `image` — 2-D or 3-D binary image (CPU or GPU array).
- `maxit` — maximum radius (number of iterations); `-1` (default) uses
  `floor(max(DT)) + 1`.
- `invert` — invert the phases first.
- `normalize` — if `True`, `prob` is normalised by the total deleted
  volume; otherwise by the initial volume.
- `border_value` — `1` (default) treats the image border as
  transparent (lenient, as in `scipy`'s EDT); `0` treats it as
  background (objects touching the border are eroded on that side too).
- `return_img` — if `True`, also returns the local-thickness map (GPU
  array).

Returns `(vol, prob)`: `vol` is the **deleted** volume per radius (not
cumulative remaining), `prob` the corresponding probability. Unlike the
two opening-based functions there is no `selem` parameter: the inscribed
shape is always the Euclidean disk/sphere. Raises `ImportError` if
`cupy` is not installed.

> **Performance note (vs the opening-based functions).** The cost is
> `O(r_max)` Euclidean distance transforms (each `O(N)`), whereas the
> opening-based functions do `O(r_max)` erosions/dilations with a
> structuring element of radius up to `r_max` (`O(N·r_max³)` in 3-D).
> In 3-D the distance-transform version is therefore much faster
> (measured ~47× on a 128³ image); in 2-D the overhead of many small
> distance transforms makes the opening-based version the faster one.

### `distance_transform_numba`

```python
distance_transform_numba(binary_image, metric="euclidean") -> np.ndarray
```

Numba distance transform, for the `euclidean`, `taxicab` and
`chessboard` metrics. Convention (as `scipy`): the distance of each
**foreground** (True/1) voxel to the nearest **background** (False/0)
voxel, and 0 on the background. The Euclidean metric (`_edt_2d` /
`_edt_3d` kernels) is the distance map used by
`granulometry_dt_numba` (the GPU version `granulometry_dt_cupy` uses
the equivalent CuPy transform).

### `extract_percolating_pixels`

```python
extract_percolating_pixels(im, face="x", connectivity="cityblock")
```

For a 3-D binary image where porosity = 0 and solid = 1, return the
image with non-percolating porosity closed (set to 1). A pore
percolates along `face` (`'x'`, `'y'` or `'z'`) when it is connected
(using `connectivity`: `'cityblock'` = 6- or `'chessboard'` = 26-
connectivity) to **both** opposite faces along that axis. The result
keeps the input convention: `False` (0) where the pore percolates,
`True` (1) elsewhere. Numba-accelerated via `pymiam.ops.label`.

#### `extract_percolating_pixels_cupy`

```python
extract_percolating_pixels_cupy(im, face="x", connectivity="cityblock")
```

GPU (CuPy) version of `extract_percolating_pixels`, with the same
signature, semantics and return convention. It runs the classical
two-pass `binary_fill_holes` method (the original implementation)
entirely on the GPU via `cupyx.scipy.ndimage`, so it is a drop-in for
GPU-resident pipelines (accepts a `cupy.ndarray`, returns a
`cupy.ndarray`, no host transfer). For binary inputs the result is
bit-identical to the CPU version.

> **Performance note:** the Numba CPU version (`extract_percolating_pixels`)
> is a single O(N) union-find pass and is the fastest option overall.
> The CuPy version is faster than the *original* scipy implementation, but
> its two `binary_fill_holes` (BFS) passes scale with pore count and path
> length, so it degrades relative to the Numba version at large volumes and
> high porosity. Prefer the Numba version for pure speed; use the CuPy
> version to keep a GPU pipeline on-device.

### `pREV`

```python
pREV(array, n=1, nstep=10)          # porosity in volumes of increasing sizes at n random locations
```

Porosity sampling helper (see source for the full parameter meaning).

---

## `pymiam.ops`

Low-level morphological primitives. The Numba kernels are used when
available; `dilation`/`erosion`/`gaussian_filter` fall back to
`scipy.ndimage` where noted.

### `dilation` / `erosion`

```python
dilation(input, footprint=None, mode="reflect", cval=0.0, output=None, origin=0)
erosion (input, footprint=None, mode="reflect", cval=0.0, output=None, origin=0)
```

Grey-level dilation (local maximum) and erosion (local minimum) over a
`footprint`. Binary or grayscale, 2-D and 3-D. Parameters mirror
`scipy.ndimage.grey_dilation` / `grey_erosion`
(`mode ∈ {reflect, constant, nearest, mirror, wrap}`, `cval`, `origin`).

### `opening` / `closing`

```python
opening(input, footprint=None, output=None, mode="reflect", cval=0.0)
closing(input, footprint=None, output=None, mode="reflect", cval=0.0)
```

Grey-level opening (`dilation(erosion(input))`) and closing
(`erosion(dilation(input))`). The parameter list and order mirror
`scipy.ndimage.grey_opening` / `grey_closing` exactly, so the calls are a
drop-in substitute; the result is **bit-identical** to the scipy version
(they are the same composition scipy performs internally). Binary or
grayscale, 2-D and 3-D, Numba-accelerated via `dilation`/`erosion`.

- `footprint=None` uses the all-ones `3×3[×3]` structuring element (the
  local default, matching `dilation`/`erosion` above).
- `output` is an optional array to receive the result (may be `input`
  itself for an in-place call, as in scipy).

### `gaussian_filter`

```python
gaussian_filter(input, sigma=1.0, mode="reflect", cval=0.0, truncate=4.0)
```

Separable Gaussian smoothing (Numba, single precision). Mirrors
`scipy.ndimage.gaussian_filter`: one pass per axis, `sigma` a scalar or
per-axis sequence, axes with `sigma <= 1e-15` skipped, result cast back
to the input dtype. The computation runs in `float32`, so the result
agrees with `scipy` to within a few ULPs of the output dtype rather
than being bit-identical (see [Behaviour notes](#behaviour-notes)).

### `infrec` / `suprec` (and `_cupy`)

```python
infrec(input, marker, connectivity="chessboard")          # dilation-based reconstruction
suprec(input, marker, connectivity="chessboard")          # erosion-based reconstruction
infrec_cupy(...) / suprec_cupy(...)                        # GPU variants
```

Morphological reconstruction. `infrec` iterates
`marker <- min(dilation(marker), input)` until convergence (well-posed
when `marker <= input`); `suprec` iterates
`marker <- max(erosion(marker), input)` (well-posed when
`marker >= input`). `connectivity` is `'chessboard'` (full
neighbourhood, default) or `'taxicab'` (face-adjacent).

### `label`

```python
label(input, structure=None) -> (labels, num_features)
```

Connected-component labeling of a binary image. Mirrors
`scipy.ndimage.label`: nonzero voxels are foreground, components are
assigned 1..N in C scan order. Returns an int32 `labels` array (0 in the
background) and `num_features`. `structure` defaults to the
face-adjacent (taxicab) structure.

---

## `pymiam.filters`

Higher-level filters built on `pymiam.ops`. Most have a `_cupy` GPU
variant (and, for the reconstruction-based ones, a `_numba` CPU
variant).

### Holes and small objects

| function | description |
|---|---|
| `area_opening(im, n=1, connectivity="chessboard")` (+ `_cupy`) | remove connected components containing fewer than `n` voxels |
| `fill_holes(im, connectivity="chessboard")` (+ `_cupy`) | remove isolated solid parts (value 1) not touching the borders |
| `fill_noisy_holes(im, size=1, d=3)` (+ `_cupy`) | remove noisy holes (`size` iterations of dilation/erosion) |

### Regional extrema

| function | description |
|---|---|
| `regmin(f, h=1, connectivity="chessboard")` (+ `_cupy`, `_numba`) | regional minima (h-dominos if `h > 1`); `regmin = (suprec(f, f+h) - f > 0)` |
| `regmax(f, h=1, connectivity="chessboard")` (+ `_cupy`, `_numba`) | regional maxima (h-domes if `h > 1`); `regmax = (f - infrec(f, f-h) > 0)` |

### Reconstruction opening / closing

| function | description |
|---|---|
| `openrec(im, se, connectivity="chessboard")` (+ `_cupy`) | opening by reconstruction (erosion-based) |
| `closerec(im, se, connectivity="chessboard")` (+ `_cupy`) | closing by reconstruction (dilation-based) |

### Intensity filters

| function | description |
|---|---|
| `normalize(array)` | rescale a real image to `[0, 1]` |
| `sharpen(im, alpha=1.0)` (+ `_cupy`) | unsharp masking; `alpha` is the strength (realistic 0.5–2.0) |
| `contrast(image, se=None)` (+ `_cupy`) | toggle-contrast filter (dilation/erosion based) |

### `anisotropic_diffusion`

```python
anisotropic_diffusion(img, dt=0.0625, it=10, conductance=2, mode="gradient",
                      option=1, voxelspacing=None, parallel=True)
```

Edge-preserving anisotropic diffusion (Perona–Malik style), 2-D and 3-D,
without `SimpleITK`. Both PDE modes (`"gradient"`, `"curvature"`) are
discretized with a Jacobi pass (each voxel update reads a frozen
snapshot), so the result does not depend on traversal order and
`parallel=True` is bit-identical to `parallel=False`.

- `dt` — time step; pick `dt <= 0.25` in 2-D and `dt <= 1/6` in 3-D
  (the default `0.0625` is safe everywhere).
- `it` — number of iterations.
- `conductance` — conduction coefficient `kappa`; low values preserve
  steep edges, large values reduce the influence of the gradient.
- `option` — `1` favours high-contrast edges, `2` favours wide regions
  (gradient mode only).
- The input is cast to `float64` for the computation; the output has
  the dtype of `img`; the input is never modified.

---

## `pymiam.local_orientations`

Local orientation / anisotropy fields, computed from the orientation
tensor of the local endpoint cloud of each voxel.

### `local_orientation_field`

```python
local_orientation_field(img, list_of_coords=None, rank=2, mode="length",
                        n_dir=2, smooth=False, smoothsize=1, parallel=True,
                        smooth_iter=1, dtype=np.float32) -> (x, y, z, scalars)
```

Main entry point. For each processed voxel it computes the orientation
tensor, writes the eigenvector of rank `rank` to `(x, y, z)`, and the
scalar of `mode` to `scalars`.

| parameter | meaning |
|---|---|
| `img` | 3-D array, background = 0, object > 0. Any integer/float dtype accepted (membership is `img > 0`). Never modified. |
| `list_of_coords` | voxels to process. `None` or `"auto"` → every `img > 0` voxel. Voxels not in the list stay 0 in all four outputs. |
| `rank` | 0 = smallest, 1 = intermediate, 2 = largest eigenvalue. Selects the eigenvector written to `x/y/z` **and** the axis both scalar modes are computed about. |
| `mode` | scalar written to `scalars`: `"length"` or `"average"` (below). |
| `n_dir` | angular sampling; each axis cut into `2n+1` points → `[(2n+1)³−(2n−1)³]/2` directions (`n=1` → 13, `n=2` → 49, `n=3` → 109). |
| `smooth` | smooth the direction field (below). |
| `smoothsize` | smoothing filter radius (`1` → 3×3×3). |
| `parallel` | `True` → Numba `prange`; `False` → serial. Both give the **same result bit-for-bit**. |
| `smooth_iter` | number of smoothing passes (≥ 1, ignored if `smooth=False`). |
| `dtype` | **storage** dtype of the four outputs (`float32` default or `float64`). Internal arithmetic stays `float64` in both cases. |

Returns four C-order arrays of shape `img.shape` and dtype `dtype`:
`x, y, z` (unit eigenvector of rank `rank`) and `scalars`.

**Scalar modes.** Both are geometric and are computed about the
`rank`-th eigenvector, so the vector and the scalar cannot diverge:

- `mode="length"` — mean half-distance along that eigenvector
  (`d = (l₊ + l₋)/2`), i.e. the local "thickness" in that direction.
- `mode="average"` — mean radius (Altendorf et al. 2009): half-chords
  projected on the plane perpendicular to the eigenvector, sorted,
  central window averaged.

**Smoothing (`smooth=True`).** A deterministic Jacobi smoothing of the
**direction field** (double-buffered, so traversal order does not
matter). It smooths the directions, not the tensor, and `scalars` is
recomputed on the smoothed direction. `smooth_iter` controls the number
of passes.

> The eigenvector **sign** is arbitrary — only the axis it spans is
> meaningful. Do not compare eigenvector fields by signed equality.

### `anisotropy_field` / `eigen_orientation_field`

```python
anisotropy_field(img, list_of_coords=None, n_dir=2, parallel=True, dtype=np.float32) -> out
# out = (λ_max − λ_mid) / (λ_max + λ_mid), dimensionless

eigen_orientation_field(img, list_of_coords=None, n_dir=2, parallel=True, dtype=np.float32)
# -> (eigenvalues (3, nx, ny, nz), eigenvectors (3, 3, nx, ny, nz))
```

Tensor-derived quantities, both single-pass with no smoothing (there is
no "smoothed tensor" in this pipeline). `eigenvalues` are sorted
increasing at every voxel; `eigenvectors[k, :, i, j, m]` is the unit
eigenvector of `eigenvalues[k, i, j, m]`. A voxel whose endpoint cloud is
empty (e.g. a single-voxel object) has all three eigenvalues 0, hence a
NaN anisotropy.

### Public helpers

| function | description |
|---|---|
| `directions_endpoints(n)` | the `n` unit directions (full hemisphere) used for the angular sampling |
| `angle_projection(i, n)` | projection of index `i` onto `[-1, 1]` for a cut into `2n+1` points |
| `orientation_tensor(data)` | orientation tensor `M = (1/N) Σ vᵢ⊗vᵢ` for `data` of shape `(N, 3)`, then diagonalization (eigenvalues increasing, eigenvectors in columns) |
| `compute_half_chords(coords, img, vectors, limit=0.0)` | half-chords for one voxel over a set of directions |
| `compute_segment_length(img, vector, coords, limit=0.0)` | the two half-chords along a single vector |

### CLI

```bash
python -m pymiam.local_orientations \
    --input FILE [--output FILE] [--rank 2] [--ndir 2] \
    [--mode length] [--smooth] [--smoothsize 1] \
    [--box i0 i1 j0 j1 k0 k1] [--nometa] [--view]
```

`--rank` 0/1/2 (minor / major / local-orientation axis), `--ndir`
direction count, `--mode length|average`, `--box` sub-volume (exclusive
bounds). `--nometa` skips the companion `.json` sidecar (see
`pymiam.io`), `--view` displays the result.

---

## `pymiam.io`

Unified image and vector-field read/write across VTK, HDF5 and NumPy,
plus a run-metadata sidecar for reproducibility.

### Core read / write

```python
read_image(path, dataset=None, dtype=None) -> ndarray
write_image(arr, path, dataset="data", dtype=None) -> None

read_scalar_field(path, dataset=None, dtype=None) -> ndarray
read_vector_field(path, dataset=None, dtype=None) -> (x, y, z)
write_vector_field(x, y, z, path, dataset="vectors", dtype=None) -> None
```

Dispatch by extension (`.vtk`, `.vti`, `.h5`/`.hdf5`, `.npy`); an
unknown extension raises `ValueError` listing the accepted ones.
`dataset` only applies to HDF5; `dataset=None` means "the file's only
dataset". `dtype=None` means "the file's dtype on read, the array's
dtype on write".

> **Ordering trap.** VTK stores x-fastest, NumPy stores z-fastest. The
> conversion is applied transparently by these functions, but a
> transposed volume is *plausible but wrong* — check orientation against
> a known reference when in doubt. A vector field in VTK is interleaved
> (row `p` is the vector of point `p`), not component-major.

### Raw binary

```python
read_raw(path, dtype, shape, endian="native") -> ndarray   # headerless binary; size must be exactly prod(shape)*itemsize
load_raw(filename, data_type, dims, byteswap=False)        # historical x-fastest (VTK/ITK) convention
```

### Orientation-field writer

```python
write_orientation_field(path, x, y, z, scalars, metadata=None,
                        vector_dataset="vectors", scalar_dataset="scalars",
                        dtype=None, suffixes=("-vectors", "-scalars")) -> dict
```

Writes the vector field and the scalar field (and an optional metadata
sidecar). Returns `{"vector": path, "scalar": path, "metadata":
path-or-None}`; in HDF5 `vector` and `scalar` name the same file, in
`.vtk`/`.vti`/`.npy` they are two files.

### Run-metadata sidecar (reproducibility)

A volume of local directions says nothing about the configuration that
produced it, yet the configuration changes the result. The sidecar
records it.

```python
build_run_metadata(parameters=None, input_path=None, input_array=None, input_box=None,
                   input_normalization="auto", pad_before_compute=0, pad_value=0,
                   input_dtype=np.uint8, created_utc=None, environment=None) -> dict
write_run_metadata(output_path, metadata) -> path
read_run_metadata(metadata_path)          -> dict     # accepts the .json path or an output path
verify_run_metadata(metadata_path, input_path=None, strict=False, output_paths=None) -> dict
metadata_path(output_path)                -> path     # <base>.json
rebuild_input(metadata, input_path=None)  -> ndarray  # the exact kernel image
```

The sidecar of an output is the **output path without extension** plus
`.json`. Replay recipe (reproduces the field exactly):

```python
from pymiam import io
from pymiam.local_orientations import local_orientation_field

meta = io.read_run_metadata("FIELD-R2-...-champ.json")
img  = io.rebuild_input(meta)
x, y, z, scalars = local_orientation_field(img=img, **meta["parameters"])
```

`input.file_sha256` hashes the **file bytes** on disk; `input.sha256`
hashes the **working array** after box → binarization → cast → border.
Both are kept: they catch different kinds of change.

### Legacy wrappers

`open_image`, `save_image`, `vtk_file_to_numpy`, `vtk_to_numpy`,
`vtk_vectors_to_numpy`, `load_hdf5`, `save_as_hdf5`, `numpy_to_vtk`,
`numpy_vector_field_to_vtk`, `load_raw`, `save_ma_as_hdf5`,
`load_ma_from_hdf5` are kept as thin wrappers over the API above.

---

## `pymiam.vizu` (optional)

Requires the visualisation backends (VTK  / pyvista). Not
imported if those are missing.

| function | description |
|---|---|
| `view_vector_field(x, y, z, scalar=None, representation="arrow", ...)` | display a vector field (`orientation_legend=True` adds a colour sphere) |
| `view_scalar_field(data, mode="plane", ...)` | display a scalar field |
| `view_file(vtkfile, mode="plane", ...)` | display a VTK file |
| `ImageSliceViewer3D(volume, ...)` | interactive slice viewer |
| `direction_to_rgb(directions)` | map unit directions to RGB (X→R, Y→V, Z→B) |

---

## Behaviour notes

A few facts that are needed to use and compare the functions correctly.

- **Opening-based vs distance-transform-based.**
  `granulometry_by_opening` (CPU) and `granulo_by_opening_cupy` (GPU)
  implement granulometry by **sequential opening** and agree with each
  other. `granulometry_dt_numba` (CPU) and `granulometry_dt_cupy` (GPU)
  implement granulometry by **inscribed balls / local thickness**
  (distance transform) and give **different** values — see the note on
  `granulo_by_opening_cupy` above. They coincide only for ideal shapes
  (spheres / cubes / octahedra).

- **CPU vs GPU parity.** Where a `_cupy` variant exists it is the same
  algorithm on GPU (a speed path, not a different method), and is
  intended to return the same result as its CPU counterpart: this holds
  for `granulometry_by_opening` / `granulo_by_opening_cupy`, for
  `granulometry_dt_numba` / `granulometry_dt_cupy` (verified
  bit-exact on test images by `tests/compare_dt_numba_vs_cupy.py`) and
  for `extract_percolating_pixels` /
  `extract_percolating_pixels_cupy`.

- **`float32` vs `float64`.** `gaussian_filter` and
  `local_orientation_field` compute in `float64` and store in the
  requested dtype (`float32` default). The result is therefore accurate
  to within a few ULPs of the output dtype, not bit-identical to a
  pure-double reference. This is a precision choice, not a divergence.

- **Eigenvector sign.** Eigenvector outputs (local-orientation fields)
  have arbitrary sign; only the axis is meaningful.

- **Determinism.** The parallel (`prange`) and serial paths of
  `anisotropic_diffusion` and `local_orientation_field` give the same
  result bit-for-bit; the smoothing is double-buffered so it does not
  depend on traversal order.
