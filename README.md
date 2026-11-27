# pymiam

**Python Module for Image Analysis and Manipulation** — analysis of
porous-medium images: 2-D/3-D binary and grayscale volumes, with
morphological operators, filters, granulometry, local-orientation fields
and a unified image/vector read-write layer.

Heavy primitives are implemented as **Numba** kernels (CPU), with
optional **CuPy** GPU counterparts (`_cupy` variants) intended to
return the *same* result as their CPU counterpart.

![Local orientation field (rank 2, `length` mode) of FILLED-PM5S-Etat0 — vector field colored by direction](examples/FIELD-R2-FILLED-PM5S-Etat0-vectors.png)

*Local orientation field (`local_orientation_field`, rank 2, `length` mode): the smoothed eigenvector field rendered as a VTK vector field — see [`examples/local_orientations.ipynb`](examples/local_orientations.ipynb).*

## Features

- **Granulometry** (2-D/3-D), two definitions:
  - *sequential opening* — `granulometry_by_opening` (CPU) /
    `granulo_by_opening_cupy` (GPU);
  - *distance transform / local thickness* (inscribed balls) —
    `granulometry_dt_numba` (CPU) / `granulometry_dt_cupy` (GPU).
- **Morphological primitives** (`pymiam.ops`): erosion, dilation,
  opening, closing, morphological reconstruction (`infrec`/`suprec`),
  connected-component labeling, Gaussian filtering.
- **Filters** (`pymiam.filters`): anisotropic diffusion, contrast,
  sharpening, area opening, hole filling (incl. noisy holes),
  reconstruction-based `openrec`/`closerec`, gray-level min/max filters.
- **Local orientation fields** (`pymiam.local_orientations`):
  direction-based ray marching, orientation tensors, anisotropy maps.
- **Distance transforms** (`pymiam.analysis`): Euclidean, taxicab and
  chessboard metrics, Numba-accelerated.
- **Percolation analysis**: `extract_percolating_pixels` (+ GPU).
- **I/O** (`pymiam.io`): unified VTK / HDF5 / NumPy / raw-binary
  read-write (`read_image`, `write_image`, …).
- **Visualization** (`pymiam.vizu`, optional): interactive slice
  viewers and vector fields (PyVista / VTK).

## Installation

Requires Python >= 3.9.

```bash
pip install -e .
```

Core dependencies (`numpy`, `scipy`, `scikit-image`, `h5py`, `numba`)
are installed automatically. Optional extras:

```bash
pip install -e .[gpu]       # cupy  — GPU (_cupy) variants
pip install -e .[vizu]      # vtk, pyvista — visualization
```

Optional dependencies are imported lazily: a missing one only disables
the functions that need it (a `RuntimeWarning` is emitted on import),
never the whole package.

## Quickstart

```python
import numpy as np
import pymiam.analysis as A

# binary 3-D image (nonzero = solid phase)
img = ...

# granulometry by sequential opening (CPU, Numba kernels)
vol, prob = A.granulometry_by_opening(img, output="granulo.csv")

# granulometry by distance transform (CPU or GPU, same result)
vol, prob, local_thickness = A.granulometry_dt_numba(img, return_img=True)

# distance transform (euclidean / taxicab / chessboard)
dt = A.distance_transform_numba(img, metric="euclidean")
```

Spectrum convention: `vol[k]` is the volume of material **deleted at
radius `k + 1`** (diameter `2 * (k + 1)`); `prob` is the corresponding
probability (normalized by the total deleted volume, or by the initial
volume with `normalize=False`).

## Modules

| module | purpose |
|---|---|
| `pymiam.analysis` | granulometry (opening- and distance-transform based), distance transform, percolation, porosity |
| `pymiam.ops` | low-level morphological primitives (dilation, erosion, opening, closing, reconstruction, labeling, Gaussian) |
| `pymiam.filters` | higher-level filters built on `ops` (holes, regional extrema, sharpening, anisotropic diffusion, …) |
| `pymiam.local_orientations` | local orientation / anisotropy vector fields + CLI |
| `pymiam.io` | unified VTK / HDF5 / NumPy read-write, raw binary |
| `pymiam.vizu` | optional interactive visualisation (VTK / PyVista) |

The full function reference, parameter semantics and behavioural notes
are in [`docs/API.md`](docs/API.md).

## Tests and validation

- Unit tests (pytest): `tests/test_ops.py`, `tests/test_filters.py`,
  `tests/test_extract_percolating_cupy.py`.
- Cross-backend parity / comparison scripts (exit non-zero on
  mismatch):
  - `tests/compare_distance_transform.py` — Numba distance transforms vs
    `scipy.ndimage`;
  - `tests/compare_dt_numba_vs_cupy.py` — `granulometry_dt_numba` vs
    `granulometry_dt_cupy` (bit-exact on the reference images);
  - `tests/compare_dt_vs_opening.py` — the two granulometry definitions
    (DT vs sequential opening), with plots and videos;
  - `tests/benchmark_backends.py` — CPU vs GPU timings.

Run one, e.g. from the repository root:

```bash
python tests/compare_dt_numba_vs_cupy.py
```

GPU-based tests require `cupy` (NVIDIA GPU), `pip install -e .[gpu]`.

## Examples

Jupyter notebooks in [`exemples/`](exemples/):

- `granulometry.ipynb` — 2-D/3-D granulometry, both definitions,
  local-thickness maps and spectra;
- `anisotropic_diffusion.ipynb` — Perona–Malik style anisotropic
  diffusion;
- `local_orientations.ipynb` — local orientation / anisotropy fields.

A sample volume is provided in [`data/`](data/).

## License

GNU General Public License (v2 or any later version) — see the file
headers.

## Author

Jérôme Lux — <jerome.lux@univ-lr.fr>
