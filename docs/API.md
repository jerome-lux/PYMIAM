# `pymiam.local_orientations` — API

Frozen contract of the numba port. The test suite codes
against it. Any change to this document is an API change and
must be explicitly validated.

The module is the port of `pymiam/TODOconvert_from27_to_3/`
(Python 2 + `weave`, dead: last release 0.53.11, no
py3.12+/Windows support). The executable oracle on this
machine is `tests/data/*.vtk` + `tests/data/SHA256SUMS.txt`
(the only surviving copy of the numerical truth produced by
the real weave on a 100³ image).

---

## 1. Import

```python
from pymiam import local_orientations
from pymiam.local_orientations import local_orientation_field
```

The module imports without `cupy`, `vtk`, `mayavi`, `h5py`
or `SimpleITK`. No optional dependency is imported at module
level (verified: `python -c "import sys; from pymiam import
local_orientations; print([m for m in ('vtk','h5py','cupy',
'mayavi') if m in sys.modules])"` prints `[]`).

---

## 2. `local_orientation_field` — main API (frozen)

```python
def local_orientation_field(
    img,                        # ndarray uint8 3-D. background=0, object>0
    list_of_coords=None,        # iterable of (i,j,k), or "auto". None/"auto" -> voxels where img>0
    rank=2,                     # 0=smallest eigenvalue, 1=intermediate, 2=LARGEST
    mode="length",              # 'length'|'average'
    n_dir=2,
    smooth=False,
    smoothsize=1,
    parallel=True,
    smooth_iter=1,              # passes of the vector-field smoothing
    dtype=np.float32,           # STORAGE dtype; float64 arithmetic
)  # -> (x, y, z, scalars)
```

### Parameters

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `img` | `ndarray` 3D | — | background = 0, object > 0. `uint8` expected but any integer/float dtype is accepted (object membership is `img > 0`). Must be C-contiguous **on output**; the input is made C-contiguous if needed. |
| `list_of_coords` | `iterable` of `(i, j, k)`, `None` or `"auto"` | `None` | Voxels to process. `None` **and** the string `"auto"` -> every `img > 0` voxel. Accepts an `ndarray`, a list of tuples, a list of lists, a generator. Any other string raises `ValueError`. **Voxels absent from the list stay 0 in all four output arrays.** |
| `rank` | `int` in {0,1,2} | `2` | Rank of the **eigenvector** written to `x/y/z` — and the only "which axis" control, for both modes. `ValueError` otherwise. |
| `mode` | `str` | `"length"` | Quantity written to `scalars`. See §3. |
| `n_dir` | `int` | `2` | Each axis cut into `2n+1` points, i.e. `[(2n+1)³ − (2n−1)³]/2` directions: `n=1` -> 13, `n=2` -> 49, `n=3` -> 109. |
| `smooth` | `bool` | `False` | Smooth the vector field (see §4). |
| `smoothsize` | `int` | `1` | Radius of the smoothing filter. `1` -> 3×3×3. |
| `parallel` | `bool` | `True` | `True` -> `prange` (shared memory, no processes). `False` -> serial loop. Both give the **same result bit for bit**, smoothing included (measured, §4.3). |
| `smooth_iter` | `int` ≥ 1 | `1` | Number of vector-field smoothing passes. Ignored if `smooth=False`. §4. |
| `dtype` | `np.float32` \| `np.float64` | `np.float32` | **Storage dtype** of the four output arrays and of the double buffer. Internal arithmetic stays float64 in both cases. §8. |

### Returns

Four **C-order** `ndarray`, of shape `img.shape`, allocated
and initialized to `0`, of dtype `dtype`:

- `x`, `y`, `z`: components of the rank-`rank` eigenvector.
  The vector is **unit** (`|v| = 1` to 1 ulp) everywhere the
  voxel was processed, in `float32` as in `float64`.
- `scalars`: the scalar of `mode`.

`img` is never modified.

### Raises

- `ValueError`: `rank` not in {0,1,2}, unknown `mode`,
  `img.ndim != 3`, `dtype` neither `np.float32` nor
  `np.float64`, or `smooth=True` with `smooth_iter < 1`.
- `TypeError`: unexpected keyword argument (the accepted
  parameter list is named in the message).

---

## 3. Scalars — two geometric modes here, two tensor-derived functions besides

| function | quantity | `rank` respected? |
|---|---|---|
| `local_orientation_field(..., mode="length")` | mean half-distance along **`u_rank`**: march on `u_rank`, `d = (l₊ + l₋)/2` | **yes** |
| `local_orientation_field(..., mode="average")` | Altendorf et al. (2009) mean radius: half-chords **projected on the plane perpendicular to `u_rank`**, sorted, central window averaged | **yes** |
| `anisotropy_field(...)` | `(λ₂ − λ₁)/(λ₂ + λ₁)`, dimensionless | n/a (tensor quantity) |
| `eigen_orientation_field(...)` | the three eigenvalues (sorted increasing) and the three eigenvectors of the orientation tensor | n/a (tensor quantity) |

`u_rank` is the **eigenvector** of rank `rank` — the one
written to `x/y/z`. `scalars` and the vector field therefore
cannot diverge.

### 3.1 What was removed, and the error raised instead

| value | error |
|---|---|
| `mode="eigenval"`, `"anisotropy"` | `ValueError` — use `eigen_orientation_field` / `anisotropy_field` (single pass, no smoothing, see §3.2) |
| `mode="min"`, `"max"` | `ValueError` — these were `rank` in disguise: `rank=0, mode="length"` / `rank=1, mode="length"` |
| `mode="maxlength"`, `"minlength"` | `ValueError` — the longest/shortest **side** of the chord is a segment length, not an axis |
| `smooth_radius_mode=…` | `TypeError` — the parameter no longer exists |

None of these is silent: each raises before any computation,
with the replacement named in the message.

### 3.2 The tensor-derived functions

```python
def anisotropy_field(img, list_of_coords=None, n_dir=2,
                     parallel=True, dtype=np.float32) -> out
# out: (nx, ny, nz), (lambda_max - lambda_mid) / (lambda_max + lambda_mid)

def eigen_orientation_field(img, list_of_coords=None, n_dir=2,
                            parallel=True, dtype=np.float32)
# -> (eigenvalues (3, nx, ny, nz), eigenvectors (3, 3, nx, ny, nz))
# eigenvalues sorted increasing at every voxel;
# eigenvectors[k, :, i, j, m] is the unit eigenvector of eigenvalues[k, i, j, m]
```

Both are **single passes** with no smoothing, like every
quantity that is a function of the tensor itself: there is no
"smoothed tensor" in this pipeline, so smoothing them would
require a quantity that does not exist. A voxel whose
endpoint cloud is empty (e.g. a single-voxel object) has all
three eigenvalues equal to 0, hence a NaN in the anisotropy.

The sign of an eigenvector is arbitrary: only the axis it
spans is meaningful.

---

## 4. Smoothing (`smooth=True`) — Jacobi with a double buffer

### 4.1 What the py2 did, and why it was unusable

The py2 `local_smooth` did **a single Gauss-Seidel pass**:
for each voxel it read `x/y/z` at its neighbours **while**
rewriting `x[ci,cj,ck]`. The result therefore depended on
which thread touched which voxel first. In py2 the order came
from a `multiprocessing.Pool.map` over unordered chunks, so
even the py2 was not reproducible.

### 4.2 The method: two stages, separated by an implicit barrier

The single pass is split into two `prange` loops, the end of
the first serving as the barrier between them.

**Stage 1 — smoothed vector field** (`_smooth_field_impl`).
For each voxel, reads **only** the neighbourhood in a frozen
snapshot `x0/y0/z0`, accumulates the **opposite** vectors
when their dot product with the running mean is negative (the
py2 rule, kept as-is), normalizes, and writes to `x1/y1/z1`.
Read and write never overlap: the traversal order **cannot**
influence the result, by construction, without serializing
anything.

**Stage 2 — scalar** (`_smooth_scalar_impl`). For each voxel,
reads **its own** smoothed vector `x1[ci,cj,ck]` and the
image, does the march, writes `scalars[ci,cj,ck]`. Verified
against the original code: this stage does **no cross-read
between voxels** (it reads only its own voxel and `img`,
which is never written). It was already deterministic; stage
1 was the problem.

Stage 1 accumulates in **float64** even when the buffers are
float32: the read does `np.float64(x0[i,j,k])` explicitly.

**Both modes are geometric**, so `scalars` is **always
recomputed on the smoothed direction**. There is no tensor
mode left in this function, hence no `RuntimeWarning` either:
the warning the old API emitted for `eigenval`/`anisotropy`
is obsolete, those quantities moved to the dedicated
functions (§3.2).

### 4.3 Determinism — measured, not assumed

Test volume **non-trivial**: 52³, two families of cylindrical
grains with **opposite** axes `(1,1,0)/√2` and `(0,1,1)/√2`
separated by an oblique boundary, plus one oblique solid
cylinder — 41.5 % filling, **58,390 processed voxels**. A
uniform cube would give an isotropic tensor, hence aligned
neighbours, and would prove nothing.

The test is not trivial, measured:

| | value |
|---|---|
| `max|smooth − non_smooth|` on `x`, `y`, `z` | **2**, **2**, **1.9734** |
| `max|smooth − non_smooth|` on `scalars` | **33.0571** |
| mean `\|cos\|` between smoothed and unsmoothed field | **0.963318225** |
| voxels whose direction changes by more than 1° | **49,704 / 58,390** (iter 1), **52,455 / 58,390** (iter 2 and 3) |
| stdev of `x+y+z` of the unsmoothed field (0 = isotropic) | **0.9208** |

**42 comparisons, all strictly identical** (`np.array_equal` +
byte-for-byte equality of the 4 arrays, hence `==` and not
`allclose`):

| variable | tested values |
|---|---|
| `parallel` | `True` / `False` |
| `NUMBA_NUM_THREADS` (separate processes) | 1, 2, 5, 20 |
| repeatability | 2 successive runs at `parallel=True`, 2 runs at `parallel=False` |
| `smooth_iter` | **1, 2, 3** |
| `dtype` | `float32`, `float64` |

Per configuration: **58,390 voxels compared on the object**
(140,608 voxels of the volume, 562,432 elements over the 4
fields), **0 difference**, `identical bytes = True`. Reference
taken at `parallel=False`, `NUMBA_NUM_THREADS=1`.

The `prange` gain is intact after the change: 52³, `n_dir=2`,
smoothing included, best of 3 runs — `parallel=False`
0.5985 s / `parallel=True` 0.0679 s ⇒ **8.82×** in float32,
0.6007 s / 0.0814 s ⇒ **7.38×** in float64.

### 4.4 `smooth_iter`

**Why it exists.** Gauss-Seidel propagated information across
the whole domain in one pass: voxel *N* received the already
smoothed values of its neighbours, which had themselves
received them from *their* neighbours. In one Jacobi pass a
voxel sees only the **unsmoothed** values of its neighbours.
With `smoothsize=1` (3×3×3) the gap is negligible; if the
wide reach of Gauss-Seidel matters, `smooth_iter` is the
honest setting to approach it.

**What is not done.** It does not iterate to convergence: the
py2 did **a single pass**, this is not the solution of an
equation. The default stays `1`. `smooth_iter < 1` with
`smooth=True` raises a `ValueError`.

**Implementation.** Ping-pong: iteration *k* reads buffer *A*
and writes buffer *B*, iteration *k+1* swaps. Both buffers
are initialized by copy of the original state, so voxels
absent from `list_of_coords` — not written by stage 1 — stay
0 in both. The result is read from the write buffer of the
last iteration; the parity of `smooth_iter` decides the
buffer, never the result (measured, §4.3).

### 4.5 Memory cost — measured

The peak is reached during stage 1: 4 output volumes + 3
snapshot volumes.

| volume | dtype | 4 outputs | snapshot (3) | peak | bytes/voxel at peak |
|---|---|---|---|---|---|
| 100³ | `float32` | 15.26 MB | 11.44 MB | **26.70 MB** | **28** |
| 100³ | `float64` | 30.52 MB | 22.89 MB | **53.41 MB** | **56** |
| 512³ | `float32` | 2048 MB | 1536 MB | **3584 MB = 3.50 GiB** | **28** |
| 512³ | `float64` | 4096 MB | 3072 MB | **7168 MB = 7.00 GiB** | **56** |

Check on the real 100³ volume: `sum(o.nbytes for o in output)`
= **16.19 MiB** in float32, **32.39 MiB** in float64
(4 × 102³ × 4 and × 8 bytes).

This is **the price of reproducibility**: 28 bytes/voxel at
the peak instead of 56, i.e. 3.5 GiB instead of 7 GiB at
512³. Without the double buffer there is no reproducibility.

### 4.6 Alternatives ruled out, and why

- **Force the traversal order (serial scan).** Deterministic,
  yes, but it destroys the 8.82× `prange` gain exactly where
  it matters. The double buffer makes the constraint
  unnecessary.
- **Coloring / wavefront.** Needed only for **in-place**
  updates: only voxels that are not neighbours can be
  parallel. The double buffer removes the need to parallelize,
  hence removes the overhead of `#colors` passes.
  Over-engineering.
- **"Ordered" Gauss-Seidel by thread numbering.** Functional
  in theory, but it pushes the complexity — and a hard-to-guarantee
  invariant — into code nobody will maintain the guarantee for.

### 4.7 Recalculation rule for `scalars` (replaces `smooth_radius_mode`)

**There is no `smooth_radius_mode` anymore.** The `mode`
argument applies to **both** passes, before and after
smoothing. The rule is inscribed in the mode itself, so there
is no second control that could contradict it.

Smoothing smooths the **direction field**, not the
**orientation tensor**. Hence, in the current API:

| family | modes | `scalars` after smoothing | why |
|---|---|---|---|
| geometric | `length`, `average` | **recomputed** on the smoothed direction | both are functions of the direction; recomputing is the only coherent choice |

Correspondences with the old `smooth_radius_mode`:

| old `smooth_radius_mode` | old `scalars` | new equivalent | check |
|---|---|---|---|
| `"length"` | `(l₊+l₋)/2` along the smoothed vector | `mode="length"` | **bit-for-bit identical** (measured) |
| `"radius"` | Altendorf mean radius around the smoothed vector | `mode="average"` | **bit-for-bit identical** (measured) |
| `"no"` | value of the first pass | `eigen_orientation_field` / `anisotropy_field` | **bit-for-bit identical** (measured) |
| `"maxlength"` / `"minlength"` | `max`/`min(l₊, l₋)` | **none** | `ValueError` — a segment length, not an axis (§3.1) |

Passing `smooth_radius_mode=…` raises a **`TypeError`** naming
the parameter. It is a `TypeError` and not a `ValueError`
because the parameter itself is gone: the problem is the
keyword, not its value.

The old `"no"` branch was, in the py2, `dist = d[c]` where
`d` did not exist -> `NameError`. It is interpreted here as
"keep the scalar of the previous step", which is confirmed by
the `--smoothmode` help text (`'no': return the value computed
in previous step`) and by the neighbouring py2 file
`orientations.py`, where the branch disappeared and the write
of `scalars` became conditional.

### 4.8 A kept defect: division by zero

If the whole `(2·smoothsize+1)³` window of a voxel is zero (or
carries null vectors), `nrm == 0` and stage 1 writes `0/0` ⇒
**NaN**. The py2 did not protect against it either; fixing it
would be an output change, hence a separate project. No NaN
was observed on the test volume (58,390 voxels) nor on the
100³ golden (78,722 voxels), in the 6 `smooth_iter`/`dtype`
configurations tested.

---

## 5. Public helpers

### `directions_endpoints(n) -> list[tuple[float, float, float]]`

A set of `n` **unit** directions, full hemisphere, sorted as
in the py2. `n=2` -> 49 directions. The `n` returned are the
"positive" representatives; the `n` others, useful to the
tensor, are their opposites (§6).

### `angle_projection(i, n) -> float`

Projection of index `i` onto `[-1, 1]` for a cut into `2n+1`
points.

### `orientation_tensor(data) -> (eigenval, eigenvec)`

Orientation tensor `M = (1/N) Σ vᵢ⊗vᵢ` for `data` of shape
`(N, 3)`, then diagonalization. Returns the **eigenvalues
sorted in increasing order** and the matrix of **eigenvectors
in columns** (`eigenvec[:, k]` = eigenvector of `eigenval[k]`).

Uses `np.linalg.eigh`. The original py2 used `np.linalg.eig`,
the general solver, which returns **complex** vectors for a
symmetric matrix; the `astype(np.float64)` that followed
silently truncated the imaginary part. `eigh` is correct,
real and faster. Measured on a real tensor: gap between `eig`
and `eigh` on the **eigenvalues** = 1.4e-14 (target 1e-12).
The **vectors** can rotate inside a degenerate subspace and
their **sign is indeterminate** — that is not an error, do not
test it by equality.

### `compute_half_chords(coords, img, vectors, limit=0.0) -> ndarray (2n, 3)`

Half-chords for **one** voxel and a set of directions. Rows
`n..2n-1` are the **opposites** of rows `0..n-1` (py2
antisymmetry).

> **Signature change** vs the py2: the function returned the
> caller-provided array, which it wrote in place, because the
> `multiprocessing` field had to share it between workers.
> That mechanism is gone; the function now returns a new array.

### `compute_segment_length(img, vector, coords, limit=0.0) -> (float, float)`

The two half-chords along a single vector. The `n=1` case of
`compute_half_chords`.

### `safe_filename(text) -> str` / `illegal_output_chars(path) -> (list, drive)`

Windows-filename sanitation used by the CLI: `safe_filename`
replaces every character forbidden in a file name by `_`
(brackets and colons included); `illegal_output_chars` returns
the forbidden characters of an output path **and** the
requested drive letter, because `os.path.basename` alone
misses both the drive-letter trap and the 8.3 bracket trap.

---

## 6. Numerical details needed to interpret the results

- **Exploited antisymmetry**: `half_chords[n:] =
  -half_chords[:n]`. The tensor is built on the `2n` rows, as
  in the py2.
- **Two distinct `limit`s**, as in the py2:
  `compute_half_chords` receives `2·max(img.shape)`,
  `compute_segment_length` receives `0.` (hence
  `max(img.shape)`). The march is discretized by
  `nstep = round(max|d|)`: **`limit` changes the result**, it
  is not a mere safeguard.
- **`nstep`**: C-style `round()` (0.5 away from zero), not
  Python's banker's `round()`.
- **Truncation sampling**: the sampled voxel is
  `img[int(p0), int(p1), int(p2)]`, truncation toward zero.
  The half-chord is therefore **discontinuous** at 1 ulp of
  direction: if `stepsize` is `0.9999999999999999` instead of
  `1.0`, `int(p)` stays on the current voxel for one more
  step. Observed: on a border voxel whose eigenvector is
  exactly aligned on an axis, two LAPACKs differing by 1 ulp
  give `d = 0.5` or `d = 1.5`. This is the original py2 rule,
  not a port artifact. **Take it into account for any golden
  comparison at `rank=0/1` with a geometric mode** (`length`,
  `average`) — the old `min`/`max` were exactly these modes on
  `u_0` / `u_1`.
- **Out of image**: a read outside `img` is 0 (background).
  The original C++ indexed without bounds checking.
- **Geometry in float64**, while the original C++ used
  `std::valarray<float>` (float32).
- **`fastmath=False`** on every numba decorator: `fastmath`
  lets LLVM reorder floating-point operations and would break
  reproducibility.
- **`parallel=True` / `parallel=False` give the same result
  bit for bit**, first pass as well as smoothing, for every
  `smooth_iter` and both `dtype` (§4.3, 42 comparisons, 0
  difference).
- **Two distinct Python functions** for `parallel=True` and
  `parallel=False`, not a flag passed to `njit()`: the numba
  cache key (`caching._index_key = (signature, magic_tuple(),
  hash(co_code))`) does **not** contain the compilation
  options, so a shared object file would make a `parallel=False`
  run re-read the version already compiled in parallel.
  Verified empirically.

---

## 7. Off-API: `docs/bench_local_orientations.py`

Development tool (not part of `pymiam`). Contains a
**pure Python/NumPy reference** of the same march algorithm,
the numba ↔ reference cross-check, and the timing benchmark.
`weave` does not run under Python 3.13: no executable
baseline of the original code exists, the Python reference is
the only honest baseline.

```bash
python docs/bench_local_orientations.py --check   # cross-check
python docs/bench_local_orientations.py --bench   # benchmark
```

Cross-check, measured on the golden volume (120 sampled
voxels, both ranks, both modes, plus the two tensor-derived
functions): vectors within **1 float32 ulp**
(`|1−|cos||max = 1.192e-07`, storage quantization), scalars of
the geometric modes **exactly equal** (`|ds|max = 0`),
eigenvalues relative error **5.4e-8**, anisotropy **3e-8**.

---

## 8. `dtype`: float32 storage, float64 arithmetic

### 8.1 The split

`local_orientation_field(..., dtype=np.float32)` (default) or
`dtype=np.float64`; any other dtype raises a `ValueError`.

- **Storage**: `x`, `y`, `z`, `scalars` and the snapshot
  `x1/y1/z1` are allocated in `dtype`.
- **Arithmetic**: **float64 in both cases** — march,
  orientation tensor, `np.linalg.eigh`, sign-signed
  accumulation of the smoothing, everything is float64. Only
  the *write site* casts, and it casts explicitly. The type
  therefore never propagates from the array.

Why not do the geometry in float32: the march consumes
practically **no memory** — it is fused into the kernel and
uses local variables only. Qualifying it in float32 would
therefore be paid for by a null gain.

### 8.2 The numbers that justify the choice

Comparing float32 against float64 **on the march of the
reference image** (100³, 78,722 object voxels):

| case | marches | mean relative gap | max relative gap | flips |
|---|---|---|---|---|
| generic directions (98) | 372,000 | 1.14e-6 | **3.80e-6** | **0** |
| aligned axes (6), border voxels included | 18,000 | **0** | **0** | **0** |

Aligned axes give an **exactly null** gap: the step is then
`1.0`, exactly representable in both precisions. The 1-ulp
risk identified previously (§6) therefore does **not** come
from float32/float64 arithmetic, but from the difference
between the numpy and numba LAPACK eigenvectors. Two distinct
phenomena.

What memory **really** occupies, during smoothing only, is the
arrays: 28 bytes/voxel at the peak in float32 against 56 in
float64, i.e. **3.50 GiB → 7.00 GiB** at 512³ (measured,
§4.5).

### 8.3 What float32 really changes — measured

Gap between float32 and float64 storage, **measured on the
reference volume** (78,722 voxels, `length` smoothing,
`smooth_iter=1`):

| field | no smoothing | with smoothing |
|---|---|---|
| `x`, `y`, `z` — `max_rel` | 5.95e-8 / 5.91e-8 / 5.95e-8 | 5.08e-5 / 5.67e-5 / **5.03e-4** |
| `scalars` — `max_rel` | 5.88e-8 | 2.25e-6 |

`mean_rel` is of the order of 2e-8 to 4e-8 everywhere: that
is float32 quantization, not a divergence.

**The trap, measured, and it is real.** On the synthetic 52³
volume, **3 voxels out of 58,390** show a `scalars` gap
**greater than 0.25**, i.e. **a whole march step** (the
discretization step is 0.5 in the axis directions). The cause
is not rounding: it is the **1-ulp direction discontinuity**
of §6. A single float32-quantized component is enough to
cross the boundary where `int(p)` changes voxel, so the march
stops one step earlier or later. On the 100³ golden this
phenomenon did **not** appear (0 voxel beyond 0.25,
`max_rel` 5.9e-8), but it is not guaranteed absent.

### 8.4 Tolerance margin

float32 storage quantization is worth **~6e-8 relative**. The
goldens are **already** stored in float32 (§10.3), so this
quantization is already present in the reference: it does not
degrade the golden comparison, it aligns it. The relative
tolerance `rtol = 1e-5` (test harness) therefore keeps only
~2.4 decades of margin instead of ~2.9 against a 6e-8
rounding error.

**Real gap measured against the goldens, independent of the
dtype**:

| comparison | `dtype=float64` | `dtype=float32` |
|---|---|---|
| `SCALAR-R2`: `n_bad` / `max_abs` / `max_rel` | 74,442 / 51.8325 / 79.2059 | **74,442 / 51.8325 / 79.2059** |
| `VEC-R2`: mean `\|cos\|` / min `\|cos\|` / `n<0.99` | 0.982193789 / 4.253e-5 / 16,003 | **0.982193789 / 4.253e-5 / 16,003** |

The figures are **identical to the bit**: the float32 default
does not degrade the golden comparison. The gap itself is
**inherited from milestone A**, not from this work, and
remains to be explained by the non-regression agent.
Characterization (two independent tests, on the **unsmoothed**
field, 78,721 voxels):

| `\|cos\|` slice | n | scalar `max\|Δ\|` | mean `\|Δ\|` | median golden/us ratio |
|---|---|---|---|---|
| [0, 0.9) | 2,703 | 38.1854 | 4.47101 | 1.091825556 |
| [0.9, 0.99) | 13,300 | 51.8325 | 4.43480 | 1.041166274 |
| [0.99, 0.999) | 38,090 | 47.3604 | 3.87259 | 1.010101873 |
| [0.999, 0.9999) | 21,050 | 43.9902 | 2.41113 | 1.000000255 |
| [0.9999, 1.0001) | 3,578 | 39.0306 | 1.16882 | 1.000000022 |

On the 3,578 voxels where the direction is identical to 1e-4,
the scalar still differs by `max 39.03`, `mean −0.0487`,
`std 2.945`, and **1,655 of these 3,578 gaps are exact
multiples of 0.5** (frequencies: 0.0 -> 1,680 voxels, 0.5 ->
747, 1.0 -> 372, 1.5 -> 193, 2.0 -> 117). In other words:
same direction, **different march step count**. The divergence
is therefore in the **march discretization**, not in the
linear algebra — which points at `limit` / `nstep` (§6), not
at `eigh`.

---

## 9. `pymiam.io` — unified vtk / hdf5 / npy API

### 9.1 Contract

```python
def read_image(path, dataset=None, dtype=None)          -> ndarray
def write_image(arr, path, dataset="data", dtype=None)  -> None
def read_scalar_field(path, dataset=None, dtype=None)   -> ndarray
def read_vector_field(path, dataset=None, dtype=None)   -> (x, y, z)
def write_vector_field(x, y, z, path, dataset="vectors", dtype=None) -> None

# headerless binary: the user specifies type, shape, byte order
def read_raw(path, dtype, shape, endian="native")        -> ndarray

# field + sidecar in a single pass
def write_orientation_field(path, x, y, z, scalars, metadata=None,
                            vector_dataset="vectors",
                            scalar_dataset="scalars", dtype=None,
                            suffixes=("-vectors", "-scalars")) -> dict

# sidecar
METADATA_SCHEMA = "pymiam.run/1"
def build_run_metadata(parameters=None, input_path=None, input_array=None,
                       input_box=None, input_normalization="auto",
                       pad_before_compute=0, pad_value=0,
                       input_dtype=np.uint8, created_utc=None,
                       environment=None)               -> dict
def write_run_metadata(output_path, metadata)           -> path
def read_run_metadata(metadata_path)                   -> dict
def verify_run_metadata(metadata_path, input_path=None, strict=False,
                        output_paths=None)             -> dict
def metadata_path(output_path)                         -> path
def rebuild_input(metadata, input_path=None)            -> ndarray

# sidecar pieces, reusable alone
def describe_environment()                             -> dict
def describe_input(path=None, array=None, box=None, normalization="auto",
                   pad_before_compute=0, pad_value=0, dtype=np.uint8) -> dict
def summarize_list_of_coords(list_of_coords)           -> "auto" | dict
def image_digest(arr)                                  -> hex
def sha256_file(path, chunk=1 << 20)                   -> hex

# input recipe
def resolve_binary_policy(img)                         -> str
def binarize(img, policy="auto")                       -> ndarray uint8
def pad_array(arr, pad=1, value=0)                     -> ndarray
def apply_box(arr, box)                                -> ndarray
```

`write_orientation_field` returns
`{"vector": path, "scalar": path, "metadata": path or None}`;
in hdf5 `vector` and `scalar` designate the **same** file. In
`.vtk` / `.vti` / `.npy`, two files: `<base>-vectors<ext>` and
`<base>-scalars<ext>`.

Dispatch by extension:

| extension | read | write |
|---|---|---|
| `.vtk` | `vtkStructuredPointsReader` | `vtkStructuredPointsWriter`, **binary** |
| `.vti` | `vtkXMLImageDataReader` | `vtkXMLImageDataWriter`, binary |
| `.h5`, `.hdf5` | `h5py` | `h5py`, one dataset |
| `.npy` | `np.load(allow_pickle=False)` | `np.save(allow_pickle=False)` |

Unknown extension => **`ValueError` listing the accepted
extensions**. No more `print('Unrecognized file extension')`
followed by an `UnboundLocalError`: that was the old file's
behavior.

`SPACING`/`ORIGIN` are ignored on read and equal
`(1,1,1)`/`(0,0,0)` on write, as everywhere in pymiam
(reasoning in unit voxels).

`read_raw(path, dtype, shape, endian="native")` reads a
**headerless** binary file: the user specifies the voxel
type, the dimensions (1-4 axes, a bare `int` = 1-D, numpy
C order) and the byte order (`"native"` / `"little"` /
`"big"`, or a prefix baked into the dtype string, e.g.
`">i2"`; both must agree when both are given). The file
size must be exactly `prod(shape) * itemsize` — anything
else is a `ValueError`, so a wrong guess fails loudly
instead of returning a plausible-but-wrong array. A
non-native file is byteswapped on read: the result always
carries the plain native dtype with the correct values.
For the VTK / ITK raw convention (x-fastest), `load_raw`
keeps the historical behavior.

### 9.2 The ordering trap

VTK stores **x-fastest** (`p = i + nx*j + nx*ny*k`), numpy
stores **z-fastest**. The canonical conversion, used everywhere
in `pymiam.io`, is:

```python
# read
vtk_to_numpy(arr).reshape(dims[2], dims[1], dims[0]).transpose()
# write
arr.transpose().ravel()
```

A wrong order raises nothing: you get a transposed volume,
i.e. an image that is **plausible but wrong**.

For a vector field, `VECTORS` is **interleaved** — vtk returns
an `(npoints, 3)` array where row `p` is the vector of point
`p`. This is **not** component-major. Treated as `(3,
npoints)`, the golden `VEC-R2` gives a mean `|v|` over the
object of **0.12642824649810791** instead of
**0.99998730421066284** (the single null vector `(0, 17, 64)`
explains the gap to 1; on non-null voxels the mean is exactly
1).

For writing a vector, the correct form is
`np.ascontiguousarray(np.stack([x, y, z], 0).transpose()).reshape(-1, 3)`:
the `transpose()` puts the component axis last, so the C-order
`ravel` gives x-fastest then component, i.e. the VTK
interleaving. *(Mistake measured during the port:
`np.ascontiguousarray(V.transpose(1,2,3,0))` gives a
C-order ravel of `(nx,ny,nz,3)`, hence **z**-fastest, and the
round-trip fails on 102 elements out of 105.)*

**Round-trip verified, byte for byte**: `write(read(f))` then
`read` gives back exactly the same bytes. 40 combinations
covered — scalar `uint8`, `float32`, `float64`, `int16` ×
`.vtk`, `.vti`, `.h5`, `.hdf5`, `.npy`; vector `float32` (the
golden) and `float64` × the 5 extensions; plus golden ->
write -> read for the 8 Scalar/Vector × 4 format combinations.

The vtk result is a **transposed view** (not C-contiguous):
that is the canonical conversion, with no copy.
`np.ascontiguousarray` if a downstream computation requires it.

### 9.3 Vector field convention — unique, never guessed

| format | vector | scalar |
|---|---|---|
| hdf5 | a single dataset `(3, nx, ny, nz)` | a dataset `(nx, ny, nz)` |
| npy | a single array `(3, nx, ny, nz)` | an array `(nx, ny, nz)` |
| vtk | a single interleaved `VECTORS` | a single `SCALARS` |

`read_vector_field` **requires** this form. On hdf5/npy, an
array that is not 4D with first axis 3 raises a `ValueError`
naming `read_scalar_field`; on vtk, the absence of `VECTORS`
raises a `ValueError` naming `read_scalar_field`.
`read_scalar_field` does the opposite. Nothing is guessed.

`dataset` only serves hdf5. `dataset=None` means **"the
file's only dataset"**: if the file holds several, a
`ValueError` lists them. The old `load_hdf5` took "the first
in key order", which is wrong as soon as a file has two, the
hdf5 key order not being creation order. On `.npy`, passing
`dataset` is a `ValueError` (single anonymous array); on
`.npy` in write, `dataset` is ignored.

A 2D scalar is promoted to `(nx, ny, 1)` by `write_image` /
`write_vector_field`, as the old `save_image` did.

### 9.4 `dtype` in IO

`dtype=None` (default) = the file's dtype on read, the array's
dtype on write. Otherwise an explicit conversion. Consistent
with §8: the goldens are already float32, so
`read_scalar_field(..., dtype=np.float32)` is lossless on them.

### 9.5 Backward compatibility — what was removed, and why

| item | fate | why |
|---|---|---|
| `import scipy.misc` in `vtk_to_png` | removed | `scipy.misc` removed from scipy ≥ 1.12 (absent from 1.17). It was **not used** anyway: only `vtk` and `PIL` were. `vtk_to_png` is rewritten on `PIL` alone, and its `.replace("vti", "png")` bug in the `.vtk` branch is fixed. |
| `np.sctypeDict` (`load_raw` docstring) | removed | removed in numpy 2. The function body already used `np.dtype`, which stays valid. |
| `tvtk` in `numpy_to_vtk` / `numpy_vector_field_to_vtk` | removed | not installed, no Windows wheels, unmaintained. Rewritten on `vtk` + `vtk.util.numpy_support`. **Type change**: without `filename`, these functions return a `vtk.vtkImageData` where the py2 returned a `tvtk.StructuredPoints`. |
| `h5py.File` left open in `load_hdf5` and `load_ma_from_hdf5` | fixed | descriptor leak; both now use `with`. |
| "first dataset in key order" | fixed | see §9.3. |
| `print("OK")` on every `vtk_to_numpy` call | removed | hundreds of thousands of lines on a large volume. |
| `print('Unrecognized file extension')` + `UnboundLocalError` | removed | see §9.1. |
| PIL path of `open_image` / `save_image` | removed | no more silent "unknown" format; `.png` goes through the new explicit API. |

Thin wrappers kept: `open_image`, `save_image`,
`vtk_file_to_numpy`, `vtk_to_numpy`, `vtk_vectors_to_numpy`,
`load_hdf5`, `save_as_hdf5`, `numpy_to_vtk`,
`numpy_vector_field_to_vtk`, `load_raw`, plus
`save_ma_as_hdf5` / `load_ma_from_hdf5`. `save_as_hdf5`
**keeps** the automatic `.h5` appending when the name has
none: `pymiam.analysis.granulo` calls it with
`os.path.splitext(output)[0]`.

`load_raw` keeps its historical **x-fastest** order (measured:
a buffer written in numpy C order does not read back with it;
use `arr.transpose().ravel().tofile(...)`). This is the VTK
convention.

### 9.6 Strict vtk typing

`int64`, `uint64`, `complex128` are **refused** with a
`ValueError` naming the accepted types:
`numpy_support.get_vtk_array_type` silently maps `complex128`
onto `VTK_DOUBLE`, which would write double the complexity
without warning. Accepted: `uint8`, `int8`, `int16`, `uint16`,
`int32`, `uint32`, `float32`, `float64`.

Byte note: VTK 9.7 writes a **5.1** header, and `COLOR_SCALARS`
for a `uint8` (instead of `SCALARS` in 4.0 in the py2 goldens).
This is the behavior of the VTK writer itself; the array
round-trip is exact, the file bytes are not identical to the
goldens'.

---

## 10. Golden non-regression status

### 10.1 The invariant of the `mode` refactor, verified byte for byte

`rank=2`, `mode="length"`, `smooth=False`, on
`FILLED-PM5S-Etat0-100x100x100.vtk` bordered with one voxel
then cropped (78,722 voxels). SHA256 of **shape + dtype +
C-order bytes**, before and after the refactor:

| field | `n_dir=3` (109 dir.) | `n_dir=2` (49 dir.) |
|---|---|---|
| `x` | `41204cdb…bf2c8f3` | `b24167b8…3bc3a4fd` |
| `y` | `d8c838b8…5c7bf7b48` | `2dec67ee…b608e18` |
| `z` | `999636e7…f842c9af9` | `472074679e…1693e3d` |
| `scalars` | `8ff77bce…92a65455` | `4dc4499f…f9fe85ff2` |

**The 8 fingerprints are identical** before and after, at both
`n_dir`. Statistics unchanged as well: `scalars` min 0.0, max
**55.989131927490234**, mean 1.494038701057434, 0 NaN,
78,722 non-null voxels.

This is the expected consequence of §3: with `rank=2`, `length`
already marched on `eigenvec[:, 2]`.

Beyond this invariant, the before/after matrix gives **34 scalar
equivalences and 23 full equivalences** (`x`, `y`, `z` **and**
`scalars`), **0 failure**, including:

| after | before | relation |
|---|---|---|
| `rank=0, mode="length"` | old `mode="min"` | **bit-for-bit identical** |
| `rank=1, mode="length"` | old `mode="max"` | **bit-for-bit identical** |
| `mode="length", smooth=True` | old `smooth_radius_mode="length"` | **bit-for-bit identical** |
| `mode="average", smooth=True` | old `smooth_radius_mode="radius"` | **bit-for-bit identical** |
| `mode="eigenval", smooth=True` | old `smooth_radius_mode="no"` | **bit-for-bit identical** (now `eigen_orientation_field`) |
| `mode="anisotropy", smooth=True` | old `smooth_radius_mode="no"` | **bit-for-bit identical** (now `anisotropy_field`) |

And **4 deliberate changes**, all confirmed: `mode="length"`
and `mode="average"` at `rank=0` and `rank=1` change, because
they move from the hard-coded `u_2` to `u_rank`. That is the
fixed defect, not a regression.

Smoothing determinism, re-measured after the refactor: **96
arrays compared** (4 modes × `smooth_iter` ∈ {1,2,3} × 2
`dtype` × `parallel` × 2 runs) -> **0 divergence**, plus 4
comparisons without smoothing. `prange` gain intact:
**8.71×** (0.0886 s / 0.7716 s, 100³, `n_dir=2`, 20 threads)
— which also proves that the `parallel=False` entry does not
re-read from the cache of the `parallel=True` entry.

`average` does respect `rank`, cross-checked with a
**pure-Python counter-reference** (400 real voxels,
`dtype=float64`): `max_rel` **4.4e-15** against `u_0`,
**1.2e-14** against `u_1`, **2.0e-14** against `u_2`. Negative
proof: `u_2` does **not** match for `rank=0` nor `rank=1`.

### 10.2 pytest

`pytest -q` : **90 passed, 1 skipped, 4 xfailed** (38.0 s),
with the `vtk` env of miniforge (Python 3.12.9, vtk 9.3.1,
numpy 2.1.3, numba 0.61.0, pytest 9.1.1).

The suite was red at the start of the work (**12 failed, 66
passed, 4 xfailed, 13 errors**, 41.5 s) for a single root
cause: it still passed `smooth_radius_mode=…` to
`local_orientation_field`, a parameter since removed (§4.7).
The fix, mechanical and dictated by §4.7, was applied on the 12
sites listed in `docs/HANDOFF.md` §1. No test was rewritten,
only updated; no measurement changed.

### 10.3 The 5 golden readings, measured with this API

| reading | result |
|---|---|
| `read_image("FILLED-PM5S-Etat0-100x100x100.vtk")` | `(100, 100, 100)`, `uint8` |
| … `frac > 0` | **0.078722** (78,722 voxels) |
| `read_vector_field("VEC-R2-…vtk")` mean `\|v\|` on the object | **0.99998730421066284** |
| `read_scalar_field("SCALAR-R2-…vtk")` | `float32`, min 0, max 55.9892, mean 19.4521 |
| `read_scalar_field("SCALAR-R2-SMOOTHED-…vtk")` | `float32`, max 8.92085, mean 3.47787 |
| … gap `max\|SCALAR − SCALAR_SMOOTHED\|` | 53.7715 |

Current port against the goldens (rank=2, mode="length",
n_dir=2, unsmoothed): mean `|cos|` **0.999487** (harness
floor 0.99), scalar mean **19.3647** against the documented
port value 19.3648, scalar `|Δ|` median 0.0978, p99 11.5357.
The residual gap is the march-discretization divergence
characterized in §8.4, not a port defect.

---

## 11. The sidecar (`pymiam.run/1`) — the companion file

A volume of local directions says nothing about the
configuration that produced it. Yet the configuration
**changes the result**: `n_dir` changes the angular sampling,
the compute border changes what happens on voxels touching it,
the `mode` and the rank change the scalar and the vector. A
file without this information demands a **full sweep** to be
interpreted.

### 11.1 Naming — a single rule, no exception

The sidecar of an output is the **output path without
extension**, plus `.json`:

    SCALAR-R2-toto.vtk  ->  SCALAR-R2-toto.json
    champ.h5            ->  champ.json
    out.mhd             ->  out.json

The rule bears on the **base name**, not the format. For a
`.h5` output, which holds two datasets (`vectors` and
`scalars`) in **a single file**, the sidecar is all the more
useful: nothing in the name distinguishes the vector field
from the scalar field. It is the `outputs` block that says
which is which.

`pymiam.io.metadata_path("SCALAR-R2-toto.vtk")` applies the
rule and accepts any extension. `read_run_metadata` accepts
**either** the JSON path **or** that of an output.

### 11.2 The four blocks

| block | what it holds | mandatory? |
|---|---|---|
| `environment` | `python`, `numpy`, `numba`, `numba_threads`, `platform`, `bitness` | optional (added if missing); `describe_environment()` **measures**, does not declare |
| `input` | `path`, `file_sha256`, `box`, `normalization`, `dtype`, `shape`, `padded_shape`, `pad_before_compute`, `pad_value`, `n_object_voxels`, `sha256` | **required** by `write_run_metadata` |
| `parameters` | every argument of `local_orientation_field`, `list_of_coords` summarized | **required** by `write_run_metadata` |
| `outputs` | `path` + `sha256` of the vector and of the scalar | optional at build, filled by `write_orientation_field` |

`environment.numba_threads` is `numba.get_num_threads()`, i.e.
the number of threads actually in use at write time: it is part
of the execution context, just like the numba version.

### 11.3 Why `sha256` AND `file_sha256`

| | `input.file_sha256` | `input.sha256` |
|---|---|---|
| hashes | the **file bytes** on disk | the **working array**, after box -> binarization -> cast -> border |
| detects | every edit of the file: header, data order, compression | two **logically different** images that would produce the same field |

The argument, measured on a 0-255 image whose **single**
object voxel passes from **255 to 200**:

| field | before | after | identical? |
|---|---|---|---|
| `input.file_sha256` | `f0…` | `1a…` | **no** |
| `input.sha256` | `f507…` | `f507…` | **yes** |
| `input.n_object_voxels` | 1728 | 1728 | yes |
| `input.normalization` | `threshold` | `threshold` | yes |

`file_sha256` sees the change; `sha256` does **not**, because
the normalization thresholds both images to the same binary
result. With `sha256` alone, the sidecar would claim the input
is intact when it changed. With `file_sha256` alone, it would
claim two identical images have different contents — true but
unusable, since the kernel never sees the file. **Both
together close the loop.**

`image_digest` hashes the **shape** and the **dtype** in
addition to the bytes, so that two arrays with the same bytes
but different shapes — or transposed — do not share a
fingerprint. That is exactly this module's VTK ordering trap.

### 11.4 Why `pad_before_compute` exists

In the kernel, `limit = 2 * max(img.shape)`. The number of
march steps depends on it, **hence the half-chord depends on
it**. Without the field, `shape` is ambiguous:

| `pad_before_compute` | `shape` | `padded_shape` |
|---|---|---|
| `0` | `[100, 100, 100]` | `[100, 100, 100]` |
| `1` | `[100, 100, 100]` | `[102, 102, 102]` |
| `2` | `[100, 100, 100]` | `[104, 104, 104]` |

`shape` is the image **before** the border, `padded_shape`
**after**. Both are present because that is precisely the
confusion `pad_before_compute` is meant to dispel: without it,
`shape == padded_shape` does not say whether there was a border,
and a border of 1 or 2 voxels does not give the same result.
The original py2 value is **1**.

This is not cosmetic: on the 100³ golden, **5,076 object
voxels touch the border of the volume**. Without a border, the
march's exit detection truncates their half-chords.

### 11.5 Real example

Extract of the sidecar produced by the CLI (§12) on
`FILLED-PM5S-Etat0-100x100x100.vtk`, with
`--box 10 90 10 90 10 90 --mode length --rank 2 --ndir 2`
(`environment` values are machine-dependent; this capture is
from a Windows run):

```json
{
  "schema": "pymiam.run/1",
  "created_utc": "2026-10-04T22:13:47+00:00",
  "environment": {
    "python": "3.13.12",
    "numpy": "2.4.2",
    "numba": "0.68.0",
    "numba_threads": 20,
    "bitness": 64,
    "platform": "Windows-11-10.0.26200-SP0"
  },
  "input": {
    "path": "...\\FILLED-PM5S-Etat0-100x100x100.vtk",
    "file_sha256": "4f211d94907eb698bfbb42410c78afe11b4084b27032ecef7d68e6edfff72b32",
    "box": [10, 90, 10, 90, 10, 90],
    "normalization": "already_binary",
    "dtype": "uint8",
    "shape": [80, 80, 80],
    "padded_shape": [82, 82, 82],
    "pad_before_compute": 1,
    "pad_value": 0,
    "n_object_voxels": 35494,
    "sha256": "f507b3d7f442bc04ad047ba740ccb7c45fdb1b7a3eef2de93913d3ead15600c2"
  },
  "parameters": {
    "rank": 2,
    "mode": "length",
    "n_dir": 2,
    "smooth": false,
    "smoothsize": 1,
    "parallel": true,
    "smooth_iter": 1,
    "dtype": "float32",
    "list_of_coords": "auto"
  },
  "outputs": {
    "vector": { "path": "...\\FIELD-R2-BOX_...-champ.h5", "sha256": "c1822a48..." },
    "scalar": { "path": "...\\FIELD-R2-BOX_...-champ.h5", "sha256": "c1822a48..." }
  }
}
```

`list_of_coords: "auto"` — never the list. 78,722 triplets in
a JSON are unreadable and add nothing to reproducibility;
`count` + `bbox` + a fingerprint suffice (§11.6).

### 11.6 `summarize_list_of_coords`

`None` **and** `"auto"` -> the string `"auto"`, i.e. "every
voxel of the object". Otherwise a compact dict:

```json
{"kind": "explicit", "count": 78722,
 "bbox": [[0, 99], [0, 99], [0, 99]], "sha256": "..."}
```

An already-formed description (a dict with a `kind` key, among
`auto`, `explicit`, `mask`, `region`, `file`) is accepted
as-is: the caller can describe a selection that is not a list
of triplets.

### 11.7 Replay recipe — bit for bit

```python
from pymiam import io
from pymiam.local_orientations import local_orientation_field

meta = io.read_run_metadata("FIELD-R2-...-champ.json")   # or the output .h5
img  = io.rebuild_input(meta)                            # the exact kernel image
x, y, z, scalars = local_orientation_field(img=img, **meta["parameters"])
```

`parameters.list_of_coords` is `"auto"`; `local_orientation_field`
accepts the string and treats it as `None`. That is what makes
the recipe **literally** executable, without the caller having
to know a convention. Before, the string was iterated
character by character and raised
`invalid literal for int() with base 10: 'a'`.

`rebuild_input` replays the recurrence: read -> `input.box` ->
`input.normalization` -> `input.dtype` -> border of
`input.pad_before_compute` voxels of `input.pad_value`.

**Verified: the replay reproduces the field to the bit.** On
the §11.5 sidecar, the four arrays compared **byte by byte**
with those written by the CLI:

| field | identical bytes | `max|Δ|` |
|---|---|---|
| `x` | `True` | `0.000e+00` |
| `y` | `True` | `0.000e+00` |
| `z` | `True` | `0.000e+00` |
| `scalars` | `True` | `0.000e+00` |

Integrity check: `io.verify_run_metadata(sidecar,
input_path=...)` recomputes both fingerprints and compares
them. It returns `{"ok": bool, "checks": [...], "path",
"checked", "skipped"}`, each check being `{"name", "ok",
"detail"}` with `ok ∈ {True, False, None}`. An infeasible
check is recorded **skipped** (`ok=None`) rather than counted
as passed; `strict=True` turns a skipped check into a failure.

`docs/check_sidecar.py` verifies all of this end to end
(round trip, tamper detection, 255->200 invisibility, replay
from the JSON alone, CLI output, `--nometa`, `--box`) and
prints `ALL CHECKS PASSED`.

---

## 12. The CLI

```bash
python -m pymiam.local_orientations \
    --input FILE.vtk [--output FILE.vtk] [--rank 2] [--ndir 2] \
    [--mode length] [--smooth] [--smoothsize 1] \
    [--box i0 i1 j0 j1 k0 k1] [--nometa] [--view]
```

| argument | meaning |
|---|---|
| `--input` / `-i` | input binary file (`.vtk`, `.vti`, `.h5`, `.hdf5`, `.npy`), mandatory |
| `--output` / `-o` | output file; default: the input with the `.vtk` extension |
| `--rank` | 0: minor axis, 1: major axis, 2: local orientation (default) |
| `--ndir` / `-n` | direction count `[(2n+1)³−(2n−1)³]/2`; default 2 (49) |
| `--mode` | `length` (default) or `average` — the scalar of §3; the axis is chosen by `--rank` for both |
| `--smooth` | smooth the vector field (§4) |
| `--smoothsize` | smoothing filter radius, default 1 (3×3×3) |
| `--box` | 6 integers, sub-volume (exclusive bounds) |
| `--nometa` | do not write the companion `.json` |
| `--view` | display the vector image (mayavi) |

There is **no `--smoothmode`** anymore: the mode applies to
both passes (§4.7). Input recipe, in this order — it is what
the sidecar records and what `pymiam.io.rebuild_input`
replays:

    read -> `--box` sub-volume -> binarize -> 1-voxel background border

Binarization policy: `0 <= min and max <= 1` -> the image is
**already binary**, taken as-is; otherwise threshold at `> 127`.

Every option is validated **before** any file read
(`check_options`): unknown extension, `--ndir 0` (a division by
zero in `angle_projection`), `--rank` outside {0,1,2}, an
unordered or out-of-bounds `--box`, a forbidden character or a
foreign drive letter in `--output` — all answer with a message
and exit code 2, never a crash. Output names are sanitized
only for the `BOX[..]` tag (`safe_filename`); the user-provided
name is rejected instead of renamed.

A single computation produces a single sidecar: the base name
is `FIELD-R<rank>-`, prefixed with `SMOOTHED-` and/or the
sanitized `BOX[..]-` tag when applicable, and
`write_orientation_field` derives `-vectors` / `-scalars` and
the `.json` from it.
