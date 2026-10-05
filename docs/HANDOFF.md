# Handoff — PYMIAM py2 -> py3 migration + new orientation API

State as of 2026-10-05. Branch `dev`, HEAD `2fc33b3`, **no remote
configured**. Everything below is in the working tree, **uncommitted**
(20 modified files + untracked `.kilo/agents/`).

This file is a resume note, not a contract. The API contract and the
measurements are authoritative in `docs/API.md`; this only says where
to pick up.

## 0. Environment of this machine (Linux, not the Windows machine)

- **Python to use: the miniforge `vtk` env** —
  `/home/jlux/miniforge3/envs/vtk/bin/python` (Python 3.12.9, vtk
  9.3.1, numpy 2.1.3, numba 0.61.0). `pytest` (9.1.1) was installed
  there by pip on 2026-10-05: no conda env had it, and
  `/usr/bin/pytest` (system Python 3.14) has neither numba nor vtk —
  never use it.
- Test command:
  `cd /home/jlux/Nextcloud/Codes/python3/PYMIAM && /home/jlux/miniforge3/envs/vtk/bin/python -m pytest -q tests/`
- The py2 archive `C:\Users\jerom\Nextcloud\Codes\python27\` **does
  not exist on this machine**. The local copy
  `pymiam/TODOconvert_from27_to_3/` is partial (`misc.py`,
  `orientations.py`, `PythonFCSTGridGenerator.py` only — no
  `local_orientations.py`) and is left untouched as a historical
  reference. The executable oracle here is `tests/data/*.vtk` +
  `tests/data/SHA256SUMS.txt` (§4).
- **Nextcloud trap**: Windows->Linux sync sometimes restores CRLF
  line endings. Symptom: `git status` shows `M` but `git diff` is
  empty (content identical to HEAD). Fix: `sed -i 's/\r$//' <files>`
  then `git add` to refresh the index.

## 1. Done (all uncommitted)

- `pymiam/local_orientations.py` fully rewritten to the new API:
  `rank` (0/1/2, default 2) selects the eigenvector axis; `mode`
  (`"length"`/`"average"`, default `"length"`) replaces the removed
  `radius`/`smooth_radius_mode` parameter; new unsmoothed
  `anisotropy_field()` and `eigen_orientation_field()`; comments in
  English; numba kernels (`prange`, `cache=True`); CLI gained
  `--mode` (`choices=["average","length"]`), `--smoothmode` removed;
  the sidecar parameter block uses the `"mode"` key. Exact
  signatures:
  - `local_orientation_field(img, list_of_coords=None, rank=2, mode='length', n_dir=2, smooth=False, smoothsize=1, parallel=True, smooth_iter=1, dtype=np.float32, **kwargs)`
  - `anisotropy_field(img, list_of_coords=None, n_dir=2, parallel=True, dtype=np.float32, **kwargs)`
  - `eigen_orientation_field(img, list_of_coords=None, n_dir=2, parallel=True, dtype=np.float32, **kwargs)`
  - `compute_half_chords(coords, img, vectors, limit=0.0)`
- `pymiam/io.py` (1669 lines), `__init__.py`, `filters.py`,
  `misc.py`, `vizu.py`, `analysis.py` translated to English
  (`utils.py` already was); `from __future__ import division`
  removed from `io.py`; `import pymiam` and `import pymiam.io`
  verified. All `pymiam/*.py` sources are ASCII-clean.
- `tests/**` translated and updated to the new API by the
  `qualite-tests` agent (10 files, +584/-529): the dead
  `pymiam.TODOconvert_from27_to_3.local_orientations` entry was
  removed from `CANDIDATE_MODULE_PATHS`; the xfail parametrization
  was rewritten to `(0,"length"),(0,"average"),(1,"length"),(1,"average")`
  so the 4 xfails stay strict.
- `docs/API.md` rewritten in English for the new API;
  `docs/check_sidecar.py` and `docs/bench_local_orientations.py`
  rewritten and both verified (§3).

## 2. Test suite: GREEN

`/home/jlux/miniforge3/envs/vtk/bin/python -m pytest -q tests/` ->
**90 passed, 1 skipped, 4 xfailed** (23-38 s depending on numba
cache warmth and machine load; measured 38.01 s cold, 23.41 s warm).

The 1 skip is a *measurement*, not an assertion
(`tests/test_regression_golden.py:917`): the median gap |Δ|=0.4092
(p99 0.8504) between two identical runs was measured as normal, so a
strict comparison there would be meaningless.

## 3. Verification results (measured 2026-10-05)

- **A/B vs the git-HEAD module** (rank=2, n_dir=3, smooth=False,
  parallel=True, padded golden): bit-identical, max|d| = 0.0.
- **Golden non-regression** (unsmoothed rank-2 vs `tests/data`):
  vectors mean|cos| = **0.999487** (suite floor 0.99); scalar mean =
  **19.3647** (documented 19.3648).
- `docs/check_sidecar.py`: **ALL CHECKS PASSED** — writes and reads
  the `pymiam.run/1` sidecar, replays the field from it, and checks
  every CLI error message (`--ndim`, `--rank`, `--box` ordering,
  output extension, forbidden output characters, input extension,
  missing input, `--mode` invalid choice).
- `docs/bench_local_orientations.py --check`: cross-check of
  rank∈{0,1,2} × mode∈{length,average} plus `eigen_orientation_field`
  and `anisotropy_field` against the pure-Python reference —
  |1-|cos||max = 1.192e-07, |ds|max = 0 (all 6 combos), eigenvalue
  relative error = 5.428e-08, anisotropy |ds|max = 2.967e-08.

## 4. Golden comparison rule (else false positives are guaranteed)

`np.linalg.eig`/`eigh` does not fix eigenvector signs: a perfectly
faithful port can produce an oppositely-signed `VEC-R2`. **Never
compare x/y/z component by component.** Compare eigenvalues, the
**absolute-value** correlation of the vectors, and `scalars`.

## 5. Cross-check gotcha

Any cross-check script must pass `limit=2*max(img.shape)` to
`compute_half_chords`: the kernel uses `limit_hc = 2*max(img.shape)`,
while the default `limit=0.0` resolves to `max(img.shape)` and
changes the march step size.

## 6. Ownership / guardrails

- `pymiam/**` is the `developpeur` agent's write zone (that agent is
  only callable manually by the user); `tests/**` is
  `qualite-tests`'; docs and root-level files are unassigned. Never
  let two agents write the same file.
- The py2 archive is untouchable (read-only oracle on the Windows
  machine; absent here). The executable oracle here is
  `tests/data/*.vtk` + `tests/data/SHA256SUMS.txt`.
- No commit without having read `git status`, `git diff`,
  `git log --oneline -10`.

## 7. Open backlog (optional, nothing blocking)

- `pymiam/analysis.py` uses `np.product` (removed in numpy 2) around
  line 181; `pymiam/filters.py` and
  `pymiam/TODOconvert_from27_to_3/PythonFCSTGridGenerator.py` are
  still on the py2-era backlog. In the archive, `orientations.py:479`
  and `PythonFCSTGridGenerator.py:18` (print statement) do not parse
  under py3; `misc.py:29` has an orphan `def _` duplicating
  `pymiam/misc.py`.
- py2 variants not yet ported (absent from this machine):
  `anisotropy_map.py`, `directions_tensor_map.py`,
  `directional_analysis.py`, `directions_map-mp*.py`,
  `locdir-field.py`, `3D-dirmap-view.py`. Possible x2 gain:
  `directions_endpoints_alt(n)` in the py2 archive's `test.py` yields
  a fully symmetric direction set; the current version treats `+v`
  and `-v` separately although antisymmetry is already exploited for
  the tensor.
