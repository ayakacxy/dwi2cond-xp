# v0.6.0 release notes

[English](../en/RELEASE_NOTES_v0.6.0.md) | [简体中文](../zh/RELEASE_NOTES_v0.6.0.md)

[Documentation](README.md) · [Project home](../../README.md) · [Changelog](CHANGELOG.md)

Release date: 2026-12-26.

Building on the `v0.5.0` domain-layered architecture, `v0.6.0` delivers a broad numerical, algorithmic, and performance overhaul. It establishes a consistent two-tier floating-point architecture (`float32` volume storage and I/O, strict IEEE-754 `float64` compute with `fastmath=False`), aligns multiple edge cases with FSL 6.0.4 and SimNIBS 4.6.0, and rewrites the core FNIRT, PPD, FLIRT, DTI fitting, and distortion-correction kernels in pure Python + Numba. On the 8-core HCP 108-volume workflow, default CPU execution runs **41.4% faster (1.71×)** than `v0.4.0`/`v0.5.0` while using a single process (`5.78 GiB` peak RSS), and optional CUDA execution reduces peak GPU memory by **89.2% (`8.83 → 0.96 GiB`)** while finishing under 2 minutes.

## Highlights vs v0.4.0 / v0.5.0

### 1. Unified two-tier floating-point architecture

- **Consistent `float32` storage / `float64` compute**: Volumes and NIfTI I/O stay in `float32` (`bool`/`uint8` for masks), while interpolation, coordinate transforms, histograms, spline contractions, optimizers, and eigendecompositions run in strict IEEE-754 `float64` (`fastmath=False`), eliminating redundant single/double round-trip casts inside numerical kernels.
- **Fixed implicit `float32` truncation in Numba kernels**: Replaced `float(arr[...])` with explicit `np.float64(...)` when reading `float32` arrays inside `@njit` kernels (WLS fitting, cyclic Jacobi decomposition, FLIRT trilinear interpolation, pyramid resampling, and PPD displacement finite differences), tightening operator accuracy from `~1e-7` to `~1e-15`.
- **Unified line-search logic**: Consolidated duplicate synchronous and generator Brent routines in `preprocessing/registration/flirt_optimizer.py` into one shared numerical implementation.

### 2. Core engine upgrades and performance gains

- **Separable 3D B-spline engine and block-structured FNIRT operators** (`preprocessing/_spline_separable.py`, `preprocessing/registration/fnirt.py`, `preprocessing/registration/backends/cuda/fnirt.py`, `preprocessing/distortion/topup_optimizer.py`):
  - Replaced legacy spline Hessian assembly with X→Y→Z separable `float64` contractions using `int32` CSR/CSC indices and canonical pre-sorted block construction, eliminating SciPy validation and transpose copies.
  - Added `FnirtBlockHessianCpu` and `FnirtBlockHessianCuda`, sharing a single `int32` CSR index pattern across the six symmetric displacement blocks with $`O(1)`$ Levenberg–Marquardt diagonal damping. On CUDA, gather, diagonal extraction, warp-per-row shared-memory SpMV, and the entire diagonal PCG loop stay resident on the GPU, avoiding 25M-nnz `bmat` assembly and device-to-host transfers.
  - `fnirt_estimation` dropped from `93.34 s` to **`27.59 s` (3.38×)** on CPU and from `58.10 s` to **`27.62 s` (2.10×)** on CUDA.
- **Single-kernel fused CPU/CUDA PPD and shared cyclic Jacobi eigensolver** (`preprocessing/registration/nonlinear.py`, `preprocessing/registration/backends/cuda/ppd.py`, `core/tensor.py`):
  - Implemented an inlined `float64` 3×3 cyclic Jacobi eigensolver (`_eigh3_jacobi_f64`, converging to `~1e-15` within 15 sweeps) and fused trilinear sampling, finite-difference Jacobians, FA/degeneracy checks, PPD rotation, and $`\mathbf R\mathbf D\mathbf R^{\mathsf T}`$ into a single parallel Numba CPU kernel and a single pure-Python `@cuda.jit` GPU kernel.
  - `warp_resample_ppd` dropped from `12.43 s` to **`3.16 s` (3.93×)** on CPU and from `7.06 s` to **`0.95 s` (7.43×)** on CUDA, while peak GPU memory fell from `8.83 GiB` to **`0.96 GiB` (-89.2%)**.
  - `core/tensor.py` reuses the same FP64 Jacobi kernel for tensor decomposition (`2.72–3.31 s → 1.47–1.49 s`).
- **Lock-free concurrent FLIRT and inlined flat trilinear sampling** (`core/runtime.py`, `preprocessing/registration/flirt_cost.py`, `preprocessing/registration/flirt_pyramid.py`, `preprocessing/registration/t1.py`):
  - Added `RLock`-guarded `numba_threads` and lock-free `shared_numba_threads`, enabling concurrent 12-DOF and 6-DOF T1 registrations on thread-safe TBB/OpenMP backends without global thread-count races.
  - Added inlined 1D Fortran-flat `float64` trilinear interpolation (`_trilinear_flat_f64`) with hoisted `unit_moving_weight` loops and scalar registers in `_linear_sample`, cutting `register_t1` from `27.03 s` to **`22.84 s`** on CPU (`dual_flirt_registration` `16.64 → 15.04 s`) and from `26.32 s` to **`23.35 s`** on GPU, with `FA2T1.mat` closer to FSL 6.0.4.
- **In-process single-pass WLS DTI fitting and peripheral speedups** (`dti/fit.py`, `dti/nifti.py`, `core/tensor.py`, `preprocessing/registration/affine.py`, `preprocessing/distortion/{eddy,eddy_gp,eddy_warp,fieldmap}.py`, `core/image_ops.py`, `preprocessing/workflows/qa.py`, `core/io.py`):
  - Implemented register-level parallel `_fit_tensor_wls_kernel` (Cholesky with partial-pivoting LU fallback, reusing one 7×7 factorization across both passes) and replaced the 8-worker `ProcessPoolExecutor` in `fit_dti_nifti` with in-process z-slab parallelism. Peak process count drops from `9` to **`1`** and CPU peak host RSS falls to **`5.78 GiB`**.
  - Parallelized dual-input QA mean calculations (`pipeline_qa` `11.41 → 9.18 s`), lowered parallel gzip thresholds and fixed buffer recovery on submission failure in `core/io.py`, and switched internal `DWIforfit` storage to uncompressed `.nii`.
  - Isolated operator speedups (`workers=4`): TOPUP sparse Hessian **36.1×**, affine 6×6 tensor rotation **25.1×**, EDDY tiled normal equations **9.55×**, fieldmap forward warp **7.48×**, and 3-axis separable Gaussian smoothing **6.09×**.

### 3. FSL 6.0.4 and SimNIBS 4.6.0 alignment fixes

- **FLIRT**: Added endpoint shrinking in `_find_range_x` (`costfns.cc:651-670`), separated RMS deviation from deduplication radius, enforced `[0.5, 2.0]` scale clamping, preserved unrefined coarse-interpolated seeds for local minima (`flirt.cc`), and applied zero-padding on unweighted pyramid edges.
- **FNIRT and PPD**: Enforced `minimum_jacobian <= 1.0 <= maximum_jacobian` and step bounds in `fsl_constrain_topology`; aligned PPD corner bounds with `grid-constant` to prevent boundary-slice zeroing on non-binary voxel sizes; added non-finite Jacobian guards and fixed `low_fa_threshold=0.0` on zero tensors; forwarded `expand_bias_field` and `return_jacobian_matrices` in FNIRT's identity fast path.
- **TOPUP, GRE, and EDDY**: Added 3D single-volume reverse-PE support and `b0_threshold = 100.0` in `topup_eddy.py`; applied unmasked displacement shifts when unwarping `b0` in `fieldmap.py` (`fugue.cc`); fixed z-axis cubic translation, added `ApplyLocationReference` before `final_resampling`, and added centered-zero validation plus `target_indices` bounds checks in `eddy_warp.py`/`eddy.py`/`eddy_gp.py`.
- **Rigid motion, brain mask, and metadata**: Restored lazy stage-0 chained initialization and eliminated nested thread oversubscription in `rigid.py` and `legacy.py`; excluded 1-ring neighbors and applied the factor of 2 in `brain_mask.py` (`mesh.cpp`); populated `qform`/`sform` on `valid_image` in `affine.py`.

## End-to-end performance and accuracy

Measured on Linux (Intel Xeon Gold 6230 pinned to 8 physical cores, NVIDIA RTX 2080 Ti, warm JIT cache with zero cache writes) using the same HCP single-shell 108-volume dataset (`145×174×145×108`, 1.25 mm with `grad_dev`; T1 `260×311×260`, 0.7 mm; `nomoco` + nonlinear registration + QA + `m2m` publication; FEM off):

| Version / Backend | Elapsed time | Speedup vs v0.4.0 / v0.5.0 | Speedup vs FSL | Peak host RSS | Peak processes | Peak GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **v0.6.0 CPU** | **120.42 s** | **1.71×** (-41.4%) | **10.71×** | **5.78 GiB** | **1** | — |
| **v0.6.0 CUDA** | **117.27 s** | **1.39×** (-28.2%) | **11.00×** | **6.01 GiB** | **1** | **0.96 GiB** (-89.2%) |
| v0.4.0 / v0.5.0 CPU | 205.45 s | 1.00× | 6.28× | 6.50 GiB | 9 | — |
| v0.4.0 / v0.5.0 CUDA | 163.34 s | 1.00× | 7.90× | 6.72 GiB | 9 | 8.83 GiB |
| v0.3.0 CPU | 564.41 s | — | 2.29× | 25.47 GiB | — | — |
| SimNIBS 4.6 / FSL 6.0.4 | 1290.07 s | — | 1.00× | 3.79 GiB | — | — |

End-to-end accuracy against FSL 6.0.4 matches or improves on previous releases:

- **Raw brain mask Dice**: `0.996247` (`0.996115` in `v0.4.0`/`v0.5.0`).
- **T1 affine `FA2T1.mat`**: linear max difference `1.065e-3`, translation `0.1488 mm` (`1.270e-3` / `0.1976 mm` previously).
- **Final T1-space tensor**: max difference `1.531e-3`, P99 `6.975e-6 (CPU) / 7.518e-6 (GPU)` (`1.654e-3` / `9.717e-6` previously).
- **CPU vs CUDA agreement**: raw `DTI_tensor`, `DTI_FA`, `DTI_sse`, and `FA2T1.mat` are identical (`0.000e+00`); final `valid_mask` Dice is `0.999997`; warp difference is median `0.0049 mm`, P99 `0.063 mm`, max `0.231 mm`.

Full stage timings and operator benchmarks are reported in [Benchmarks](BENCHMARKS.md) and [Validation](VALIDATION.md).

## Upgrade notes and optional CUDA

- **Drop-in compatibility**: All `v0.5.0` package layers, CLI commands, default geometry options (`corrected` / `physical` / `stable`), and output layouts remain preserved.
- **Cross-platform CPU default**: The pure Python + Numba CPU path runs natively across Linux, macOS, and Windows with no FSL or GPU requirement.
- **Optional CUDA acceleration**: Both `--fnirt-device cuda` (separable GPU Hessian + GPU-resident PCG) and `--ppd-device cuda` (fused GPU PPD) use Numba CUDA and CuPy (tested with CUDA 12.8 and CuPy 14.2.0). If an explicitly requested CUDA backend cannot initialize, execution raises an error instead of silently falling back to CPU.
