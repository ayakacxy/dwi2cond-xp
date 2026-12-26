# Changelog

[English](../en/CHANGELOG.md) | [简体中文](../zh/CHANGELOG.md)

[Documentation](README.md) · [Project home](../../README.md)

Notable changes are listed by release. Detailed test results and timings live in [Validation](VALIDATION.md) and [Benchmarks](BENCHMARKS.md).

## [Unreleased]

## [0.6.0] - 2026-12-26

### Summary

Building on the `v0.5.0` domain-layered architecture, unified two-tier `float32` storage / strict IEEE-754 `float64` compute (`fastmath=False`), aligned additional FSL 6.0.4 and SimNIBS 4.6.0 edge cases, and rewrote the core FNIRT, PPD, FLIRT, DTI fitting, and distortion-correction kernels. On the 8-core HCP 108-volume workflow, CPU execution speeds up **1.71×** (`205.45 → 120.42 s`, single-process `5.78 GiB` peak RSS) and optional CUDA speeds up **1.39×** (`163.34 → 117.27 s`) while cutting peak GPU memory by **89.2%** (`8.83 → 0.96 GiB`).

### Performance and architecture

- Added the separable 3D B-spline engine (`preprocessing/_spline_separable.py`) and shared-index `int32` block FNIRT operators (`FnirtBlockHessianCpu` / `FnirtBlockHessianCuda`). On CUDA, gather, SpMV, and the entire diagonal PCG solver stay resident on the GPU, eliminating 25M-nnz `bmat` assembly and D2H copies (`fnirt_estimation` CPU `93.34 → 27.59 s`).
- Added an inlined `float64` 3×3 cyclic Jacobi eigensolver (`core/tensor.py`) and single-kernel fused CPU/CUDA PPD, speeding up `warp_resample_ppd` by **3.93× (CPU) / 7.43× (CUDA)** and lowering peak VRAM from `8.83 GiB` to `0.96 GiB`.
- Upgraded `flirt_cost.py` and `flirt_pyramid.py` with inlined 1D flat `float64` trilinear interpolation and lock-free `shared_numba_threads` concurrent 12/6-DOF registration, lowering `register_t1` from `27.03 s` to `22.84 s`.
- Replaced `dti/fit.py` with register-level single-pass parallel WLS and moved `dti/nifti.py` to in-process z-slabs (peak processes `9 → 1`), parallelized dual-input QA in `qa.py`, and accelerated TOPUP Hessian (36.1×), affine 6×6 tensor rotation (25.1×), EDDY normal equations (9.55×), fieldmap forward warp (7.48×), and separable Gaussian smoothing (6.09×).

### Fixed

- Removed nested mixed-precision casts and fixed implicit `float(float32)` truncation inside Numba `@njit` kernels, tightening core operator parity to `~1e-15`.
- Aligned FSL 6.0.4 and SimNIBS 4.6.0 details: FLIRT endpoint shrinking and `[0.5, 2.0]` scale clamping, FNIRT topology step bounds and identity fast-path forwarding, PPD `grid-constant` corner bounds and non-finite Jacobian guards, TOPUP 3D single-volume support and `b0_threshold = 100.0`, GRE unmasked `b0` unwarping, EDDY z-axis translation and `ApplyLocationReference`, brain-mask 1-ring neighborhood scaling, and lazy stage-0 chained initialization in `rigid.py`/`legacy.py`.
- Fixed lock scoping in `core/runtime.py` `numba_threads` and buffer recovery after submission failure in `core/io.py`.

### Changed

- Streamlined numerical kernel implementations and updated bilingual guides, benchmark records, and release documentation.

[v0.6.0 release notes and upgrade guide](RELEASE_NOTES_v0.6.0.md).

## [0.5.0] - 2026-12-02

### Summary

Reorganized and refactored the package, CLI, and test suite into a clean domain-layered architecture for high cohesion and low coupling while keeping all numerical algorithms and outputs unchanged.

### Changed

- Extracted shared low-level primitives (`io`, `runtime`, `tensor`, `transforms`, `orientation`, `image_ops`, `resampling`, `pipeline`) into `dwi2cond_xp.core`, removing cross-layer reverse dependencies.
- Grouped top-level domain modules into `dwi2cond_xp.dti`, `dwi2cond_xp.simnibs` (merging `simnibs_adapter` and `simnibs_tensor_consumer`), and `dwi2cond_xp.viz`.
- Reorganized `dwi2cond_xp.preprocessing` into `registration/` (with `backends/cuda/` for optional FNIRT/PPD CUDA kernels and merged `flirt_cost`), `distortion/` (splitting `eddy` cleanly into `eddy_gp`, `eddy_warp`, and `eddy`), and `workflows/`.
- Split the monolithic CLI into `dwi2cond_xp.cli` command modules (`dti_commands`, `preprocess_commands`) while preserving the `dwi2cond-xp` entrypoint and lazy public exports.
- Organized the test suite under domain subdirectories (`core/`, `dti/`, `simnibs/`, `viz/`, `preprocessing/`, `release/`).
- Polished bilingual documentation for clarity and readability.

## [0.4.0] - 2026-10-14

### Summary

Corrected gradient and tensor geometry across the pipeline, with CPU and optional CUDA workflow acceleration.

### Fixed

- Corrected legacy motion-gradient rotation and physical vector/tensor component transforms during storage reordering.
- Fixed GRE/TOPUP/EDDY image-handedness handling, physical PPD derivatives, and conductivity bases on oblique grids.
- Separated NIfTI header sampling scales (`pixdim`) from the active world affine.
- Applied the selected eigensystem and basis settings to SimNIBS FEM and lead-field sessions.
- Fixed Windows in-place and hard-link NIfTI writes.
- Verified prepared external fields and completed final QA before publishing `m2m` tensors and provenance.

### Changed

- Reduced redundant preparation, matrix assembly, spline traversal, image I/O, and large temporary arrays.
- Added optional `--fnirt-device cuda` and `--ppd-device cuda` backends (CPU remains the default).
- Preserved solver schedules, stopping criteria, and separate raw/final WLS fits.
- Reorganized bilingual guides and synchronized packaged documentation.

See [v0.4.0 release notes and migration guide](archive/RELEASE_NOTES_v0.4.0.md).

## [0.3.0] - 2026-08-30

### Fixed

- Resolved workflow data-flow, mask, b-vector normalization, derived-map, pre-fitted import, and `m2m` publication issues from the v0.2.0 audit.
- Matched FSL/NewNifti orientation rules, pinned the validated NumPy/Numba stack, and fixed CHARM sentinel and mesh resolution.
- Fixed legacy matrix bases, BET ray endpoints and sampling, and TOPUP coefficient intent metadata.
- Added `stable` and `simnibs46-literal` conductivity eigensystems, explicit singular-VN handling, and stronger FEM execution identity; disabled cache reuse for real FEM solves.

Finding-level details are preserved in the third and fourth review reports and remediation records (scientific baseline `ae5a6a7`).

## [0.2.0] - 2026-08-24

### Added

- Pure-Python implementations of the SimNIBS 4.6 preprocessing paths: legacy motion/eddy correction, GRE fieldmap, TOPUP, and single-shell EDDY.
- Automatic affine and FNIRT nonlinear registration with PPD tensor reorientation.
- Stage provenance, caching, and numerical reference fixtures.

Scientific baseline `20f4092`; findings from the subsequent [algorithm audit](archive/V0.2.0_ALGORITHM_AUDIT_REPORT_2026-08-25.md) were resolved in v0.3.0.

## [0.1.0] - 2026-08-21

### Added

- Two-pass WLS DTI fitting with optional gradient-nonlinearity correction.
- Tensor resampling, reorientation, and `scalar`/`vn`/`dir`/`mc` conductivity mapping.
- SimNIBS fixed-montage and lead-field interfaces, field comparison plots, and QA records.

Scientific baseline `29f98a4`.

## Release history

The v0.1.0–v0.3.0 tags were republished on 2026-08-29 to update documentation and metadata, and the v0.3.0 tag was updated on 2026-08-30 following the fourth algorithm review. All audit reports, remediation records, and tagged baselines are retained in the repository.

[0.6.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.6.0
[0.5.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.5.0
[0.4.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.4.0
[0.3.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.3.0
[0.2.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.2.0
[0.1.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.1.0
