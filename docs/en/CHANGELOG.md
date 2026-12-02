# Changelog

[English](../en/CHANGELOG.md) | [简体中文](../zh/CHANGELOG.md)

[Documentation](README.md) · [Project home](../../README.md)

Notable changes are listed by release. Detailed test results and timings live in [Validation](VALIDATION.md) and [Benchmarks](BENCHMARKS.md).

## [Unreleased]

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

[0.5.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.5.0
[0.4.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.4.0
[0.3.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.3.0
[0.2.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.2.0
[0.1.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.1.0
