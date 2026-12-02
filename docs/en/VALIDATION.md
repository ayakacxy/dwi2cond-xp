# Validation

[English](../en/VALIDATION.md) | [简体中文](../zh/VALIDATION.md)

[Documentation](README.md) · [Project home](../../README.md)

This page summarizes test coverage, numerical verification against FSL 6.0.4 and SimNIBS 4.6.0, and CPU/CUDA agreement by release and processing stage. Runtime measurements are reported separately in [Benchmarks](BENCHMARKS.md).

## v0.4.0 validation — 2026-10-14

| Check | Result | Configuration |
| --- | --- | --- |
| Linux release suite | 948 main + 12 montage tests passed (0 skipped) | Local FSL 6.0.4 and SimNIBS 4.6.0 reference probes enabled |
| Statement coverage | 15,364 / 15,364 statements (100%) | Cold Numba caches plus synthetic TOPUP, EDDY, and FNIRT CLI runs |
| Linux / macOS / Windows CI | 902 main + 12 montage tests passed per platform | 46 optional FSL/SimNIBS reference tests skipped when tools are absent |
| Conductivity adapter | 30 passed with SimNIBS; 18 passed, 12 skipped without | Includes 4 independent mathematical reference cases |
| CUDA backend unit tests | 36 device-free tests passed | Covers kernel math and error handling; see GPU run below |

The release also passed package build, installation, version-sync, CodeQL, and dependency checks, and the published wheel and source archive were verified against their SHA-256 checksums.

## CPU vs. CUDA agreement

In the end-to-end Linux run (RTX 2080 Ti, single-shell HCP input, `nomoco`, gradient-deviation correction, nonlinear T1 registration, QA, and `m2m` publication, with FEM off), the CPU run executed with optional GPU imports disabled.

- **Artifact agreement**: 61 of 64 numerical artifacts were byte-identical between CPU and CUDA, including masks, FNIRT spline coefficients, dense deformation fields, and LM logs.
- **Tensor and FA**: Brain-tensor relative L2 difference was `1.8693e-9`; final FA maximum absolute difference was `8.7172e-7`.
- **Principal direction (`V1`)**: Across all non-degenerate anisotropic voxels (`FA > 0.1` in both runs and relative principal-eigenvalue gap `> 1e-5`, sign-invariant), the P99 axial angle difference was `1.2074e-6` degrees.

Full timing conditions and stage breakdowns are reported in [Benchmarks](BENCHMARKS.md).

## Numerical reference checks against FSL 6.0.4

Synthetic regression tests compare each preprocessing and registration path against real FSL 6.0.4 outputs:

| Stage | Recorded agreement |
| --- | --- |
| Storage orientation | High-obliquity counterexample and all 48 signed permutations match FSL's discrete orientation decision |
| WLS with `grad_dev` | Synthetic tensor max / mean absolute differences: `1.16e-10` / `8.26e-12` |
| GRE transform composition | Non-identity 90° `premat` plus 1-voxel shift is array-exact on the `9×9×3` trilinear fixture |
| TOPUP | Field and corrected-pair relative L2: `0.00430` / `0.00161` |
| EDDY | All 4 injected bad slices detected with 0 false positives; interior DWI / tensor relative L2: `0.0035352` / `0.0060714` |
| FNIRT | Corrected-image / displacement-field relative L2: `0.001298916` / `0.175488519`; max field-component difference: `0.994548967 mm` |

Because the FNIRT optimizer runs independently from FSL's C++ solver, small nonzero field differences remain. Additional regression tests cover storage permutations, both image handednesses, non-1-mm PPD, `pixdim`/affine scale mismatches, SimNIBS conductivity adapters, and publication rollback. As in FSL `dtifit`, unconstrained WLS can produce negative eigenvalues or `FA > 1` in noisy voxels.

## FEM and lead-field verification

An earlier private-subject study ran CHARM and C3–C4 1 mA Pardiso solves for `scalar`, `vn`, `dir`, and `mc`, producing finite vector fields masked to WM, GM, and CSF. On the scalar model, Pardiso vs. Hypre differed by at most `2.98e-8 V/m` (relative L2 `6.28e-9`).

Subsequent FEM composition updates were verified against SimNIBS 4.6 `SESSION._prepare()` together with adapter, construction, and publication tests without repeating the full subject solve. Lead-field tests verify session setup, reference-electrode handling, and HDF5/NumPy export formats; full-subject all-electrode lead-field benchmarks remain future work.

## Historical baseline records

- **v0.3.0 baseline (`ae5a6a7`)**: Passed 666 main tests, 12 montage tests, and synthetic TOPUP/EDDY/FNIRT CLI checks with 100% statement coverage (13,663 / 13,663 statements).
- **Early HCP WLS study**: Across 881,299 masked voxels (881,194 valid, 105 zeroed), tensor relative L2 against FSL was `4.18e-6`, with max / mean / P99 absolute differences of `2.43e-6` / `4.78e-10` / `2.10e-9` over 5,287,164 valid entries.
- **2026-08-23 nonlinear study**: Displacement-vector mean / P99 / max differences were `0.0130` / `0.0626` / `0.1828 mm`, tensor relative L2 was `0.00631`, support Dice was `0.99962`, and `V1` mean / P99 angle differences were `0.343°` / `3.104°`. Feeding the identical FSL warp into Python PPD reduced tensor relative L2 to `1.51e-6`, confirming that most of the difference arises from independent warp optimization.
- **Dated algorithm reviews**: Finding-level records and fixes are preserved in the [v0.2.0 audit](archive/V0.2.0_ALGORITHM_AUDIT_REPORT_2026-08-25.md), [third v0.3.0 review](archive/V0.3.0_THIRD_FRESH_INDEPENDENT_ALGORITHM_REAUDIT_REPORT_2026-08-29.md), and [fourth v0.3.0 review](archive/V0.3.0_FOURTH_FRESH_INDEPENDENT_ALGORITHM_REAUDIT_REPORT_2026-08-30.md).

## Scope

Real-data results come primarily from one private HCP subject, and reference checks target the SimNIBS 4.6 preprocessing and registration presets rather than arbitrary FSL configurations. No source images or subject derivatives are distributed. See [Inputs](INPUTS.md) for supported inputs and coordinate conventions.
