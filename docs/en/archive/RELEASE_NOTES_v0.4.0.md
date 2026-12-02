# v0.4.0 release notes

[English](../../en/archive/RELEASE_NOTES_v0.4.0.md) | [简体中文](../../zh/archive/RELEASE_NOTES_v0.4.0.md)

[Documentation](../README.md) · [Project home](../../../README.md) · [Changelog](../CHANGELOG.md)

Release date: 2026-10-14.

v0.4.0 fixes gradient and tensor coordinate handling across the pipeline and substantially accelerates preprocessing, registration, and QA. CPU remains the default backend, with optional CUDA backends for FNIRT Hessian assembly and PPD tensor reorientation.

## Algorithm fixes

- Legacy motion correction rotates gradients in the same FSL scaled-mm basis as the final motion transforms.
- Storage axis reorientation transforms b-vectors, packed tensors, and column-major gradient-deviation matrices together with the image axes.
- GRE, TOPUP, and EDDY handle positive- and negative-determinant inputs consistently at the internal radiological-grid boundary.
- Affine and dense-warp sampling separate header `pixdim` from the world affine; paths requiring matching scales report an error when they differ.
- PPD and fold QA compute the physical Jacobian using target voxel sizes.
- Conductivity mapping normalizes affine columns individually and passes the selected basis and eigensystem to SimNIBS FEM and lead-field sessions.
- Windows supports writing a NIfTI back onto its input file or hard link.
- External-field QA inspects the prepared field, and final QA completes before publishing the `m2m` tensor and provenance.

## Performance improvements

Raw preparation and WLS reuse invariant matrices and reduce large temporary copies; affine and rigid QA registrations share read-only image pyramids. FNIRT reuses spline traversals and stores the LM working Hessian in CSR format for the CPU PCG solver. PPD, tensor decomposition, and QA run in bounded batches.

Optional CUDA backends perform `float64` Hessian accumulation and batched PPD sampling, Jacobians, eigendecomposition, and rotation, while LM/PCG and file I/O remain on CPU.

## Migration from v0.3.0

| Setting | Default | Comparison option |
| --- | --- | --- |
| Motion rotation of gradients | `--bvec-mode corrected` | `--bvec-mode compat46` |
| Storage components | `--component-mode physical` | `--component-mode simnibs46-literal` |
| PPD Jacobian | `--jacobian-mode physical` | `--jacobian-mode simnibs46-literal` |
| Tensor-to-world basis | `--basis-mode physical` | `--basis-mode simnibs46-literal` |
| Conductivity eigensystem | `--eigensystem-mode stable` | `--eigensystem-mode simnibs46-literal` |
| FNIRT Hessian device | `--fnirt-device cpu` | `--fnirt-device cuda` |
| PPD device | `--ppd-device cpu` | `--ppd-device cuda` |

The `stable` eigensystem was already the default in v0.3.0 and now also applies to SimNIBS FEM and lead-field sessions. Because coordinate handling was corrected, affected tensor and field outputs will change relative to v0.3.0.

`--bvec-mode compat46` omits motion rotation only (storage reorientation still rotates gradients under `--component-mode physical`), and `--jacobian-mode simnibs46-literal` retains physical fold QA. All comparison flags are independent of `strict-fsl`/`robust` validity policies and do not disable GRE/TOPUP/EDDY or publication fixes. See [Inputs](../INPUTS.md) for full details.

## CPU and optional CUDA usage

Install the wheel in Python 3.11 (SimNIBS workflows require SimNIBS 4.6.0; see [Installation](../../../README.md#-installation)).

To enable both CUDA backends on nonlinear registration:

```bash
dwi2cond-xp run-pipeline raw_dwi.nii.gz bvals bvecs m2m_subject workflow_gpu --fnirt-device cuda --ppd-device cuda --workers 8
```

`--fnirt-device cuda` requires Numba CUDA, and `--ppd-device cuda` additionally requires CuPy (neither is bundled in the base wheel). Both flags also apply to `register-t1-nonlinear` and `run-prefit-pipeline`.

## End-to-end benchmark summary

On Linux (8-core Xeon Gold 6230, RTX 2080 Ti), a warm-cache HCP single-shell run (`nomoco`, `grad_dev`, nonlinear T1 registration, QA, and `m2m` publication, with FEM off) took **205.452 s on CPU** (peak host RSS **6.498 GiB**) and **163.342 s on CUDA** (peak host RSS **6.723 GiB**, peak GPU allocation **8.834 GiB**). See [Benchmarks](../BENCHMARKS.md) for stage breakdowns and comparisons with v0.3.0 and FSL 6.0.4.

## Release validation

Linux testing passed **960 tests** (zero skips, including real FSL 6.0.4 and SimNIBS 4.6.0 probes) with **100% statement coverage** (15,364 / 15,364 statements). In the CPU vs. CUDA comparison, 61 of 64 numerical outputs were byte-identical, with brain-tensor relative L2 difference `1.8693e-9`. See [Validation](../VALIDATION.md) for platform checks and numerical reference cases.
