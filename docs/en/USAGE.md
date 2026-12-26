# Command examples

[English](../en/USAGE.md) | [简体中文](../zh/USAGE.md)

[Documentation](README.md) · [Project home](../../README.md)

These examples assume `dwi2cond-xp` is installed. Replace placeholder filenames with your own data; output directories are created automatically. See [Inputs](INPUTS.md) for data and coordinate requirements.

## Complete raw-DWI workflow

Runs legacy motion/eddy correction followed by nonlinear T1 registration, publishing the tensor and provenance to `m2m_subject` after QA passes:

```bash
dwi2cond-xp run-pipeline \
  raw_dwi.nii.gz bvals bvecs m2m_subject workflow_outputs \
  --workers 8
```

## Reverse-phase-encoding data

Prepares TOPUP and EDDY together from a reverse-PE series. Readout time is in seconds, and phase-encoding directions refer to internal FSL axes:

```bash
dwi2cond-xp run-pipeline \
  raw_dwi.nii.gz bvals bvecs m2m_subject workflow_outputs \
  --preprocessing-mode eddy \
  --reverse-phase-encoding reverse_pe_4d.nii.gz \
  --readout-seconds 0.05 --phase-encoding-direction y --workers 8
```

## Pre-fitted tensor

Imports a tensor ordered `Dxx, Dxy, Dxz, Dyy, Dyz, Dzz` and runs T1 registration, QA, and publication:

```bash
dwi2cond-xp run-prefit-pipeline \
  DTI_tensor.nii.gz m2m_subject workflow_outputs --workers 8
```

## `nomoco` preparation

Use when motion, eddy-current, and susceptibility corrections are unnecessary or already completed externally:

```bash
dwi2cond-xp preprocess-nomoco \
  raw_dwi.nii.gz bvals bvecs nomoco_outputs \
  --workers 8
```

Writes tensor, FA, SSE, brain and validity masks, and `nomoco_qa.json`. Aligned `b0` volumes are used to build the reference image and mask without transforming the diffusion volumes.

## Legacy motion/eddy correction

Runs two-pass correction with motion-aware gradient rotation:

```bash
dwi2cond-xp preprocess-legacy \
  raw_dwi.nii.gz bvals bvecs legacy_outputs \
  --workers 8 --bvec-mode corrected
```

Writes the corrected DWI, final per-volume transforms, `nodif`, brain mask, tensor maps, and `legacy_qa.json`. Use `--bvec-mode compat46` to skip motion rotation, and `--component-mode simnibs46-literal` only when comparing storage-component handling against upstream SimNIBS.

## GRE fieldmap

Prepares an unwrapped `rad/s` fieldmap and passes the resulting displacement field to legacy correction:

```bash
dwi2cond-xp prepare-fieldmap \
  magnitude.nii.gz field_rads.nii.gz nodif_brain.nii.gz fieldmap_out \
  --dwell-ms 0.5 --phase-encoding-direction y- --workers 8
dwi2cond-xp preprocess-legacy \
  raw_dwi.nii.gz bvals bvecs legacy_outputs \
  --fieldmap-displacement fieldmap_out/displacement_world_mm.nii.gz \
  --fieldmap-corrected-mask fieldmap_out/corrected_mask.nii.gz --workers 8
```

Dwell time is in milliseconds; the displacement output is in signed world millimetres and pairs with its corrected mask. Wrapped phase maps should be unwrapped externally first.

## Standalone TOPUP

Estimates susceptibility distortion from matching forward and reverse `b0` images:

```bash
dwi2cond-xp prepare-topup \
  forward_b0.nii.gz reverse_b0.nii.gz topup_out \
  --readout-seconds 0.05 --phase-encoding-direction y --workers 8
```

Writes the Hz field, spline coefficients, motion parameters, corrected images, mask, and QA. `topup_fieldcoef.nii.gz` and `topup_movpar.txt` form an FSL-compatible prefix bundle. Supported PE directions are `x`, `x-`, `y`, and `y-`.

## Standalone EDDY

Runs single-shell EDDY with an optional TOPUP susceptibility field:

```bash
dwi2cond-xp prepare-eddy \
  raw_dwi.nii.gz bvals bvecs brain_mask.nii.gz eddy_out \
  --readout-seconds 0.05 --phase-encoding-direction y --workers 8 \
  --susceptibility-field topup_out/field_hz.nii.gz
```

Omit `--susceptibility-field` to run without TOPUP. Outputs include corrected and prediction-replaced DWI, 16 parameters per volume, rotated gradients, outlier and shell-alignment files, iteration logs, and QA.

## Fit preprocessed DWI

Fits a tensor using a same-grid mask, matching gradients, and optional gradient-deviation volume:

```bash
dwi2cond-xp fit-dti \
  preprocessed_dwi.nii.gz bvals bvecs brain_mask.nii.gz tensor_dwi.nii.gz \
  --grad-dev grad_dev.nii.gz \
  --workers 8 \
  --valid-mask-out tensor_valid_mask.nii.gz \
  --qa-json tensor_fit_qa.json
```

For multishell data, select one shell explicitly; near-zero b-values can be included with `--b0-threshold` (see [Inputs](INPUTS.md)).

## Apply an existing alignment

When external processing has already aligned DWI and T1 world coordinates:

```bash
dwi2cond-xp register-tensor \
  tensor_dwi.nii.gz m2m_subject/T1.nii.gz \
  m2m_subject/DTI_coregT1_tensor.nii.gz \
  --source-mask tensor_valid_mask.nii.gz \
  --assume-aligned \
  --qa-json tensor_registration_qa.json
```

Otherwise pass an input-world-to-reference-world affine with `--world-transform`, or estimate registration with `register-t1`.

## Automatic affine registration

Estimates FA-to-T1 alignment and writes registered tensors and QA:

```bash
dwi2cond-xp register-t1 dti_outputs m2m_subject t1_registration_outputs \
  --mode affine --workers 8
```

## Fixed-montage FEM

Previews a C3–C4 tDCS configuration without running the solver:

```bash
dwi2cond-xp simulate-tdcs m2m_subject simulation_outputs \
  --mode vn \
  --anode C3 --cathode C4 --current-ma 1 \
  --shape rect --dimensions 50 50 --thickness 4 \
  --solver pardiso --volume-tissues 1 2 3 \
  --cpus 8 --dry-run
```

Remove `--dry-run` to solve, using separate output directories for `scalar`, `vn`, `dir`, and `mc`. Each run exports a T1-grid vector NIfTI (`Ex, Ey, Ez`) masked to WM/GM/CSF (labels 1, 2, 3), with magnitude `sqrt(Ex^2 + Ey^2 + Ez^2)`.

## Compare electric fields

Plots all four vector fields on a shared symmetric component scale:

```bash
dwi2cond-xp compare-fields \
  scalar_E.nii.gz vn_E.nii.gz dir_E.nii.gz mc_E.nii.gz \
  m2m_subject/T1.nii.gz m2m_subject/final_tissues.nii.gz \
  electric_field_xyz_3x4.png \
  --view components --plane axial --mask-labels 1 2 3
```

Rows show `Ex`, `Ey`, and `Ez`; columns show `scalar`, `vn`, `dir`, and `mc`, sliced at the largest brain-mask area. See [SimNIBS integration](USAGE.md) for lead-field output conventions.

## CPU and CUDA

CPU is the default. To enable both optional CUDA backends during nonlinear registration:

```bash
dwi2cond-xp run-pipeline raw_dwi.nii.gz bvals bvecs m2m_subject workflow_gpu --fnirt-device cuda --ppd-device cuda --workers 8
```

Both `--fnirt-device cuda` (separable spline Hessian assembly and GPU-resident diagonal PCG) and `--ppd-device cuda` (single-kernel fused PPD) require Numba CUDA and CuPy; NIfTI file writes remain on CPU. These options also apply to `register-t1-nonlinear` and `run-prefit-pipeline`. See [Reproducibility](REPRODUCIBILITY.md) for dependency details.

## SimNIBS 4.6 integration

Simulation commands operate on a complete SimNIBS 4.6 CHARM head model (`m2m_<subject>`). The tensor-processing core runs without SimNIBS, whereas mesh conductivity mapping, FEM, and lead-field workflows require SimNIBS 4.6.0.

### Head model inputs

Simulations require the head mesh, T1 image, `final_tissues.nii.gz`, and an EEG cap file. Anisotropic modes additionally require `DTI_coregT1_tensor.nii.gz` on the T1 grid. If the default subject mesh filename is absent and the directory contains a single `.msh` file, it is passed explicitly to the SimNIBS session.

### Fixed-montage tDCS

`simulate-tdcs` creates a SimNIBS `SESSION` (defaulting to the Pardiso solver) and writes each conductivity mode to its own output directory with a manifest. The selected eigensystem and tensor basis are applied via an instance-local adapter without altering installed SimNIBS modules.

The exported T1-grid vector electric field is ordered `Ex, Ey, Ez` along the last axis and masked to WM, GM, and CSF (labels 1, 2, and 3; voxels outside these tissues are zero). See [Usage](USAGE.md) for dry-run and solve examples.

### Lead field

`simulate-leadfield` configures `TDCSLEADFIELD` for `scalar`, `vn`, `dir`, or `mc`. The native HDF5 array has shape `(N_basis, N_spatial, 3)`: the first electrode in the cap serves as the reference, and each remaining electrode provides a 1 A basis.

Optional NumPy export reshapes the matrix to `(N_spatial * 3, N_basis)` and writes a JSON manifest recording electrode order, reference electrode, units, spatial sampling, component order, tensor path, mode, and solver. ROI and avoid masks are saved as separate Boolean `.npy` files while preserving mesh labels.

Interfaces and output formats are covered by automated tests; full-subject all-electrode lead-field benchmarks have not yet been collected. See [Validation](VALIDATION.md) for recorded FEM and numerical results.
