# Input files and coordinates

[English](en/INPUTS.md) | [简体中文](zh/INPUTS.md)

[Documentation](en/README.md) · [Project home](../README.md)

`dwi2cond-xp` accepts raw single-shell DWI, preprocessed DWI, or a pre-fitted six-component tensor. Choose the entry point that matches how far your data have already been processed.

## Required files

| Input | Requirements |
| --- | --- |
| DWI | Finite 4-D NIfTI with b-values and b-vectors in matching volume order |
| Gradients | One b-value and one vector per volume; b-vectors may be `3×N` or `N×3` |
| Brain mask | Same spatial shape and affine as the image it masks |
| Gradient deviation | Optional 9-component HCP/FSL `grad_dev` volume on the original DWI grid |
| Fitted tensor | Finite `(X, Y, Z, 6)` NIfTI ordered as `Dxx, Dxy, Dxz, Dyy, Dyz, Dzz` |
| Head model | SimNIBS 4.6 CHARM `m2m_<subject>` directory containing T1 and segmentation outputs |

The tensor model fits `b=0` volumes together with one nonzero shell. For multishell acquisitions, select a single shell first with `select-shell` or `fit-dti --shell`. Standalone `fit-dti --b0-threshold` can include near-zero b-values, whereas raw-DWI pipeline commands select exact `b=0`. Shell selection is independent of the `strict-fsl` and `robust` fitting policies.

## Raw DWI without motion or distortion correction (`nomoco`)

`preprocess-nomoco` aligns `b0` volumes to build the reference image and brain mask, then fits the DWI directly without applying motion, eddy-current, or susceptibility corrections to the diffusion volumes. Use this path when your data do not require correction or have already been corrected externally.

Storage reorientation follows FSL/NewNifti `float32` Gram–Schmidt and signed-permutation rules. By default, physical component handling transforms b-vectors and column-major `grad_dev` matrices into the reoriented FSL basis. The nonnegative signal floor is applied at the final fitting stage.

Uncompressed `float32` `.nii` files that are already in canonical orientation with finite, nonnegative values are memory-mapped directly after blockwise validation. All other inputs (including `.nii.gz`) are normalized once into `DWIforfit.nii`. The chosen I/O path is logged in `nomoco_qa.json`.

## Motion and distortion correction

### Legacy correction

`preprocess-legacy` runs two 6/12-DOF correction passes, aligns the corrected diffusion mean to `nodif`, and uses direct 6-DOF `b0` registrations. It then composes the transforms and performs a single final sinc interpolation per original volume.

The default `--bvec-mode corrected` applies the finite-strain rotation of each final motion affine in the FSL scaled-mm basis and renormalizes nonzero-shell vectors. `--bvec-mode compat46` omits motion rotation (storage-axis reorientation still rotates vectors unless `--component-mode simnibs46-literal` is also set).

### GRE fieldmap

`prepare-fieldmap` takes a magnitude image, an unwrapped fieldmap in radians per second, and a `b0` brain image, together with `--dwell-ms` and the phase-encoding direction. Optional masks must match their respective image grids. Wrapped Siemens phase images should be unwrapped externally beforehand.

The generated displacement field has shape `(X, Y, Z, 3)` in signed NIfTI-world millimetres on the DWI grid. Pass it and its corrected mask to `preprocess-legacy --fieldmap-displacement`, or let `run-pipeline` prepare both directly from the GRE inputs.

### Reverse-PE TOPUP and EDDY

`prepare-topup` takes two finite 3-D `b0` images with identical shape and affine, a positive readout time, and a phase-encoding direction in `x`, `x-`, `y`, or `y-` (matching the SimNIBS 4.6 / FSL 6.0.4 TOPUP workflow).

`prepare-eddy` takes a single-shell DWI, matching gradients, a same-grid brain mask, and a positive readout time. Without TOPUP, EDDY also supports `z` and `z-`. An optional susceptibility field must be finite, in Hz, and on the DWI grid.

When given a 4-D reverse-PE series, `run-pipeline` handles storage reorientation, rigid alignment and averaging, TOPUP estimation, EDDY mask creation from the first corrected `b0`, and EDDY execution (for `x`/`y` phase-encoding directions). Without reverse-PE data, it builds an exact-`b0` mean and a BET `f=0.2` mask; `--dwi-brain-mask` overrides this mask and is logged in the manifest.

Phase-encoding flags refer to FSL internal axes after storage reorientation rather than raw NIfTI/BIDS `i/j/k` axes. See [Usage](en/USAGE.md) for examples.

## Preprocessed DWI and fitted tensors

When calling `fit-dti`, provide motion- and distortion-corrected DWI along with gradients that already reflect any motion rotations, keeping the DWI, gradients, and mask aligned.

`run-prefit-pipeline` imports a six-component tensor, reorients storage axes while preserving physical tensor directions, decomposes the tensor, and runs T1 registration and QA. Include the fitting validity mask when available.

## Coordinates and compatibility options

| Option | Default | Comparison behavior |
| --- | --- | --- |
| `--bvec-mode` | `corrected` | `compat46` omits motion-induced gradient rotation |
| `--component-mode` | `physical` | `simnibs46-literal` reorders storage without transforming components |
| `--jacobian-mode` | `physical` | `simnibs46-literal` uses per-voxel PPD derivatives |
| `--basis-mode` | `physical` | `simnibs46-literal` uses upstream affine normalization |
| `--eigensystem-mode` | `stable` | `simnibs46-literal` uses the upstream general eigensolver |

These flags are independent of one another and of the validity policy (`strict-fsl` raises errors on invalid fits or unsafe warps; `robust` excludes invalid fit voxels, zero-fills unsafe warp locations, and logs them in QA).

## T1 alignment

`register-t1` estimates an affine transform from `DTI_FA.nii.gz` to T1 and maps `DTI_tensor.nii.gz` onto the T1 grid. It requires CHARM `T1.nii.gz`, `segmentation/labeling.nii.gz`, `segmentation/T1_bias_corrected.nii.gz`, and `final_tissues.nii.gz` (optional `DTI_sse.nii.gz` enables SSE QA). Affine mode runs 12-DOF registration with an independent 6-DOF QA transform; rigid mode uses 6 DOF.

`register-tensor` applies a supplied 4×4 input-world-to-reference-world affine without estimating one. Only pass `--assume-aligned` when external processing has confirmed that DWI and T1 already share world coordinates (images from the same subject are not automatically aligned).

`register-t1-nonlinear` runs the SimNIBS 4.6 FNIRT schedule and PPD reorientation, applying the required brain mask after PPD. It writes spline coefficients, deformation field, Jacobians, registered tensor/FA/V1, validity mask, and QA; folded or near-singular regions follow the selected validity policy.

FSL-style sampling uses header `pixdim`, whereas world coordinates use the active affine. Affine and dense-warp paths handle differing `pixdim` and affine scales; raw preprocessing and FNIRT require them to match (resample mismatched inputs beforehand). Physical PPD computes millimetre displacement derivatives using target voxel sizes, and fold QA uses the physical Jacobian in both PPD modes. The physical conductivity basis normalizes affine columns separately and rejects shear.

## CHARM outputs and conductivity

All T1 workflows require `final_tissues.nii.gz` (even with FEM disabled) and write the final T1-grid tensor to `m2m_<subject>/DTI_coregT1_tensor.nii.gz`. The diffusion brain mask covers CHARM tissue labels 1–499.

FEM simulations also require an EEG cap and a head mesh; if the standard subject mesh filename is absent and exactly one mesh exists in the directory, it is passed explicitly to SimNIBS (see [SimNIBS integration](en/SIMNIBS_INTEGRATION.md)).

For `tensor-to-mesh`, nonzero singular `vn` tensors raise an error by default; `--vn-singular-policy regularize` explicitly repairs their spectrum before standard safety clamping and logs the repaired count. See [Conductivity models](en/CONDUCTIVITY.md) for equations and policies.
