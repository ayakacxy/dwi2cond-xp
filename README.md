<div align="center">

# dwi2cond-xp

Cross-platform, FSL-free DTI-to-conductivity workflows for SimNIBS 4.6.

[![Release](https://img.shields.io/github/v/release/ayakacxy/dwi2cond-xp?display_name=tag&sort=semver)](https://github.com/ayakacxy/dwi2cond-xp/releases/latest)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![SimNIBS 4.6](https://img.shields.io/badge/SimNIBS-4.6.0-6D4AFF.svg)](docs/en/USAGE.md)
[![CUDA: Optional FP64](https://img.shields.io/badge/CUDA-Optional_FP64-76B900.svg?logo=nvidia&logoColor=white)](docs/en/REPRODUCIBILITY.md#cpu-and-optional-cuda)
[![License: GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-blue.svg)](LICENSE)

![Linux](https://img.shields.io/badge/Linux-FCC624?logo=linux&logoColor=black)
![macOS](https://img.shields.io/badge/macOS-000000?logo=apple&logoColor=white)
![Windows](https://img.shields.io/badge/Windows-0078D6?logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxNCAxNCIgZmlsbD0id2hpdGUiPjxwYXRoIGQ9Ik0wIDJsNS44LS44djUuNUgwVjJ6bTYuNS0uOUwxNCAwdjYuN0g2LjVWMS4xek0wIDcuM2g1Ljh2NS41TDAgMTJWNy4zem02LjUgMEgxNFYxNGwtNy41LTEuMVY3LjN6Ii8%2BPC9zdmc%2B)

[English](README.md) | [简体中文](README.zh-CN.md) · [Documentation](docs/en/README.md) · [Benchmarks](docs/en/BENCHMARKS.md) · [Validation](docs/en/VALIDATION.md) · [Release notes](docs/en/RELEASE_NOTES_v0.6.0.md)

🧠 **DTI fitting** · ⚡ **FSL-free Numba CPU** · 🧭 **Tensor reorientation** · ⚡ **Anisotropic FEM** · 🖥️ **Optional CUDA**

</div>

## 📚 Contents

- [Performance at a glance](#-performance-at-a-glance)
- [Scope](#-scope)
- [Conductivity modes](#-conductivity-modes)
- [Installation](#-installation)
- [Input files and coordinates](#-input-files-and-coordinates)
- [Minimal workflow](#-minimal-workflow)
- [Voxel-level comparison](#-voxel-level-comparison)
- [Lead-field support](#-lead-field-support)
- [Validation evidence](#-validation-evidence)
- [Roadmap](#-roadmap)
- [Documentation and community](#-documentation-and-community)
- [Citation and license](#-citation-and-license)

`dwi2cond-xp` converts single-shell diffusion MRI into anisotropic conductivity tensors for SimNIBS 4.6 and exposes matching FEM and lead-field interfaces. It accepts raw DWI, preprocessed DWI, or pre-fitted diffusion tensors, and runs in Python without requiring FSL.

The default backend is pure Python accelerated with Numba, running natively across Linux, macOS, and Windows with `float32` volume storage and strict IEEE-754 `float64` computation (`fastmath=False`). Optional CUDA acceleration is available for nonlinear FNIRT registration and PPD tensor reorientation on NVIDIA GPUs. Installation and common commands are outlined below; see the [usage guide](docs/en/USAGE.md) for the full CLI reference.

## ⚡ Performance at a glance

End-to-end HCP single-shell workflow (`145×174×145×108` DWI with gradient-deviation correction, `nomoco`, nonlinear T1 registration onto `260×311×260` T1, QA, and `m2m` tensor publication; FEM disabled) measured on Linux (Intel Xeon Gold 6230, 8 physical CPU cores, NVIDIA RTX 2080 Ti, warm JIT cache):

| Version / Backend | Elapsed time | Speedup vs v0.4.0 / v0.5.0 | Speedup vs FSL | Peak host RSS | Peak GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| **v0.6.0 CPU** | **120.42 s** | **1.71×** (-41.4%) | **10.71×** | **5.78 GiB** | — |
| **v0.6.0 CUDA** | **117.27 s** | **1.39×** (-28.2%) | **11.00×** | **6.01 GiB** | **0.96 GiB** (-89.2%) |
| v0.4.0 / v0.5.0 CPU | 205.45 s | 1.00× | 6.28× | 6.50 GiB | — |
| v0.4.0 / v0.5.0 CUDA | 163.34 s | 1.00× | 7.90× | 6.72 GiB | 8.83 GiB |
| v0.3.0 CPU | 564.41 s | — | 2.29× | 25.47 GiB | — |
| SimNIBS 4.6 / FSL 6.0.4 | 1290.07 s | — | 1.00× | 3.79 GiB | — |

In `v0.6.0`, the default CPU workflow runs 43 s faster than `v0.4.0`/`v0.5.0` CUDA while reducing host memory to a single-process footprint (`5.78 GiB`), and the optional CUDA backend lowers peak VRAM by 89.2% (`8.83 → 0.96 GiB`) while running FNIRT Hessian assembly, diagonal PCG, and fused PPD directly on the GPU. Full stage breakdowns, operator benchmarks, and FSL numerical comparisons are in [Benchmarks](docs/en/BENCHMARKS.md) and the [v0.6.0 release notes](docs/en/RELEASE_NOTES_v0.6.0.md).

## 🧭 Scope

```text
raw or preprocessed single-shell DWI, or a fitted diffusion tensor
  -> preprocessing and two-pass WLS fitting
  -> T1 registration and tensor reorientation
  -> QA and publication to the CHARM m2m directory
  -> scalar / vn / dir / mc conductivity mapping
  -> SimNIBS FEM or lead-field calculation
```

Supported preprocessing paths match the SimNIBS 4.6 workflows: `nomoco`, two-pass legacy motion/eddy correction, GRE fieldmap correction, reverse-PE TOPUP, and single-shell EDDY. T1 registration supports affine alignment and the SimNIBS 4.6 FNIRT/PPD nonlinear schedule.

The tensor-processing core relies on Python, NumPy, SciPy, NiBabel, Numba, and h5py. Mesh conductivity, FEM, and lead-field workflows require SimNIBS 4.6.0. FSL is needed only if you wish to run optional numerical reference comparisons.

## 🧩 Conductivity modes

| Mode | Meaning |
| --- | --- |
| `scalar` | Fixed scalar conductivity per tissue; does not use DTI. |
| `vn` | Preserves tensor direction and anisotropy ratio while normalizing the local determinant to the tissue reference conductivity. Recommended default for anisotropic modeling. |
| `dir` | Preserves direction, anisotropy ratio, and spatial intensity variation, scaled by a single global calibration factor. |
| `mc` | Locally isotropic tensors sharing the same spatially varying geometric-mean conductivity as `dir`; useful as a control for intensity variation without directional anisotropy. |

### Implemented equations

The equations below match the conductivity mappings implemented in SimNIBS 4.6. For element or voxel $`i`$ in anisotropic tissue $`t`$, write the repaired diffusion tensor as

$$
\mathbf D_i = \mathbf V_i\mathrm{diag}
(d_{i1},d_{i2},d_{i3})\mathbf V_i^{\mathsf T},
\qquad d_{i1}\ge d_{i2}\ge d_{i3}>0,
$$

where $`\mathbf V_i`$ holds the principal directions, $`\sigma_t`$ is the reference scalar conductivity of tissue $`t`$, and $`w_i`$ is the tetrahedron volume (or $`1`$ for unweighted voxel calculations).

#### `vn`: volume-normalized anisotropic mapping

With local geometric mean $`g_i=(d_{i1}d_{i2}d_{i3})^{1/3}`$, the mapping is

$$
\boldsymbol\Sigma_i^{\mathrm{vn}}
=\sigma_t\mathbf V_i
\mathrm{diag}\left(
\frac{d_{i1}}{g_i},\frac{d_{i2}}{g_i},\frac{d_{i3}}{g_i}
\right)\mathbf V_i^{\mathsf T},
\qquad
\det\left(\boldsymbol\Sigma_i^{\mathrm{vn}}\right)^{1/3}=\sigma_t.
$$

`vn` preserves principal directions and relative anisotropy while fixing the local geometric-mean conductivity to the tissue reference value [3,4].

#### `dir`: directly scaled anisotropic mapping

For each anisotropic tissue, compute the volume-weighted tensor scale

$$
m_t=
\left(
\frac{\sum_{i\in t}w_i\det(\mathbf D_i)}
     {\sum_{i\in t}w_i}
\right)^{1/3}.
$$

A single global factor $`s`$ is then fitted jointly across all anisotropic tissues:

$$
s=\underset{a}{\mathrm{argmin}}
\sum_t(am_t-\sigma_t)^2
=\frac{\sum_t\sigma_t m_t}{\sum_t m_t^2},
\qquad
\boldsymbol\Sigma_i^{\mathrm{dir}}=s\mathbf D_i.
$$

This retains DTI-derived direction, anisotropy, and spatial magnitude variations [1,2,4].

#### `mc`: mean-conductivity control

`mc` uses the same global factor $`s`$ as `dir`, replacing each local tensor with an isotropic tensor of equal determinant:

$$
\boldsymbol\Sigma_i^{\mathrm{mc}}
=\det\left(\boldsymbol\Sigma_i^{\mathrm{dir}}\right)^{1/3}\mathbf I
=s\det(\mathbf D_i)^{1/3}\mathbf I.
$$

This isolates spatial variation in mean conductivity from directional anisotropy [4].

All three modes enforce SimNIBS-compatible eigenvalue, maximum-conductivity, and anisotropy-ratio bounds; tissues outside the anisotropic set use $`\boldsymbol\Sigma_i=\sigma_t\mathbf I`$. In `vn`, normalization and bound clamping are applied in two passes, so clamping on the second pass can slightly shift the exact determinant equality above.

Degenerate inputs are handled explicitly by mode:

- **Singular `vn` tensors**: A nonzero rank-deficient tensor has zero determinant and cannot be volume-normalized, so `vn` raises an error by default. Passing `tensor-to-mesh --vn-singular-policy regularize` projects singular spectra to the configured anisotropy bound before the standard safety passes and logs the repaired count in QA.
- **All-zero `dir`/`mc` tissues**: With default intensity calibration (`correct_intensity=True`), an all-zero anisotropic tissue leaves the global scale undefined and raises an error. Passing `--no-correct-intensity` switches to the uncalibrated safety path.
- **Eigensystem and coordinate basis**: All workflows default to `--eigensystem-mode stable` (symmetric `eigh`, guaranteeing an orthogonal basis even for repeated eigenvalues) and `--basis-mode physical` (normalizing affine columns individually for oblique, anisotropic voxels while rejecting shear). Both have `--*-mode simnibs46-literal` options for direct upstream comparison. During FEM and lead-field runs, these settings are injected per `SESSION` instance without modifying the installed SimNIBS package.

References:

1. Tuch DS, Wedeen VJ, Dale AM, George JS, Belliveau JW. *Conductivity tensor
   mapping of the human brain using diffusion tensor MRI*. PNAS. 2001;
   98(20):11697-11701. [doi:10.1073/pnas.171473898](https://doi.org/10.1073/pnas.171473898)
2. Rullmann M, Anwander A, Dannhauer M, Warfield SK, Duffy FH, Wolters CH.
   *EEG source analysis of epileptiform activity using a 1 mm anisotropic
   hexahedra finite element head model*. NeuroImage. 2009;44(2):399-410.
   [doi:10.1016/j.neuroimage.2008.09.009](https://doi.org/10.1016/j.neuroimage.2008.09.009)
3. Güllmar D, Haueisen J, Reichenbach JR. *Influence of anisotropic electrical
   conductivity in white matter tissue on the EEG/MEG forward and inverse
   solution. A high-resolution whole head simulation study*. NeuroImage.
   2010;51(1):145-163.
   [doi:10.1016/j.neuroimage.2010.02.014](https://doi.org/10.1016/j.neuroimage.2010.02.014)
4. Opitz A, Windhoff M, Heidemann RM, Turner R, Thielscher A. *How the brain
   tissue shapes the electric field induced by transcranial magnetic
   stimulation*. NeuroImage. 2011;58(3):849-859.
   [doi:10.1016/j.neuroimage.2011.06.069](https://doi.org/10.1016/j.neuroimage.2011.06.069)

Implementation details for SimNIBS's upstream mapping are described in the official [dwi2cond documentation](https://simnibs.github.io/simnibs/build/html/documentation/command_line/dwi2cond.html).

## 🐍 Installation

`dwi2cond-xp` targets Python 3.11. To add it to an existing SimNIBS 4.6.0 environment without altering its dependencies, download the wheel from the [v0.6.0 Release page](https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.6.0) and run:

```bash
conda activate simnibs
python -c "import simnibs; assert simnibs.__version__ == '4.6.0'"
python -m pip install --no-deps dwi2cond_xp-0.6.0-py3-none-any.whl
dwi2cond-xp --help
```

To create a dedicated full-workflow environment from source:

```bash
conda env create -f environment.yml
conda activate dwi2cond-xp-simnibs46
python -m pip install -e .
```

If you only need the tensor-processing core (without SimNIBS FEM or lead fields), run `python -m pip install .` in any Python 3.11 environment. Optional CUDA packages are installed separately. See [Reproducibility](docs/en/REPRODUCIBILITY.md) for full setup and GPU instructions.

## 📥 Input files and coordinates

- **DWI and gradients**: 4-D DWI, b-values, and b-vectors must follow the same volume order. The DTI model fits `b=0` plus one nonzero shell; extract a single shell first for multishell acquisitions.
- **Masks and `grad_dev`**: Brain masks and optional 9-component HCP/FSL `grad_dev` volumes must match their corresponding image grids.
- **Pre-fitted tensors**: Finite `(X, Y, Z, 6)` NIfTI volumes ordered as `Dxx, Dxy, Dxz, Dyy, Dyz, Dzz`.
- **Coordinate defaults**: Gradient rotation, storage-axis reorientation, PPD, and tensor-basis modes all preserve physical directions by default; upstream comparison modes are available as explicit flags.
- **T1 registration**: Requires a complete CHARM `m2m_<subject>` directory and writes `DTI_coregT1_tensor.nii.gz` onto the T1 grid.

See [Input files and coordinates](docs/en/INPUTS.md) for phase-encoding conventions, supported distortion corrections, and coordinate options.

## 🚀 Minimal workflow

Default end-to-end run (legacy motion/eddy correction + nonlinear T1 registration):

```bash
dwi2cond-xp run-pipeline \
  raw_dwi.nii.gz bvals bvecs m2m_subject workflow_outputs \
  --workers 8
```

With reverse phase-encoding data (TOPUP + EDDY):

```bash
dwi2cond-xp run-pipeline \
  raw_dwi.nii.gz bvals bvecs m2m_subject workflow_outputs \
  --preprocessing-mode eddy \
  --reverse-phase-encoding reverse_pe_4d.nii.gz \
  --readout-seconds 0.05 --phase-encoding-direction y --workers 8
```

Starting from a pre-fitted diffusion tensor:

```bash
dwi2cond-xp run-prefit-pipeline \
  DTI_tensor.nii.gz m2m_subject workflow_outputs --workers 8
```

Once QA passes, the workflow publishes the registered tensor and its provenance record into `m2m_subject` (rolling back to the previous validated files if a write fails). To preview a C3–C4 tDCS simulation configuration:

```bash
dwi2cond-xp simulate-tdcs m2m_subject simulation_outputs \
  --mode vn \
  --anode C3 --cathode C4 --current-ma 1 \
  --shape rect --dimensions 50 50 --thickness 4 \
  --solver pardiso --volume-tissues 1 2 3 \
  --cpus 8 --dry-run
```

Drop `--dry-run` to run the solver, using a separate output directory for each conductivity mode. The exported electric field is a T1-grid vector NIfTI (`Ex, Ey, Ez`) masked to WM/GM/CSF (labels 1, 2, 3). Standalone stage commands are documented in [Usage](docs/en/USAGE.md).

## 🎨 Voxel-level comparison

```bash
dwi2cond-xp compare-fields \
  scalar_E.nii.gz vn_E.nii.gz dir_E.nii.gz mc_E.nii.gz \
  m2m_subject/T1.nii.gz m2m_subject/final_tissues.nii.gz \
  electric_field_xyz_3x4.png \
  --view components --plane axial --mask-labels 1 2 3
```

Rows show `Ex`, `Ey`, and `Ez`; columns show `scalar`, `vn`, `dir`, and `mc` on a shared symmetric color scale, sliced at the largest brain-mask cross-section:

![Four-mode electric-field components](docs/images/electric_field_xyz_3x4.png)

The magnitude view displays the same vector fields on a shared positive scale:

![Four-mode electric-field magnitude](docs/images/electric_field_magnitude_2x2.png)

Both figures were generated from a four-mode validation simulation on private HCP data.

## ⚡ Lead-field support

`simulate-leadfield` configures SimNIBS `TDCSLEADFIELD` across all four conductivity modes. Native HDF5 outputs can be exported as a NumPy array of shape `(N_spatial * 3, N_electrode - 1)` alongside a JSON manifest. The first cap electrode serves as the reference, with each remaining electrode providing a 1 A basis.

Interfaces and output formats are covered by automated tests; full-subject lead-field timing benchmarks have not yet been collected. See [SimNIBS integration](docs/en/USAGE.md) for format conventions.

## 🧪 Validation evidence

Automated tests cover image orientation, gradient handling, two-pass WLS fitting, GRE/TOPUP/EDDY preprocessing, affine and FNIRT registration, PPD reorientation, conductivity mapping, and SimNIBS integration, including synthetic comparisons against FSL 6.0.4 and SimNIBS 4.6.0.

In `v0.6.0`, the regression suite passes **920 tests** (`46` optional external-tool probes skipped when FSL/SimNIBS are absent), and core operators match analytical or reference `float64` implementations to `~1e-15`. On the HCP 108-volume end-to-end run against FSL 6.0.4, the raw brain mask reaches Dice `0.9962`, `FA2T1.mat` improves to `1.065e-3` linear max difference (`0.149 mm` translation), and the final T1-space tensor achieves `6.975e-6` P99 difference (CPU vs. CUDA raw outputs are identical at `0.0`, final `valid_mask` Dice `0.999997`, warp median difference `0.0049 mm`). Full metrics and test conditions are documented in [Validation](docs/en/VALIDATION.md).

Real-data validation uses private WU-Minn HCP data; the repository includes only the two rendered comparison figures above, with no source images or subject derivatives. Data access is governed by the [WU-Minn HCP terms](https://hcp-db.humanconnectome.org/study/hcp-young-adult/document/wu-minn-hcp-consortium-open-access-data-use-terms).

## 🎯 Roadmap

Ongoing maintenance prioritizes numerical correctness, cross-platform compatibility, and verified runtime optimizations. See [Project status](docs/en/ROADMAP.md) for current scope and priorities.

## 📂 Documentation and community

- [Documentation index](docs/en/README.md)
- [Commands](docs/en/USAGE.md) and [input requirements](docs/en/INPUTS.md)
- [Methods](docs/en/METHODS.md) and [conductivity equations](docs/en/CONDUCTIVITY.md)
- [Validation](docs/en/VALIDATION.md), [benchmarks](docs/en/BENCHMARKS.md), and [reproducibility](docs/en/REPRODUCIBILITY.md)
- [v0.6.0 release notes](docs/en/RELEASE_NOTES_v0.6.0.md) and [changelog](docs/en/CHANGELOG.md)
- [Contributing](docs/en/COMMUNITY.md), [support](docs/en/COMMUNITY.md), [security](docs/en/COMMUNITY.md), and [code of conduct](docs/en/COMMUNITY.md)
- [Third-party notices](THIRD_PARTY_NOTICES.md)

## 🙏 Citation and license

If you use `dwi2cond-xp` in published work, please cite [CITATION.cff](CITATION.cff) along with SimNIBS and any diffusion-processing tools used in your pipeline. This project is an independent community effort licensed under [GPL-3.0-only](LICENSE); third-party dependencies retain their respective licenses.

Validation data were provided in part by the WU-Minn Human Connectome Project, led by David Van Essen and Kamil Ugurbil, supported by NIH Blueprint funding and the McDonnell Center for Systems Neuroscience at Washington University. See [HCP citation guidance](https://hcp-db.humanconnectome.org/study/hcp-young-adult/document/hcp-citations).
