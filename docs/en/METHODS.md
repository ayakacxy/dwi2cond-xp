# Methods

[English](../en/METHODS.md) | [简体中文](../zh/METHODS.md)

[Documentation](README.md) · [Project home](../../README.md)

`dwi2cond-xp` follows the preprocessing, tensor-fitting, registration, and conductivity-mapping stages used by SimNIBS 4.6. Image processing, DTI fitting, and registration are implemented in Python; finite-element solving uses the installed SimNIBS solver. See [Inputs](INPUTS.md) for data and coordinate conventions, and [Usage](USAGE.md) for CLI commands.

## Preprocessing paths

| Path | Summary |
| --- | --- |
| `nomoco` | Aligns `b0` volumes to build the reference image and brain mask; fits diffusion volumes directly without motion or distortion correction. |
| `legacy` | Two-pass 6/12-DOF motion and eddy-current correction, transform composition, and a single final sinc interpolation per original volume. |
| GRE | SimNIBS 4.6 FLIRT/FUGUE fieldmap workflow using an unwrapped `rad/s` fieldmap. |
| TOPUP | Nine-level `b02b0_nosubsamp.cnf` susceptibility estimation schedule. |
| EDDY | Five-round single-shell motion and quadratic eddy-current model with spherical-GP prediction, outlier slice replacement, gradient rotation, and optional TOPUP field. |

When storage axes are reoriented to standard radiological order, b-vectors, packed tensors, and column-major gradient-deviation matrices are transformed together by default. Legacy motion correction rotates gradients using the final transforms in the FSL scaled-mm basis. GRE, TOPUP, and EDDY operate in internal radiological coordinates consistently regardless of input handedness, and phase-encoding flags refer to those internal axes.

## DTI fitting

The tensor model fits `b=0` plus one nonzero shell. Standalone `fit-dti` supports explicit shell selection and a near-zero b-value threshold; raw-DWI pipelines select exact `b=0`.

Fitting runs two weighted least-squares (WLS) passes, weighting positive signals by their squared intensity and nonpositive signals by `1`. The first pass estimates $`S_0`$; before the second logarithmic pass, signals are floored at `1%` of $`S_0`$ while keeping the weights fixed. Optional gradient-nonlinearity (`grad_dev`) volumes adjust local gradient directions and b-values voxel by voxel.

Both passes execute inside a single-pass register-level parallel Numba kernel (Cholesky with partial-pivoting LU fallback), reusing one strict `float64` 7×7 factorization per voxel and iterating across z-slabs in-process to avoid multiprocess duplication. Outputs include the fitted tensor, FA, MD, MO, `L1`–`L3`, `V1`–`V3`, `S0`, SSE, and validity diagnostics, using a shared inlined `float64` 3×3 cyclic Jacobi eigensolver.

Two validity policies are available:

- `strict-fsl` (default): follows the validated FSL exceptional-value handling.
- `robust`: excludes voxels with nonfinite signals or no positive signal, writes zero tensors at those locations, and records them in QA.

Because WLS fitting is unconstrained, noisy or artifactual voxels can yield negative eigenvalues or `FA > 1`.

## Tensor registration and reorientation

Affine mapping applies an input-world-to-reference-world transform with inverse voxel sampling. Its orthogonal polar factor is extracted in the source and reference FSL scaled-mm bases, and tensors are reoriented as $`\mathbf R\mathbf D\mathbf R^{\mathsf T}`$. Automatic T1 registration runs the 6/12-DOF FLIRT schedule alongside an independent rigid QA registration.

Nonlinear registration uses the four-level SimNIBS 4.6 FNIRT schedule followed by preservation of principal direction (PPD). Physical PPD differentiates millimetre displacements using target voxel sizes, and both tensor rotation and Jacobian fold QA use this physical Jacobian. The analytic FNIRT nonlinear Jacobian is also saved when requested.

Sampling reads header `pixdim` independently of the world affine. Affine and dense-warp paths support mismatched `pixdim`/affine scales, whereas raw preprocessing and FNIRT require them to agree. For conductivity mapping, the physical basis normalizes each spatial affine column individually and checks orthogonality, supporting oblique and anisotropic voxels while rejecting shear.

### CPU execution and memory

The pipeline uses a unified two-tier precision design: `float32` volume storage and I/O paired with strict IEEE-754 `float64` computation (`fastmath=False`). Raw preparation streams eligible `float32` gzip inputs once into an uncompressed working image (`DWIforfit.nii`), and WLS runs in-process across z-slabs. T1 affine (12-DOF) and rigid QA (6-DOF) registrations share a read-only image pyramid and execute concurrently without global thread locks on TBB/OpenMP backends using inlined 1D flat `float64` trilinear interpolation.

FNIRT and TOPUP share an X→Y→Z separable 3D B-spline contraction engine. FNIRT builds a shared-index `int32` CSR block Hessian (`FnirtBlockHessianCpu`) with $`O(1)`$ scalar Levenberg–Marquardt damping updates, avoiding dense or `bmat` sparse assembly. PPD fuses trilinear sampling, finite-difference Jacobians, cyclic Jacobi eigendecomposition, and rotation into a single parallel kernel while skipping unused 5D Jacobian storage. Aggregate QA parallelizes dual-input statistics, and atomic writes preserve the previous validated file on I/O errors.

### Optional CUDA acceleration

- `--fnirt-device cuda`: assembles spline Hessians with coalesced three-stage separable `float64` Numba CUDA kernels and constructs a GPU-resident block operator (`FnirtBlockHessianCuda`), keeping gather, diagonal extraction, warp-per-row shared-memory SpMV, and the entire diagonal PCG loop on the GPU without 25M-nnz device-to-host copies.
- `--ppd-device cuda`: fuses trilinear sampling, finite differences, cyclic Jacobi eigendecomposition, and PPD rotation into a single pure-Python `@cuda.jit(fastmath=False)` kernel with source tensors and displacement fields resident on the device across slabs, cutting peak VRAM sharply; derived maps and NIfTI I/O remain on CPU.

Both options default to `cpu` and use Numba CUDA with CuPy (tested on Linux with an RTX 2080 Ti, CUDA 12.8, Numba 0.64.0, and CuPy 14.2.0). Device choices are logged in stage parameters and QA, and requesting CUDA fails immediately if the backend cannot initialize instead of silently falling back to CPU. See [Benchmarks](BENCHMARKS.md) for measured timings.

## Workflow provenance and caching

Every stage logs its parameters, software versions, input hashes, timing, resource usage, and QA results. Cached artifacts are verified for structure and content before reuse, and cache hits are explicitly marked in the manifest. Raw-QA fitting, final nonnegative-threshold fitting, and post-write QA remain separate steps.

Final tensors and provenance records are published to `m2m_<subject>` only after QA succeeds; if publication fails, the previous accepted pair is restored. External-field QA inspects the prepared field on the working grid.

Full FEM solves are always executed fresh rather than reused from cache because dynamically loaded native solver dependencies are not fully captured in the cache key; deterministic `--dry-run` preparation can still be cached. Solver manifests record inspected SimNIBS modules, numerical library versions, and native-library hashes.

## Conductivity mapping

Tensors are sampled onto mesh elements using the chosen coordinate basis and eigensystem:

- `vn` normalizes the local determinant to the tissue reference conductivity.
- `dir` fits one global calibration factor across anisotropic tissues.
- `mc` applies the same global factor while making each local tensor isotropic.

All modes enforce configured eigenvalue, maximum-conductivity, and anisotropy-ratio limits. The default symmetric `eigh` solver guarantees an orthogonal basis; literal `eig` ordering is available for upstream comparisons. During FEM and lead-field runs, these settings are passed through an instance-local adapter without altering installed SimNIBS modules.

Nonzero singular `vn` tensors raise an error unless regularization is explicitly enabled, and all-zero anisotropic `dir`/`mc` tissues fail under global calibration unless `--no-correct-intensity` is selected. Full equations and references are given in [Conductivity models](CONDUCTIVITY.md).
