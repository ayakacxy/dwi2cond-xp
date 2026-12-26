# Benchmarks

[English](../en/BENCHMARKS.md) | [简体中文](../zh/BENCHMARKS.md)

[Documentation](README.md) · [Project home](../../README.md)

This page reports the end-to-end `v0.6.0` CPU/CUDA workflow and operator benchmarks first, followed by historical `v0.4.0` and earlier per-stage measurements. Each section specifies its dataset, timing scope, and reference; timings across different sections are not additive.

## How to read these numbers

- **Process vs. stage timing**: End-to-end elapsed time includes Python startup, imports, I/O, QA, and `m2m` publication; internal stage timers measure only their own work.
- **Cache state**: Cold JIT compilation, warm caches, and cached stage outputs represent distinct conditions and are noted per table.
- **Memory metrics**: Host RSS and GPU memory allocation are reported separately. RSS is sampled across the process tree and may double-count shared pages; GPU allocation includes CUDA context and allocator caches.
- **FSL comparisons**: Ratios against FSL reflect differences in parallelization, output sets, and implementation details described in each section.

## 2026-12-26: v0.6.0 end-to-end and operator comparison

`v0.6.0` was benchmarked on the same Linux host and private HCP single-shell input used for `v0.4.0`: Intel Xeon Gold 6230 pinned to 8 physical cores (`workers=8`, BLAS/OMP/MKL set to `1`), NVIDIA RTX 2080 Ti; `145×174×145×108` float32 DWI (1.25 mm, 18×b0 + 90×b≈1000, with `grad_dev`) and `260×311×260` T1 (0.7 mm). Elapsed time covers process startup, I/O, `nomoco`, nonlinear T1 registration, aggregate QA, and `m2m` tensor publication with FEM disabled and warm JIT caches (`saved=0`). The CPU run completed with optional GPU imports blocked. See [v0.6.0 release notes](RELEASE_NOTES_v0.6.0.md) for implementation details.

### End-to-end runtime, host memory, and GPU memory

| Version / Implementation | Elapsed time | Speedup vs v0.4.0 / v0.5.0 | Speedup vs v0.3.0 | Speedup vs FSL | Peak host RSS | Peak processes | Peak GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v0.6.0 CPU** | **120.42 s** | **1.71×** (-41.4%) | **4.69×** | **10.71×** | **5.78 GiB** | **1** | — |
| **v0.6.0 CUDA** | **117.27 s** | **1.39×** (-28.2%) | **4.81×** | **11.00×** | **6.01 GiB** | **1** | **0.96 GiB** (-89.2%) |
| v0.4.0 / v0.5.0 CPU | 205.45 s | 1.00× | 2.75× | 6.28× | 6.50 GiB | 9 | — |
| v0.4.0 / v0.5.0 CUDA | 163.34 s | 1.00× | 3.46× | 7.90× | 6.72 GiB | 9 | 8.83 GiB |
| Published v0.3.0 CPU | 564.41 s | — | 1.00× | 2.29× | 25.47 GiB | — | — |
| SimNIBS 4.6 / FSL 6.0.4 | 1290.07 s | — | — | 1.00× | 3.79 GiB | — | — |

- The default `v0.6.0` CPU pipeline runs `42.92 s` faster than `v0.4.0`/`v0.5.0` CUDA and executes DTI fitting in-process, reducing peak process count from `9` to `1` and peak host RSS to `5.78 GiB`.
- The `v0.6.0` CUDA path keeps shared-index block FNIRT Hessians, the full diagonal PCG solver, and single-kernel fused PPD resident on the GPU, lowering peak GPU memory from `8.834 GiB` to `0.955 GiB` (-89.2%).

### Stage and sub-stage breakdown (v0.4.0 / v0.5.0 → v0.6.0)

| Stage / Sub-stage | v0.4.0 / v0.5.0 CPU | **v0.6.0 CPU** | v0.4.0 / v0.5.0 CUDA | **v0.6.0 CUDA** |
| --- | ---: | ---: | ---: | ---: |
| Raw DTI QA preparation and fit | 20.02 s | 19.86 s | 19.64 s | 18.65 s |
| `nomoco` and final fit | 12.46 s | 12.68 s | 12.35 s | 12.34 s |
| T1 affine registration and QA | 27.03 s | **22.84 s** | 26.32 s | **23.35 s** |
| └ Dual FLIRT registration (12/6-DOF) | 16.64 s | **15.04 s** | 16.63 s | **15.43 s** |
| FNIRT, PPD, and nonlinear outputs | 121.13 s | **42.83 s** (2.83×) | 80.54 s | **40.62 s** (1.98×) |
| └ FNIRT estimation | 93.34 s | **27.59 s** (3.38×) | 58.10 s | **27.62 s** (2.10×) |
| └ Tensor resampling and PPD | 22.29 s | **10.62 s** (2.10×) | 17.25 s | **8.37 s** (2.06×) |
| └ Fused PPD sampling and rotation | 12.43 s | **3.16 s** (3.93×) | 7.06 s | **0.95 s** (7.43×) |
| └ Tensor eigendecomposition | 2.72 s | **1.47 s** (1.85×) | 3.31 s | **1.49 s** (2.22×) |
| Aggregate QA | 11.41 s | **9.18 s** | 10.93 s | **9.07 s** |
| `m2m` tensor publication | 0.89 s | 0.88 s | 0.88 s | 0.87 s |
| Startup and outer overhead | 12.51 s | 12.15 s | 12.67 s | 12.37 s |
| **Complete elapsed time** | **205.45 s** | **120.42 s** | **163.34 s** | **117.27 s** |

### Isolated operator comparison (v0.4.0 / v0.5.0 → v0.6.0, `workers=4`, RTX 2080 Ti)

Each operator was warmed and timed in an isolated subprocess with identical inputs and strict `fastmath=False` semantics:

| Operator and workload | v0.4.0 / v0.5.0 | **v0.6.0** | Speedup | Memory / VRAM impact |
| --- | ---: | ---: | ---: | --- |
| TOPUP sparse Hessian (CPU, `28×28×18`, knot 2) | 0.2000 s | **0.0055 s** | **36.1×** | Hessian `91.8 → 9.4 MiB` (-89.7%) |
| Affine 6×6 tensor rotation (CPU, `128×144×128×6`) | 1.0445 s | **0.0416 s** | **25.1×** | Host RSS -44.4% |
| FNIRT spline Hessian (CPU, `32×36×32`, 6 blocks) | 0.5697 s | **0.0488 s** | **11.7×** | Host RSS -19.6% |
| FNIRT expand + fused PPD (CPU, `128×144×128`) | 3.9041 s | **0.3556 s** | **11.0×** | Skips 5D Jacobian, host RSS -56.5% |
| EDDY tiled normal equations (CPU, `64×64×36`, 15 params) | 0.1582 s | **0.0166 s** | **9.55×** | Zero extra temporary arrays |
| FNIRT spline Hessian (CUDA, `48×56×48`, 6 blocks) | 1.1976 s | **0.1473 s** | **8.13×** | Host RSS -29.1% |
| GRE fieldmap forward warp (CPU, `96×112×64`) | 0.1364 s | **0.0182 s** | **7.48×** | Reduced inner loop to $`O(N_y)`$ |
| Separable 3-axis Gaussian smooth (CPU, `128×144×128`) | 0.2907 s | **0.0477 s** | **6.09×** | Delta RSS -56.0% |
| Fused PPD kernel (CUDA, `128×144×128`) | 0.5285 s | **0.1116 s** | **4.74×** | CuPy pool `2464 → 92 MiB` (-96.3%), D2H -79.1% |
| EDDY spherical-GP prediction (CPU, `64×64×36×30`) | 0.1077 s | **0.0726 s** | **1.48×** | Delta RSS -56.1% |

### End-to-end numerical comparison (v0.6.0)

- **Raw space vs FSL 6.0.4**: brain mask Dice `0.996247` (`0.996115` previously), `DTI_FA` P99 difference `2.980e-8`.
- **T1 affine `FA2T1.mat` vs FSL 6.0.4**: linear max difference `1.065e-3`, translation `0.1488 mm` (`1.270e-3` / `0.1976 mm` previously), registration cost improved from `0.155458` to `0.155434`.
- **Nonlinear outputs vs FSL 6.0.4**: `FA2T1_warp` median difference `0.0073 mm (CPU) / 0.0093 mm (GPU)`, P99 `0.105 / 0.109 mm`; `DTI_coregT1_FA` P99 `2.596e-3 / 3.286e-3`; final `DTI_coregT1_tensor` max `1.531e-3`, P99 `6.975e-6 / 7.518e-6` (`1.654e-3` / `9.717e-6` previously).
- **CPU vs CUDA**: raw `DTI_tensor`, `DTI_FA`, `DTI_sse`, and `FA2T1.mat` match at `0.000e+00`, final `valid_mask` Dice is `0.999997`, and `FA2T1_warp` differs by median `0.0049 mm`, P99 `0.063 mm`, max `0.231 mm`.

## 2026-10-14: v0.4.0 end-to-end comparison

All four runs used the same private HCP single-shell dataset on one Linux server (Intel Xeon Gold 6230, NVIDIA RTX 2080 Ti, pinned to 8 physical CPU cores, at most 8 Numba/worker threads, BLAS/OMP/MKL set to 1):

- **Input**: `145×174×145×108` `float32` DWI (1.25 mm; 18 exact `b=0` and 90 `b≈1000` volumes), identical gradients and `grad_dev`, and a `260×311×260` (0.7 mm) CHARM T1/segmentation directory.
- **Workflow**: `nomoco` preprocessing, nonlinear T1 registration, native QA, and `m2m` tensor publication (FEM disabled). Python runs also executed full project aggregate QA.
- **Measurement conditions**: One warm-cache run per configuration in a fresh process and clean output directory, with no stage-cache hits and no JIT cache writes (OS page caches kept warm; first-compilation runs excluded). Seed copying and post-run comparison were outside the timer. CPU ran with optional GPU imports blocked; CUDA ran with `float64` Hessian assembly and the CuPy PPD backend (`float32` sampling/displacement checkpoints, `float64` Jacobian and matrix math).

| Implementation | Complete elapsed time | Peak process-tree RSS | Peak GPU allocation |
| --- | ---: | ---: | ---: |
| v0.4.0 CPU | 205.452 s | 6.498 GiB | — |
| v0.4.0 CUDA | 163.342 s | 6.723 GiB | 8.834 GiB |
| Published v0.3.0 CPU | 564.406 s | 25.469 GiB | — |
| SimNIBS 4.6 / FSL 6.0.4 subscripts | 1290.073 s | 3.794 GiB | — |

Key observations from this run:

- **vs. v0.3.0 CPU**: v0.4.0 CPU and CUDA ran **2.75×** and **3.46×** faster (elapsed time reduced by 63.6% and 71.1%), while peak host RSS dropped by 74.5% and 73.6%. The v0.3.0 baseline used the archived wheel (`SHA256: bbcc959280de4b1405a4d17697ef9f097b89f67222b8804c36cee0b9198e9493`, tag commit `b71d320a5095efb95f3547ac8648f5fa5de7bd19`). Note that v0.4.0 also introduced corrected physical coordinate and PPD defaults (see [Release notes](archive/RELEASE_NOTES_v0.4.0.md)).
- **vs. FSL 6.0.4**: v0.4.0 CPU and CUDA ran **6.28×** and **7.90×** faster, while FSL used less host memory (v0.4.0 CPU/CUDA peak RSS was ~71%/77% higher). The FSL driver sourced the official preprocessing and registration subscripts with native `--gradnonlin`, skipped `nii2msh` visual mesh export, and ran mostly single-threaded within the 8-core budget, whereas Python runs produced additional aggregate QA, validity/PPD diagnostics, and dense Jacobian outputs.
- **CPU vs. CUDA**: CUDA ran **1.26×** faster overall, with 61 of 64 numerical outputs byte-identical (identical dense fields, spline coefficients, masks, and LM records). Brain-tensor relative L2 difference was `1.8693e-9`; P99 `V1` axial-angle difference across non-degenerate anisotropic voxels (`FA > 0.1`, relative principal-eigenvalue gap `> 1e-5`, sign-invariant) was `1.2074e-6` degrees.
- **Raw-space agreement**: Against v0.3.0, mask Dice was `1.0`, common-mask FA/SSE were exact, and tensor relative L2 was `6.46e-17`. Against FSL, mask Dice was `0.9961145`, and common-mask tensor / FA / SSE relative L2 differences were `6.2193e-7` / `5.2792e-7` / `5.0044e-6`.

### Stage breakdown

Stage timings below come from the same runs above and include per-stage output checks; the remaining overhead covers process startup, imports, and outer orchestration.

| Stage | Published v0.3.0 CPU | v0.4.0 CPU | v0.4.0 CUDA |
| --- | ---: | ---: | ---: |
| Raw DTI QA preparation and fit | 52.880 s | 20.021 s | 19.645 s |
| `nomoco` and final fit | 69.704 s | 12.456 s | 12.354 s |
| T1 affine registration and QA | 49.620 s | 27.029 s | 26.320 s |
| FNIRT, PPD, and nonlinear outputs | 361.763 s | 121.131 s | 80.543 s |
| Aggregate QA | 17.437 s | 11.414 s | 10.928 s |
| `m2m` tensor publication | 0.835 s | 0.889 s | 0.876 s |
| Startup and remaining overhead | 12.167 s | 12.513 s | 12.674 s |
| **Complete elapsed time** | **564.406 s** | **205.452 s** | **163.342 s** |

Native FSL's coarse timestamps report ~333 s for raw preprocessing and ~957 s for T1 affine/FNIRT/PPD/native QA combined. Raw benchmark logs are archived locally under `benchmark-v040-comparison-20261014`.

## Historical stage measurements (v0.1.0–v0.3.0)

The measurements below were collected during v0.1.0–v0.3.0 development on their respective fixtures and are kept for stage-level reference.

### Raw-DWI preprocessing

#### `nomoco` on HCP `b0 + b1000`

Private input: 108 volumes on a `145×174×145` grid, 8 worker processes (1 BLAS thread each) vs. unmodified SimNIBS 4.6 `--prepro --nomoco --keepstuff`.

| Implementation and input | Execution | Elapsed time | CPU utilization | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| `dwi2cond-xp`, validated `.nii` mmap | 8 workers | 18.82 s | 306% | 1,770,256 KiB |
| `dwi2cond-xp`, `.nii.gz` single decode | 8 workers | 52.92 s | 170% | 4,791,436 KiB |
| SimNIBS 4.6 / FSL 6.0.4 | 1 process | 257.30 s | 99% | 3,167,907,840 bytes |

Both Python paths produced bitwise-identical outputs (`13.67×` and `4.86×` runtime ratios vs. FSL; FSL input compression was not controlled in this early test). Against FSL, brain-mask Dice was `0.993205660`, and within the 877,892 shared-mask voxels, tensor / FA / SSE relative L2 errors were `6.4647e-6` / `6.9847e-6` / `3.5067e-5`.

#### Legacy correction

Public synthetic fixture: 14 volumes on a `20×20×20` grid, 8 workers vs. SimNIBS 4.6 legacy path.

| Implementation | Elapsed time | Peak RSS |
| --- | ---: | ---: |
| `dwi2cond-xp` (median of 3: 2.75 / 2.71 / 2.87 s) | 2.75 s | 226,824 KiB |
| SimNIBS 4.6 / FSL 6.0.4 | 6.766 s | 145,436,672 bytes |

Observed median ratio was `2.46×` (the first 8 mm pass stays sequential while independent 4 mm per-volume stages use 8 processes). Across the 14 transforms, max matrix difference vs. FSL was `0.0699333`, with mean / max FOV corner displacement differences of `0.0652414 mm` / `0.0941606 mm`. Corrected-DWI and `b>0`-mean relative L2 errors were `0.00910157` and `0.0130192`, with mask Dice `0.993194707`. With FSL matrices fixed, Python sinc resampling achieved `7.42962e-7` relative L2 (`0.00428009` max abs), showing that most difference originates in the optimizer endpoint. On this sharp noiseless fixture, common-mask tensor / FA / SSE relative L2 was `0.772510` / `0.0373037` / `1.06086`, dropping to `0.00287432` / `0.00248977` for tensor / FA across 836 interior voxels after 3 mask erosions.

#### GRE fieldmap correction

Public synthetic fixture: `16×14×12` magnitude/fieldmap/`b0` grid, unwrapped `rad/s` field, `y-` PE, `0.5 ms` dwell time, 8 candidate workers, 11,349 6-DOF MI cost evaluations.

| Implementation | Process elapsed time | Internal pipeline time | Peak RSS |
| --- | ---: | ---: | ---: |
| `dwi2cond-xp` | 1.49 / 1.51 / 1.51 s | 0.589 / 0.632 / 0.623 s | 204,644–205,204 KiB |
| SimNIBS 4.6 / FSL 6.0.4 | 0.46 s | included | — |

On this tiny grid, startup and compiled-optimizer overhead favored FSL. Max matrix difference vs. FSL was `1.266861e-5`. For `y-`, relative L2 errors on distorted magnitude, mapped field, voxel shift, and corrected `b0` were `4.56e-8`, `6.66e-7`, `8.93e-7`, and `7.36e-8` (exact masks); for `y`, they were `4.98e-8`, `2.03e-7`, `3.06e-7`, and `6.64e-8` (exact masks).

#### TOPUP

Public reverse-PE fixture: 2 volumes on a `16×14×12` grid using the 9-level `b02b0_nosubsamp.cnf` schedule, 8 Numba workers with warm disk cache.

| Implementation | Process elapsed time | Median peak RSS |
| --- | ---: | ---: |
| `dwi2cond-xp prepare-topup` | 2.14 / 2.06 / 2.12 / 2.18 / 2.34 / 2.04 / 2.03 / 2.04 / 2.26 s (median 2.12 s) | ~225 MiB |
| FSL 6.0.4 `topup` | 4.77 / 4.59 / 4.61 s (median 4.61 s) | ~14 MiB |

Median ratio was `2.17×` on this small synthetic fixture. Against FSL, final field relative L2 / max abs differences were `0.00429657` / `0.451101 Hz`; corrected-pair relative L2 / max abs were `0.00161346` / `1.41406` (pair consistency `0.00922993` vs. FSL's `0.00892792`). Max movement-parameter difference was `0.00241634`, while the movement matrix matched a direct FSL C++ probe within `2.78e-17`.

#### EDDY `--repol`

Public deterministic fixture: 26 volumes on a `26×26×18` grid (2 `b0`, 24 directions, known motion and quadratic EC, 4 injected outlier slices), seed 1, 8 threads on the same host.

| Implementation | Elapsed time | User time | Peak RSS |
| --- | ---: | ---: | ---: |
| `dwi2cond-xp prepare-eddy` | 7.76 s (6.896 s internal) | 39.68 s | 238,076 KiB |
| FSL 6.0.4 `eddy_openmp` | 9.77 s | 37.93 s | 36,680 KiB |

Process ratio was `1.26×`. All 4 injected outliers at `(5, 8)`, `(11, 9)`, `(18, 7)`, and `(23, 10)` were detected accurately, and repeated runs produced byte-identical parameter and outlier files. Within the 3,512-voxel mask, relative L2 errors were `0.0035352` (corrected DWI), `0.0031508` (outlier-free scan-space data), and `0.0014983` (rotated b-vectors). Fitting both outputs with the same WLS solver gave tensor / FA / SSE relative L2 of `0.0060714` / `0.0035526` / `0.0539494`, with SSE mean / P99 / max absolute differences of `0.001279` / `0.01844` / `0.07959` (the near-zero residual denominator inflates relative SSE).

### DTI fitting

Private HCP `b0 + b1000` input: 108 volumes on a `145×174×145` grid, 881,299 masked voxels, identical WLS and `grad_dev` settings.

| Implementation | Workers | Elapsed time | CPU utilization | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| `dwi2cond-xp` Python | 16 | 9.76 s | 670% | 767,656 KiB |
| FSL 6.0.4 | 1 process | 108.23 s | 99% | 2,023,996 KiB |

Observed runtime ratio was `11.09×`, with Python peak RSS at ~37.9% of FSL's (exact CPU model was not recorded in this early log).

### DTI-to-T1 registration

#### Automatic affine registration

Private whole-head input: fitted tensor/FA/SSE plus CHARM T1, labeling, and bias-corrected T1, including 12-DOF registration, independent 6-DOF QA, tensor interpolation/rotation, FA/V1 decomposition, and gzip outputs (8 candidate workers).

| Implementation | Elapsed time | CPU utilization | Peak RSS |
| --- | ---: | ---: | ---: |
| `dwi2cond-xp` | 53.23 s | 2351% | 3,103,744 KiB |
| SimNIBS 4.6 / FSL 6.0.4 | 233.18 s | 99% | 2,142,568 KiB |

Observed ratio was `4.38×` (~5 s T1 prep, 17–20 s 12/6-DOF registration, ~29 s tensor and derived outputs). Against FSL, max 12-DOF matrix difference was `0.00661515` (mean / max corner displacement `0.00385192` / `0.00771821 mm`); registered tensor and FA relative L2 were `2.37187e-4` and `3.23951e-4` across 3,947,315 identical FA-support voxels. `V1` axial-angle mean / P99 were `0.0156600°` / `0.155766°` (max `84.2445°` at a low-anisotropy boundary voxel). Independent 6-DOF FA and SSE QA relative L2 were `1.23549e-4` and `2.22144e-4`, with identical grids, T1 brain, and brain rim.

#### Nonlinear registration

Public `24×23×22` synthetic fixture with shared FA, tensor, T1 reference, and affine initialization, running `fnirt --subsamp=8,4,2,2`, `vecreg`, and tensor decomposition (Python also writes a validity mask, two Jacobians, and structured QA).

| Implementation | Elapsed time | Peak RSS |
| --- | ---: | ---: |
| `dwi2cond-xp` CLI, 8 workers | 9.74 s (8.98 s internal) | 289,984 KiB |
| SimNIBS 4.6 / FSL 6.0.4 | 9.203 s | 118,861,824 bytes |

Python was ~5.8% slower on this small fixture while writing extra diagnostic outputs. Warped-FA relative L2 was `0.00309871`; deformation error mean / P99 / max was `0.204` / `0.603` / `1.147 mm`; Jacobian relative L2 was `0.0253746`; common-support tensor relative L2 was `0.0445701`; FA-support Dice was `0.996765`; common-support FA relative L2 was `6.90e-8`; and sign-invariant `V1` angle mean / P99 / max was `2.533°` / `8.131°` / `11.352°`. Because the sparse PCG system is ill-conditioned, small floating-point reduction differences can shift the final optimizer endpoint relative to FSL.
