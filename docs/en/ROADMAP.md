# Project Status

[English](../en/ROADMAP.md) | [简体中文](../zh/ROADMAP.md)

[Documentation](README.md) · [Project home](../../README.md)

`dwi2cond-xp` provides a complete single-shell diffusion-to-conductivity pipeline for SimNIBS 4.6, covering raw DWI preprocessing or pre-fitted tensor import, T1 registration, tensor reorientation, conductivity mapping, and FEM/lead-field interfaces.

## Maintenance priorities

- Numerical accuracy in gradient, tensor, and image-coordinate handling.
- Cross-platform and dependency compatibility (Linux, macOS, Windows).
- Verified runtime improvements that preserve numerical behavior.
- Clear installation, input, and output documentation.

The default backend runs in pure Python + Numba on CPU across Linux, macOS, and Windows. Optional CUDA backends add block FNIRT Hessian assembly, GPU-resident diagonal PCG, and single-kernel fused PPD for NVIDIA GPUs. See [Benchmarks](BENCHMARKS.md) for current timings and memory profiles.

## Scope

The project targets the preprocessing and registration workflows used by SimNIBS 4.6 with one nonzero shell per tensor fit. Phase unwrapping and arbitrary custom TOPUP, EDDY, or FNIRT configurations fall outside this scope and should be handled with dedicated tools.

Feature proposals are welcome via [GitHub issues](https://github.com/ayakacxy/dwi2cond-xp/issues); please include the target acquisition or analysis use case, expected outputs, and a reproducible test case. Completed releases are tracked in [the changelog](CHANGELOG.md).
