# Reproducibility

[English](../en/REPRODUCIBILITY.md) | [简体中文](../zh/REPRODUCIBILITY.md)

[Documentation](README.md) · [Project home](../../README.md)

## Environment setup

`dwi2cond-xp` targets Python 3.11 with pinned NumPy `2.3.0` and Numba `0.64.0`. SimNIBS-facing workflows require SimNIBS `4.6.0`; the tensor-processing core runs without SimNIBS.

To install into an existing SimNIBS 4.6.0 environment without altering its dependencies, download the wheel from the [v0.6.0 release page](https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.6.0) and run:

```bash
conda activate simnibs
python -m pip install --no-deps dwi2cond_xp-0.6.0-py3-none-any.whl
python -c "import simnibs, dwi2cond_xp; assert simnibs.__version__ == '4.6.0'"
python -m pip check
```

To create a dedicated full-workflow environment from source:

```bash
conda env create -f environment.yml
conda activate dwi2cond-xp-simnibs46
python -m pip install -e .
dwi2cond-xp --help
```

If you only need the tensor-processing core, create a Python 3.11 virtual environment and install the base package:

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` (Linux/macOS) or `.venv\Scripts\Activate.ps1` (Windows PowerShell), then run `python -m pip install .`.

### Development and packaging

Install `.[test,release,viz]` for development and release tools. Run `pytest -m "not slow" -q` for the standard regression suite, `pytest -q` for the full suite, and `scripts/check_markdown_links.py` plus `scripts/verify_version.py` after documentation updates. Optional coverage reports can be generated with `python scripts/run_coverage.py`.

Build and verify distributions with:

```bash
python -m build --outdir .work/package/dist
python -m twine check .work/package/dist/*
python scripts/build_release_metadata.py --dist .work/package/dist
python scripts/verify_release.py --dist .work/package/dist
```

Keeping build and benchmark caches inside `.work/package` avoids polluting system directories. On Linux/macOS:

```bash
mkdir -p .work/package/tmp .work/package/cache
export TMPDIR="$PWD/.work/package/tmp" TMP="$PWD/.work/package/tmp" TEMP="$PWD/.work/package/tmp"
export XDG_CACHE_HOME="$PWD/.work/package/cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
```

On Windows PowerShell:

```powershell
$workDir = Join-Path (Get-Location) ".work/package"
New-Item -ItemType Directory -Force "$workDir/tmp", "$workDir/cache" | Out-Null
$env:TMPDIR = $env:TMP = $env:TEMP = "$workDir/tmp"
$env:XDG_CACHE_HOME = "$workDir/cache"
$env:PIP_CACHE_DIR = "$workDir/cache/pip"
$env:NUMBA_CACHE_DIR = "$workDir/cache/numba"
$env:MPLCONFIGDIR = "$workDir/cache/matplotlib"
```

Each release includes a wheel, source archive, CycloneDX SBOM, and `SHA256SUMS`. After downloading, verify checksums, install the wheel in a clean environment, and confirm import and CLI help. See [Release process](COMMUNITY.md) for publishing steps.

## CPU and optional CUDA

FNIRT Hessian assembly, PCG solving, and PPD default to the pure Python + Numba CPU backend across Linux, macOS, and Windows, requiring neither CUDA nor CuPy. Enabling `--fnirt-device cuda` or `--ppd-device cuda` requires an NVIDIA driver, compatible CUDA toolkit, Numba CUDA, and compatible CuPy; these optional packages are not installed with the base wheel.

The `v0.6.0` reference CUDA test environment was Linux, NVIDIA RTX 2080 Ti, CUDA 12.8, Numba 0.64.0, and CuPy 14.2.0. See [Validation](VALIDATION.md) and [Benchmarks](BENCHMARKS.md) for numerical and timing measurements.

## Optional reference tools

Numerical comparisons against upstream tools use locally installed FSL 6.0.4 and SimNIBS 4.6.0. FSL is never required at runtime; reference tests skip automatically when those tools are absent. See [FSL reference](FSL_REFERENCE.md) for script hashes and comparison fixtures.

## Reproducing real-data runs

Obtain diffusion and anatomical datasets under their respective data-use terms and generate the CHARM head model. To make results reproducible, record input hashes, image shapes, shell selection, masks, gradient handling, coordinate options, solver, thread count, software versions, full commands, and QA manifests.

When comparing runtimes, use identical inputs and clearly note whether startup, JIT compilation, caches, QA, publication, and FEM are included; report cold-start and warm-cache runs separately and keep outputs from different configurations in separate directories. See [Benchmarks](BENCHMARKS.md) for recorded runs.
