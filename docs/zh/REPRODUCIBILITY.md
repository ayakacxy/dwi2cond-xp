# 安装与结果复现

[English](../en/REPRODUCIBILITY.md) | [简体中文](../zh/REPRODUCIBILITY.md)

[文档目录](README.md) · [项目首页](../../README.zh-CN.md)

## 环境配置

`dwi2cond-xp` 使用 Python 3.11，核心数值依赖锁定为 NumPy `2.3.0` 与 Numba `0.64.0`。SimNIBS 集成流程需要 SimNIBS `4.6.0`，张量计算核心则可独立运行。

在已有 SimNIBS 4.6.0 环境中安装（不改动原有依赖），可从 [v0.6.0 发布页](https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.6.0)下载 wheel 后执行：

```bash
conda activate simnibs
python -m pip install --no-deps dwi2cond_xp-0.6.0-py3-none-any.whl
python -c "import simnibs, dwi2cond_xp; assert simnibs.__version__ == '4.6.0'"
python -m pip check
```

从源码新建独立的完整流程环境：

```bash
conda env create -f environment.yml
conda activate dwi2cond-xp-simnibs46
python -m pip install -e .
dwi2cond-xp --help
```

仅使用张量核心时，可在 Python 3.11 虚拟环境中安装基础包：

```bash
python -m venv .venv
```

在 Linux/macOS 下执行 `source .venv/bin/activate`（Windows PowerShell 下执行 `.venv\Scripts\Activate.ps1`）激活环境，然后运行 `python -m pip install .`。

### 开发与打包

开发与发布工具通过 `.[test,release,viz]` 安装。常用验证命令为 `pytest -m "not slow" -q`（快速回归）和 `pytest -q`（完整测试）；修改文档后执行 `scripts/check_markdown_links.py` 与 `scripts/verify_version.py`。如需生成测试覆盖率报告，可运行 `python scripts/run_coverage.py`。

构建并校验发行包：

```bash
python -m build --outdir .work/package/dist
python -m twine check .work/package/dist/*
python scripts/build_release_metadata.py --dist .work/package/dist
python scripts/verify_release.py --dist .work/package/dist
```

建议将构建与测试缓存放在项目目录 `.work/package` 下，避免污染系统目录。Linux/macOS 示例：

```bash
mkdir -p .work/package/tmp .work/package/cache
export TMPDIR="$PWD/.work/package/tmp" TMP="$PWD/.work/package/tmp" TEMP="$PWD/.work/package/tmp"
export XDG_CACHE_HOME="$PWD/.work/package/cache"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
```

Windows PowerShell 示例：

```powershell
$workDir = Join-Path (Get-Location) ".work/package"
New-Item -ItemType Directory -Force "$workDir/tmp", "$workDir/cache" | Out-Null
$env:TMPDIR = $env:TMP = $env:TEMP = "$workDir/tmp"
$env:XDG_CACHE_HOME = "$workDir/cache"
$env:PIP_CACHE_DIR = "$workDir/cache/pip"
$env:NUMBA_CACHE_DIR = "$workDir/cache/numba"
$env:MPLCONFIGDIR = "$workDir/cache/matplotlib"
```

每次发布均包含 wheel、源码包、CycloneDX SBOM 与 `SHA256SUMS`。下载后可校验摘要、在干净环境中安装并检查导入和 `--help`。发布步骤见[发布流程](COMMUNITY.md)。

## CPU 与可选 CUDA

FNIRT Hessian 装配、PCG 求解和 PPD 默认采用纯 Python + Numba CPU 后端，原生支持 Linux、macOS 与 Windows，不依赖 CUDA 或 CuPy。开启 `--fnirt-device cuda` 或 `--ppd-device cuda` 需要可用的 NVIDIA 驱动、兼容的 CUDA 工具包、Numba CUDA 与兼容版本的 CuPy；这些可选依赖不会随基础包安装。

`v0.6.0` 参考 CUDA 测试环境为 Linux、NVIDIA RTX 2080 Ti、CUDA 12.8、Numba 0.64.0 与 CuPy 14.2.0。数值与性能实测见[验证记录](VALIDATION.md)和[性能报告](BENCHMARKS.md)。

## 可选参考工具

与上游工具的数值对照依赖本地安装的 FSL 6.0.4 和 SimNIBS 4.6.0。运行时不需要 FSL；缺少这些工具时，对应参考测试会自动跳过。参考脚本摘要与测试样例见[FSL 参考说明](FSL_REFERENCE.md)。

## 真实数据复现

请按原始数据协议获取扩散与结构影像并生成 CHARM 头模型。为便于复现，建议记录输入哈希、图像尺寸、选壳方式、掩膜、梯度与坐标参数、求解器、线程数、软件版本、完整命令以及 QA 清单。

开展耗时对比时，请使用相同输入并明确标注是否包含启动、JIT 编译、缓存、QA、发布与 FEM 阶段；冷启动与热缓存结果分开报告，不同配置的输出保存在独立目录中。已有实测见[性能报告](BENCHMARKS.md)。
