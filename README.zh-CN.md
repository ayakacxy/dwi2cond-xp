<div align="center">

# dwi2cond-xp

面向 SimNIBS 4.6 的跨平台、无 FSL 依赖 DTI-电导率构建工具。

[![Release](https://img.shields.io/github/v/release/ayakacxy/dwi2cond-xp?display_name=tag&sort=semver)](https://github.com/ayakacxy/dwi2cond-xp/releases/latest)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![SimNIBS 4.6](https://img.shields.io/badge/SimNIBS-4.6.0-6D4AFF.svg)](docs/zh/USAGE.md)
[![CUDA: Optional FP64](https://img.shields.io/badge/CUDA-Optional_FP64-76B900.svg?logo=nvidia&logoColor=white)](docs/zh/REPRODUCIBILITY.md#cpu-与可选-cuda)
[![License: GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-blue.svg)](LICENSE)

![Linux](https://img.shields.io/badge/Linux-FCC624?logo=linux&logoColor=black)
![macOS](https://img.shields.io/badge/macOS-000000?logo=apple&logoColor=white)
![Windows](https://img.shields.io/badge/Windows-0078D6?logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxNCAxNCIgZmlsbD0id2hpdGUiPjxwYXRoIGQ9Ik0wIDJsNS44LS44djUuNUgwVjJ6bTYuNS0uOUwxNCAwdjYuN0g2LjVWMS4xek0wIDcuM2g1Ljh2NS41TDAgMTJWNy4zem02LjUgMEgxNFYxNGwtNy41LTEuMVY3LjN6Ii8%2BPC9zdmc%2B)

[English](README.md) | [简体中文](README.zh-CN.md) · [文档](docs/zh/README.md) · [性能报告](docs/zh/BENCHMARKS.md) · [验证](docs/zh/VALIDATION.md) · [版本说明](docs/zh/RELEASE_NOTES_v0.6.0.md)

🧠 **DTI 拟合** · ⚡ **运行时无 FSL（Numba CPU）** · 🧭 **张量重定向** · ⚡ **各向异性 FEM** · 🖥️ **可选 CUDA**

</div>

## 📚 目录

- [性能概览](#-性能概览)
- [支持范围](#-支持范围)
- [电导率模式](#-电导率模式)
- [安装](#-安装)
- [输入文件与坐标](#-输入文件与坐标)
- [最小流程](#-最小流程)
- [四模式图](#-四模式图)
- [先导场支持](#-先导场支持)
- [验证结果](#-验证结果)
- [后续路线图](#-后续路线图)
- [文档与社区](#-文档与社区)
- [引用与许可证](#-引用与许可证)

`dwi2cond-xp` 将单壳层扩散 MRI 转换为适用于 SimNIBS 4.6 的各向异性电导率张量，并提供对应的 FEM 与先导场接口。支持原始 DWI、已预处理 DWI 和已拟合张量三种入口，全程在 Python 中运行，无需安装 FSL。

默认后端基于纯 Python 与 Numba 实现，原生支持 Linux、macOS 和 Windows，采用 `float32` 体积存储与严格 IEEE-754 `float64` 计算（`fastmath=False`）。在 NVIDIA 显卡环境下可选启用 CUDA，加速非线性 FNIRT 配准和主方向保持（PPD）张量重定向。下文介绍安装方式与常用命令，完整命令请参考[使用说明](docs/zh/USAGE.md)。

## ⚡ 性能概览

在 Linux（Intel Xeon Gold 6230、8 个物理 CPU 核心、NVIDIA RTX 2080 Ti、热 JIT 缓存）上，运行同一组 HCP 单壳层端到端流程（`145×174×145×108` DWI 含梯度偏差校正、`nomoco` 预处理、非线性 T1 配准至 `260×311×260` T1、QA 及 `m2m` 张量发布，关闭 FEM），实测对比如下：

| 版本与后端 | 端到端耗时 | 相对 v0.4.0 / v0.5.0 | 相对 FSL | 主机 RSS 峰值 | GPU 显存峰值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **v0.6.0 CPU** | **120.42 秒** | **1.71×**（-41.4%） | **10.71×** | **5.78 GiB** | — |
| **v0.6.0 CUDA** | **117.27 秒** | **1.39×**（-28.2%） | **11.00×** | **6.01 GiB** | **0.96 GiB**（-89.2%） |
| v0.4.0 / v0.5.0 CPU | 205.45 秒 | 1.00× | 6.28× | 6.50 GiB | — |
| v0.4.0 / v0.5.0 CUDA | 163.34 秒 | 1.00× | 7.90× | 6.72 GiB | 8.83 GiB |
| v0.3.0 CPU | 564.41 秒 | — | 2.29× | 25.47 GiB | — |
| SimNIBS 4.6 / FSL 6.0.4 | 1290.07 秒 | — | 1.00× | 3.79 GiB | — |

在 `v0.6.0` 中，默认 CPU 后端比 `v0.4.0`/`v0.5.0` CUDA 快 43 秒，全程单进程执行并将峰值主机内存降至 `5.78 GiB`；可选 CUDA 后端在 GPU 显存内直接完成 FNIRT Hessian 装配、对角 PCG 求解与融合 PPD，将峰值显存由 `8.83 GiB` 降至 `0.96 GiB`（降低 89.2%）。完整分阶段耗时、算子对比和 FSL 数值精度见[性能报告](docs/zh/BENCHMARKS.md)和[v0.6.0 发布说明](docs/zh/RELEASE_NOTES_v0.6.0.md)。

## 🧭 支持范围

```text
原始或已预处理的单壳层 DWI，或已拟合的扩散张量
  -> 预处理与两轮加权最小二乘（WLS）拟合
  -> T1 配准与张量重定向
  -> QA 检查并写入 CHARM m2m 目录
  -> scalar / vn / dir / mc 电导率映射
  -> SimNIBS FEM 仿真或先导场计算
```

预处理路径与 SimNIBS 4.6 保持一致，涵盖 `nomoco`、两轮 legacy 运动与涡流校正、GRE 场图校正、反向相位编码 TOPUP 和单壳层 EDDY；T1 配准支持仿射对齐及 SimNIBS 4.6 的 FNIRT/PPD 非线性方案。

张量计算核心基于 Python、NumPy、SciPy、NiBabel、Numba 和 h5py。网格电导率赋值、FEM 仿真和先导场计算需要 SimNIBS 4.6.0；FSL 仅在需要运行可选数值对照时使用。

## 🧩 电导率模式

| 模式 | 含义 |
| --- | --- |
| `scalar` | 每类组织使用固定标量电导率，不使用 DTI 数据。 |
| `vn` | 保留张量主方向与各向异性比例，并将局部行列式归一化到组织参考电导率。这是推荐的各向异性模式。 |
| `dir` | 保留方向、各向异性比例和空间强度变化，再通过单个全局系数进行强度校准。 |
| `mc` | 使用与 `dir` 相同的空间平均电导率分布，但局部保持各向同性，常用于剥离方向性影响的对照实验。 |

### 实现公式

以下电导率映射公式与 SimNIBS 4.6 保持一致。对于各向异性组织 $`t`$ 中的网格单元或体素 $`i`$，将修复后的扩散张量写为

$$
\mathbf D_i = \mathbf V_i\mathrm{diag}
(d_{i1},d_{i2},d_{i3})\mathbf V_i^{\mathsf T},
\qquad d_{i1}\ge d_{i2}\ge d_{i3}>0,
$$

其中 $`\mathbf V_i`$ 的列向量为主方向，$`\sigma_t`$ 为组织 $`t`$ 的参考标量电导率，$`w_i`$ 为四面体体积（体素级无加权计算时取 $`w_i=1`$）。

#### `vn`：体积归一化各向异性映射

定义局部几何均值 $`g_i=(d_{i1}d_{i2}d_{i3})^{1/3}`$，核心映射为

$$
\boldsymbol\Sigma_i^{\mathrm{vn}}
=\sigma_t\mathbf V_i
\mathrm{diag}\left(
\frac{d_{i1}}{g_i},\frac{d_{i2}}{g_i},\frac{d_{i3}}{g_i}
\right)\mathbf V_i^{\mathsf T},
\qquad
\det\left(\boldsymbol\Sigma_i^{\mathrm{vn}}\right)^{1/3}=\sigma_t.
$$

`vn` 在保留主方向和相对各向异性的同时，将每个位置的几何平均电导率固定为对应组织的参考值 [3,4]。

#### `dir`：直接缩放各向异性映射

先计算每种各向异性组织的体积加权张量尺度：

$$
m_t=
\left(
\frac{\sum_{i\in t}w_i\det(\mathbf D_i)}
     {\sum_{i\in t}w_i}
\right)^{1/3}.
$$

随后在所有各向异性组织间联合拟合一个全局缩放因子 $`s`$：

$$
s=\underset{a}{\mathrm{argmin}}
\sum_t(am_t-\sigma_t)^2
=\frac{\sum_t\sigma_t m_t}{\sum_t m_t^2},
\qquad
\boldsymbol\Sigma_i^{\mathrm{dir}}=s\mathbf D_i.
$$

该映射同时保留 DTI 给出的主方向、各向异性比例和空间强度变化 [1,2,4]。

#### `mc`：平均电导率对照

`mc` 沿用 `dir` 拟合的全局因子 $`s`$，但将每个局部张量替换为行列式相等的各向同性张量：

$$
\boldsymbol\Sigma_i^{\mathrm{mc}}
=\det\left(\boldsymbol\Sigma_i^{\mathrm{dir}}\right)^{1/3}\mathbf I
=s\det(\mathbf D_i)^{1/3}\mathbf I.
$$

这样既保留了 DTI 驱动的平均电导率空间分布，又去除了方向各向异性，可作为对照模式 [4]。

三种模式均遵循 SimNIBS 的特征值、最大电导率和各向异性比安全约束；未选为各向异性的组织统一使用 $`\boldsymbol\Sigma_i=\sigma_t\mathbf I`$。`vn` 模式会执行两轮“归一化与边界截断”，若第二轮触发边界截断，最终行列式可能与上述理想等式略有偏差。

退化输入与数值选项的处理方式如下：

- **奇异 `vn` 张量**：非零秩亏张量的行列式为零，无法做体积归一化，因此 `vn` 默认直接报错。如需自动修复，可显式指定 `tensor-to-mesh --vn-singular-policy regularize`，程序会先将奇异谱投影到设定的最大各向异性比，再执行常规安全截断，并在 QA 中记录修复的单元数。
- **全零 `dir`/`mc` 组织**：默认开启强度校准（`correct_intensity=True`）时，若某各向异性组织全为零则无法拟合全局缩放因子，程序会报错；指定 `--no-correct-intensity` 可切换至未校准的安全路径。
- **特征分解与坐标基底**：所有流程默认启用 `--eigensystem-mode stable`（采用对称 `eigh`，保证重特征值下仍输出正交基底）与 `--basis-mode physical`（分别归一化仿射矩阵各列，支持倾斜及非等距体素并拒绝剪切变换）。两者均提供 `--*-mode simnibs46-literal` 选项用于与上游行为对照。在 FEM 与先导场运行期间，这些设置仅注入当前 `SESSION` 实例，不会改动本地已安装的 SimNIBS 包。

参考文献：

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

SimNIBS 上游实现细节可参考官方 [dwi2cond 文档](https://simnibs.github.io/simnibs/build/html/documentation/command_line/dwi2cond.html)。

## 🐍 安装

本工具基于 Python 3.11。在已有的 SimNIBS 4.6.0 环境中，可从 [v0.6.0 发布页](https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.6.0)下载 wheel，并在不改动原有依赖的前提下安装：

```bash
conda activate simnibs
python -c "import simnibs; assert simnibs.__version__ == '4.6.0'"
python -m pip install --no-deps dwi2cond_xp-0.6.0-py3-none-any.whl
dwi2cond-xp --help
```

如需从源码创建独立的完整流程环境：

```bash
conda env create -f environment.yml
conda activate dwi2cond-xp-simnibs46
python -m pip install -e .
```

如果只需要张量计算核心（不调用 SimNIBS 仿真），在任意 Python 3.11 环境中运行 `python -m pip install .` 即可。CUDA 依赖为可选项，需另行安装。详细环境配置见[复现说明](docs/zh/REPRODUCIBILITY.md)。

## 📥 输入文件与坐标

- **DWI 与梯度**：四维 DWI、b 值和 b 向量需按相同的采集卷顺序排列。DTI 模型拟合 `b=0` 与单个非零壳层，多壳层数据需先显式选壳。
- **掩膜与 `grad_dev`**：脑掩膜和可选的 HCP/FSL 九分量 `grad_dev` 须与对应图像网格一致。
- **已拟合张量**：有限值 `(X, Y, Z, 6)` NIfTI，分量顺序为 `Dxx, Dxy, Dxz, Dyy, Dyz, Dzz`。
- **默认坐标约定**：梯度旋转、存储重排、PPD 和张量基底默认均保持物理方向；如需与上游行为对照，可通过显式参数切换。
- **T1 配准**：需要完整的 CHARM `m2m_<subject>` 目录，并将配准后的 `DTI_coregT1_tensor.nii.gz` 写入 T1 网格。

相位编码轴约定、支持的畸变校正和坐标选项详见[输入文件与坐标](docs/zh/INPUTS.md)。

## 🚀 最小流程

默认端到端流程（legacy 运动/涡流校正 + 非线性 T1 配准）：

```bash
dwi2cond-xp run-pipeline \
  raw_dwi.nii.gz bvals bvecs m2m_subject workflow_outputs \
  --workers 8
```

包含反向相位编码数据时（TOPUP + EDDY）：

```bash
dwi2cond-xp run-pipeline \
  raw_dwi.nii.gz bvals bvecs m2m_subject workflow_outputs \
  --preprocessing-mode eddy \
  --reverse-phase-encoding reverse_pe_4d.nii.gz \
  --readout-seconds 0.05 --phase-encoding-direction y --workers 8
```

从已拟合的扩散张量直接进入配准与发布阶段：

```bash
dwi2cond-xp run-prefit-pipeline \
  DTI_tensor.nii.gz m2m_subject workflow_outputs --workers 8
```

QA 通过后，流程会将配准张量及其溯源记录写入 `m2m_subject`（若写入失败会自动回滚到此前校验通过的文件）。预览 C3–C4 固定电极 tDCS 仿真配置：

```bash
dwi2cond-xp simulate-tdcs m2m_subject simulation_outputs \
  --mode vn \
  --anode C3 --cathode C4 --current-ma 1 \
  --shape rect --dimensions 50 50 --thickness 4 \
  --solver pardiso --volume-tissues 1 2 3 \
  --cpus 8 --dry-run
```

去掉 `--dry-run` 即可执行求解，四种电导率模式请使用各自独立的输出目录。导出的电场为 T1 网格上的 `Ex, Ey, Ez` 向量 NIfTI，掩膜限定为白质/灰质/脑脊液（标签 1、2、3）。各独立阶段命令见[使用说明](docs/zh/USAGE.md)。

## 🎨 四模式图

```bash
dwi2cond-xp compare-fields \
  scalar_E.nii.gz vn_E.nii.gz dir_E.nii.gz mc_E.nii.gz \
  m2m_subject/T1.nii.gz m2m_subject/final_tissues.nii.gz \
  electric_field_xyz_3x4.png \
  --view components --plane axial --mask-labels 1 2 3
```

行依次为 `Ex`、`Ey`、`Ez`，列依次为 `scalar`、`vn`、`dir`、`mc`，使用统一的对称色阶，切片取脑掩膜面积最大的层面：

![四模式电场分量](docs/images/electric_field_xyz_3x4.png)

幅值图基于同一组向量场，采用统一的正值色阶：

![四模式电场幅值](docs/images/electric_field_magnitude_2x2.png)

两幅图均生成自私有 HCP 数据上的四模式验证仿真。

## ⚡ 先导场支持

`simulate-leadfield` 支持在全部四种电导率模式下配置 SimNIBS `TDCSLEADFIELD`。原生 HDF5 结果可导出为 `(N_spatial * 3, N_electrode - 1)` 的 NumPy 矩阵及 JSON 说明文件。电极帽中的第一个电极作为参考，其余每个电极构成一个 1 A 基底。

接口调用与输出格式均已通过自动化测试，全被试、全电极的先导场耗时基准尚未开展。详细约定见[SimNIBS 集成](docs/zh/USAGE.md)。

## 🧪 验证结果

自动化测试覆盖图像方向、梯度处理、两轮 WLS 拟合、GRE/TOPUP/EDDY 预处理、仿射与 FNIRT 配准、PPD 重定向、电导率映射及 SimNIBS 集成，包含与真实 FSL 6.0.4 和 SimNIBS 4.6.0 的合成数据对照。

在 `v0.6.0` 中，回归测试套件通过 **920 项测试**（未配置 FSL/SimNIBS 环境时跳过 `46` 项可选外部工具对照），核心数值算子与解析解或参考 `float64` 实现的一致性达到 `~1e-15`。在 HCP 108 卷端到端流程与 FSL 6.0.4 的对照中，原空间脑掩膜 Dice 达到 `0.9962`，`FA2T1.mat` 线性最大差收紧至 `1.065e-3`（平移差 `0.149 mm`），最终 T1 空间张量 P99 误差为 `6.975e-6`；CPU 与 CUDA 的原空间产物差异为 `0.0`，最终有效掩膜 Dice 为 `0.999997`，形变场差异中位数为 `0.0049 mm`。完整指标和测试条件见[验证记录](docs/zh/VALIDATION.md)。

真实数据验证基于私有 WU-Minn HCP 数据。本仓库仅包含上述两张渲染后的对比图，不分发原始影像或被试衍生数据；数据获取须遵守 [WU-Minn HCP 使用条款](https://hcp-db.humanconnectome.org/study/hcp-young-adult/document/wu-minn-hcp-consortium-open-access-data-use-terms)。

## 🎯 后续路线图

后续维护聚焦于数值正确性、跨平台兼容性以及经过实测验证的运行效率优化。当前支持范围与工作重点见[项目状态](docs/zh/ROADMAP.md)。

## 📂 文档与社区

- [文档目录](docs/zh/README.md)
- [命令示例](docs/zh/USAGE.md)与[输入要求](docs/zh/INPUTS.md)
- [算法说明](docs/zh/METHODS.md)与[电导率公式](docs/zh/CONDUCTIVITY.md)
- [验证记录](docs/zh/VALIDATION.md)、[性能报告](docs/zh/BENCHMARKS.md)与[复现说明](docs/zh/REPRODUCIBILITY.md)
- [v0.6.0 版本说明](docs/zh/RELEASE_NOTES_v0.6.0.md)与[更新记录](docs/zh/CHANGELOG.md)
- [贡献指南](docs/zh/COMMUNITY.md)、[使用支持](docs/zh/COMMUNITY.md)、[安全政策](docs/zh/COMMUNITY.md)与[社区行为准则](docs/zh/COMMUNITY.md)
- [第三方说明](docs/zh/THIRD_PARTY_NOTICES.md)

## 🙏 引用与许可证

在发表成果中使用 `dwi2cond-xp` 时，请引用 [CITATION.cff](CITATION.cff)，并同时引用 SimNIBS 及流程中使用的扩散图像处理软件。本项目由社区独立维护，采用 [GPL-3.0-only](LICENSE) 许可证，第三方依赖保留各自许可。

验证数据部分由 WU-Minn Human Connectome Project 提供（David Van Essen 与 Kamil Ugurbil 领导，获 NIH Blueprint 及华盛顿大学 McDonnell Center for Systems Neuroscience 支持）。详见 [HCP 引用指南](https://hcp-db.humanconnectome.org/study/hcp-young-adult/document/hcp-citations)。
