# 命令示例

[English](../en/USAGE.md) | [简体中文](../zh/USAGE.md)

[文档目录](README.md) · [项目首页](../../README.zh-CN.md)

以下示例假设已完成安装。请将示例文件名替换为实际数据路径，输出目录会自动创建。输入格式与坐标约定见[输入说明](INPUTS.md)。

## 原始 DWI 完整流程

默认执行 legacy 运动/涡流校正与非线性 T1 配准，QA 通过后将张量与溯源记录写入 `m2m_subject`：

```bash
dwi2cond-xp run-pipeline \
  raw_dwi.nii.gz bvals bvecs m2m_subject workflow_outputs \
  --workers 8
```

## 反向相位编码数据

传入反向相位编码序列时，流程自动串联 TOPUP 与 EDDY。读出时间单位为秒，PE 方向指 FSL 内部坐标轴：

```bash
dwi2cond-xp run-pipeline \
  raw_dwi.nii.gz bvals bvecs m2m_subject workflow_outputs \
  --preprocessing-mode eddy \
  --reverse-phase-encoding reverse_pe_4d.nii.gz \
  --readout-seconds 0.05 --phase-encoding-direction y --workers 8
```

## 已拟合张量

导入分量顺序为 `Dxx, Dxy, Dxz, Dyy, Dyz, Dzz` 的张量，直接执行 T1 配准、QA 与发布：

```bash
dwi2cond-xp run-prefit-pipeline \
  DTI_tensor.nii.gz m2m_subject workflow_outputs --workers 8
```

## `nomoco` 准备

适用于无需运动、涡流和磁敏感校正，或已由外部工具完成校正的数据：

```bash
dwi2cond-xp preprocess-nomoco \
  raw_dwi.nii.gz bvals bvecs nomoco_outputs \
  --workers 8
```

输出包含张量、FA、SSE、脑掩膜、有效性掩膜和 `nomoco_qa.json`。对齐后的 `b0` 均值仅用于生成参考图像和掩膜，不对扩散采集卷施加变换。

## Legacy 运动与涡流校正

执行两轮校正并按运动变换旋转梯度：

```bash
dwi2cond-xp preprocess-legacy \
  raw_dwi.nii.gz bvals bvecs legacy_outputs \
  --workers 8 --bvec-mode corrected
```

输出包含校正后的 DWI、最终逐卷变换、`nodif`、脑掩膜、张量图及 `legacy_qa.json`。`--bvec-mode compat46` 可跳过运动旋转；仅在需要与上游存储分量行为对照时才添加 `--component-mode simnibs46-literal`。

## GRE 场图校正

准备已解缠的 `rad/s` 场图，并将生成的位移场传入 legacy 校正：

```bash
dwi2cond-xp prepare-fieldmap \
  magnitude.nii.gz field_rads.nii.gz nodif_brain.nii.gz fieldmap_out \
  --dwell-ms 0.5 --phase-encoding-direction y- --workers 8
dwi2cond-xp preprocess-legacy \
  raw_dwi.nii.gz bvals bvecs legacy_outputs \
  --fieldmap-displacement fieldmap_out/displacement_world_mm.nii.gz \
  --fieldmap-corrected-mask fieldmap_out/corrected_mask.nii.gz --workers 8
```

Dwell 时间单位为毫秒，输出位移为带符号的世界坐标毫米并配套生成校正掩膜。包裹相位图需先在外部解缠。

## 独立 TOPUP

从网格一致的正反向 `b0` 图像估计磁敏感畸变场：

```bash
dwi2cond-xp prepare-topup \
  forward_b0.nii.gz reverse_b0.nii.gz topup_out \
  --readout-seconds 0.05 --phase-encoding-direction y --workers 8
```

输出包含 Hz 场、样条系数、运动参数、校正图像、掩膜和 QA；其中 `topup_fieldcoef.nii.gz` 与 `topup_movpar.txt` 可直接作为 FSL 兼容前缀文件组使用。支持 `x`、`x-`、`y`、`y-` 四个方向。

## 独立 EDDY

运行单壳层 EDDY，可选传入已准备好的 TOPUP 场：

```bash
dwi2cond-xp prepare-eddy \
  raw_dwi.nii.gz bvals bvecs brain_mask.nii.gz eddy_out \
  --readout-seconds 0.05 --phase-encoding-direction y --workers 8 \
  --susceptibility-field topup_out/field_hz.nii.gz
```

不使用 TOPUP 时省略 `--susceptibility-field` 即可。输出包括校正及预测替换后的 DWI、每卷 16 项运动/涡流参数、旋转后的梯度、异常切片与壳层对齐文件、迭代日志及 QA。

## 拟合预处理 DWI

使用同网格掩膜、对应梯度及可选梯度偏差文件拟合张量：

```bash
dwi2cond-xp fit-dti \
  preprocessed_dwi.nii.gz bvals bvecs brain_mask.nii.gz tensor_dwi.nii.gz \
  --grad-dev grad_dev.nii.gz \
  --workers 8 \
  --valid-mask-out tensor_valid_mask.nii.gz \
  --qa-json tensor_fit_qa.json
```

多壳层数据需显式选壳；近零 b 值可通过 `--b0-threshold` 纳入，详见[输入说明](INPUTS.md)。

## 应用已有对齐

当外部处理已确认 DWI 与 T1 处于同一世界坐标系时：

```bash
dwi2cond-xp register-tensor \
  tensor_dwi.nii.gz m2m_subject/T1.nii.gz \
  m2m_subject/DTI_coregT1_tensor.nii.gz \
  --source-mask tensor_valid_mask.nii.gz \
  --assume-aligned \
  --qa-json tensor_registration_qa.json
```

否则请通过 `--world-transform` 提供输入世界坐标到参考世界坐标的仿射矩阵，或使用下一条命令自动估计配准。

## 自动仿射配准

估计 FA 到 T1 的仿射对齐并输出配准张量与 QA：

```bash
dwi2cond-xp register-t1 dti_outputs m2m_subject t1_registration_outputs \
  --mode affine --workers 8
```

## 固定电极 FEM 仿真

预览 C3–C4 tDCS 仿真配置（不启动求解器）：

```bash
dwi2cond-xp simulate-tdcs m2m_subject simulation_outputs \
  --mode vn \
  --anode C3 --cathode C4 --current-ma 1 \
  --shape rect --dimensions 50 50 --thickness 4 \
  --solver pardiso --volume-tissues 1 2 3 \
  --cpus 8 --dry-run
```

去掉 `--dry-run` 即可执行求解，`scalar`、`vn`、`dir`、`mc` 四种模式请分别指定独立输出目录。每次求解导出 T1 网格上的 `Ex, Ey, Ez` 向量 NIfTI，掩膜限定为白质/灰质/脑脊液（标签 1、2、3），幅值为 `sqrt(Ex^2 + Ey^2 + Ez^2)`。

## 比较电场

使用统一对称色阶绘制四种模式的电场分量图：

```bash
dwi2cond-xp compare-fields \
  scalar_E.nii.gz vn_E.nii.gz dir_E.nii.gz mc_E.nii.gz \
  m2m_subject/T1.nii.gz m2m_subject/final_tissues.nii.gz \
  electric_field_xyz_3x4.png \
  --view components --plane axial --mask-labels 1 2 3
```

行对应 `Ex`、`Ey`、`Ez`，列对应 `scalar`、`vn`、`dir`、`mc`，自动选取脑掩膜面积最大的切片。先导场输出约定见[SimNIBS 集成](USAGE.md)。

## CPU 与 CUDA

默认使用 CPU。在非线性配准中同时启用两个可选 CUDA 后端：

```bash
dwi2cond-xp run-pipeline raw_dwi.nii.gz bvals bvecs m2m_subject workflow_gpu --fnirt-device cuda --ppd-device cuda --workers 8
```

`--fnirt-device cuda`（可分离样条 Hessian 装配与 GPU 常驻对角 PCG）和 `--ppd-device cuda`（单核融合 PPD）均需要 Numba CUDA 与 CuPy；NIfTI 文件写出仍在 CPU 完成。这两个参数同样适用于 `register-t1-nonlinear` 和 `run-prefit-pipeline`。依赖配置见[复现说明](REPRODUCIBILITY.md)。

## SimNIBS 4.6 集成

仿真命令基于完整的 SimNIBS 4.6 CHARM 头模型（`m2m_<subject>`）。张量处理核心可在未安装 SimNIBS 的环境下独立运行，网格电导率映射、FEM 仿真和先导场计算则需要 SimNIBS 4.6.0。

### 头模型输入

仿真需要头模型网格、T1 图像、`final_tissues.nii.gz` 以及 EEG 电极帽文件；各向异性模式还需要位于 T1 网格上的 `DTI_coregT1_tensor.nii.gz`。如果目录中缺少默认命名的网格文件但仅存在一份 `.msh` 网格，程序会自动将其显式传给 SimNIBS 会话。

### 固定电极 tDCS 仿真

`simulate-tdcs` 会创建 SimNIBS `SESSION`（默认使用 Pardiso 求解器），各电导率模式写入各自独立的输出目录并生成运行清单。所选特征系统与张量基底通过当前会话实例的适配器注入，不会改动已安装的 SimNIBS 模块。

导出的 T1 网格向量电场 NIfTI 末轴顺序为 `Ex, Ey, Ez`，掩膜限定为白质、灰质和脑脊液（标签 1、2、3），其余区域为零。Dry-run 预览与正式求解命令见[使用说明](USAGE.md)。

### 先导场

`simulate-leadfield` 支持在 `scalar`、`vn`、`dir` 和 `mc` 模式下配置 `TDCSLEADFIELD`。原生 HDF5 数组形状为 `(N_basis, N_spatial, 3)`，电极帽中的第一个电极作为参考，其余每个电极对应一个 1 A 基底。

可选的 NumPy 导出会将矩阵重排为 `(N_spatial * 3, N_basis)`，并附带 JSON 清单记录电极顺序、参考电极、单位、空间采样、分量顺序、张量路径、模式及求解器。ROI 与避让掩膜分别保存为布尔型 `.npy` 文件，网格标签保持不变。

该路径的接口调用与输出格式均已通过自动化测试，全被试、全电极先导场的耗时基准尚未开展。已有的数值与 FEM 验证结果见[验证记录](VALIDATION.md)。
