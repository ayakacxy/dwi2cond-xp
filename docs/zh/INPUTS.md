# 输入文件与坐标

[English](../en/INPUTS.md) | [简体中文](../zh/INPUTS.md)

[文档目录](README.md) · [项目首页](../../README.zh-CN.md)

`dwi2cond-xp` 支持原始单壳层 DWI、预处理后的 DWI 以及已拟合的六分量张量三种输入，请根据数据当前的处理阶段选择对应入口。

## 所需文件

| 输入 | 要求 |
| --- | --- |
| DWI | 有限值四维 NIfTI；b 值和 b 向量与图像采集卷顺序一致 |
| 梯度 | 每个采集卷对应一个 b 值和一个向量；b 向量支持 `3×N` 或 `N×3` |
| 脑掩膜 | 与目标图像具有相同的空间尺寸和仿射矩阵 |
| 梯度偏差 | 可选 HCP/FSL 九分量 `grad_dev`，位于原始 DWI 网格 |
| 拟合张量 | 有限值 `(X, Y, Z, 6)` NIfTI，分量顺序为 `Dxx, Dxy, Dxz, Dyy, Dyz, Dzz` |
| 头模型 | SimNIBS 4.6 CHARM 生成的 `m2m_<subject>` 目录，包含 T1 与分割结果 |

张量模型拟合 `b=0` 图像卷及单个非零壳层。多壳层数据需先用 `select-shell` 或 `fit-dti --shell` 显式选壳。独立的 `fit-dti --b0-threshold` 可纳入近零 b 值，而原始 DWI 完整流程采用精确 `b=0` 选择。选壳设置与 `strict-fsl` / `robust` 拟合策略相互独立。

## 不做运动/畸变校正的原始 DWI（`nomoco`）

`preprocess-nomoco` 对齐 `b0` 图像卷以生成参考图像和脑掩膜，随后直接拟合 DWI，不对扩散采集卷施加运动、涡流或磁敏感校正。该入口适用于无需校正或已由外部工具完成校正的数据。

存储重排遵循 FSL/NewNifti 的 `float32` Gram–Schmidt 与带符号轴置换规则。默认启用物理分量处理，同步将 b 向量和列优先 `grad_dev` 矩阵变换到重排后的 FSL 基底。非负信号下限在最终拟合前应用。

若输入是方向已规范、数值有限且非负的未压缩 `float32` `.nii` 文件，经分块校验后会直接通过内存映射（mmap）读取；其他格式（包括 `.nii.gz`）会一次性规范化为 `DWIforfit.nii`，实际采用的方式会记录在 `nomoco_qa.json` 中。

## 运动与畸变校正

### Legacy 校正

`preprocess-legacy` 执行两轮 6/12 自由度校正，将校正后的扩散均值图对齐到 `nodif`，并使用直接的 6 自由度 `b0` 配准；最后组合变换，对每个原始采集卷仅做一次 sinc 插值。

默认 `--bvec-mode corrected` 在 FSL scaled-mm 基底中应用最终运动仿射的有限应变旋转，并对非零壳层向量重新归一化。`--bvec-mode compat46` 跳过运动旋转（但存储轴变化时仍会旋转向量，除非同时指定 `--component-mode simnibs46-literal`）。

### GRE 场图校正

`prepare-fieldmap` 接收幅度图、已解缠的 `rad/s` 场图和 `b0` 脑图像，并需提供 `--dwell-ms` 与相位编码方向；可选掩膜应与对应图像网格一致。包裹的 Siemens 相位图需先使用外部工具解缠。

生成的位移场形状为 `(X, Y, Z, 3)`，单位为带符号的 NIfTI 世界坐标毫米，与 DWI 网格一致。可将其与校正掩膜传给 `preprocess-legacy --fieldmap-displacement`，或由 `run-pipeline` 直接从 GRE 输入自动准备。

### 反向相位编码 TOPUP 与 EDDY

`prepare-topup` 接收两幅尺寸和仿射矩阵完全一致的有限值三维 `b0` 图像，读出时间须为正值，相位编码方向支持 `x`、`x-`、`y`、`y-`（对应 SimNIBS 4.6 / FSL 6.0.4 的 TOPUP 流程）。

`prepare-eddy` 接收单壳层 DWI、对应梯度、同网格脑掩膜及正读出时间。不使用 TOPUP 时，EDDY 也支持 `z`、`z-`。可选磁敏感场须为有限值、单位为 Hz 且位于 DWI 网格。

提供四维反向相位编码序列时，`run-pipeline` 会依次完成存储重排、刚体对齐与平均、TOPUP 估计、基于首幅校正 `b0` 生成 EDDY 掩膜以及 EDDY 校正（支持 `x`/`y` 方向）。若无反向序列，流程自动构建精确 `b0` 均值和 BET `f=0.2` 掩膜，也可用 `--dwi-brain-mask` 覆盖该掩膜（来源会写入清单）。

相位编码参数均指存储重排后的 FSL 内部坐标轴，程序不会自动换算原始 NIfTI/BIDS 的 `i/j/k` 轴。具体命令见[使用示例](USAGE.md)。

## 预处理 DWI 与已拟合张量

调用 `fit-dti` 时，输入 DWI 应已完成所需的运动与畸变校正，梯度也应包含对应的运动旋转，并确保 DWI、梯度和掩膜彼此对齐。

`run-prefit-pipeline` 导入六分量张量，在保持物理方向的前提下完成存储重排与张量分解，随后进入 T1 配准和 QA。如有拟合有效性掩膜建议一并传入。

## 坐标与兼容选项

| 选项 | 默认值 | 对照行为 |
| --- | --- | --- |
| `--bvec-mode` | `corrected` | `compat46` 跳过运动引起的梯度旋转 |
| `--component-mode` | `physical` | `simnibs46-literal` 仅重排存储、不变换物理分量 |
| `--jacobian-mode` | `physical` | `simnibs46-literal` 使用逐体素 PPD 导数 |
| `--basis-mode` | `physical` | `simnibs46-literal` 使用上游仿射归一化方式 |
| `--eigensystem-mode` | `stable` | `simnibs46-literal` 使用上游通用特征求解器 |

这些选项彼此独立，且不影响有效性策略（`strict-fsl` 对无效拟合或不安全形变报错；`robust` 剔除无效拟合体素、对不安全形变位置填零并记入 QA）。

## T1 配准

`register-t1` 基于 `DTI_FA.nii.gz` 估计到 T1 的仿射变换，并将 `DTI_tensor.nii.gz` 映射至 T1 网格。需要 CHARM 目录中的 `T1.nii.gz`、`segmentation/labeling.nii.gz`、`segmentation/T1_bias_corrected.nii.gz` 和 `final_tissues.nii.gz`（可选 `DTI_sse.nii.gz` 用于 SSE QA）。仿射模式执行 12 自由度配准并附带独立的 6 自由度 QA 配准；刚体模式使用 6 自由度。

`register-tensor` 直接应用外部提供的 4×4 输入世界坐标到参考世界坐标仿射矩阵，不自行估计配准。仅当外部工具已确认 DWI 与 T1 处于同一世界坐标系时再使用 `--assume-aligned`（同一被试的图像默认未必对齐）。

`register-t1-nonlinear` 运行 SimNIBS 4.6 对应的 FNIRT 方案与 PPD 重定向，并在 PPD 之后应用必填的脑掩膜。输出包含样条系数、形变场、Jacobian、配准后的张量/FA/V1、有效性掩膜和 QA；折叠或近奇异区域按所选有效性策略处理。

FSL 风格采样读取头字段 `pixdim`，世界坐标使用有效仿射矩阵。仿射与稠密形变路径支持两者尺度不同，而原始预处理和 FNIRT 要求二者一致（不一致时请先重采样到明确网格）。物理 PPD 按目标体素尺寸计算毫米位移导数，两种 PPD 模式下的折叠 QA 均使用物理 Jacobian。物理电导率基底分别归一化仿射各列并拒绝剪切。

## CHARM 输出与电导率

所有 T1 流程均要求存在 `final_tissues.nii.gz`（即使关闭 FEM），并将最终张量写至 `m2m_<subject>/DTI_coregT1_tensor.nii.gz`。扩散脑掩膜对应 CHARM 标签 1–499。

FEM 仿真还需 EEG 电极帽文件和头模型网格；若缺少默认命名的网格且目录中仅存在一份网格，程序会显式传给 SimNIBS（见[SimNIBS 集成](SIMNIBS_INTEGRATION.md)）。

`tensor-to-mesh` 默认对非零奇异 `vn` 张量报错，指定 `--vn-singular-policy regularize` 可在常规安全截断前显式修复其谱并记录修复数量。详见[电导率模型](CONDUCTIVITY.md)。
