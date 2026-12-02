# v0.4.0 发布说明

[English](../../en/archive/RELEASE_NOTES_v0.4.0.md) | [简体中文](../../zh/archive/RELEASE_NOTES_v0.4.0.md)

[文档目录](../README.md) · [项目首页](../../../README.zh-CN.md) · [更新记录](../CHANGELOG.md)

发布日期：2026-10-14。

v0.4.0 修正了全流程中的梯度与张量坐标处理，并显著提升了预处理、配准与 QA 的运行效率。默认仍使用 CPU，同时提供可选 CUDA 后端以加速 FNIRT Hessian 装配和 PPD 张量重定向。

## 算法修正

- Legacy 运动校正在最终运动变换所用的 FSL scaled-mm 基底中旋转梯度。
- 存储轴重排时同步变换 b 向量、压缩张量与列优先梯度偏差矩阵（`grad_dev`）。
- GRE、TOPUP 和 EDDY 在内部放射学网格边界统一处理正负行列式输入。
- 仿射和稠密形变采样区分头字段 `pixdim` 与世界仿射；要求尺度一致的路径在不一致时直接报错。
- PPD 与折叠 QA 使用包含目标体素尺寸的物理 Jacobian。
- 电导率映射分别归一化仿射矩阵各列，并将所选基底与特征系统传递给 SimNIBS FEM 及先导场会话。
- 修复 Windows 下将 NIfTI 写回原输入文件或硬链接时的失败问题。
- 外部场 QA 在准备后的场图上执行，最终 QA 全部通过后再将张量与溯源记录写入 `m2m` 目录。

## 性能提升

原始数据准备和 WLS 复用不变矩阵并减少大数组拷贝；仿射与刚体 QA 配准共享只读图像金字塔。FNIRT 复用样条遍历并以 CSR 格式保存 LM 工作 Hessian，继续使用 CPU PCG 求解。PPD、张量分解和 QA 均采用受控分批处理。

可选 CUDA 后端支持 `float64` Hessian 累加以及分批 PPD 采样、Jacobian、特征分解与旋转；LM/PCG 求解和文件读写仍在 CPU 执行。

## 从 v0.3.0 迁移

| 设置 | 默认值 | 对照选项 |
| --- | --- | --- |
| 梯度运动旋转 | `--bvec-mode corrected` | `--bvec-mode compat46` |
| 存储分量 | `--component-mode physical` | `--component-mode simnibs46-literal` |
| PPD Jacobian | `--jacobian-mode physical` | `--jacobian-mode simnibs46-literal` |
| 张量到世界坐标基底 | `--basis-mode physical` | `--basis-mode simnibs46-literal` |
| 电导率特征系统 | `--eigensystem-mode stable` | `--eigensystem-mode simnibs46-literal` |
| FNIRT Hessian 设备 | `--fnirt-device cpu` | `--fnirt-device cuda` |
| PPD 设备 | `--ppd-device cpu` | `--ppd-device cuda` |

`stable` 特征系统在 v0.3.0 中已是默认选项，本版起同时应用于 SimNIBS FEM 和先导场会话。由于修正了坐标处理，受影响的张量与电场输出会相对 v0.3.0 发生变化。

`--bvec-mode compat46` 仅跳过运动旋转（在 `--component-mode physical` 下，存储重排仍会旋转梯度）；`--jacobian-mode simnibs46-literal` 仍保留物理折叠 QA。各对照选项与 `strict-fsl`/`robust` 有效性策略相互独立，也不会关闭 GRE/TOPUP/EDDY 或发布回滚修复。详见[输入说明](../INPUTS.md)。

## CPU 与可选 CUDA 用法

在 Python 3.11 环境中安装 wheel（SimNIBS 流程要求 4.6.0，见[安装说明](../../../README.zh-CN.md#-安装)）。

在非线性配准中同时启用两个 CUDA 后端：

```bash
dwi2cond-xp run-pipeline raw_dwi.nii.gz bvals bvecs m2m_subject workflow_gpu --fnirt-device cuda --ppd-device cuda --workers 8
```

`--fnirt-device cuda` 需要 Numba CUDA，`--ppd-device cuda` 还需要 CuPy（基础包不包含这两项依赖）。两个选项同样适用于 `register-t1-nonlinear` 和 `run-prefit-pipeline`。

## 端到端实测摘要

在 Linux（8 核 Xeon Gold 6230、RTX 2080 Ti）上，热缓存 HCP 单壳层运行（`nomoco`、`grad_dev`、非线性 T1 配准、QA 与 `m2m` 写入，关闭 FEM）耗时为 **CPU 205.452 秒**（主机 RSS 峰值 **6.498 GiB**）、**CUDA 163.342 秒**（主机 RSS 峰值 **6.723 GiB**，GPU 分配峰值 **8.834 GiB**）。分阶段耗时及与 v0.3.0 和 FSL 6.0.4 的对比见[性能报告](../BENCHMARKS.md)。

## 发布验证

Linux 测试通过 **960 项测试**（无跳过，含真实 FSL 6.0.4 与 SimNIBS 4.6.0 对照），语句覆盖率 **100%**（15,364 / 15,364 条语句）。CPU 与 CUDA 对照中 64 项数值产物有 61 项逐字节一致，脑内张量相对 L2 差为 `1.8693e-9`。跨平台测试与数值对照结果见[验证记录](../VALIDATION.md)。
