# 更新记录

[English](../en/CHANGELOG.md) | [简体中文](../zh/CHANGELOG.md)

[文档目录](README.md) · [项目首页](../../README.zh-CN.md)

按版本记录主要变更。详细测试指标与耗时数据见[验证记录](VALIDATION.md)和[性能报告](BENCHMARKS.md)。

## [Unreleased]

## [0.6.0] - 2026-12-26

### 概述

在 `v0.5.0` 领域分层架构上统一 `float32` 存储与严格 IEEE-754 `float64` 计算体系（全程 `fastmath=False`），进一步对齐 FSL 6.0.4 与 SimNIBS 4.6.0 算法边界，并重构 FNIRT、PPD、FLIRT、DTI 拟合与畸变校正核心引擎。HCP 108 卷 8 核全流程 CPU 提速 **1.71×**（`205.45 → 120.42 s`，峰值内存 `5.78 GiB` 单进程），可选 CUDA 提速 **1.39×**（`163.34 → 117.27 s`）且峰值显存降低 **89.2%**（`8.83 → 0.96 GiB`）。

### 性能与架构升级

- 新增可分离 3D B 样条引擎（`preprocessing/_spline_separable.py`）与共享 `int32` CSR 索引的分块 FNIRT 算子（`FnirtBlockHessianCpu` / `FnirtBlockHessianCuda`），GPU 路径将聚集、SpMV 与整段对角 PCG 驻留在显存中执行，消除 25M+ 非零元素的 `bmat` 拼接与设备到主机拷贝（`fnirt_estimation` CPU `93.34 → 27.59 s`）。
- 新增内联 `float64` 3×3 循环 Jacobi 特征分解（`core/tensor.py`）并实现单核融合 CPU / CUDA PPD 核函数，`warp_resample_ppd` 提速 **3.93× (CPU) / 7.43× (CUDA)**，GPU 峰值显存从 `8.83 GiB` 降至 `0.96 GiB`。
- 重构 `flirt_cost.py` 与 `flirt_pyramid.py`，采用内联一维扁平 `float64` 三线性插值与无锁 `shared_numba_threads` 并发执行 12/6 自由度配准，`register_t1` 从 `27.03 s` 降至 `22.84 s`。
- 将 `dti/fit.py` 改为单遍寄存器级并行 WLS 拟合、`dti/nifti.py` 改为进程内 z 切片并行（峰值进程数 `9 → 1`），`qa.py` 并发计算双路均值，并大幅加速 TOPUP Hessian（36.1×）、仿射张量 6×6 旋转（25.1×）、EDDY 法方程（9.55×）、场图前向形变（7.48×）与高斯平滑（6.09×）。

### 修复

- 清除嵌套混合精度转换，修复 Numba `@njit` 核函数中 `float(float32)` 未升位导致的隐性单精度截断，核心算子相对参考实现误差收敛至 `~1e-15`。
- 对齐 FSL 6.0.4 与 SimNIBS 4.6.0 细节：FLIRT 端点收缩与 `[0.5, 2.0]` 尺度钳位、FNIRT 拓扑步数保护与恒等快路径参数透传、PPD `grid-constant` 逐角点边界判断与非有限行列式拦截、TOPUP 3D 单卷支持与 `b0_threshold = 100.0`、GRE 未掩膜 `b0` 解变形、EDDY z 轴平移与 `ApplyLocationReference`、脑掩膜 1-ring 邻域系数以及 `rigid`/`legacy` 阶段 0 惰性链式初值传递。
- 修复 `core/runtime.py` 共享线程池锁作用域与 `core/io.py` 压缩提交失败后的缓冲恢复。

### 调整

- 简化数值代码结构并更新双语技术文档、基准记录与发布说明。

[v0.6.0 发布说明与升级指南](RELEASE_NOTES_v0.6.0.md)。

## [0.5.0] - 2026-12-02

### 概述

按领域分层对包结构、CLI 与测试目录进行系统性整理与模块化重构，实现高内聚、低耦合，同时保持全部算法逻辑与数值结果完全不变。

### 调整

- 将共享底层原语（`io`、`runtime`、`tensor`、`transforms`、`orientation`、`image_ops`、`resampling`、`pipeline`）沉淀至 `dwi2cond_xp.core`，彻底消除跨层反向依赖。
- 将顶层领域模块归类为 `dwi2cond_xp.dti`、`dwi2cond_xp.simnibs`（合并 `simnibs_adapter` 与 `simnibs_tensor_consumer`）及 `dwi2cond_xp.viz`。
- 将 `dwi2cond_xp.preprocessing` 重组为 `registration/`（含独立 `backends/cuda/` 可选 CUDA 后端及合并后的 `flirt_cost`）、`distortion/`（将 `eddy` 拆分为 `eddy_gp`、`eddy_warp` 与 `eddy`）及 `workflows/`。
- 将单文件 CLI 拆分为 `dwi2cond_xp.cli` 子命令模块（`dti_commands`、`preprocess_commands`），同时保留 `dwi2cond-xp` 命令入口与惰性公开导出接口。
- 将测试套件按领域整理至 `core/`、`dti/`、`simnibs/`、`viz/`、`preprocessing/`、`release/` 子目录。
- 优化双语文档表述，提升可读性与流畅度。

## [0.4.0] - 2026-10-14

### 概述

修正全流程中的梯度与张量几何处理，提供 CPU 优化及可选 CUDA 加速。

### 修复

- 修正 legacy 运动梯度旋转，以及存储重排时的物理向量与张量分量变换。
- 修复 GRE/TOPUP/EDDY 图像手性处理、物理 PPD 导数和倾斜网格上的电导率基底。
- 区分 NIfTI 头字段采样尺度（`pixdim`）与有效世界仿射矩阵。
- 将所选特征系统和基底设置应用到 SimNIBS FEM 与先导场会话。
- 修复 Windows 下原地及硬链接 NIfTI 写回失败问题。
- 在准备后的外部场上执行 QA，并在最终 QA 全部通过后再发布 `m2m` 张量与溯源记录。

### 调整

- 减少重复数据准备、矩阵装配、样条遍历、图像 I/O 及大型临时数组分配。
- 新增可选 `--fnirt-device cuda` 与 `--ppd-device cuda` 后端（默认保持 CPU）。
- 保留原有求解器调度、停止条件及独立的原始/最终 WLS 拟合。
- 重整双语文档并同步打包文档。

详见 [v0.4.0 发布说明与迁移指南](archive/RELEASE_NOTES_v0.4.0.md)。

## [0.3.0] - 2026-08-30

### 修复

- 修复 v0.2.0 审计中发现的数据流、掩膜、b 向量归一化、派生图、预拟合导入与 `m2m` 发布问题。
- 对齐 FSL/NewNifti 方向规则，锁定经验证的 NumPy/Numba 版本，修复 CHARM 标记与网格解析。
- 修正 legacy 矩阵基底、BET 射线端点与采样，以及 TOPUP 系数 intent 元数据。
- 新增 `stable` 与 `simnibs46-literal` 电导率特征系统、显式奇异 VN 处理及更完整的 FEM 执行标识，并禁用真实 FEM 求解的缓存复用。

逐项细节保留在第三、第四轮复核及整改记录中（科学基线 `ae5a6a7`）。

## [0.2.0] - 2026-08-24

### 新增

- 纯 Python 实现 SimNIBS 4.6 预处理路径：legacy 运动/涡流校正、GRE 场图、TOPUP 与单壳层 EDDY。
- 自动仿射与 FNIRT 非线性配准，以及 PPD 张量重定向。
- 阶段溯源、缓存及数值参考样例。

科学基线 `20f4092`；后续[算法审计](archive/V0.2.0_ALGORITHM_AUDIT_REPORT_2026-08-25.md)中的问题已在 v0.3.0 中修复。

## [0.1.0] - 2026-08-21

### 新增

- 两轮 WLS DTI 拟合及可选梯度非线性校正。
- 张量重采样、重定向及 `scalar`/`vn`/`dir`/`mc` 电导率映射。
- SimNIBS 固定电极与先导场接口、电场对比图及 QA 记录。

科学基线 `29f98a4`。

## 发布历史

v0.1.0–v0.3.0 标签于 2026-08-29 重新发布以更新文档和元数据，v0.3.0 标签于 2026-08-30 在第四轮复核后更新。所有审计报告、整改记录及标签基线均保留在仓库中。

[0.6.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.6.0
[0.5.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.5.0
[0.4.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.4.0
[0.3.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.3.0
[0.2.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.2.0
[0.1.0]: https://github.com/ayakacxy/dwi2cond-xp/releases/tag/v0.1.0
