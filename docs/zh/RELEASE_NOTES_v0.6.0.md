# v0.6.0 发布说明

[English](../en/RELEASE_NOTES_v0.6.0.md) | [简体中文](../zh/RELEASE_NOTES_v0.6.0.md)

[文档目录](README.md) · [项目首页](../../README.zh-CN.md) · [更新记录](CHANGELOG.md)

发布日期：2026-12-26。

`v0.6.0` 在 `v0.5.0` 领域分层架构基础上完成了数值架构、算法一致性与核心计算引擎的全面升级：统一了 `float32` 存储 / 严格 IEEE-754 `float64` 计算（全程 `fastmath=False`）的双层精度体系，进一步对齐了 FSL 6.0.4 与 SimNIBS 4.6.0 的多处边界细节，并重写了 FNIRT、PPD、FLIRT、DTI 拟合与畸变校正核心算子。所有核心实现保持纯 Python + Numba 跨平台架构，默认 CPU 端到端耗时相对 `v0.4.0`/`v0.5.0` 缩短 **41.4%（1.71×）**，可选 CUDA 后端将峰值显存削减 **89.2%（8.83 → 0.96 GiB）** 并将全流程带入 2 分钟以内。

## 对比 v0.4.0 / v0.5.0 的核心改进

### 1. 统一双层精度架构

- **`float32` 存储 / `float64` 计算分层**：体数据与 NIfTI 读写统一保持 `float32`（掩膜为 `bool` / `uint8`），所有插值、坐标变换、直方图统计、样条装配、优化器与特征分解计算统一在严格 IEEE-754 `float64`（`fastmath=False`）下完成，消除了算法中间步骤反复在单双精度之间来回转换的问题。
- **修复 Numba 隐性单精度截断**：修复了 `@njit` 核函数中 `float(arr[...])` 读取 `float32` 数组仍保留单精度的问题，在 WLS 拟合、Jacobi 张量分解、FLIRT 三线性插值、金字塔重采样与 PPD 位移差分中统一改为显式 `np.float64(...)`，算子误差从 `~1e-7` 收敛至 `~1e-15`。
- **优化器结构统一**：合并 `preprocessing/registration/flirt_optimizer.py` 中重复的一维线搜索（Brent）实现，使同步与协程路径共用同一套数值逻辑。

### 2. 核心计算引擎重构与性能提升

- **可分离 3D B 样条引擎与分块 FNIRT 算子**（`preprocessing/_spline_separable.py`、`preprocessing/registration/fnirt.py`、`preprocessing/registration/backends/cuda/fnirt.py`、`preprocessing/distortion/topup_optimizer.py`）：
  - 以 X→Y→Z 可分离 `float64` 收缩统一实现 FNIRT 与 TOPUP Hessian 装配，使用 `int32` 索引表并直接构造规范排序 CSR/CSC 块，避免重复校验与转置拷贝。
  - 引入 `FnirtBlockHessianCpu` 与 `FnirtBlockHessianCuda`，6 个对称位移块共享一套 `int32` CSR 索引，通过标量缩放实现 $`O(1)`$ Levenberg–Marquardt 阻尼更新；GPU 路径将聚集、对角提取、warp-per-row 共享内存 SpMV 与整段对角 PCG 全部驻留在显存内执行，消除 2500 万级非零元素的 `bmat` 拼接与设备到主机拷贝。
  - `fnirt_estimation` 耗时在 CPU 上从 `93.34 s` 降至 **`27.59 s`（3.38×）**，在 GPU 上从 `58.10 s` 降至 **`27.62 s`（2.10×）**。
- **融合单核 CPU/CUDA PPD 与共享循环 Jacobi 特征分解**（`preprocessing/registration/nonlinear.py`、`preprocessing/registration/backends/cuda/ppd.py`、`core/tensor.py`）：
  - 实现内联 `float64` 3×3 循环 Jacobi 特征分解（`_eigh3_jacobi_f64`，15 次扫描以内收敛至 `~1e-15`），将三线性采样、有限差分雅可比、FA/重根判定、PPD 旋转与 $`\mathbf R\mathbf D\mathbf R^{\mathsf T}`$ 融合成单遍并行 Numba CPU 核和纯 Python `@cuda.jit` GPU 核，消除大批次中间 `(slab, 3, 3)` 矩阵与数十个小核启动开销。
  - `warp_resample_ppd` 在 CPU 上从 `12.43 s` 降至 **`3.16 s`（3.93×）**，在 GPU 上从 `7.06 s` 降至 **`0.95 s`（7.43×）**；GPU 峰值显存由 `8.83 GiB` 降至 **`0.96 GiB`（-89.2%）**。
  - `core/tensor.py` 复用同一 FP64 Jacobi 核执行张量特征分解，耗时从 `2.72–3.31 s` 降至 **`1.47–1.49 s`**。
- **FLIRT 无锁共享并发与内联一维三线性插值**（`core/runtime.py`、`preprocessing/registration/flirt_cost.py`、`preprocessing/registration/flirt_pyramid.py`、`preprocessing/registration/t1.py`）：
  - 新增 `numba_threads`（`RLock` 保护）与 `shared_numba_threads`，在线程安全的 TBB/OpenMP 后端下无锁并发执行 12 自由度与 6 自由度 T1 配准。
  - 新增内联一维 Fortran 扁平 `float64` 三线性插值 `_trilinear_flat_f64` 并外提 `unit_moving_weight` 分支，`register_t1` 在 CPU 上从 `27.03 s` 降至 **`22.84 s`**（其中 `dual_flirt_registration` 从 `16.64 s` 降至 **`15.04 s`**），且配准矩阵更接近 FSL 6.0.4。
- **进程内单遍 WLS DTI 拟合与外围算子加速**（`dti/fit.py`、`dti/nifti.py`、`core/tensor.py`、`preprocessing/registration/affine.py`、`preprocessing/distortion/{eddy,eddy_gp,eddy_warp,fieldmap}.py`、`core/image_ops.py`、`preprocessing/workflows/qa.py`、`core/io.py`）：
  - 新增寄存器级并行 `_fit_tensor_wls_kernel`（Cholesky 优先、部分主元 LU 兜底，单次 7×7 分解复用两遍 RHS）；`fit_dti_nifti` 改为进程内 z 切片并行，消除 8 个 fork 子进程与共享内存重复计入，整链峰值进程数由 `9` 降至 **`1`**，CPU 峰值 RSS 降至 **`5.78 GiB`**。
  - `qa.py` 在存在原始与校正 DWI 时并发计算两路均值统计（`pipeline_qa` `11.41 → 9.18 s`）；`core/io.py` 降低并行 gzip 阈值并修复提交失败后的缓冲恢复；工作流内部拟合临时图 `DWIforfit` 改用未压缩 `.nii`。
  - 其余核心算子隔离实测提速（`workers=4`）：TOPUP 稀疏 Hessian **36.1×**、仿射张量 6×6 旋转 **25.1×**、EDDY 分片法方程 **9.55×**、场图前向形变 **7.48×**、三轴可分离高斯平滑 **6.09×**。

### 3. 算法与 FSL 6.0.4 / SimNIBS 4.6.0 对齐修复

- **FLIRT**：按 FSL `costfns.cc:651-670` 为 `_find_range_x` 增加端点收缩；按 `flirt.cc` 分离 RMS 偏差与去重半径、添加 `[0.5, 2.0]` 尺度钳位并保留粗层插值初值供局部极小值优化；无权重下采样边缘改为零填充。
- **FNIRT 与 PPD**：`fsl_constrain_topology` 校验 `minimum_jacobian <= 1.0 <= maximum_jacobian` 并增加梯度步数保护；PPD 采样改为与 `grid-constant` 一致的逐角点边界判断，避免非精确二进制小数体素尺寸导致的边界切片误清零；补齐非有限雅可比行列式拦截与 `low_fa_threshold=0.0` 零张量判定；FNIRT 恒等快路径正确透传 `expand_bias_field` 与 `return_jacobian_matrices`。
- **TOPUP、GRE 与 EDDY**：`topup_eddy.py` 支持 3D 单卷反向相位编码输入并对齐 `b0_threshold = 100.0`；`fieldmap.py` 按 `fugue.cc` 使用未掩膜位移场解变形 `b0`，仅对输出 `voxel_shift` 施加掩膜；`eddy_warp.py`/`eddy.py`/`eddy_gp.py` 修正 `axis == 2` 三次样条 z 向平移，在 `final_resampling` 前补齐 `ApplyLocationReference` 逻辑，并为 `predict_spherical_gp` 增加中心化零值检查与 `target_indices` 越界校验。
- **刚体配准、脑掩膜与元数据**：恢复 `rigid.py` 与 `legacy.py` 阶段 0 的惰性链式初值传递并避免嵌套线程超订；`brain_mask.py` 排除 1-ring 邻域并按 FSL `mesh.cpp` 补齐系数 2；`affine.py` 为 `valid_image` 补齐 `qform`/`sform`。

## 端到端性能与精度对比

测试环境：Linux（Intel Xeon Gold 6230 绑定 8 个物理核心，NVIDIA RTX 2080 Ti，热 JIT 缓存 `saved=0`），同一组 HCP 单壳层 108 卷输入（`145×174×145×108`，1.25 mm，含梯度非线性 `grad_dev`；T1 `260×311×260`，0.7 mm），`nomoco` + 非线性配准 + QA + `m2m` 发布，关闭 FEM。

| 版本与后端 | 端到端耗时 | 相对 v0.4.0 / v0.5.0 | 相对 FSL | 峰值主机内存 (RSS) | 最大进程数 | 峰值显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **v0.6.0 CPU** | **120.42 s** | **1.71×**（-41.4%） | **10.71×** | **5.78 GiB** | **1** | — |
| **v0.6.0 CUDA** | **117.27 s** | **1.39×**（-28.2%） | **11.00×** | **6.01 GiB** | **1** | **0.96 GiB**（-89.2%） |
| v0.4.0 / v0.5.0 CPU | 205.45 s | 1.00× | 6.28× | 6.50 GiB | 9 | — |
| v0.4.0 / v0.5.0 CUDA | 163.34 s | 1.00× | 7.90× | 6.72 GiB | 9 | 8.83 GiB |
| v0.3.0 CPU | 564.41 s | — | 2.29× | 25.47 GiB | — | — |
| SimNIBS 4.6 / FSL 6.0.4 | 1290.07 s | — | 1.00× | 3.79 GiB | — | — |

与 FSL 6.0.4 的端到端数值对照中，`v0.6.0` 在全部核心指标上保持一致或进一步更接近参考实现：

- **原空间脑掩膜 Dice**：`0.996247`（`v0.4.0`/`v0.5.0` 为 `0.996115`）。
- **T1 仿射矩阵 `FA2T1.mat`**：线性部分最大差 `1.065e-3`、平移差 `0.1488 mm`（此前为 `1.270e-3` / `0.1976 mm`）。
- **最终 T1 空间张量**：最大差 `1.531e-3`、P99 `6.975e-6 (CPU) / 7.518e-6 (GPU)`（此前为 `1.654e-3` / `9.717e-6`）。
- **CPU vs CUDA 一致性**：原空间 `DTI_tensor`、`DTI_FA`、`DTI_sse` 与 `FA2T1.mat` 差异均为 `0.000e+00`，最终有效掩膜 Dice 为 `0.999997`，形变场差异中位数 `0.0049 mm`、P99 `0.063 mm`、最大 `0.231 mm`。

更多分阶段耗时与算子级数据见[性能报告](BENCHMARKS.md)和[验证记录](VALIDATION.md)。

## 升级说明与可选 CUDA

- **完全向后兼容**：`v0.6.0` 完整保留 `v0.5.0` 的领域分层包结构、全部 CLI 命令、坐标默认项（`corrected` / `physical` / `stable`）与输出目录布局。
- **跨平台默认后端**：纯 Python + Numba CPU 后端在 Linux、macOS 和 Windows 上均可直接运行，不依赖 FSL 或 GPU。
- **可选 CUDA 后端**：启用 `--fnirt-device cuda` 或 `--ppd-device cuda` 需要在 NVIDIA 显卡环境中安装 Numba CUDA 与兼容版本的 CuPy（如 CUDA 12.8 + CuPy 14.2.0）。如显式请求的 CUDA 后端不可用，程序会直接报错提示而不会静默切换回 CPU。
