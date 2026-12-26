# 项目状态

[English](../en/ROADMAP.md) | [简体中文](../zh/ROADMAP.md)

[文档目录](README.md) · [项目首页](../../README.zh-CN.md)

`dwi2cond-xp` 提供面向 SimNIBS 4.6 的完整单壳层扩散数据到电导率流程，涵盖原始 DWI 预处理或已拟合张量导入、T1 配准、张量重定向、电导率映射以及 FEM / 先导场接口。

## 维护重点

- 保持梯度、张量与图像坐标处理的数值准确性。
- 维护 Linux、macOS、Windows 跨平台及依赖兼容性。
- 在不改变数值方法的前提下推进经实测验证的性能优化。
- 持续完善安装、输入与输出文档。

默认后端基于纯 Python + Numba CPU 实现，原生运行于 Linux、macOS 和 Windows。可选 CUDA 后端提供 FNIRT 分块 Hessian、GPU 常驻对角 PCG 与单核融合 PPD 加速，在配备 NVIDIA 显卡的环境中可进一步缩短耗时并保持低显存占用。当前耗时与内存表现见[性能报告](BENCHMARKS.md)。

## 支持范围

本项目面向 SimNIBS 4.6 所使用的预处理与配准流程，每次张量拟合处理单个非零壳层。包裹相位解缠以及任意自定义的 TOPUP、EDDY 或 FNIRT 参数组合超出当前范围，建议使用专门工具处理。

欢迎通过 [GitHub issues](https://github.com/ayakacxy/dwi2cond-xp/issues) 提出功能建议，并在提议中说明采集或分析场景、预期输出及可复现样例。历史变更见[更新记录](CHANGELOG.md)。
