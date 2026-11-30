# 与 SimNIBS 4.6 配合使用

[English](../en/SIMNIBS_INTEGRATION.md) | [简体中文](../zh/SIMNIBS_INTEGRATION.md)

[文档目录](README.md) · [项目首页](../../README.zh-CN.md)

仿真命令基于完整的 SimNIBS 4.6 CHARM 头模型（`m2m_<subject>`）。张量处理核心可在未安装 SimNIBS 的环境下独立运行，网格电导率映射、FEM 仿真和先导场计算则需要 SimNIBS 4.6.0。

## 头模型输入

仿真需要头模型网格、T1 图像、`final_tissues.nii.gz` 以及 EEG 电极帽文件；各向异性模式还需要位于 T1 网格上的 `DTI_coregT1_tensor.nii.gz`。如果目录中缺少默认命名的网格文件但仅存在一份 `.msh` 网格，程序会自动将其显式传给 SimNIBS 会话。

## 固定电极 tDCS 仿真

`simulate-tdcs` 会创建 SimNIBS `SESSION`（默认使用 Pardiso 求解器），各电导率模式写入各自独立的输出目录并生成运行清单。所选特征系统与张量基底通过当前会话实例的适配器注入，不会改动已安装的 SimNIBS 模块。

导出的 T1 网格向量电场 NIfTI 末轴顺序为 `Ex, Ey, Ez`，掩膜限定为白质、灰质和脑脊液（标签 1、2、3），其余区域为零。Dry-run 预览与正式求解命令见[使用说明](USAGE.md)。

## 先导场

`simulate-leadfield` 支持在 `scalar`、`vn`、`dir` 和 `mc` 模式下配置 `TDCSLEADFIELD`。原生 HDF5 数组形状为 `(N_basis, N_spatial, 3)`，电极帽中的第一个电极作为参考，其余每个电极对应一个 1 A 基底。

可选的 NumPy 导出会将矩阵重排为 `(N_spatial * 3, N_basis)`，并附带 JSON 清单记录电极顺序、参考电极、单位、空间采样、分量顺序、张量路径、模式及求解器。ROI 与避让掩膜分别保存为布尔型 `.npy` 文件，网格标签保持不变。

该路径的接口调用与输出格式均已通过自动化测试，全被试、全电极先导场的耗时基准尚未开展。已有的数值与 FEM 验证结果见[验证记录](VALIDATION.md)。
