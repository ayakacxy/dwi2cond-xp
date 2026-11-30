# FSL 参考比较

[English](../en/FSL_REFERENCE.md) | [简体中文](../zh/FSL_REFERENCE.md)

[文档目录](README.md) · [项目首页](../../README.zh-CN.md)

FSL 6.0.4 作为 SimNIBS 4.6 预处理与配准路径的可选数值参考，需单独安装，不是 `dwi2cond-xp` 的运行依赖。

## 参考来源

参考脚本来自 SimNIBS 4.6.0（`dwi2cond` 版本 `0.4`），配套 FSL 构建为 `6.0.4:ddd0a010`：

| 脚本 | SHA-256 |
| --- | --- |
| `dwi2cond` | `0978b26ab1c4d4d303b10151dbe4d0da8ed0c080c3d09af0855412c7b5c46340` |
| `dwi2cond.prepro.source.sh` | `4671e6f72b0dd0da496297e722df3e3682e659dab9c06502c83907fb287f8f78` |
| `dwi2cond.functions.source.sh` | `b133dd7e41ecac773d0af983bacb3f23b62fd2c91f84379ff81df42f89ee5932` |
| `dwi2cond.t1reg.source.sh` | `539d1951621111495792c0957705494fc592579a9c0f3dc807dd6549a904205d` |
| `dwi2cond.check.source.sh` | `29c3c907cd174bc628b3770feafb69831d4f4c76b41c91a97e1cfd938b655541` |

复现对照时请使用相匹配的本地 FSL 构建；其他 FSL 版本的输出应作为独立参考记录。

## 阶段产物别名

对照测试框架通过统一别名标识各阶段的输入与输出：

| 阶段 | 公开别名 |
| --- | --- |
| 输入规范化 | `dwi_raw`, `bvals`, `bvecs` |
| `b0` 与掩膜 | `nodif`, `nodif_brain`, `nodif_brain_mask`, `raw_fa`, `raw_sse` |
| `nomoco` 拟合输入 | `dwi_for_fit`, `fit_bvals`, `fit_bvecs`, `fit_mask` |
| 张量拟合 | `tensor`, `fa`, `sse` |
| T1 配准 | `world_transform` 或 `warp`, `t1_tensor`, `registered_fa`, `registered_v1`, `registered_sse` |
| 最终 QA | `brain_rim`, `first_eigenvector_mesh`, `run_log` |

NIfTI 摘要记录形状、dtype、affine、`qform`、`sform`、有限/非零值计数与有限值范围（重复几何信息通过 `grid_ref` 复用，掩膜同时记录体素数）。

## 执行方式

每条参考命令在独立子进程与工作目录中运行。缺少外部工具时标记为 `status: skipped`，非零退出、超时或缺失必需产物则标记为 `status: failed`。清单记录工具版本、源码哈希、脱敏命令、线程数、耗时与资源占用，数值验收阈值在评估前预先固定。

## 公开参考记录

`tests/fixtures/reference/` 保存合成测试定义、阈值与汇总参考结果：

- `synthetic_nomoco_manifest.json` 与 `synthetic_nomoco_reference.json`
- `synthetic_legacy_reference.json`
- `synthetic_b0_motion_manifest.json` 与 `synthetic_preprocessing_manifest.json`
- GRE、TOPUP 与 EDDY 参考 JSON 文件
- `synthetic_eddy_interspersed_b0_reference.json`
- `synthetic_t1_registration_reference.json`
- `private_nomoco_reference.json`（仅含汇总统计）

合成图像按需生成，公开记录不含原始体素数组、凭据或可识别被试信息。可通过以下命令审计参考目录：

```bash
PYTHONPATH=src python tools/audit_reference_assets.py tests/fixtures/reference
```

实测一致性与验证范围见[验证记录](VALIDATION.md)。
