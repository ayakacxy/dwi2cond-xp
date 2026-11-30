# 电导率模型

[English](../en/CONDUCTIVITY.md) | [简体中文](../zh/CONDUCTIVITY.md)

[文档目录](README.md) · [项目首页](../../README.zh-CN.md)

| 模式 | 含义 |
| --- | --- |
| `scalar` | 每类组织使用固定标量电导率 |
| `vn` | 逐点归一化行列式，保留张量方向与各向异性比例 |
| `dir` | 在各向异性组织间拟合单个全局尺度，保留局部方向与强度变化 |
| `mc` | 使用与 `dir` 相同的全局尺度，局部张量保持各向同性 |

以下公式基于组织参考电导率及采样到目标体素或网格单元的扩散张量。

## 实现公式

以下映射与 SimNIBS 4.6 保持一致。对于各向异性组织 $`t`$ 中的单元或体素 $`i`$，将修复后的扩散张量写为

$$
\mathbf D_i = \mathbf V_i\mathrm{diag}
(d_{i1},d_{i2},d_{i3})\mathbf V_i^{\mathsf T},
\qquad d_{i1}\ge d_{i2}\ge d_{i3}>0,
$$

其中 $`\mathbf V_i`$ 的列向量为主方向，$`\sigma_t`$ 为组织 $`t`$ 的参考标量电导率，$`w_i`$ 为四面体体积（无加权体素计算时取 $`w_i=1`$）。

### `vn`：体积归一化各向异性映射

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

`vn` 保留主方向与相对各向异性，同时将每个位置的几何平均电导率固定为对应组织的参考值。这是 Güllmar 等提出、SimNIBS 推荐使用的体积归一化方法 [3,4]。

### `dir`：直接缩放各向异性映射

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

该映射同时保留 DTI 给出的方向、各向异性及空间强度变化，对应 Tuch 等、Rullmann 等与 Opitz 等所述的线性直接映射 [1,2,4]。

### `mc`：平均电导率对照

`mc` 沿用 `dir` 拟合的全局因子 $`s`$，但将每个局部张量替换为行列式相等的各向同性张量：

$$
\boldsymbol\Sigma_i^{\mathrm{mc}}
=\det\left(\boldsymbol\Sigma_i^{\mathrm{dir}}\right)^{1/3}\mathbf I
=s\det(\mathbf D_i)^{1/3}\mathbf I.
$$

该模式保留了 DTI 驱动的几何平均电导率空间分布，同时移除了方向各向异性，常用于对照实验 [4]。

## 安全约束与坐标设置

三种映射均执行预设的特征值、最大电导率和各向异性比限制；非各向异性组织使用标量参考电导率 $`\sigma_t\mathbf I`$。`vn` 执行两轮“归一化与边界截断”，若第二轮触发边界截断，最终行列式可能与上述理想等式略有偏差。

- **奇异 `vn` 张量**：非零秩亏张量的行列式为零，默认直接报错。指定 `tensor-to-mesh --vn-singular-policy regularize` 可先将其谱投影到设定的最大各向异性比，再执行常规安全截断，并在 QA 中记录 `regularized_singular_tensors`。此选项仅适用于 `vn`，在 `dir` 或 `mc` 模式下会被拒绝。
- **全零 `dir`/`mc` 组织**：开启强度校准时，全零各向异性组织无法拟合全局尺度，程序会报错；指定 `--no-correct-intensity` 可切换至未校准的安全路径。
- **特征分解与坐标基底**：默认 `--eigensystem-mode stable` 采用对称 `eigh`，`simnibs46-literal` 复现 SimNIBS 4.6 的通用 `eig` 排序并在 QA 中记录基底正交性。默认 `--basis-mode physical` 分别归一化空间仿射各列并拒绝剪切，`simnibs46-literal` 保留上游归一化方式供对照。

在 FEM 与先导场会话中，这些设置通过当前会话实例的适配器注入，不会改动已安装的 SimNIBS 模块。输出格式见[SimNIBS 集成](SIMNIBS_INTEGRATION.md)。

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

SimNIBS 上游实现定义可参考官方 [dwi2cond 文档](https://simnibs.github.io/simnibs/build/html/documentation/command_line/dwi2cond.html)。
