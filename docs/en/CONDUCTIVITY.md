# Conductivity models

[English](../en/CONDUCTIVITY.md) | [简体中文](../zh/CONDUCTIVITY.md)

[Documentation](README.md) · [Project home](../../README.md)

| Mode | Meaning |
| --- | --- |
| `scalar` | Fixed scalar conductivity per tissue |
| `vn` | Local determinant normalization; retains tensor direction and anisotropy ratio |
| `dir` | Single global scale across anisotropic tissues; retains local direction and intensity variation |
| `mc` | Same global scale as `dir`, with locally isotropic tensors |

The equations below use tissue reference conductivities and diffusion tensors sampled onto target voxels or mesh elements.

## Implemented equations

These mappings match SimNIBS 4.6. For element or voxel $`i`$ in anisotropic tissue $`t`$, write the repaired diffusion tensor as

$$
\mathbf D_i = \mathbf V_i\mathrm{diag}
(d_{i1},d_{i2},d_{i3})\mathbf V_i^{\mathsf T},
\qquad d_{i1}\ge d_{i2}\ge d_{i3}>0,
$$

where $`\mathbf V_i`$ contains the principal directions, $`\sigma_t`$ is the reference scalar conductivity of tissue $`t`$, and $`w_i`$ is the tetrahedron volume (or $`1`$ for unweighted voxel calculations).

### `vn`: volume-normalized anisotropic mapping

With local geometric mean $`g_i=(d_{i1}d_{i2}d_{i3})^{1/3}`$, the mapping is

$$
\boldsymbol\Sigma_i^{\mathrm{vn}}
=\sigma_t\mathbf V_i
\mathrm{diag}\left(
\frac{d_{i1}}{g_i},\frac{d_{i2}}{g_i},\frac{d_{i3}}{g_i}
\right)\mathbf V_i^{\mathsf T},
\qquad
\det\left(\boldsymbol\Sigma_i^{\mathrm{vn}}\right)^{1/3}=\sigma_t.
$$

`vn` preserves eigenvectors and relative anisotropy while setting the local geometric-mean conductivity to the tissue reference value. This is the volume-normalized mapping introduced by Güllmar et al. and recommended by SimNIBS [3,4].

### `dir`: directly scaled anisotropic mapping

For each anisotropic tissue, compute the volume-weighted tensor scale

$$
m_t=
\left(
\frac{\sum_{i\in t}w_i\det(\mathbf D_i)}
     {\sum_{i\in t}w_i}
\right)^{1/3}.
$$

One global factor $`s`$ is then fitted jointly across the anisotropic tissues:

$$
s=\underset{a}{\mathrm{argmin}}
\sum_t(am_t-\sigma_t)^2
=\frac{\sum_t\sigma_t m_t}{\sum_t m_t^2},
\qquad
\boldsymbol\Sigma_i^{\mathrm{dir}}=s\mathbf D_i.
$$

This retains DTI-derived direction, anisotropy, and spatial magnitude variations, following the linear diffusion-to-conductivity family described by Tuch et al., Rullmann et al., and Opitz et al. [1,2,4].

### `mc`: mean-conductivity control

`mc` uses the same global factor $`s`$ as `dir`, replacing each local tensor with an isotropic tensor of equal determinant:

$$
\boldsymbol\Sigma_i^{\mathrm{mc}}
=\det\left(\boldsymbol\Sigma_i^{\mathrm{dir}}\right)^{1/3}\mathbf I
=s\det(\mathbf D_i)^{1/3}\mathbf I.
$$

This retains DTI-driven spatial variation in geometric-mean conductivity while removing directional anisotropy, serving as a control mode [4].

## Safety bounds and coordinate settings

All mappings enforce configured eigenvalue, maximum-conductivity, and anisotropy-ratio bounds; non-anisotropic tissues use the scalar reference $`\sigma_t\mathbf I`$. In `vn`, normalization and bound clamping run in two passes, so clamping on the second pass can slightly perturb the exact determinant equality above.

- **Singular `vn` tensors**: A nonzero rank-deficient tensor has zero determinant and raises an error by default. `tensor-to-mesh --vn-singular-policy regularize` explicitly projects its spectrum to the configured anisotropy bound before the standard safety passes and logs `regularized_singular_tensors` in QA. This option applies only to `vn` and is rejected for `dir` and `mc`.
- **All-zero `dir`/`mc` tissues**: With intensity calibration enabled, an all-zero anisotropic tissue leaves the global scale undefined and raises an error. Passing `--no-correct-intensity` switches to the uncalibrated safety path.
- **Eigensystem and basis**: `--eigensystem-mode stable` (default) uses symmetric `eigh`, while `simnibs46-literal` reproduces SimNIBS 4.6's general `eig` ordering and records basis orthogonality in QA. `--basis-mode physical` (default) normalizes each spatial affine column separately and rejects shear, while `simnibs46-literal` retains upstream normalization for comparison.

During FEM and lead-field sessions, these settings are applied through an instance-local adapter without modifying installed SimNIBS modules. See [SimNIBS integration](SIMNIBS_INTEGRATION.md) for output formats.

References:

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

Upstream implementation definitions are summarized in the official [SimNIBS dwi2cond documentation](https://simnibs.github.io/simnibs/build/html/documentation/command_line/dwi2cond.html).
