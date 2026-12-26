"""FSL-compatible expansion of cubic FNIRT coefficient fields."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from typing import Final

import math

import numpy as np
from numba import njit, prange
from scipy.sparse import bmat, csc_matrix, csr_matrix, hstack, tril

from dwi2cond_xp.core.runtime import numba_threads
from .._spline_separable import (
    FnirtBlockHessianCpu,
    SeparableJtjPattern,
    _gather_csr_values,
    build_separable_jtj_pattern,
    pack_selected_weights_xyzk,
    separable_expand_displacement,
    separable_expand_displacement_and_jacobian,
    separable_jte_many,
    separable_jtj_csr_blocks,
    separable_jtj_pair_values,
)
from .fnirt_topology import fsl_constrain_topology, fsl_good_fft_size
from ..distortion.topup import (
    _spline_jte_fsl_order,
    _spline_row_support,
    bending_energy,
    bending_energy_hessian,
    cubic_spline_value,
    expand_spline_coefficients,
    fit_spline_coefficients,
    fsl_coefficient_shape,
    fsl_knot_spacing,
    spline_design_matrix,
)
from dwi2cond_xp.core.transforms import fsl_voxel_to_scaled_mm


_SplineHessianBuilder = Callable[..., tuple[csc_matrix, ...]]


@dataclass(frozen=True)
class FnirtWarpExpansion:
    """Dense FNIRT field components and the analytic nonlinear Jacobian."""

    nonlinear_displacement: np.ndarray
    affine_displacement: np.ndarray
    displacement: np.ndarray
    nonlinear_jacobian: np.ndarray | None
    nonlinear_jacobian_determinant: np.ndarray
    knot_spacing: tuple[int, int, int]


@dataclass(frozen=True)
class FnirtLevel:
    """One frozen level of the SimNIBS 4.6 FNIRT invocation."""

    subsampling: int
    maximum_iterations: int
    input_fwhm_mm: float
    reference_fwhm_mm: float
    regularization_weight: float
    estimate_intensity: bool


@dataclass(frozen=True)
class FnirtPreparedImages:
    """Globally scaled FNIRT inputs and their implicit/explicit masks."""

    reference: np.ndarray
    moving: np.ndarray
    reference_mask: np.ndarray
    moving_mask: np.ndarray
    reference_mean: float
    moving_mean: float


@dataclass(frozen=True)
class FnirtLevelImages:
    """Smoothed inputs and reference-grid data for one FNIRT level."""

    reference: np.ndarray
    moving: np.ndarray
    reference_mask: np.ndarray
    moving_mask: np.ndarray
    reference_voxel_sizes_mm: tuple[float, float, float]


@dataclass(frozen=True)
class FnirtWarpedMoving:
    """One FNIRT pull result and every mask contributing to its SSD."""

    values: np.ndarray
    coordinates: np.ndarray
    derivatives_per_mm: np.ndarray
    data_mask: np.ndarray
    warped_moving_mask: np.ndarray
    mask: np.ndarray


@njit(cache=True, inline="always", fastmath=False)
def _sample_trilinear_fsl(
    source: np.ndarray, x: float, y: float, z: float
) -> tuple[float, float, float, float]:
    """Reproduce ``volume<float>::interp3partial`` with constant padding in float64."""

    ix = int(np.floor(x))
    iy = int(np.floor(y))
    iz = int(np.floor(z))
    dx = x - float(ix)
    dy = y - float(iy)
    dz = z - float(iz)
    nx, ny, nz = source.shape[0], source.shape[1], source.shape[2]
    v000 = float(source[ix, iy, iz]) if (0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz) else 0.0
    v001 = float(source[ix, iy, iz + 1]) if (0 <= ix < nx and 0 <= iy < ny and 0 <= iz + 1 < nz) else 0.0
    v010 = float(source[ix, iy + 1, iz]) if (0 <= ix < nx and 0 <= iy + 1 < ny and 0 <= iz < nz) else 0.0
    v011 = float(source[ix, iy + 1, iz + 1]) if (0 <= ix < nx and 0 <= iy + 1 < ny and 0 <= iz + 1 < nz) else 0.0
    v100 = float(source[ix + 1, iy, iz]) if (0 <= ix + 1 < nx and 0 <= iy < ny and 0 <= iz < nz) else 0.0
    v101 = float(source[ix + 1, iy, iz + 1]) if (0 <= ix + 1 < nx and 0 <= iy < ny and 0 <= iz + 1 < nz) else 0.0
    v110 = float(source[ix + 1, iy + 1, iz]) if (0 <= ix + 1 < nx and 0 <= iy + 1 < ny and 0 <= iz < nz) else 0.0
    v111 = float(source[ix + 1, iy + 1, iz + 1]) if (0 <= ix + 1 < nx and 0 <= iy + 1 < ny and 0 <= iz + 1 < nz) else 0.0
    one_minus_z = 1.0 - dz
    one_minus_y = 1.0 - dy
    one_minus_x = 1.0 - dx
    tmp11 = one_minus_z * v000 + dz * v001
    tmp12 = one_minus_z * v010 + dz * v011
    tmp13 = one_minus_z * v100 + dz * v101
    tmp14 = one_minus_z * v110 + dz * v111
    derivative_x = one_minus_y * (tmp13 - tmp11) + dy * (tmp14 - tmp12)
    derivative_y = one_minus_x * (tmp12 - tmp11) + dx * (tmp14 - tmp13)
    tmp11 = one_minus_y * v000 + dy * v010
    tmp12 = one_minus_y * v001 + dy * v011
    tmp13 = one_minus_y * v100 + dy * v110
    tmp14 = one_minus_y * v101 + dy * v111
    tmp21 = one_minus_x * tmp11 + dx * tmp13
    tmp22 = one_minus_x * tmp12 + dx * tmp14
    derivative_z = tmp22 - tmp21
    value = one_minus_z * tmp21 + dz * tmp22
    return value, derivative_x, derivative_y, derivative_z


@njit(cache=True, inline="always", fastmath=False)
def _sample_trilinear_value_fsl(
    source: np.ndarray, x: float, y: float, z: float
) -> float:
    """Reproduce ``q_tri_interpolation`` with constant padding in float64."""

    ix = int(np.floor(x))
    iy = int(np.floor(y))
    iz = int(np.floor(z))
    dx = x - float(ix)
    dy = y - float(iy)
    dz = z - float(iz)
    nx, ny, nz = source.shape[0], source.shape[1], source.shape[2]
    v000 = float(source[ix, iy, iz]) if (0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz) else 0.0
    v001 = float(source[ix, iy, iz + 1]) if (0 <= ix < nx and 0 <= iy < ny and 0 <= iz + 1 < nz) else 0.0
    v010 = float(source[ix, iy + 1, iz]) if (0 <= ix < nx and 0 <= iy + 1 < ny and 0 <= iz < nz) else 0.0
    v011 = float(source[ix, iy + 1, iz + 1]) if (0 <= ix < nx and 0 <= iy + 1 < ny and 0 <= iz + 1 < nz) else 0.0
    v100 = float(source[ix + 1, iy, iz]) if (0 <= ix + 1 < nx and 0 <= iy < ny and 0 <= iz < nz) else 0.0
    v101 = float(source[ix + 1, iy, iz + 1]) if (0 <= ix + 1 < nx and 0 <= iy < ny and 0 <= iz + 1 < nz) else 0.0
    v110 = float(source[ix + 1, iy + 1, iz]) if (0 <= ix + 1 < nx and 0 <= iy + 1 < ny and 0 <= iz < nz) else 0.0
    v111 = float(source[ix + 1, iy + 1, iz + 1]) if (0 <= ix + 1 < nx and 0 <= iy + 1 < ny and 0 <= iz + 1 < nz) else 0.0
    temp1 = (v100 - v000) * dx + v000
    temp2 = (v101 - v001) * dx + v001
    temp3 = (v110 - v010) * dx + v010
    temp4 = (v111 - v011) * dx + v011
    temp5 = (temp3 - temp1) * dy + temp1
    temp6 = (temp4 - temp2) * dy + temp2
    return (temp6 - temp5) * dz + temp5


@njit(cache=True, parallel=True, fastmath=False)
def _warp_fnirt_fsl_order(
    moving: np.ndarray,
    moving_mask: np.ndarray,
    reference_mask: np.ndarray,
    inverse_affine_sampling: np.ndarray,
    moving_mm_to_voxel: np.ndarray,
    displacement: np.ndarray,
    calculate_derivatives: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Warp independent voxels in parallel using float64 coordinate and interpolation math."""

    nx, ny, nz = reference_mask.shape
    values = np.empty((nx, ny, nz), dtype=np.float32)
    coordinates = np.empty((3, nx, ny, nz), dtype=np.float32)
    derivatives = np.empty((nx, ny, nz, 3), dtype=np.float32)
    data_mask = np.empty((nx, ny, nz), dtype=np.bool_)
    warped_mask = np.empty((nx, ny, nz), dtype=np.bool_)
    total_mask = np.empty((nx, ny, nz), dtype=np.bool_)
    i00, i01, i02, i03 = float(inverse_affine_sampling[0, 0]), float(inverse_affine_sampling[0, 1]), float(inverse_affine_sampling[0, 2]), float(inverse_affine_sampling[0, 3])
    i10, i11, i12, i13 = float(inverse_affine_sampling[1, 0]), float(inverse_affine_sampling[1, 1]), float(inverse_affine_sampling[1, 2]), float(inverse_affine_sampling[1, 3])
    i20, i21, i22, i23 = float(inverse_affine_sampling[2, 0]), float(inverse_affine_sampling[2, 1]), float(inverse_affine_sampling[2, 2]), float(inverse_affine_sampling[2, 3])
    m00, m01, m02, m03 = float(moving_mm_to_voxel[0, 0]), float(moving_mm_to_voxel[0, 1]), float(moving_mm_to_voxel[0, 2]), float(moving_mm_to_voxel[0, 3])
    m10, m11, m12, m13 = float(moving_mm_to_voxel[1, 0]), float(moving_mm_to_voxel[1, 1]), float(moving_mm_to_voxel[1, 2]), float(moving_mm_to_voxel[1, 3])
    m20, m21, m22, m23 = float(moving_mm_to_voxel[2, 0]), float(moving_mm_to_voxel[2, 1]), float(moving_mm_to_voxel[2, 2]), float(moving_mm_to_voxel[2, 3])
    tolerance = 1.0e-8
    max_x = moving.shape[0] - 1
    max_y = moving.shape[1] - 1
    max_z = moving.shape[2] - 1
    for x in prange(nx):
        fx = float(x)
        for y in range(ny):
            fy = float(y)
            for z in range(nz):
                fz = float(z)
                o1 = i00 * fx + i01 * fy + i02 * fz + i03 + float(displacement[x, y, z, 0])
                o2 = i10 * fx + i11 * fy + i12 * fz + i13 + float(displacement[x, y, z, 1])
                o3 = i20 * fx + i21 * fy + i22 * fz + i23 + float(displacement[x, y, z, 2])
                c1 = m00 * o1 + m01 * o2 + m02 * o3 + m03
                c2 = m10 * o1 + m11 * o2 + m12 * o3 + m13
                c3 = m20 * o1 + m21 * o2 + m22 * o3 + m23
                coordinates[0, x, y, z] = np.float32(c1)
                coordinates[1, x, y, z] = np.float32(c2)
                coordinates[2, x, y, z] = np.float32(c3)
                if calculate_derivatives:
                    value, dx, dy, dz = _sample_trilinear_fsl(moving, c1, c2, c3)
                    values[x, y, z] = np.float32(value)
                    derivatives[x, y, z, 0] = np.float32(dx * m00 + dy * m10 + dz * m20)
                    derivatives[x, y, z, 1] = np.float32(dx * m01 + dy * m11 + dz * m21)
                    derivatives[x, y, z, 2] = np.float32(dx * m02 + dy * m12 + dz * m22)
                else:
                    values[x, y, z] = np.float32(_sample_trilinear_value_fsl(moving, c1, c2, c3))
                    derivatives[x, y, z, 0] = 0.0
                    derivatives[x, y, z, 1] = 0.0
                    derivatives[x, y, z, 2] = 0.0
                inside = (
                    -tolerance <= c1 <= max_x + tolerance
                    and -tolerance <= c2 <= max_y + tolerance
                    and -tolerance <= c3 <= max_z + tolerance
                )
                data_mask[x, y, z] = inside
                sampled_mask = _sample_trilinear_value_fsl(moving_mask, c1, c2, c3)
                mask_value = np.uint8(sampled_mask) != 0
                warped_mask[x, y, z] = mask_value
                total_mask[x, y, z] = reference_mask[x, y, z] and inside and mask_value
    return values, coordinates, derivatives, data_mask, warped_mask, total_mask


@dataclass(frozen=True)
class FnirtIntensityMapping:
    """FNIRT global polynomial and local multiplicative bias field."""

    global_coefficients: np.ndarray
    bias_coefficients: np.ndarray
    bias_field: np.ndarray
    bias_knot_spacing: tuple[int, int, int]


@dataclass(frozen=True)
class FnirtCostEvaluation:
    """Separated terms of FNIRT's mean-SSD objective."""

    total: float
    mean_squared_difference: float
    displacement_regularization: float
    intensity_regularization: float
    voxel_count: int
    warped_moving: FnirtWarpedMoving
    scaled_reference: np.ndarray


@dataclass(frozen=True)
class FnirtGradientEvaluation:
    """FNIRT gradient in FSL's displacement, bias, and global order."""

    gradient: np.ndarray
    displacement_gradient: np.ndarray
    bias_gradient: np.ndarray
    global_gradient: np.ndarray
    cost: FnirtCostEvaluation
    weighted_reference: np.ndarray | None = None


@dataclass(frozen=True)
class FnirtHessianEvaluation:
    """Sparse FNIRT Gauss-Newton Hessian in FSL parameter order."""

    hessian: csc_matrix
    displacement_hessian: csc_matrix
    intensity_hessian: csc_matrix
    cross_hessian: csc_matrix
    gradient: FnirtGradientEvaluation


@dataclass(frozen=True)
class FnirtLevelOptimization:
    """Optimized parameters and separated fields for one FNIRT level."""

    displacement_coefficients: np.ndarray
    intensity_mapping: FnirtIntensityMapping
    parameters: np.ndarray
    cost: float
    status: str
    successful_iterations: int
    trace: tuple[object, ...]


@dataclass(frozen=True)
class FnirtRunResult:
    """Complete frozen four-level FNIRT result before NIfTI serialization."""

    coefficients: np.ndarray
    intensity_mapping: FnirtIntensityMapping
    expansion: FnirtWarpExpansion
    levels: tuple[FnirtLevelOptimization, ...]
    jacobian_ranges: tuple[tuple[float, float], ...]


SIMNIBS46_FNIRT_LEVELS: Final[tuple[FnirtLevel, ...]] = tuple(
    FnirtLevel(*values)
    for values in zip(
        (8, 4, 2, 2),
        (5, 5, 5, 5),
        (6.0, 4.0, 2.0, 2.0),
        (4.0, 2.0, 0.0, 0.0),
        (240.0, 120.0, 60.0, 60.0),
        (True, True, True, False),
        strict=True,
    )
)


@njit(cache=True, parallel=True, fastmath=False)
def _spm_like_mean_fsl_order(values: np.ndarray) -> float:
    """Compute FSL's two-pass foreground mean in parallel float64."""

    nx, ny, nz = values.shape
    slice_sums = np.zeros(nz, dtype=np.float64)
    for z in prange(nz):
        s = 0.0
        for y in range(ny):
            for x in range(nx):
                s += float(values[x, y, z])
        slice_sums[z] = s
    total = 0.0
    for z in range(nz):
        total += slice_sums[z]
    mean = total / (nx * ny * nz)
    threshold = 0.125 * mean
    slice_counts = np.zeros(nz, dtype=np.int64)
    for z in prange(nz):
        s = 0.0
        c = 0
        for y in range(ny):
            for x in range(nx):
                v = float(values[x, y, z])
                if v > threshold:
                    s += v
                    c += 1
        slice_sums[z] = s
        slice_counts[z] = c
    fg_sum = 0.0
    fg_count = 0
    for z in range(nz):
        fg_sum += slice_sums[z]
        fg_count += slice_counts[z]
    return fg_sum / fg_count if fg_count else np.nan


def _fsl_smooth_kernel(sigma_voxels: float) -> np.ndarray:
    """Build ``newimage::gaussian_kernel1D`` in float64."""

    radius = int(sigma_voxels - 0.001) * 2 + 3
    values = np.empty(2 * radius + 1, dtype=np.float64)
    total = 0.0
    sigma = float(sigma_voxels)
    denom = 2.0 * sigma * sigma
    for output, offset in enumerate(range(-radius, radius + 1)):
        if sigma > 1e-6:
            value = math.exp(-(offset * offset) / denom)
        else:
            value = 1.0 if offset == 0 else 0.0
        values[output] = value
        total += value
    values *= 1.0 / total
    return values


@njit(cache=True)
def _convolve_axis_fsl_serial(
    source: np.ndarray, kernel: np.ndarray, axis: int
) -> np.ndarray:
    nx, ny, nz = source.shape
    radius = kernel.size // 2
    output = np.empty_like(source)
    for voxel in range(nx * ny * nz):
        x = voxel % nx
        y = (voxel // nx) % ny
        z = voxel // (nx * ny)
        value = 0.0
        for index in range(kernel.size):
            offset = index - radius
            sx, sy, sz = x, y, z
            if axis == 0:
                sx += offset
            elif axis == 1:
                sy += offset
            else:
                sz += offset
            if 0 <= sx < nx and 0 <= sy < ny and 0 <= sz < nz:
                value += float(source[sx, sy, sz]) * float(kernel[index])
        output[x, y, z] = np.float32(value)
    return output


@njit(cache=True, parallel=True, fastmath=False)
def _convolve_axis_fsl_parallel(
    source: np.ndarray, kernel: np.ndarray, axis: int
) -> np.ndarray:
    """Zero-padded 1D separable convolution with branch-free axis specialization."""

    nx, ny, nz = source.shape
    radius = kernel.size // 2
    ksize = kernel.size
    output = np.empty_like(source)
    if axis == 0:
        for z in prange(nz):
            for y in range(ny):
                for x in range(nx):
                    value = 0.0
                    s0 = max(0, radius - x)
                    s1 = min(ksize, nx + radius - x)
                    for index in range(s0, s1):
                        value += float(source[x + index - radius, y, z]) * kernel[index]
                    output[x, y, z] = np.float32(value)
    elif axis == 1:
        for z in prange(nz):
            for y in range(ny):
                s0 = max(0, radius - y)
                s1 = min(ksize, ny + radius - y)
                for x in range(nx):
                    value = 0.0
                    for index in range(s0, s1):
                        value += float(source[x, y + index - radius, z]) * kernel[index]
                    output[x, y, z] = np.float32(value)
    else:
        for z in prange(nz):
            s0 = max(0, radius - z)
            s1 = min(ksize, nz + radius - z)
            for y in range(ny):
                for x in range(nx):
                    value = 0.0
                    for index in range(s0, s1):
                        value += float(source[x, y, z + index - radius]) * kernel[index]
                    output[x, y, z] = np.float32(value)
    return output


def fsl_fnirt_smooth(
    values: np.ndarray,
    sigma_mm: float,
    voxel_sizes_mm: tuple[float, float, float],
) -> np.ndarray:
    """Reproduce the zero-padded separable ``newimage::smooth`` operation."""

    source = np.asarray(values, dtype=np.float32)
    voxel_sizes = np.asarray(voxel_sizes_mm, dtype=np.float64)
    if source.ndim != 3 or not np.all(np.isfinite(source)):
        raise ValueError("FNIRT smoothing requires a finite 3D array")
    if (
        not np.isfinite(sigma_mm)
        or sigma_mm <= 0.0
        or voxel_sizes.shape != (3,)
        or not np.all(np.isfinite(voxel_sizes))
        or np.any(voxel_sizes <= 0.0)
    ):
        raise ValueError("sigma and three voxel sizes must be positive and finite")
    convolve = (
        _convolve_axis_fsl_parallel
        if source.size >= 100_000
        else _convolve_axis_fsl_serial
    )
    output = source
    for axis in range(3):
        output = convolve(
            output, _fsl_smooth_kernel(float(sigma_mm / voxel_sizes[axis])), axis
        )
    return output


def fsl_fnirt_bias_knot_spacing(
    voxel_sizes_mm: tuple[float, float, float],
    subsampling: int,
    *,
    bias_resolution_mm: float = 50.0,
) -> tuple[int, int, int]:
    """Return the fixed-path bias-field spacing at one pyramid level."""

    voxel_sizes = np.asarray(voxel_sizes_mm, dtype=np.float64)
    if (
        voxel_sizes.shape != (3,)
        or not np.all(np.isfinite(voxel_sizes))
        or np.any(voxel_sizes <= 0.0)
        or not np.isfinite(bias_resolution_mm)
        or bias_resolution_mm <= 0.0
    ):
        raise ValueError("bias resolution and three voxel sizes must be positive")
    fsl_fnirt_subsampled_shape((1, 1, 1), subsampling)
    first_subsampling = SIMNIBS46_FNIRT_LEVELS[0].subsampling
    initial = tuple(
        int(np.floor(bias_resolution_mm / (size * first_subsampling) + 0.5))
        for size in voxel_sizes
    )
    if any(value < 1 for value in initial):
        raise ValueError("bias resolution is incompatible with the coarsest level")
    return tuple((first_subsampling // subsampling) * value for value in initial)


def _spline_matrix_with_coefficient_size(
    field_size: int, knot_spacing: int, coefficient_size: int
) -> np.ndarray:
    return np.asarray(
        [
            [
                cubic_spline_value(voxel, coefficient, knot_spacing)
                for coefficient in range(coefficient_size)
            ]
            for voxel in range(field_size)
        ],
        dtype=np.float64,
    )


def _spline_mapping_matrix(
    field_size: int,
    target_knot_spacing: int,
    target_coefficient_size: int,
    source_knot_spacing: int,
    source_coefficient_size: int,
) -> np.ndarray:
    target = _spline_matrix_with_coefficient_size(
        field_size, target_knot_spacing, target_coefficient_size
    )
    source = _spline_matrix_with_coefficient_size(
        field_size, source_knot_spacing, source_coefficient_size
    )
    return np.linalg.pinv(target.T @ target) @ (target.T @ source)


@njit(cache=True)
def _apply_spline_coefficient_maps(
    coefficients: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    map_z: np.ndarray,
) -> np.ndarray:
    """Apply x, y, then z maps in ``splinefield::ZoomField`` loop order."""

    temporary_x = np.empty(
        (map_x.shape[0], coefficients.shape[1], coefficients.shape[2]),
        dtype=np.float64,
    )
    for z in range(coefficients.shape[2]):
        for y in range(coefficients.shape[1]):
            for output_x in range(map_x.shape[0]):
                value = 0.0
                for input_x in range(coefficients.shape[0]):
                    value += map_x[output_x, input_x] * coefficients[input_x, y, z]
                temporary_x[output_x, y, z] = value
    temporary_y = np.empty(
        (map_x.shape[0], map_y.shape[0], coefficients.shape[2]),
        dtype=np.float64,
    )
    for z in range(coefficients.shape[2]):
        for x in range(map_x.shape[0]):
            for output_y in range(map_y.shape[0]):
                value = 0.0
                for input_y in range(coefficients.shape[1]):
                    value += map_y[output_y, input_y] * temporary_x[x, input_y, z]
                temporary_y[x, output_y, z] = value
    output = np.empty(
        (map_x.shape[0], map_y.shape[0], map_z.shape[0]), dtype=np.float64
    )
    for y in range(map_y.shape[0]):
        for x in range(map_x.shape[0]):
            for output_z in range(map_z.shape[0]):
                value = 0.0
                for input_z in range(coefficients.shape[2]):
                    value += map_z[output_z, input_z] * temporary_y[x, y, input_z]
                output[x, y, output_z] = value
    return output


def zoom_fnirt_spline_coefficients(
    coefficients: np.ndarray,
    old_shape: tuple[int, int, int],
    old_voxel_sizes_mm: tuple[float, float, float],
    old_knot_spacing: tuple[int, int, int],
    new_shape: tuple[int, int, int],
    new_voxel_sizes_mm: tuple[float, float, float],
    new_knot_spacing: tuple[int, int, int],
) -> np.ndarray:
    """Reproduce FNIRT's voxel-size zoom followed by knot-spacing zoom."""

    values = np.asarray(coefficients, dtype=np.float64)
    if values.shape != fsl_coefficient_shape(old_shape, old_knot_spacing):
        raise ValueError("coefficient shape does not match the old spline field")
    old_voxels = np.asarray(old_voxel_sizes_mm, dtype=np.float64)
    new_voxels = np.asarray(new_voxel_sizes_mm, dtype=np.float64)
    if (
        old_voxels.shape != (3,)
        or new_voxels.shape != (3,)
        or np.any(old_voxels <= 0.0)
        or np.any(new_voxels <= 0.0)
        or not np.all(np.isfinite(old_voxels))
        or not np.all(np.isfinite(new_voxels))
    ):
        raise ValueError("old and new voxel sizes must be positive and finite")
    intermediate_spacing = tuple(int(value) for value in old_knot_spacing)
    intermediate_shape = fsl_coefficient_shape(new_shape, intermediate_spacing)
    fake_source_spacing = []
    for axis in range(3):
        exact = old_voxels[axis] / new_voxels[axis] * float(intermediate_spacing[axis])
        rounded = int(np.floor(exact + 0.5))
        if rounded < 1 or abs(exact - rounded) > 1e-6:
            raise ValueError("voxel-size change cannot be represented by integer knots")
        fake_source_spacing.append(rounded)
    first_maps = tuple(
        _spline_mapping_matrix(
            new_shape[axis],
            intermediate_spacing[axis],
            intermediate_shape[axis],
            fake_source_spacing[axis],
            values.shape[axis],
        )
        for axis in range(3)
    )
    intermediate = _apply_spline_coefficient_maps(values, *first_maps)
    target_shape = fsl_coefficient_shape(new_shape, new_knot_spacing)
    if tuple(int(v) for v in new_knot_spacing) == intermediate_spacing:
        return intermediate
    second_maps = tuple(
        _spline_mapping_matrix(
            new_shape[axis],
            new_knot_spacing[axis],
            target_shape[axis],
            intermediate_spacing[axis],
            intermediate.shape[axis],
        )
        for axis in range(3)
    )
    return _apply_spline_coefficient_maps(intermediate, *second_maps)


def _fit_ones_spline_coefficients(
    shape: tuple[int, int, int], knot_spacing: tuple[int, int, int]
) -> np.ndarray:
    """Rank-1 exact spline fit of a constant-1 field without allocating a 3D volume."""

    factors = []
    for axis in range(3):
        n_vox = int(shape[axis])
        ksp = int(knot_spacing[axis])
        design = spline_design_matrix(n_vox, ksp)
        n_coeff = design.shape[1]
        stabilizer = np.zeros((n_vox, n_coeff), dtype=np.float64)
        stabilizer[0, 0] = 2.0
        stabilizer[0, 1] = -1.0
        stabilizer[0, -1] = -1.0
        stabilizer[-1, 0] = -1.0
        stabilizer[-1, -2] = -1.0
        stabilizer[-1, -1] = 2.0
        augmented = np.vstack((design, 0.005 * stabilizer))
        rhs = design.T @ np.ones(n_vox, dtype=np.float64)
        factors.append(np.linalg.solve(augmented.T @ augmented, rhs))
    return factors[0][:, None, None] * factors[1][None, :, None] * factors[2][None, None, :]


def initialize_fnirt_intensity_mapping(
    reference_shape: tuple[int, int, int],
    voxel_sizes_mm: tuple[float, float, float],
    level: FnirtLevel,
) -> FnirtIntensityMapping:
    """Initialize the order-five global mapping and zoomed constant bias field."""

    full_bias_spacing = tuple(
        value * SIMNIBS46_FNIRT_LEVELS[-1].subsampling
        for value in fsl_fnirt_bias_knot_spacing(
            voxel_sizes_mm, SIMNIBS46_FNIRT_LEVELS[-1].subsampling
        )
    )
    full_coefficients = _fit_ones_spline_coefficients(reference_shape, full_bias_spacing)
    level_shape = fsl_fnirt_subsampled_shape(reference_shape, level.subsampling)
    level_voxel_sizes = tuple(
        float(value) * level.subsampling for value in voxel_sizes_mm
    )
    level_spacing = fsl_fnirt_bias_knot_spacing(voxel_sizes_mm, level.subsampling)
    level_coefficients = zoom_fnirt_spline_coefficients(
        full_coefficients,
        reference_shape,
        voxel_sizes_mm,
        full_bias_spacing,
        level_shape,
        level_voxel_sizes,
        level_spacing,
    )
    bias = expand_spline_coefficients(level_coefficients, level_shape, level_spacing)
    global_coefficients = np.zeros(5, dtype=np.float64)
    global_coefficients[1] = 1.0
    return FnirtIntensityMapping(
        global_coefficients=global_coefficients,
        bias_coefficients=level_coefficients,
        bias_field=bias,
        bias_knot_spacing=level_spacing,
    )


@njit(cache=True, parallel=True, fastmath=False)
def _apply_fnirt_intensity_mapping_fsl_order(
    reference: np.ndarray,
    global_coefficients: np.ndarray,
    bias_field: np.ndarray,
) -> np.ndarray:
    nx, ny, nz = reference.shape
    output = np.empty(reference.shape, dtype=np.float32)
    n_order = global_coefficients.size
    for z in prange(nz):
        for y in range(ny):
            for x in range(nx):
                r = float(reference[x, y, z])
                mapped = float(global_coefficients[0])
                product = 1.0
                for order in range(1, n_order):
                    product *= r
                    mapped += float(global_coefficients[order]) * product
                output[x, y, z] = np.float32(mapped * float(bias_field[x, y, z]))
    return output


def apply_fnirt_intensity_mapping(
    reference: np.ndarray, mapping: FnirtIntensityMapping
) -> np.ndarray:
    """Scale a level reference using float64 polynomial and bias evaluation."""

    values = np.asarray(reference, dtype=np.float32)
    if values.shape != mapping.bias_field.shape or not np.all(np.isfinite(values)):
        raise ValueError("reference must be finite and match the bias field")
    return _apply_fnirt_intensity_mapping_fsl_order(
        values,
        np.asarray(mapping.global_coefficients, dtype=np.float64),
        np.asarray(mapping.bias_field, dtype=np.float64),
    )


@njit(cache=True, parallel=True, fastmath=False)
def _masked_ssd_fsl_order(
    moving: np.ndarray, reference: np.ndarray, mask: np.ndarray
) -> tuple[float, int]:
    nx, ny, nz = moving.shape
    slice_totals = np.zeros(nz, dtype=np.float64)
    slice_counts = np.zeros(nz, dtype=np.int64)
    for z in prange(nz):
        total = 0.0
        count = 0
        for y in range(ny):
            for x in range(nx):
                if mask[x, y, z]:
                    diff = float(moving[x, y, z]) - float(reference[x, y, z])
                    total += diff * diff
                    count += 1
        slice_totals[z] = total
        slice_counts[z] = count
    total = 0.0
    count = 0
    for z in range(nz):
        total += slice_totals[z]
        count += slice_counts[z]
    return total, count


def evaluate_fnirt_cost(
    level_images: FnirtLevelImages,
    reference_affine: np.ndarray,
    moving_affine: np.ndarray,
    affine_matrix: np.ndarray,
    intensity_mapping: FnirtIntensityMapping,
    level: FnirtLevel,
    *,
    nonlinear_displacement: np.ndarray | None = None,
    displacement_coefficients: np.ndarray | None = None,
    displacement_knot_spacing: tuple[int, int, int] = (2, 2, 2),
    bias_regularization_weight: float = 10_000.0,
) -> FnirtCostEvaluation:
    """Evaluate the fixed FNIRT SSD, bending, and intensity terms."""

    warped = warp_fnirt_moving(
        level_images,
        reference_affine,
        moving_affine,
        affine_matrix,
        nonlinear_displacement,
        calculate_derivatives=False,
    )
    scaled_reference = apply_fnirt_intensity_mapping(
        level_images.reference, intensity_mapping
    )
    sum_squared, voxel_count = _masked_ssd_fsl_order(
        warped.values, scaled_reference, warped.mask
    )
    if voxel_count == 0:
        raise ValueError("FNIRT has no valid voxels at this level")
    mean_squared = float(sum_squared / voxel_count)

    displacement_regularization = 0.0
    if displacement_coefficients is not None:
        coefficients = np.asarray(displacement_coefficients, dtype=np.float64)
        expected = fsl_coefficient_shape(
            level_images.reference.shape, displacement_knot_spacing
        ) + (3,)
        if coefficients.shape != expected or not np.all(np.isfinite(coefficients)):
            raise ValueError(
                f"displacement_coefficients must be finite with shape {expected}"
            )
        energy = sum(
            bending_energy(
                coefficients[..., component],
                level_images.reference.shape,
                level_images.reference_voxel_sizes_mm,
                displacement_knot_spacing,
            )
            for component in range(3)
        )
        displacement_regularization = (
            mean_squared * level.regularization_weight * energy / voxel_count
        )
    if not np.isfinite(bias_regularization_weight) or bias_regularization_weight < 0:
        raise ValueError("bias_regularization_weight must be finite and nonnegative")
    intensity_regularization = 0.0
    if level.estimate_intensity:
        intensity_regularization = (
            bias_regularization_weight
            * bending_energy(
                intensity_mapping.bias_coefficients,
                level_images.reference.shape,
                level_images.reference_voxel_sizes_mm,
                intensity_mapping.bias_knot_spacing,
            )
            / voxel_count
        )
    total = mean_squared + displacement_regularization + intensity_regularization
    return FnirtCostEvaluation(
        total=total,
        mean_squared_difference=mean_squared,
        displacement_regularization=displacement_regularization,
        intensity_regularization=intensity_regularization,
        voxel_count=voxel_count,
        warped_moving=warped,
        scaled_reference=scaled_reference,
    )


@njit(cache=True)
def _fnirt_intensity_gradient_images_fsl_order(
    reference: np.ndarray,
    difference: np.ndarray,
    mask: np.ndarray,
    bias_field: np.ndarray,
    global_coefficients: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build FSL's weighted reference and global intensity gradient."""

    nx, ny, nz = reference.shape
    weighted_reference = np.empty_like(reference)
    global_gradient = np.zeros(global_coefficients.size, dtype=np.float64)
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                ref = float(reference[x, y, z])
                ref_power = ref
                weighted = float(global_coefficients[0])
                for order in range(1, global_coefficients.size):
                    weighted += ref_power * float(global_coefficients[order])
                    if order < global_coefficients.size - 1:
                        ref_power *= ref
                weighted_reference[x, y, z] = np.float32(weighted)
                if mask[x, y, z]:
                    product = 1.0
                    for order in range(global_coefficients.size):
                        global_gradient[order] -= (
                            product
                            * float(bias_field[x, y, z])
                            * float(difference[x, y, z])
                        )
                        product *= float(ref)
    return weighted_reference, global_gradient


@njit(cache=True, parallel=True, fastmath=False)
def _fnirt_displacement_jte_values(images, mask, basis_x, basis_y, basis_z):
    """Accumulate all three displacement Jte components sharing support and weights."""

    first_x, last_x = _spline_row_support(basis_x.T)
    first_y, last_y = _spline_row_support(basis_y.T)
    first_z, last_z = _spline_row_support(basis_z.T)
    shape = (basis_x.shape[1], basis_y.shape[1], basis_z.shape[1])
    result = np.zeros(shape + (3,), dtype=np.float64)
    for coefficient in prange(shape[0] * shape[1] * shape[2]):
        cx = coefficient % shape[0]
        cy = (coefficient // shape[0]) % shape[1]
        cz = coefficient // (shape[0] * shape[1])
        value_x = 0.0
        value_y = 0.0
        value_z = 0.0
        for z in range(first_z[cz], last_z[cz]):
            weight_z = basis_z[z, cz]
            if weight_z == 0.0:
                continue
            for y in range(first_y[cy], last_y[cy]):
                weight_zy = weight_z * basis_y[y, cy]
                if weight_zy == 0.0:
                    continue
                for x in range(first_x[cx], last_x[cx]):
                    if mask[x, y, z]:
                        weight = basis_x[x, cx] * weight_zy
                        value_x += weight * float(images[x, y, z, 0])
                        value_y += weight * float(images[x, y, z, 1])
                        value_z += weight * float(images[x, y, z, 2])
        result[cx, cy, cz, 0] = value_x
        result[cx, cy, cz, 1] = value_y
        result[cx, cy, cz, 2] = value_z
    return result


def _fnirt_displacement_jte(difference, derivatives, mask, basis_x, basis_y, basis_z):
    """Multiply residuals and derivatives as float32; fall back for non-finite values."""

    images = np.multiply(difference[..., None], derivatives, dtype=np.float32)
    if not np.all(np.isfinite(images)):
        return np.stack(
            [
                _spline_jte_fsl_order(images[..., component], mask, basis_x, basis_y, basis_z)
                for component in range(3)
            ],
            axis=3,
        )
    return _fnirt_displacement_jte_values(images, mask, basis_x, basis_y, basis_z)


def evaluate_fnirt_gradient(
    level_images: FnirtLevelImages,
    reference_affine: np.ndarray,
    moving_affine: np.ndarray,
    affine_matrix: np.ndarray,
    intensity_mapping: FnirtIntensityMapping,
    level: FnirtLevel,
    *,
    nonlinear_displacement: np.ndarray | None = None,
    displacement_coefficients: np.ndarray | None = None,
    displacement_knot_spacing: tuple[int, int, int] = (2, 2, 2),
    bias_regularization_weight: float = 10_000.0,
    _cost_evaluation: FnirtCostEvaluation | None = None,
) -> FnirtGradientEvaluation:
    """Evaluate FSL's analytic mean-SSD and regularization gradient."""

    coefficient_shape = fsl_coefficient_shape(
        level_images.reference.shape, displacement_knot_spacing
    )
    coefficients = (
        np.zeros(coefficient_shape + (3,), dtype=np.float64)
        if displacement_coefficients is None
        else np.asarray(displacement_coefficients, dtype=np.float64)
    )
    if coefficients.shape != coefficient_shape + (3,) or not np.all(
        np.isfinite(coefficients)
    ):
        raise ValueError(
            "displacement_coefficients must match the level displacement field"
        )
    cost = _cost_evaluation
    if cost is None:
        cost = evaluate_fnirt_cost(
            level_images,
            reference_affine,
            moving_affine,
            affine_matrix,
            intensity_mapping,
            level,
            nonlinear_displacement=nonlinear_displacement,
            displacement_coefficients=coefficients,
            displacement_knot_spacing=displacement_knot_spacing,
            bias_regularization_weight=bias_regularization_weight,
        )
    derivative_warp = warp_fnirt_moving(
        level_images,
        reference_affine,
        moving_affine,
        affine_matrix,
        nonlinear_displacement,
        calculate_derivatives=True,
    )
    cost = FnirtCostEvaluation(
        total=cost.total,
        mean_squared_difference=cost.mean_squared_difference,
        displacement_regularization=cost.displacement_regularization,
        intensity_regularization=cost.intensity_regularization,
        voxel_count=cost.voxel_count,
        warped_moving=derivative_warp,
        scaled_reference=cost.scaled_reference,
    )
    difference = np.subtract(
        cost.warped_moving.values, cost.scaled_reference, dtype=np.float32
    )
    mask = cost.warped_moving.mask
    scale = 2.0 / cost.voxel_count
    displacement_basis = tuple(
        spline_design_matrix(size, spacing)
        for size, spacing in zip(
            level_images.reference.shape, displacement_knot_spacing, strict=True
        )
    )
    displacement_hessian = bending_energy_hessian(
        level_images.reference.shape,
        level_images.reference_voxel_sizes_mm,
        displacement_knot_spacing,
    )
    data_gradients = _fnirt_displacement_jte(
        difference, cost.warped_moving.derivatives_per_mm,
        mask, *displacement_basis,
    )
    displacement_parts = []
    for component in range(3):
        data_gradient = data_gradients[..., component].reshape(-1, order="F")
        regularization_gradient = displacement_hessian @ coefficients[
            ..., component
        ].reshape(-1, order="F")
        displacement_parts.append(
            scale * data_gradient
            + (
                cost.mean_squared_difference
                * level.regularization_weight
                / cost.voxel_count
            )
            * regularization_gradient
        )
    displacement_gradient = np.concatenate(displacement_parts)

    if not level.estimate_intensity:
        empty = np.empty(0, dtype=np.float64)
        return FnirtGradientEvaluation(
            gradient=displacement_gradient,
            displacement_gradient=displacement_gradient,
            bias_gradient=empty,
            global_gradient=empty,
            cost=cost,
        )

    weighted_reference, global_gradient = _fnirt_intensity_gradient_images_fsl_order(
        np.asarray(level_images.reference, dtype=np.float32),
        difference,
        mask,
        np.asarray(intensity_mapping.bias_field, dtype=np.float32),
        np.asarray(intensity_mapping.global_coefficients, dtype=np.float64),
    )
    bias_basis = tuple(
        spline_design_matrix(size, spacing)
        for size, spacing in zip(
            level_images.reference.shape,
            intensity_mapping.bias_knot_spacing,
            strict=True,
        )
    )
    bias_gradient = -_spline_jte_fsl_order(
        np.multiply(weighted_reference, difference, dtype=np.float32),
        mask,
        *bias_basis,
    ).reshape(-1, order="F")
    bias_hessian = bending_energy_hessian(
        level_images.reference.shape,
        level_images.reference_voxel_sizes_mm,
        intensity_mapping.bias_knot_spacing,
    )
    bias_gradient += (
        0.5
        * bias_regularization_weight
        * (bias_hessian @ intensity_mapping.bias_coefficients.reshape(-1, order="F"))
    )
    bias_gradient *= scale
    global_gradient *= scale
    gradient = np.concatenate((displacement_gradient, bias_gradient, global_gradient))
    return FnirtGradientEvaluation(
        gradient=gradient,
        displacement_gradient=displacement_gradient,
        bias_gradient=bias_gradient,
        global_gradient=global_gradient,
        cost=cost,
        weighted_reference=weighted_reference,
    )


@njit(cache=True, parallel=True)
def _fill_spline_basis_sparse_fsl_order(
    field_shape: tuple[int, int, int],
    basis_x_data: np.ndarray,
    basis_x_indices: np.ndarray,
    basis_x_indptr: np.ndarray,
    basis_y_data: np.ndarray,
    basis_y_indices: np.ndarray,
    basis_y_indptr: np.ndarray,
    basis_z_data: np.ndarray,
    basis_z_indices: np.ndarray,
    basis_z_indptr: np.ndarray,
    output_data: np.ndarray,
    output_indices: np.ndarray,
    output_indptr: np.ndarray,
    coefficient_shape: tuple[int, int, int],
    worker_count: int,
) -> None:
    """Fill a 3D spline CSR directly in SciPy's original Kronecker order."""

    nx, ny, nz = field_shape
    coefficient_x, coefficient_y, _ = coefficient_shape
    for lane in prange(worker_count):
        for voxel in range(lane, nx * ny * nz, worker_count):
            voxel_x = voxel % nx
            voxel_y = (voxel // nx) % ny
            voxel_z = voxel // (nx * ny)
            offset = output_indptr[voxel]
            for position_z in range(
                basis_z_indptr[voxel_z], basis_z_indptr[voxel_z + 1]
            ):
                coefficient_z = basis_z_indices[position_z]
                value_z = basis_z_data[position_z]
                for position_y in range(
                    basis_y_indptr[voxel_y], basis_y_indptr[voxel_y + 1]
                ):
                    coefficient_y_index = basis_y_indices[position_y]
                    coefficient_offset = (
                        coefficient_z * coefficient_y + coefficient_y_index
                    ) * coefficient_x
                    value_y = basis_y_data[position_y]
                    for position_x in range(
                        basis_x_indptr[voxel_x], basis_x_indptr[voxel_x + 1]
                    ):
                        output_indices[offset] = (
                            coefficient_offset + basis_x_indices[position_x]
                        )
                        output_data[offset] = value_z * (
                            value_y * basis_x_data[position_x]
                        )
                        offset += 1


@njit(cache=True, parallel=True)
def _fill_selected_spline_basis_sparse_fsl_order(
    voxel_indices: np.ndarray,
    field_shape: tuple[int, int, int],
    basis_x_data: np.ndarray,
    basis_x_indices: np.ndarray,
    basis_x_indptr: np.ndarray,
    basis_y_data: np.ndarray,
    basis_y_indices: np.ndarray,
    basis_y_indptr: np.ndarray,
    basis_z_data: np.ndarray,
    basis_z_indices: np.ndarray,
    basis_z_indptr: np.ndarray,
    output_data: np.ndarray,
    output_indices: np.ndarray,
    output_indptr: np.ndarray,
    coefficient_shape: tuple[int, int, int],
    worker_count: int,
) -> None:
    """Fill CSR only for active voxels in full original Kronecker order."""

    nx, ny, _ = field_shape
    coefficient_x, coefficient_y, _ = coefficient_shape
    for lane in prange(worker_count):
        for output_row in range(lane, voxel_indices.size, worker_count):
            voxel = voxel_indices[output_row]
            voxel_x = voxel % nx
            voxel_y = (voxel // nx) % ny
            voxel_z = voxel // (nx * ny)
            offset = output_indptr[output_row]
            for position_z in range(
                basis_z_indptr[voxel_z], basis_z_indptr[voxel_z + 1]
            ):
                coefficient_z = basis_z_indices[position_z]
                value_z = basis_z_data[position_z]
                for position_y in range(
                    basis_y_indptr[voxel_y], basis_y_indptr[voxel_y + 1]
                ):
                    coefficient_y_index = basis_y_indices[position_y]
                    coefficient_offset = (
                        coefficient_z * coefficient_y + coefficient_y_index
                    ) * coefficient_x
                    value_y = basis_y_data[position_y]
                    for position_x in range(
                        basis_x_indptr[voxel_x], basis_x_indptr[voxel_x + 1]
                    ):
                        output_indices[offset] = (
                            coefficient_offset + basis_x_indices[position_x]
                        )
                        output_data[offset] = value_z * (
                            value_y * basis_x_data[position_x]
                        )
                        offset += 1


def _spline_basis_axes(
    field_shape: tuple[int, int, int], knot_spacing: tuple[int, int, int]
) -> tuple[csr_matrix, csr_matrix, csr_matrix]:
    """Build cached one-dimensional cubic-spline axis matrices."""

    return tuple(
        csr_matrix(spline_design_matrix(size, spacing))
        for size, spacing in zip(field_shape, knot_spacing, strict=True)
    )


def _spline_basis_sparse(
    field_shape: tuple[int, int, int],
    knot_spacing: tuple[int, int, int],
    workers: int = 1,
) -> csr_matrix:
    """Build CSR directly, bitwise identical to the x-fastest Kronecker basis."""

    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    axes = _spline_basis_axes(field_shape, knot_spacing)
    counts = (
        np.diff(axes[0].indptr)[:, None, None]
        * np.diff(axes[1].indptr)[None, :, None]
        * np.diff(axes[2].indptr)[None, None, :]
    ).reshape(-1, order="F")
    output_indptr = np.empty(int(np.prod(field_shape)) + 1, dtype=np.int64)
    output_indptr[0] = 0
    np.cumsum(counts, out=output_indptr[1:])
    output_data = np.empty(int(output_indptr[-1]), dtype=np.float64)
    output_indices = np.empty(int(output_indptr[-1]), dtype=np.int32)
    with numba_threads(workers) as active_workers:
        _fill_spline_basis_sparse_fsl_order(
            field_shape,
            axes[0].data,
            axes[0].indices,
            axes[0].indptr,
            axes[1].data,
            axes[1].indices,
            axes[1].indptr,
            axes[2].data,
            axes[2].indices,
            axes[2].indptr,
            output_data,
            output_indices,
            output_indptr,
            tuple(axis.shape[1] for axis in axes),
            active_workers,
        )
    return csr_matrix(
        (output_data, output_indices, output_indptr),
        shape=(
            int(np.prod(field_shape)),
            int(np.prod(tuple(axis.shape[1] for axis in axes))),
        ),
    )


def _selected_spline_basis_sparse(
    field_shape: tuple[int, int, int],
    knot_spacing: tuple[int, int, int],
    selected: np.ndarray,
    workers: int,
) -> csr_matrix:
    """Build spline CSR directly for masked voxels without creating the full 3D basis."""

    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    selection = np.asarray(selected, dtype=bool)
    if selection.shape != (int(np.prod(field_shape)),):
        raise ValueError("selected mask must match the flattened field")
    axes = _spline_basis_axes(field_shape, knot_spacing)
    voxel_indices = np.flatnonzero(selection)
    nx, ny, _ = field_shape
    voxel_x = voxel_indices % nx
    voxel_y = (voxel_indices // nx) % ny
    voxel_z = voxel_indices // (nx * ny)
    counts = (
        np.diff(axes[0].indptr)[voxel_x]
        * np.diff(axes[1].indptr)[voxel_y]
        * np.diff(axes[2].indptr)[voxel_z]
    )
    output_indptr = np.empty(voxel_indices.size + 1, dtype=np.int64)
    output_indptr[0] = 0
    np.cumsum(counts, out=output_indptr[1:])
    output_data = np.empty(int(output_indptr[-1]), dtype=np.float64)
    output_indices = np.empty(int(output_indptr[-1]), dtype=np.int32)
    with numba_threads(workers) as active_workers:
        _fill_selected_spline_basis_sparse_fsl_order(
            voxel_indices,
            field_shape,
            axes[0].data,
            axes[0].indices,
            axes[0].indptr,
            axes[1].data,
            axes[1].indices,
            axes[1].indptr,
            axes[2].data,
            axes[2].indices,
            axes[2].indptr,
            output_data,
            output_indices,
            output_indptr,
            tuple(axis.shape[1] for axis in axes),
            active_workers,
        )
    return csr_matrix(
        (output_data, output_indices, output_indptr),
        shape=(
            voxel_indices.size,
            int(np.prod(tuple(axis.shape[1] for axis in axes))),
        ),
    )


def _masked_sparse_jtj(
    left_basis: csr_matrix,
    right_basis: csr_matrix,
    voxel_weights: np.ndarray,
    mask: np.ndarray,
) -> csc_matrix:
    """Calculate a masked sparse ``J_left.T @ W @ J_right`` product."""

    selected = np.asarray(mask, dtype=bool).reshape(-1, order="F")
    weights = np.asarray(voxel_weights, dtype=np.float64).reshape(-1, order="F")[
        selected
    ]
    left = left_basis[selected]
    right = right_basis[selected]
    return (left.T @ right.multiply(weights[:, None])).tocsc()


def _selected_sparse_jtj(
    left_basis: csr_matrix,
    right_basis: csr_matrix,
    voxel_weights: np.ndarray,
) -> csc_matrix:
    """Compute sparse ``J_left.T W J_right`` for spline bases with the same mask."""

    weights = np.asarray(voxel_weights, dtype=np.float64)
    if weights.shape != (left_basis.shape[0],):
        raise ValueError("selected voxel weights must match the basis rows")
    return (left_basis.T @ right_basis.multiply(weights[:, None])).tocsc()


@njit(cache=True)
def _sparse_cross_column_costs(
    left_indptr: np.ndarray,
    right_indices: np.ndarray,
    right_indptr: np.ndarray,
    column_count: int,
) -> np.ndarray:
    """Estimate multiplication work per right column from left-matrix nonzeros in shared rows."""

    costs = np.zeros(column_count, dtype=np.int64)
    for row in range(right_indptr.size - 1):
        row_cost = left_indptr[row + 1] - left_indptr[row]
        for position in range(right_indptr[row], right_indptr[row + 1]):
            costs[right_indices[position]] += row_cost
    return costs


def _selected_sparse_jtj_blocks(
    left_basis: csr_matrix,
    right_basis: csr_matrix,
    voxel_weights: tuple[np.ndarray, ...],
    workers: int,
) -> tuple[csc_matrix, ...]:
    """Assemble shared-spline-basis ``J.T W J`` blocks in parallel by disjoint coefficient columns."""

    if not voxel_weights:
        return ()
    if workers == 1 or right_basis.shape[1] < 2:
        return tuple(
            _selected_sparse_jtj(left_basis, right_basis, weights)
            for weights in voxel_weights
        )
    column_count = right_basis.shape[1]
    worker_count = min(workers, column_count)
    column_costs = _sparse_cross_column_costs(
        left_basis.indptr,
        right_basis.indices,
        right_basis.indptr,
        column_count,
    )
    cumulative_costs = np.concatenate(
        (np.zeros(1, dtype=np.int64), np.cumsum(column_costs))
    )
    boundaries = [0]
    for lane in range(1, worker_count):
        target = cumulative_costs[-1] * lane / worker_count
        candidate = int(np.searchsorted(cumulative_costs, target))
        minimum = boundaries[-1] + 1
        maximum = column_count - (worker_count - lane)
        boundaries.append(max(minimum, min(candidate, maximum)))
    boundaries.append(column_count)
    ranges = tuple(zip(boundaries[:-1], boundaries[1:], strict=True))

    def build_chunk(bounds: tuple[int, int]) -> tuple[csc_matrix, ...]:
        """Compute a span of independent columns using SciPy's original sum order per column."""

        start, stop = bounds
        right = right_basis[:, start:stop]
        width = stop - start
        weighted = hstack(
            tuple(right.multiply(weights[:, None]) for weights in voxel_weights),
            format="csr",
        )
        product = (left_basis.T @ weighted).tocsc()
        return tuple(
            product[:, index * width : (index + 1) * width]
            for index in range(len(voxel_weights))
        )

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        chunks = tuple(executor.map(build_chunk, ranges))
    return tuple(
        hstack(tuple(chunk[index] for chunk in chunks), format="csc")
        for index in range(len(voxel_weights))
    )


@njit(cache=True)
def _build_symmetric_spline_lower_pattern(
    coefficient_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Generate FSL's same-basis lower-triangular ``JtJ`` structure in a compiled kernel."""

    size_x, size_y, size_z = coefficient_shape
    coefficient_count = size_x * size_y * size_z
    indptr = np.empty(coefficient_count + 1, dtype=np.int64)
    counts = np.empty(coefficient_count, dtype=np.int64)
    column = 0
    for coefficient_z in range(size_z):
        for coefficient_y in range(size_y):
            for coefficient_x in range(size_x):
                count = 0
                for row_z in range(
                    max(0, coefficient_z - 3), min(size_z, coefficient_z + 4)
                ):
                    for row_y in range(
                        max(0, coefficient_y - 3), min(size_y, coefficient_y + 4)
                    ):
                        for row_x in range(
                            max(0, coefficient_x - 3),
                            min(size_x, coefficient_x + 4),
                        ):
                            row = row_z * size_y * size_x + row_y * size_x + row_x
                            if row >= column:
                                count += 1
                counts[column] = count
                column += 1
    indptr[0] = 0
    for index in range(coefficient_count):
        indptr[index + 1] = indptr[index] + counts[index]
    indices = np.empty(int(indptr[-1]), dtype=np.int32)
    column = 0
    for coefficient_z in range(size_z):
        for coefficient_y in range(size_y):
            for coefficient_x in range(size_x):
                offset = int(indptr[column])
                for row_z in range(
                    max(0, coefficient_z - 3), min(size_z, coefficient_z + 4)
                ):
                    for row_y in range(
                        max(0, coefficient_y - 3), min(size_y, coefficient_y + 4)
                    ):
                        for row_x in range(
                            max(0, coefficient_x - 3),
                            min(size_x, coefficient_x + 4),
                        ):
                            row = row_z * size_y * size_x + row_y * size_x + row_x
                            if row >= column:
                                indices[offset] = row
                                offset += 1
                column += 1
    return indptr, indices


@lru_cache(maxsize=32)
def _symmetric_spline_lower_pattern(
    coefficient_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Cache the fixed CSC structure of FSL's cubic-spline same-basis lower ``JtJ`` triangle."""

    return _build_symmetric_spline_lower_pattern(coefficient_shape)


@njit(cache=True, inline="always")
def _spline_support_lower_bound(
    indices: np.ndarray, start: int, stop: int, voxel: int
) -> int:
    """Skip sorted support indices smaller than the other support's first voxel."""

    while start < stop:
        middle = start + (stop - start) // 2
        if indices[middle] < voxel:
            start = middle + 1
        else:
            stop = middle
    return start


@njit(cache=True, parallel=True)
def _symmetric_spline_jtj_values_fsl_order(
    basis_data: np.ndarray,
    basis_indices: np.ndarray,
    basis_indptr: np.ndarray,
    weights: np.ndarray,
    output_indices: np.ndarray,
    output_indptr: np.ndarray,
    worker_count: int,
) -> np.ndarray:
    """Accumulate the lower triangle in FSL column-spline premultiplication and x-fastest intersection order."""

    values = np.empty((output_indices.size, weights.shape[0]), dtype=np.float64)
    if weights.shape[0] == 6:
        for column in prange(output_indptr.size - 1):
            column_start = basis_indptr[column]
            column_stop = basis_indptr[column + 1]
            for output_index in range(output_indptr[column], output_indptr[column + 1]):
                row = output_indices[output_index]
                row_position = basis_indptr[row]
                row_stop = basis_indptr[row + 1]
                column_position = column_start
                if column_position < column_stop and row_position < row_stop:
                    column_voxel = basis_indices[column_position]
                    row_voxel = basis_indices[row_position]
                    if column_voxel < row_voxel:
                        column_position = _spline_support_lower_bound(
                            basis_indices, column_position, column_stop, row_voxel
                        )
                    elif row_voxel < column_voxel:
                        row_position = _spline_support_lower_bound(
                            basis_indices, row_position, row_stop, column_voxel
                        )
                value0 = 0.0
                value1 = 0.0
                value2 = 0.0
                value3 = 0.0
                value4 = 0.0
                value5 = 0.0
                while column_position < column_stop and row_position < row_stop:
                    column_voxel = basis_indices[column_position]
                    row_voxel = basis_indices[row_position]
                    if column_voxel < row_voxel:
                        column_position += 1
                    elif row_voxel < column_voxel:
                        row_position += 1
                    else:
                        column_basis = basis_data[column_position]
                        row_basis = basis_data[row_position]
                        value0 += (column_basis * weights[0, column_voxel]) * row_basis
                        value1 += (column_basis * weights[1, column_voxel]) * row_basis
                        value2 += (column_basis * weights[2, column_voxel]) * row_basis
                        value3 += (column_basis * weights[3, column_voxel]) * row_basis
                        value4 += (column_basis * weights[4, column_voxel]) * row_basis
                        value5 += (column_basis * weights[5, column_voxel]) * row_basis
                        column_position += 1
                        row_position += 1
                values[output_index, 0] = value0
                values[output_index, 1] = value1
                values[output_index, 2] = value2
                values[output_index, 3] = value3
                values[output_index, 4] = value4
                values[output_index, 5] = value5
        return values.T
    if weights.shape[0] == 1:
        for column in prange(output_indptr.size - 1):
            column_start = basis_indptr[column]
            column_stop = basis_indptr[column + 1]
            for output_index in range(output_indptr[column], output_indptr[column + 1]):
                row = output_indices[output_index]
                row_position = basis_indptr[row]
                row_stop = basis_indptr[row + 1]
                column_position = column_start
                if column_position < column_stop and row_position < row_stop:
                    column_voxel = basis_indices[column_position]
                    row_voxel = basis_indices[row_position]
                    if column_voxel < row_voxel:
                        column_position = _spline_support_lower_bound(
                            basis_indices, column_position, column_stop, row_voxel
                        )
                    elif row_voxel < column_voxel:
                        row_position = _spline_support_lower_bound(
                            basis_indices, row_position, row_stop, column_voxel
                        )
                value = 0.0
                while column_position < column_stop and row_position < row_stop:
                    column_voxel = basis_indices[column_position]
                    row_voxel = basis_indices[row_position]
                    if column_voxel < row_voxel:
                        column_position += 1
                    elif row_voxel < column_voxel:
                        row_position += 1
                    else:
                        value += (
                            basis_data[column_position] * weights[0, column_voxel]
                        ) * basis_data[row_position]
                        column_position += 1
                        row_position += 1
                values[output_index, 0] = value
        return values.T
    for column in prange(output_indptr.size - 1):
        column_start = basis_indptr[column]
        column_stop = basis_indptr[column + 1]
        for output_index in range(output_indptr[column], output_indptr[column + 1]):
            row = output_indices[output_index]
            row_position = basis_indptr[row]
            row_stop = basis_indptr[row + 1]
            column_position = column_start
            if column_position < column_stop and row_position < row_stop:
                column_voxel = basis_indices[column_position]
                row_voxel = basis_indices[row_position]
                if column_voxel < row_voxel:
                    column_position = _spline_support_lower_bound(
                        basis_indices, column_position, column_stop, row_voxel
                    )
                elif row_voxel < column_voxel:
                    row_position = _spline_support_lower_bound(
                        basis_indices, row_position, row_stop, column_voxel
                    )
            for block in range(weights.shape[0]):
                values[output_index, block] = 0.0
            while column_position < column_stop and row_position < row_stop:
                column_voxel = basis_indices[column_position]
                row_voxel = basis_indices[row_position]
                if column_voxel < row_voxel:
                    column_position += 1
                elif row_voxel < column_voxel:
                    row_position += 1
                else:
                    column_basis = basis_data[column_position]
                    row_basis = basis_data[row_position]
                    for block in range(weights.shape[0]):
                        values[output_index, block] += (
                            column_basis * weights[block, column_voxel]
                        ) * row_basis
                    column_position += 1
                    row_position += 1
    return values.T


def _symmetric_spline_jtj_blocks(
    basis: csr_matrix,
    voxel_weights: tuple[np.ndarray, ...],
    coefficient_shape: tuple[int, int, int],
    workers: int,
) -> tuple[csc_matrix, ...]:
    """Assemble multiple same-basis ``JtJ`` blocks using FSL local support and symmetry contracts."""

    matrix = basis.tocsc()
    pattern_indptr, pattern_indices = _symmetric_spline_lower_pattern(coefficient_shape)
    weight_matrix = np.vstack(
        tuple(np.asarray(values, dtype=np.float32) for values in voxel_weights)
    )
    with numba_threads(workers) as active_workers:
        block_values = _symmetric_spline_jtj_values_fsl_order(
            np.asarray(matrix.data, dtype=np.float64),
            np.asarray(matrix.indices),
            np.asarray(matrix.indptr),
            weight_matrix,
            pattern_indices,
            pattern_indptr,
            active_workers,
        )
    coefficient_count = matrix.shape[1]
    blocks = []
    for values in block_values:
        lower = csc_matrix(
            (values.copy(), pattern_indices.copy(), pattern_indptr.copy()),
            shape=(coefficient_count, coefficient_count),
        )
        lower.eliminate_zeros()
        blocks.append((lower + tril(lower, k=-1).T).tocsc())
    return tuple(blocks)


@lru_cache(maxsize=24)
def _spline_axis_support(
    field_size: int, knot_spacing: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cache fixed 1D spline bases and their contiguous nonzero support bounds."""

    basis = np.ascontiguousarray(spline_design_matrix(field_size, knot_spacing).T)
    bounds = np.zeros((basis.shape[0], 2), dtype=np.int64)
    for coefficient in range(basis.shape[0]):
        indices = np.flatnonzero(basis[coefficient] != 0.0)
        if indices.size:
            bounds[coefficient] = (indices[0], indices[-1] + 1)
    return basis, bounds


@lru_cache(maxsize=24)
def _cached_separable_pattern(
    field_shape: tuple[int, int, int],
    left_spacing: tuple[int, int, int],
    right_spacing: tuple[int, int, int],
    symmetric: bool,
) -> SeparableJtjPattern:
    """Cache 1D overlap pairs and sorted CSR scatter tables per level geometry."""

    left_axes = tuple(
        _spline_axis_support(size, spacing)[0]
        for size, spacing in zip(field_shape, left_spacing, strict=True)
    )
    right_axes = tuple(
        _spline_axis_support(size, spacing)[0]
        for size, spacing in zip(field_shape, right_spacing, strict=True)
    )
    return build_separable_jtj_pattern(left_axes, right_axes, symmetric=symmetric)


def _direct_spline_jtj_blocks(
    field_shape: tuple[int, int, int],
    left_spacing: tuple[int, int, int],
    right_spacing: tuple[int, int, int],
    selected: np.ndarray,
    voxel_weights: tuple[np.ndarray, ...],
    workers: int,
    *,
    symmetric: bool = False,
) -> tuple[csc_matrix, ...]:
    """Assemble ``J^T W_k J`` blocks via separable X -> Y -> Z FP64 contraction."""

    if not voxel_weights:
        return ()
    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if symmetric and left_spacing != right_spacing:
        raise ValueError("symmetric spline products require matching knot spacing")
    selection = np.asarray(selected, dtype=bool)
    voxel_count = int(np.prod(field_shape))
    if selection.shape != (voxel_count,):
        raise ValueError("selected mask must match the flattened field")
    nx, ny, nz = (int(v) for v in field_shape)
    pattern = _cached_separable_pattern(
        (nx, ny, nz),
        tuple(int(v) for v in left_spacing),
        tuple(int(v) for v in right_spacing),
        symmetric,
    )
    with numba_threads(workers):
        weights_xyzk = pack_selected_weights_xyzk(
            (nx, ny, nz), selection, voxel_weights
        )
        return separable_jtj_csr_blocks(weights_xyzk, pattern, as_csc=True)


def _spline_projection_many(values, selected, shape, spacing, workers=8):
    """Project multiple masked 3D fields to spline coefficients via separable passes."""

    if selected.shape != (int(np.prod(shape)),):
        raise ValueError("selected mask must match the flattened field")
    if not values or any(np.shape(value) != shape for value in values):
        raise ValueError("projection weights must match the field shape")
    mask_3d = np.asarray(selected, dtype=bool).reshape(shape, order="F")
    images_xyzk = np.empty((*shape, len(values)), dtype=np.float64)
    for col, value in enumerate(values):
        field = np.asarray(value, dtype=np.float64)
        images_xyzk[..., col] = np.where(mask_3d, field, 0.0)
    basis_axes = tuple(
        spline_design_matrix(size, ksp) for size, ksp in zip(shape, spacing, strict=True)
    )
    with numba_threads(workers):
        projected = separable_jte_many(images_xyzk, *basis_axes)
    return projected.reshape(-1, len(values), order="F")


def evaluate_fnirt_hessian(
    level_images: FnirtLevelImages,
    reference_affine: np.ndarray,
    moving_affine: np.ndarray,
    affine_matrix: np.ndarray,
    intensity_mapping: FnirtIntensityMapping,
    level: FnirtLevel,
    *,
    nonlinear_displacement: np.ndarray | None = None,
    displacement_coefficients: np.ndarray | None = None,
    displacement_knot_spacing: tuple[int, int, int] = (2, 2, 2),
    bias_regularization_weight: float = 10_000.0,
    workers: int = 1,
    _gradient_evaluation: FnirtGradientEvaluation | None = None,
    _displacement_basis: csr_matrix | None = None,
    _displacement_regularization: csc_matrix | None = None,
    _bias_basis: csr_matrix | None = None,
    _bias_regularization: csc_matrix | None = None,
    _hessian_builder: _SplineHessianBuilder | None = None,
) -> FnirtHessianEvaluation:
    """Evaluate FSL's sparse Gauss-Newton Hessian block construction."""

    if _hessian_builder is not None and (
        _displacement_basis is not None or _bias_basis is not None
    ):
        raise ValueError(
            "CUDA Hessian does not support explicitly supplied spline bases"
        )
    gradient = _gradient_evaluation
    if gradient is None:
        gradient = evaluate_fnirt_gradient(
            level_images,
            reference_affine,
            moving_affine,
            affine_matrix,
            intensity_mapping,
            level,
            nonlinear_displacement=nonlinear_displacement,
            displacement_coefficients=displacement_coefficients,
            displacement_knot_spacing=displacement_knot_spacing,
            bias_regularization_weight=bias_regularization_weight,
        )
    cost = gradient.cost
    mask = cost.warped_moving.mask
    scale = 2.0 / cost.voxel_count
    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    selected = np.asarray(mask, dtype=bool).reshape(-1, order="F")
    # Use the separable direct backend for all worker counts unless caller supplied bases.
    direct_projection = _displacement_basis is None and _bias_basis is None
    selected_displacement_basis = None
    if not direct_projection:
        selected_displacement_basis = (
            _selected_spline_basis_sparse(
                level_images.reference.shape,
                displacement_knot_spacing,
                selected,
                workers,
            )
            if _displacement_basis is None
            else _displacement_basis[selected]
        )
    partials = tuple(
        np.asarray(
            cost.warped_moving.derivatives_per_mm[..., component],
            dtype=np.float64,
        )
        for component in range(3)
    )
    regularization = (
        bending_energy_hessian(
            level_images.reference.shape,
            level_images.reference_voxel_sizes_mm,
            displacement_knot_spacing,
        )
        if _displacement_regularization is None
        else _displacement_regularization
    )
    regularization = (
        cost.mean_squared_difference * level.regularization_weight / cost.voxel_count
    ) * regularization
    displacement_blocks: list[list[csc_matrix | None]] = [
        [None, None, None],
        [None, None, None],
        [None, None, None],
    ]
    block_indices = tuple((row, column) for row in range(3) for column in range(row, 3))

    displacement_weights = tuple(
        np.multiply(partials[row], partials[column], dtype=np.float64).reshape(
            -1, order="F"
        )[selected]
        for row, column in block_indices
    )

    def build_same_basis_blocks(
        basis: csr_matrix | None,
        weights: tuple[np.ndarray, ...],
        spacing: tuple[int, int, int],
        supplied_basis: bool,
    ) -> tuple[csc_matrix, ...]:
        """Dispatch symmetric J^T W J assembly to CUDA, separable direct, or explicit basis."""

        if _hessian_builder is not None:
            return _hessian_builder(
                level_images.reference.shape,
                spacing,
                spacing,
                selected,
                weights,
                workers,
                symmetric=True,
            )
        if supplied_basis:
            return _symmetric_spline_jtj_blocks(
                basis,
                weights,
                fsl_coefficient_shape(level_images.reference.shape, spacing),
                workers,
            )
        return _direct_spline_jtj_blocks(
            level_images.reference.shape,
            spacing,
            spacing,
            selected,
            weights,
            workers,
            symmetric=True,
        )

    def assemble_displacement_hessian(
        blocks: tuple[csc_matrix, ...],
    ) -> csc_matrix:
        """Concatenate independently computed displacement Hessians in FSL 3x3 block order."""

        for (row, column), block in zip(block_indices, blocks, strict=True):
            block = scale * block
            if row == column:
                block = block + regularization
            block = block.tocsc()
            displacement_blocks[row][column] = block
            displacement_blocks[column][row] = block
        return bmat(displacement_blocks, format="csc")

    if not level.estimate_intensity:
        built_blocks = build_same_basis_blocks(
            selected_displacement_basis,
            displacement_weights,
            displacement_knot_spacing,
            _displacement_basis is not None,
        )
        displacement_hessian = assemble_displacement_hessian(built_blocks)
        empty = csc_matrix((displacement_hessian.shape[0], 0))
        return FnirtHessianEvaluation(
            hessian=displacement_hessian,
            displacement_hessian=displacement_hessian,
            intensity_hessian=csc_matrix((0, 0)),
            cross_hessian=empty,
            gradient=gradient,
        )

    reference = np.asarray(level_images.reference, dtype=np.float32)
    weighted_reference = gradient.weighted_reference
    if weighted_reference is None:
        weighted_reference, _ = _fnirt_intensity_gradient_images_fsl_order(
            reference,
            np.zeros_like(reference),
            mask,
            np.asarray(intensity_mapping.bias_field, dtype=np.float32),
            np.asarray(intensity_mapping.global_coefficients, dtype=np.float64),
        )
    weighted_reference_f64 = np.asarray(weighted_reference, dtype=np.float64)
    selected_bias_basis = None
    if not direct_projection:
        selected_bias_basis = (
            _selected_spline_basis_sparse(
                level_images.reference.shape,
                intensity_mapping.bias_knot_spacing,
                selected,
                workers,
            )
            if _bias_basis is None
            else _bias_basis[selected]
        )
    bias_regularization = (
        bending_energy_hessian(
            level_images.reference.shape,
            level_images.reference_voxel_sizes_mm,
            intensity_mapping.bias_knot_spacing,
        )
        if _bias_regularization is None
        else _bias_regularization
    )
    local_weights = np.multiply(
        weighted_reference_f64, weighted_reference_f64, dtype=np.float64
    ).reshape(-1, order="F")[selected]
    bias = np.asarray(intensity_mapping.bias_field, dtype=np.float64)
    n_orders = intensity_mapping.global_coefficients.size
    reference_flat_sel = reference.reshape(-1, order="F")[selected].astype(np.float64)
    bias_flat_sel = bias.reshape(-1, order="F")[selected]
    global_valid = np.empty((reference_flat_sel.size, n_orders), dtype=np.float64)
    power = np.ones(reference_flat_sel.size, dtype=np.float64)
    for order in range(n_orders):
        global_valid[:, order] = bias_flat_sel * power
        if order < n_orders - 1:
            power *= reference_flat_sel
    global_hessian = csc_matrix(global_valid.T @ global_valid)
    ref_f64 = reference.astype(np.float64)
    # Precompute reference powers once and share across local-global and cross terms.
    bias_powers = []
    ref_power = None
    for order in range(n_orders):
        if order == 0:
            bias_powers.append(bias)
        else:
            ref_power = ref_f64 if order == 1 else ref_power * ref_f64
            bias_powers.append(bias * ref_power)
    local_global_columns = []
    local_global_weights = []
    for order in range(n_orders):
        weight = weighted_reference_f64 * bias_powers[order]
        if direct_projection:
            local_global_weights.append(weight)
        else:
            local_global_columns.append(
                selected_bias_basis.T @ weight.reshape(-1, order="F")[selected]
            )
    local_global = csc_matrix(
        _spline_projection_many(
            local_global_weights,
            selected,
            reference.shape,
            intensity_mapping.bias_knot_spacing,
            workers,
        )
        if direct_projection
        else np.column_stack(local_global_columns)
    )
    cross_weights = tuple(
        np.multiply(partial, weighted_reference_f64, dtype=np.float64).reshape(
            -1, order="F"
        )[selected]
        for partial in partials
    )
    built_blocks = build_same_basis_blocks(
        selected_displacement_basis,
        displacement_weights,
        displacement_knot_spacing,
        _displacement_basis is not None,
    )
    local_hessian = build_same_basis_blocks(
        selected_bias_basis,
        (local_weights,),
        intensity_mapping.bias_knot_spacing,
        _bias_basis is not None,
    )[0]
    local_cross_blocks = (
        _hessian_builder(
            level_images.reference.shape,
            displacement_knot_spacing,
            intensity_mapping.bias_knot_spacing,
            selected,
            cross_weights,
            workers,
        )
        if _hessian_builder is not None
        else _selected_sparse_jtj_blocks(
            selected_displacement_basis,
            selected_bias_basis,
            cross_weights,
            workers,
        )
        if not direct_projection
        else _direct_spline_jtj_blocks(
            level_images.reference.shape,
            displacement_knot_spacing,
            intensity_mapping.bias_knot_spacing,
            selected,
            cross_weights,
            workers,
        )
    )
    displacement_hessian = assemble_displacement_hessian(built_blocks)
    local_hessian = (
        local_hessian + 0.5 * bias_regularization_weight * bias_regularization
    )
    intensity_hessian = scale * bmat(
        [
            [local_hessian, local_global],
            [local_global.T, global_hessian],
        ],
        format="csc",
    )
    cross_rows = []
    global_cross_weights = []
    for partial, local_cross_block in zip(partials, local_cross_blocks, strict=True):
        local_cross = -local_cross_block
        global_cross_columns = []
        for order in range(n_orders):
            weight = -(partial * bias_powers[order])
            if direct_projection:
                global_cross_weights.append(weight)
            else:
                global_cross_columns.append(
                    selected_displacement_basis.T
                    @ weight.reshape(-1, order="F")[selected]
                )
        global_cross = (
            None if direct_projection else csc_matrix(np.column_stack(global_cross_columns))
        )
        cross_rows.append([local_cross, global_cross])
    if direct_projection:
        projected = _spline_projection_many(
            global_cross_weights,
            selected,
            reference.shape,
            displacement_knot_spacing,
            workers,
        )
        for component in range(3):
            cross_rows[component][1] = csc_matrix(
                projected[:, component * n_orders : (component + 1) * n_orders]
            )
    del bias_powers, ref_power
    cross_hessian = scale * bmat(cross_rows, format="csc")
    hessian = bmat(
        [
            [displacement_hessian, cross_hessian],
            [cross_hessian.T, intensity_hessian],
        ],
        format="csc",
    )
    return FnirtHessianEvaluation(
        hessian=hessian,
        displacement_hessian=displacement_hessian,
        intensity_hessian=intensity_hessian,
        cross_hessian=cross_hessian,
        gradient=gradient,
    )


def _ensure_csr_int32(matrix: csc_matrix | csr_matrix) -> csr_matrix | None:
    """Convert a sparse regularization matrix to canonical int32 CSR when it fits."""

    if matrix.nnz > 2_147_483_647:
        return None
    csr = matrix.tocsr(copy=True)
    csr.sort_indices()
    csr.indptr = csr.indptr.astype(np.int32, copy=False)
    csr.indices = csr.indices.astype(np.int32, copy=False)
    csr.data = np.asarray(csr.data, dtype=np.float64)
    return csr


def build_fnirt_hessian_operator(
    level_images: FnirtLevelImages,
    reference_affine: np.ndarray,
    moving_affine: np.ndarray,
    affine_matrix: np.ndarray,
    intensity_mapping: FnirtIntensityMapping,
    level: FnirtLevel,
    *,
    nonlinear_displacement: np.ndarray | None = None,
    displacement_coefficients: np.ndarray | None = None,
    displacement_knot_spacing: tuple[int, int, int] = (2, 2, 2),
    bias_regularization_weight: float = 10_000.0,
    workers: int = 1,
    _gradient_evaluation: FnirtGradientEvaluation | None = None,
    _displacement_regularization_csr: csr_matrix | None = None,
    _bias_regularization_csr: csr_matrix | None = None,
    _cuda_block_builder: Callable[..., object] | None = None,
):
    """Build a shared-index block FNIRT Hessian operator without bmat or CSC copies."""

    gradient = _gradient_evaluation
    if gradient is None:
        gradient = evaluate_fnirt_gradient(
            level_images,
            reference_affine,
            moving_affine,
            affine_matrix,
            intensity_mapping,
            level,
            nonlinear_displacement=nonlinear_displacement,
            displacement_coefficients=displacement_coefficients,
            displacement_knot_spacing=displacement_knot_spacing,
            bias_regularization_weight=bias_regularization_weight,
        )
    cost = gradient.cost
    mask = cost.warped_moving.mask
    scale = 2.0 / cost.voxel_count
    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    field_shape = tuple(int(v) for v in level_images.reference.shape)
    disp_spacing = tuple(int(v) for v in displacement_knot_spacing)
    selected = np.asarray(mask, dtype=bool).reshape(-1, order="F")
    partials = tuple(
        np.asarray(
            cost.warped_moving.derivatives_per_mm[..., component],
            dtype=np.float64,
        )
        for component in range(3)
    )
    reg_d = _displacement_regularization_csr
    if reg_d is None:
        reg_d = _ensure_csr_int32(
            bending_energy_hessian(
                field_shape,
                level_images.reference_voxel_sizes_mm,
                disp_spacing,
            )
        )
        assert reg_d is not None
    reg_scale = (
        cost.mean_squared_difference * level.regularization_weight / cost.voxel_count
    )
    block_indices = tuple((row, column) for row in range(3) for column in range(row, 3))
    displacement_weights = tuple(
        np.multiply(partials[row], partials[column], dtype=np.float64).reshape(
            -1, order="F"
        )[selected]
        for row, column in block_indices
    )

    if not level.estimate_intensity:
        if _cuda_block_builder is not None:
            return _cuda_block_builder(
                field_shape=field_shape,
                disp_spacing=disp_spacing,
                selected=selected,
                disp_weights=displacement_weights,
                reg_d=reg_d,
                scale=scale,
                reg_scale=reg_scale,
                workers=workers,
            )
        pattern_d = _cached_separable_pattern(
            field_shape, disp_spacing, disp_spacing, True
        )
        with numba_threads(workers):
            weights_d = pack_selected_weights_xyzk(
                field_shape, selected, displacement_weights
            )
            pair_d = separable_jtj_pair_values(weights_d, pattern_d)
            disp_vals = _gather_csr_values(pair_d, pattern_d.pair_ids)
        disp_vals *= scale
        reg_d_scaled = reg_d.copy()
        reg_d_scaled.data = reg_d.data * reg_scale
        return FnirtBlockHessianCpu(
            n_d=pattern_d.matrix_shape[0],
            disp_vals=disp_vals,
            indptr_d=pattern_d.indptr,
            indices_d=pattern_d.indices,
            reg_d=reg_d_scaled,
            workers=workers,
        )

    reference = np.asarray(level_images.reference, dtype=np.float32)
    weighted_reference = gradient.weighted_reference
    if weighted_reference is None:
        weighted_reference, _ = _fnirt_intensity_gradient_images_fsl_order(
            reference,
            np.zeros_like(reference),
            mask,
            np.asarray(intensity_mapping.bias_field, dtype=np.float32),
            np.asarray(intensity_mapping.global_coefficients, dtype=np.float64),
        )
    weighted_reference_f64 = np.asarray(weighted_reference, dtype=np.float64)
    bias_spacing = tuple(int(v) for v in intensity_mapping.bias_knot_spacing)
    reg_b = _bias_regularization_csr
    if reg_b is None:
        reg_b = _ensure_csr_int32(
            bending_energy_hessian(
                field_shape,
                level_images.reference_voxel_sizes_mm,
                bias_spacing,
            )
        )
        assert reg_b is not None
    reg_b_scale = scale * 0.5 * bias_regularization_weight
    local_weights = (
        np.multiply(
            weighted_reference_f64, weighted_reference_f64, dtype=np.float64
        ).reshape(-1, order="F")[selected],
    )
    bias = np.asarray(intensity_mapping.bias_field, dtype=np.float64)
    n_orders = intensity_mapping.global_coefficients.size
    reference_flat_sel = reference.reshape(-1, order="F")[selected].astype(np.float64)
    bias_flat_sel = bias.reshape(-1, order="F")[selected]
    global_valid = np.empty((reference_flat_sel.size, n_orders), dtype=np.float64)
    power = np.ones(reference_flat_sel.size, dtype=np.float64)
    for order in range(n_orders):
        global_valid[:, order] = bias_flat_sel * power
        if order < n_orders - 1:
            power *= reference_flat_sel
    global_hessian = np.ascontiguousarray(global_valid.T @ global_valid, dtype=np.float64)
    global_hessian *= scale

    ref_f64 = reference.astype(np.float64)
    bias_powers = []
    ref_power = None
    for order in range(n_orders):
        if order == 0:
            bias_powers.append(bias)
        else:
            ref_power = ref_f64 if order == 1 else ref_power * ref_f64
            bias_powers.append(bias * ref_power)
    local_global_weights = [
        weighted_reference_f64 * bias_powers[order] for order in range(n_orders)
    ]
    local_global = _spline_projection_many(
        local_global_weights,
        selected,
        reference.shape,
        bias_spacing,
        workers,
    )
    local_global = np.ascontiguousarray(local_global, dtype=np.float64)
    local_global *= scale

    cross_weights = tuple(
        np.multiply(partial, weighted_reference_f64, dtype=np.float64).reshape(
            -1, order="F"
        )[selected]
        for partial in partials
    )
    global_cross_weights = [
        -(partial * bias_powers[order])
        for partial in partials
        for order in range(n_orders)
    ]
    projected = _spline_projection_many(
        global_cross_weights,
        selected,
        reference.shape,
        disp_spacing,
        workers,
    )
    del bias_powers, ref_power
    global_cross = np.empty((3, projected.shape[0], n_orders), dtype=np.float64)
    for component in range(3):
        global_cross[component] = projected[
            :, component * n_orders : (component + 1) * n_orders
        ]
    # Weight already carries the negative sign to match evaluate_fnirt_hessian.
    global_cross *= scale

    if _cuda_block_builder is not None:
        return _cuda_block_builder(
            field_shape=field_shape,
            disp_spacing=disp_spacing,
            selected=selected,
            disp_weights=displacement_weights,
            reg_d=reg_d,
            scale=scale,
            reg_scale=reg_scale,
            workers=workers,
            bias_spacing=bias_spacing,
            bias_weights=local_weights,
            reg_b=reg_b,
            reg_b_scale=reg_b_scale,
            cross_weights=cross_weights,
            local_global=local_global,
            global_hessian=global_hessian,
            global_cross=global_cross,
        )

    pattern_d = _cached_separable_pattern(
        field_shape, disp_spacing, disp_spacing, True
    )
    pattern_b = _cached_separable_pattern(
        field_shape, bias_spacing, bias_spacing, True
    )
    pattern_db = _cached_separable_pattern(
        field_shape, disp_spacing, bias_spacing, False
    )
    with numba_threads(workers):
        weights_d = pack_selected_weights_xyzk(
            field_shape, selected, displacement_weights
        )
        pair_d = separable_jtj_pair_values(weights_d, pattern_d)
        disp_vals = _gather_csr_values(pair_d, pattern_d.pair_ids)
        weights_b = pack_selected_weights_xyzk(field_shape, selected, local_weights)
        pair_b = separable_jtj_pair_values(weights_b, pattern_b)
        bias_vals = _gather_csr_values(pair_b, pattern_b.pair_ids)
        weights_db = pack_selected_weights_xyzk(field_shape, selected, cross_weights)
        pair_db = separable_jtj_pair_values(weights_db, pattern_db)
        cross_csr_vals = _gather_csr_values(pair_db, pattern_db.pair_ids)
        cross_csc_vals = _gather_csr_values(pair_db, pattern_db.csc_pair_ids)
    disp_vals *= scale
    bias_vals *= scale
    cross_csr_vals *= -scale
    cross_csc_vals *= -scale
    reg_d_scaled = reg_d.copy()
    reg_d_scaled.data = reg_d.data * reg_scale
    reg_b_scaled = reg_b.copy()
    reg_b_scaled.data = reg_b.data * reg_b_scale
    return FnirtBlockHessianCpu(
        n_d=pattern_d.matrix_shape[0],
        disp_vals=disp_vals,
        indptr_d=pattern_d.indptr,
        indices_d=pattern_d.indices,
        reg_d=reg_d_scaled,
        bias_vals=bias_vals,
        indptr_b=pattern_b.indptr,
        indices_b=pattern_b.indices,
        reg_b=reg_b_scaled,
        cross_csr_vals=cross_csr_vals,
        indptr_db=pattern_db.indptr,
        indices_db=pattern_db.indices,
        cross_csc_vals=cross_csc_vals,
        csc_indptr_db=pattern_db.csc_indptr,
        csc_indices_db=pattern_db.csc_indices,
        local_global=local_global,
        global_hessian=global_hessian,
        global_cross=global_cross,
        workers=workers,
    )


class _FnirtLevelObjective:
    """Adapt one fixed FNIRT level to FSL MISCMATHS optimizer callbacks."""

    def __init__(
        self,
        level_images: FnirtLevelImages,
        reference_affine: np.ndarray,
        moving_affine: np.ndarray,
        affine_matrix: np.ndarray,
        intensity_mapping: FnirtIntensityMapping,
        level: FnirtLevel,
        displacement_knot_spacing: tuple[int, int, int],
        bias_regularization_weight: float,
        workers: int = 1,
        _hessian_builder: _SplineHessianBuilder | None = None,
    ) -> None:
        self.level_images = level_images
        self.reference_affine = reference_affine
        self.moving_affine = moving_affine
        self.affine_matrix = affine_matrix
        self.template_mapping = intensity_mapping
        self.level = level
        self.displacement_knot_spacing = displacement_knot_spacing
        self.bias_regularization_weight = bias_regularization_weight
        self.workers = workers
        self._hessian_builder = _hessian_builder
        self.displacement_shape = fsl_coefficient_shape(
            level_images.reference.shape, displacement_knot_spacing
        )
        self.displacement_size = int(np.prod(self.displacement_shape))
        self.bias_size = intensity_mapping.bias_coefficients.size
        self._parameters: np.ndarray | None = None
        self._coefficients: np.ndarray | None = None
        self._displacement: np.ndarray | None = None
        self._mapping: FnirtIntensityMapping | None = None
        self._cost_parameters: np.ndarray | None = None
        self._cost_evaluation: FnirtCostEvaluation | None = None
        self._gradient_parameters: np.ndarray | None = None
        self._gradient_evaluation: FnirtGradientEvaluation | None = None
        self._displacement_regularization: csc_matrix | None = None
        self._displacement_regularization_csr: csr_matrix | None = None
        self._bias_regularization: csc_matrix | None = None
        self._bias_regularization_csr: csr_matrix | None = None

    def _ensure_regularization(self, bias_knot_spacing: tuple[int, int, int]) -> None:
        """Build and cache fixed bending-energy regularization matrices for this level."""

        if self._displacement_regularization is not None:
            return

        def build_regularization(
            spacing: tuple[int, int, int],
        ) -> csc_matrix:
            """Prepare a fixed regularization matrix reused across LM iterations within a level."""

            return bending_energy_hessian(
                self.level_images.reference.shape,
                self.level_images.reference_voxel_sizes_mm,
                spacing,
            )

        if self.level.estimate_intensity:
            with ThreadPoolExecutor(max_workers=2) as executor:
                displacement_future = executor.submit(
                    build_regularization, self.displacement_knot_spacing
                )
                bias_future = executor.submit(build_regularization, bias_knot_spacing)
                self._displacement_regularization = displacement_future.result()
                self._bias_regularization = bias_future.result()
            self._displacement_regularization_csr = _ensure_csr_int32(
                self._displacement_regularization
            )
            self._bias_regularization_csr = _ensure_csr_int32(
                self._bias_regularization
            )
        else:
            self._displacement_regularization = build_regularization(
                self.displacement_knot_spacing
            )
            self._displacement_regularization_csr = _ensure_csr_int32(
                self._displacement_regularization
            )

    def unpack(
        self, parameters: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, FnirtIntensityMapping]:
        """Decode FSL's x-fastest parameter blocks and cache dense fields."""

        values = np.asarray(parameters, dtype=np.float64)
        expected = 3 * self.displacement_size
        if self.level.estimate_intensity:
            expected += self.bias_size + self.template_mapping.global_coefficients.size
        if values.shape != (expected,) or not np.all(np.isfinite(values)):
            raise ValueError(
                f"FNIRT parameters must be finite with shape ({expected},)"
            )
        if self._parameters is not None and np.array_equal(values, self._parameters):
            assert self._coefficients is not None
            assert self._displacement is not None
            assert self._mapping is not None
            return self._coefficients, self._displacement, self._mapping
        coefficients = np.empty(self.displacement_shape + (3,), dtype=np.float64)
        for component in range(3):
            start = component * self.displacement_size
            coefficients[..., component] = values[
                start : start + self.displacement_size
            ].reshape(self.displacement_shape, order="F")
        displacement_basis = tuple(
            spline_design_matrix(size, spacing)
            for size, spacing in zip(
                self.level_images.reference.shape,
                self.displacement_knot_spacing,
                strict=True,
            )
        )
        displacement = separable_expand_displacement(coefficients, *displacement_basis)
        if self.level.estimate_intensity:
            bias_start = 3 * self.displacement_size
            bias_coefficients = values[
                bias_start : bias_start + self.bias_size
            ].reshape(self.template_mapping.bias_coefficients.shape, order="F")
            global_coefficients = values[bias_start + self.bias_size :].copy()
            bias_field = expand_spline_coefficients(
                bias_coefficients,
                self.level_images.reference.shape,
                self.template_mapping.bias_knot_spacing,
            ).astype(np.float32)
            mapping = FnirtIntensityMapping(
                global_coefficients=global_coefficients,
                bias_coefficients=bias_coefficients,
                bias_field=bias_field,
                bias_knot_spacing=self.template_mapping.bias_knot_spacing,
            )
        else:
            mapping = self.template_mapping
        self._parameters = values.copy()
        self._coefficients = coefficients
        self._displacement = displacement
        self._mapping = mapping
        return coefficients, displacement, mapping

    def cost(self, parameters: np.ndarray) -> float:
        """Return the current FSL objective value."""

        coefficients, displacement, mapping = self.unpack(parameters)
        evaluation = evaluate_fnirt_cost(
            self.level_images,
            self.reference_affine,
            self.moving_affine,
            self.affine_matrix,
            mapping,
            self.level,
            nonlinear_displacement=displacement,
            displacement_coefficients=coefficients,
            displacement_knot_spacing=self.displacement_knot_spacing,
            bias_regularization_weight=self.bias_regularization_weight,
        )
        self._cost_parameters = np.asarray(parameters, dtype=np.float64).copy()
        self._cost_evaluation = evaluation
        return evaluation.total

    def gradient(self, parameters: np.ndarray) -> np.ndarray:
        """Return the current FSL analytic gradient."""

        coefficients, displacement, mapping = self.unpack(parameters)
        values = np.asarray(parameters, dtype=np.float64)
        cached_cost = (
            self._cost_evaluation
            if self._cost_parameters is not None
            and np.array_equal(values, self._cost_parameters)
            else None
        )
        evaluation = evaluate_fnirt_gradient(
            self.level_images,
            self.reference_affine,
            self.moving_affine,
            self.affine_matrix,
            mapping,
            self.level,
            nonlinear_displacement=displacement,
            displacement_coefficients=coefficients,
            displacement_knot_spacing=self.displacement_knot_spacing,
            bias_regularization_weight=self.bias_regularization_weight,
            _cost_evaluation=cached_cost,
        )
        self._cost_parameters = None
        self._cost_evaluation = None
        self._gradient_parameters = values.copy()
        self._gradient_evaluation = evaluation
        return evaluation.gradient

    def hessian(self, parameters: np.ndarray) -> csc_matrix:
        """Return the current sparse FSL Gauss-Newton Hessian."""

        coefficients, displacement, mapping = self.unpack(parameters)
        values = np.asarray(parameters, dtype=np.float64)
        cached_gradient = (
            self._gradient_evaluation
            if self._gradient_parameters is not None
            and np.array_equal(values, self._gradient_parameters)
            else None
        )
        self._ensure_regularization(mapping.bias_knot_spacing)
        evaluation = evaluate_fnirt_hessian(
            self.level_images,
            self.reference_affine,
            self.moving_affine,
            self.affine_matrix,
            mapping,
            self.level,
            nonlinear_displacement=displacement,
            displacement_coefficients=coefficients,
            displacement_knot_spacing=self.displacement_knot_spacing,
            bias_regularization_weight=self.bias_regularization_weight,
            workers=self.workers,
            _gradient_evaluation=cached_gradient,
            _displacement_regularization=self._displacement_regularization,
            _bias_regularization=self._bias_regularization,
            _hessian_builder=self._hessian_builder,
        )
        self._gradient_parameters = None
        self._gradient_evaluation = None
        return evaluation.hessian

    def hessian_operator(self, parameters: np.ndarray):
        """Return a block-structured Hessian operator when compatible, else sparse CSC."""

        cuda_block_builder = None
        if self._hessian_builder is not None:
            cuda_block_builder = getattr(
                self._hessian_builder, "build_block_operator", None
            )
            if cuda_block_builder is None:
                return self.hessian(parameters)
        coefficients, displacement, mapping = self.unpack(parameters)
        values = np.asarray(parameters, dtype=np.float64)
        cached_gradient = (
            self._gradient_evaluation
            if self._gradient_parameters is not None
            and np.array_equal(values, self._gradient_parameters)
            else None
        )
        self._ensure_regularization(mapping.bias_knot_spacing)
        if self._displacement_regularization_csr is None or (
            self.level.estimate_intensity and self._bias_regularization_csr is None
        ):
            return self.hessian(parameters)
        operator = build_fnirt_hessian_operator(
            self.level_images,
            self.reference_affine,
            self.moving_affine,
            self.affine_matrix,
            mapping,
            self.level,
            nonlinear_displacement=displacement,
            displacement_coefficients=coefficients,
            displacement_knot_spacing=self.displacement_knot_spacing,
            bias_regularization_weight=self.bias_regularization_weight,
            workers=self.workers,
            _gradient_evaluation=cached_gradient,
            _displacement_regularization_csr=self._displacement_regularization_csr,
            _bias_regularization_csr=self._bias_regularization_csr,
            _cuda_block_builder=cuda_block_builder,
        )
        self._gradient_parameters = None
        self._gradient_evaluation = None
        return operator


def optimize_fnirt_level(
    level_images: FnirtLevelImages,
    reference_affine: np.ndarray,
    moving_affine: np.ndarray,
    affine_matrix: np.ndarray,
    intensity_mapping: FnirtIntensityMapping,
    level: FnirtLevel,
    *,
    initial_displacement_coefficients: np.ndarray | None = None,
    displacement_knot_spacing: tuple[int, int, int] = (2, 2, 2),
    bias_regularization_weight: float = 10_000.0,
    workers: int = 1,
    progress: Callable[[str, int, int, float | None], None] | None = None,
    _hessian_builder: _SplineHessianBuilder | None = None,
) -> FnirtLevelOptimization:
    """Run FSL's LM sequence for one frozen FNIRT resolution level."""

    from ..distortion.topup_optimizer import fsl_levenberg_marquardt

    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    objective = _FnirtLevelObjective(
        level_images,
        reference_affine,
        moving_affine,
        affine_matrix,
        intensity_mapping,
        level,
        displacement_knot_spacing,
        bias_regularization_weight,
        workers,
        _hessian_builder=_hessian_builder,
    )
    coefficients = (
        np.zeros(objective.displacement_shape + (3,), dtype=np.float64)
        if initial_displacement_coefficients is None
        else np.asarray(initial_displacement_coefficients, dtype=np.float64)
    )
    if coefficients.shape != objective.displacement_shape + (3,) or not np.all(
        np.isfinite(coefficients)
    ):
        raise ValueError("initial displacement coefficients have an invalid shape")
    blocks = [
        coefficients[..., component].reshape(-1, order="F") for component in range(3)
    ]
    if level.estimate_intensity:
        blocks.extend(
            (
                intensity_mapping.bias_coefficients.reshape(-1, order="F"),
                np.asarray(intensity_mapping.global_coefficients, dtype=np.float64),
            )
        )
    initial_parameters = np.concatenate(blocks)
    with numba_threads(workers):
        result = fsl_levenberg_marquardt(
            initial_parameters,
            objective.cost,
            objective.gradient,
            objective.hessian_operator,
            max_iterations=level.maximum_iterations,
            equation_tolerance=1.0e-3,
            equation_max_iterations=500,
            _csr_hessian=True,
            progress=progress,
        )
    optimized_coefficients, _, optimized_mapping = objective.unpack(result.parameters)
    return FnirtLevelOptimization(
        displacement_coefficients=optimized_coefficients,
        intensity_mapping=optimized_mapping,
        parameters=result.parameters,
        cost=result.cost,
        status=result.status,
        successful_iterations=result.iterations,
        trace=result.trace,
    )


def _spline_basis_at_coordinates(
    coordinates: np.ndarray,
    coefficient_size: int,
    knot_spacing: int,
    *,
    derivative: int = 0,
) -> np.ndarray:
    """Compute basis functions in FSL spline order, including those outside the valid FOV."""

    return np.asarray(
        [
            [
                cubic_spline_value(
                    float(coordinate), coefficient, knot_spacing, derivative
                )
                for coefficient in range(coefficient_size)
            ]
            for coordinate in coordinates
        ],
        dtype=np.float64,
    )


def _fnirt_full_jacobian_range(
    coefficients: np.ndarray,
    reference_shape: tuple[int, int, int],
    voxel_sizes_mm: tuple[float, float, float],
    affine_matrix: np.ndarray,
    knot_spacing: tuple[int, int, int],
) -> tuple[float, float]:
    """Compute the full-grid Jacobian determinant range without storing a 5D tensor."""

    basis = tuple(
        spline_design_matrix(reference_shape[axis], knot_spacing[axis])
        for axis in range(3)
    )
    derivatives = tuple(
        spline_design_matrix(reference_shape[axis], knot_spacing[axis], derivative=1)
        for axis in range(3)
    )
    _, jacobian, _ = separable_expand_displacement_and_jacobian(
        coefficients, *basis, *derivatives, return_jacobian_matrices=True
    )
    assert jacobian is not None
    jacobian /= np.asarray(voxel_sizes_mm, dtype=np.float64)
    jacobian += np.linalg.inv(affine_matrix)[:3, :3]
    determinant = np.linalg.det(jacobian)
    return float(np.min(determinant)), float(np.max(determinant))


def _constrain_fnirt_warpfield(
    coefficients: np.ndarray,
    reference_shape: tuple[int, int, int],
    voxel_sizes_mm: tuple[float, float, float],
    affine_matrix: np.ndarray,
    knot_spacing: tuple[int, int, int],
    *,
    max_tries: int,
    minimum_jacobian: float = 0.01,
    maximum_jacobian: float = 100.0,
    progress: Callable[[int, int, float], None] | None = None,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Reproduce the outer loops of ``constrain_warpfield`` and ``ForceJacobianRange``."""

    current = np.asarray(coefficients, dtype=np.float64).copy()
    current_range = _fnirt_full_jacobian_range(
        current,
        reference_shape,
        voxel_sizes_mm,
        affine_matrix,
        knot_spacing,
    )
    if progress is not None:
        progress(0, max_tries, current_range[0])
    for attempt in range(max_tries):
        if (
            current_range[0] >= minimum_jacobian
            and current_range[1] <= maximum_jacobian
        ):
            break
        extended_shape = tuple(fsl_good_fft_size(size) for size in reference_shape)
        offsets = tuple(
            (extended - original) // 2
            for extended, original in zip(extended_shape, reference_shape, strict=True)
        )
        basis = [
            _spline_basis_at_coordinates(
                np.arange(extended_shape[axis], dtype=np.float64) - offsets[axis],
                current.shape[axis],
                knot_spacing[axis],
            )
            for axis in range(3)
        ]
        nonlinear = separable_expand_displacement(current, *basis)
        sampling = np.diag((*voxel_sizes_mm, 1.0))
        affine_mapping = np.zeros((4, 4), dtype=np.float64)
        if np.max(np.abs(affine_matrix - np.eye(4, dtype=np.float64))) > 1.0e-6:
            affine_mapping = (
                np.linalg.inv(affine_matrix) - np.eye(4, dtype=np.float64)
            ) @ sampling
        grid = np.ogrid[: extended_shape[0], : extended_shape[1], : extended_shape[2]]
        relative = nonlinear.astype(np.float32)
        for component in range(3):
            relative[..., component] += np.asarray(
                affine_mapping[component, 0] * grid[0]
                + affine_mapping[component, 1] * grid[1]
                + affine_mapping[component, 2] * grid[2]
                + affine_mapping[component, 3],
                dtype=np.float32,
            )
            relative[..., component] += np.asarray(
                grid[component] * voxel_sizes_mm[component], dtype=np.float32
            )
        constrained = fsl_constrain_topology(
            relative,
            voxel_sizes_mm,
            minimum_jacobian=minimum_jacobian,
            maximum_jacobian=maximum_jacobian,
        )
        for component in range(3):
            constrained[..., component] -= np.asarray(
                grid[component] * voxel_sizes_mm[component], dtype=np.float32
            )
            constrained[..., component] -= np.asarray(
                affine_mapping[component, 0] * grid[0]
                + affine_mapping[component, 1] * grid[1]
                + affine_mapping[component, 2] * grid[2]
                + affine_mapping[component, 3],
                dtype=np.float32,
            )
        slices = tuple(
            slice(offset, offset + size)
            for offset, size in zip(offsets, reference_shape, strict=True)
        )
        cropped = constrained[slices]
        updated = np.empty_like(current)
        for component in range(3):
            updated[..., component] = fit_spline_coefficients(
                cropped[..., component], knot_spacing
            )
        previous_range = current_range
        current = updated
        current_range = _fnirt_full_jacobian_range(
            current,
            reference_shape,
            voxel_sizes_mm,
            affine_matrix,
            knot_spacing,
        )
        if progress is not None:
            progress(attempt + 1, max_tries, current_range[0])
        if (
            abs(previous_range[0] - current_range[0]) < 1.0e-6
            or abs(previous_range[1] - current_range[1]) < 1.0e-6
        ):
            break
    return current, current_range


def _make_cuda_hessian_builder() -> _SplineHessianBuilder:
    """Hold one CUDA backend instance per run, importing lazily on first Hessian call."""

    backend = None

    def _get_backend():
        """Avoid initializing CUDA before CPU worker pools are created."""

        nonlocal backend
        if backend is None:
            try:
                from .backends.cuda.fnirt import CudaHessianBackend
            except ImportError as error:
                raise RuntimeError(
                    "CUDA Hessian dependencies are unavailable; no CPU fallback"
                ) from error
            backend = CudaHessianBackend()
        return backend

    def build_blocks(*args, **kwargs) -> tuple[csc_matrix, ...]:
        return _get_backend()(*args, **kwargs)

    def build_block_operator(**kwargs):
        return _get_backend().build_block_operator(**kwargs)

    build_blocks.build_block_operator = build_block_operator  # type: ignore[attr-defined]
    return build_blocks


def run_simnibs46_fnirt(
    reference: np.ndarray,
    moving: np.ndarray,
    reference_affine: np.ndarray,
    moving_affine: np.ndarray,
    affine_matrix: np.ndarray,
    *,
    reference_mask: np.ndarray | None = None,
    moving_mask: np.ndarray | None = None,
    workers: int = 1,
    progress: Callable[[int, str, int, int, float | None], None] | None = None,
    hessian_device: str = "cpu",
    return_jacobian_matrices: bool = True,
    expand_bias_field: bool = True,
) -> FnirtRunResult:
    """Run SimNIBS 4.6 FNIRT under a thread-safe Numba worker cap."""

    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if hessian_device not in ("cpu", "cuda"):
        raise ValueError("hessian_device must be cpu or cuda")
    hessian_builder = (
        _make_cuda_hessian_builder() if hessian_device == "cuda" else None
    )
    with numba_threads(workers):
        return _run_simnibs46_fnirt(
            reference,
            moving,
            reference_affine,
            moving_affine,
            affine_matrix,
            reference_mask=reference_mask,
            moving_mask=moving_mask,
            workers=workers,
            progress=progress,
            _hessian_builder=hessian_builder,
            return_jacobian_matrices=return_jacobian_matrices,
            expand_bias_field=expand_bias_field,
        )


def _run_simnibs46_fnirt(
    reference: np.ndarray,
    moving: np.ndarray,
    reference_affine: np.ndarray,
    moving_affine: np.ndarray,
    affine_matrix: np.ndarray,
    *,
    reference_mask: np.ndarray | None = None,
    moving_mask: np.ndarray | None = None,
    workers: int = 1,
    progress: Callable[[int, str, int, int, float | None], None] | None = None,
    _hessian_builder: _SplineHessianBuilder | None = None,
    return_jacobian_matrices: bool = True,
    expand_bias_field: bool = True,
) -> FnirtRunResult:
    """Run the exact four-level FNIRT schedule used by SimNIBS 4.6."""

    reference_transform = _validate_affine(reference_affine, "reference_affine")
    moving_transform = _validate_affine(moving_affine, "moving_affine")
    affine = _validate_affine(affine_matrix, "affine_matrix")
    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    reference_values = np.asarray(reference)
    moving_values = np.asarray(moving)
    reference_neurological = np.linalg.det(reference_transform[:3, :3]) > 0
    moving_neurological = np.linalg.det(moving_transform[:3, :3]) > 0
    if (
        reference_values.ndim == 3
        and moving_values.ndim == 3
        and (reference_neurological or moving_neurological)
    ):
        reference_flip = np.eye(4, dtype=np.float64)
        reference_flip[0, 0] = -1.0
        reference_flip[0, 3] = reference_values.shape[0] - 1
        moving_flip = np.eye(4, dtype=np.float64)
        moving_flip[0, 0] = -1.0
        moving_flip[0, 3] = moving_values.shape[0] - 1
        canonical_runner = (
            run_simnibs46_fnirt if _hessian_builder is None else _run_simnibs46_fnirt
        )
        canonical_options: dict[str, object] = {
            "return_jacobian_matrices": return_jacobian_matrices,
            "expand_bias_field": expand_bias_field,
        }
        if _hessian_builder is not None:
            canonical_options["_hessian_builder"] = _hessian_builder
        canonical = canonical_runner(
            (
                np.flip(reference_values, axis=0).copy()
                if reference_neurological
                else reference_values
            ),
            (
                np.flip(moving_values, axis=0).copy()
                if moving_neurological
                else moving_values
            ),
            (
                reference_transform @ reference_flip
                if reference_neurological
                else reference_transform
            ),
            (
                moving_transform @ moving_flip
                if moving_neurological
                else moving_transform
            ),
            affine,
            reference_mask=(
                None
                if reference_mask is None
                else (
                    np.flip(np.asarray(reference_mask), axis=0).copy()
                    if reference_neurological
                    else reference_mask
                )
            ),
            moving_mask=(
                None
                if moving_mask is None
                else (
                    np.flip(np.asarray(moving_mask), axis=0).copy()
                    if moving_neurological
                    else moving_mask
                )
            ),
            workers=workers,
            progress=progress,
            **canonical_options,
        )
        if not reference_neurological:
            return canonical
        public_mapping = FnirtIntensityMapping(
            global_coefficients=canonical.intensity_mapping.global_coefficients,
            bias_coefficients=canonical.intensity_mapping.bias_coefficients,
            bias_field=(
                np.flip(canonical.intensity_mapping.bias_field, axis=0).copy()
                if canonical.intensity_mapping.bias_field.size > 0
                else canonical.intensity_mapping.bias_field
            ),
            bias_knot_spacing=canonical.intensity_mapping.bias_knot_spacing,
        )
        # Flip the already-expanded nonlinear displacement without recomputing it.
        public_nonlinear = np.flip(
            canonical.expansion.nonlinear_displacement, axis=0
        ).copy()
        public_affine = _fnirt_affine_displacement(
            tuple(int(value) for value in reference_values.shape),
            reference_transform,
            affine,
        )
        public_jacobian = (
            None
            if canonical.expansion.nonlinear_jacobian is None
            else np.flip(canonical.expansion.nonlinear_jacobian, axis=0).copy()
        )
        public_expansion = FnirtWarpExpansion(
            nonlinear_displacement=public_nonlinear,
            affine_displacement=public_affine,
            displacement=public_nonlinear + public_affine,
            nonlinear_jacobian=public_jacobian,
            nonlinear_jacobian_determinant=np.flip(
                canonical.expansion.nonlinear_jacobian_determinant, axis=0
            ).copy(),
            knot_spacing=canonical.expansion.knot_spacing,
        )
        return FnirtRunResult(
            coefficients=canonical.coefficients,
            intensity_mapping=public_mapping,
            expansion=public_expansion,
            levels=canonical.levels,
            jacobian_ranges=canonical.jacobian_ranges,
        )
    prepared = prepare_fnirt_images(
        reference,
        moving,
        reference_mask=reference_mask,
        moving_mask=moving_mask,
    )
    full_shape = prepared.reference.shape
    voxel_sizes = tuple(
        float(value) for value in np.linalg.norm(reference_transform[:3, :3], axis=0)
    )
    moving_voxel_sizes = tuple(
        float(value) for value in np.linalg.norm(moving_transform[:3, :3], axis=0)
    )
    displacement_spacing = fsl_fnirt_full_resolution_knot_spacing(voxel_sizes)
    if (
        np.array_equal(np.asarray(reference), np.asarray(moving))
        and np.array_equal(reference_transform, moving_transform)
        and np.all(np.abs(affine - np.eye(4)) < 1.0e-8)
    ):
        coefficients = np.zeros(
            fsl_coefficient_shape(full_shape, displacement_spacing) + (3,),
            dtype=np.float64,
        )
        bias_spacing = fsl_fnirt_bias_knot_spacing(voxel_sizes, 1)
        bias_coefficients = _fit_ones_spline_coefficients(full_shape, bias_spacing)
        mapping = FnirtIntensityMapping(
            global_coefficients=np.asarray(
                [0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
            ),
            bias_coefficients=bias_coefficients,
            bias_field=(
                np.ones(full_shape, dtype=np.float32)
                if expand_bias_field
                else None
            ),
            bias_knot_spacing=bias_spacing,
        )
        expansion = expand_fnirt_coefficients(
            coefficients,
            full_shape,
            reference_transform,
            affine,
            knot_spacing=displacement_spacing,
            return_jacobian_matrices=return_jacobian_matrices,
        )
        return FnirtRunResult(
            coefficients=coefficients,
            intensity_mapping=mapping,
            expansion=expansion,
            levels=(),
            jacobian_ranges=(),
        )
    coefficients: np.ndarray | None = None
    mapping: FnirtIntensityMapping | None = None
    previous_images: FnirtLevelImages | None = None
    previous_spacing: tuple[int, int, int] | None = None
    previous_level: FnirtLevel | None = None
    level_results = []
    jacobian_ranges = []
    for level_index, level in enumerate(SIMNIBS46_FNIRT_LEVELS, start=1):
        if progress is not None:
            progress(level_index, "prepare", 0, 1, None)
        same_grid_and_smoothing = (
            previous_level is not None
            and previous_images is not None
            and level.subsampling == previous_level.subsampling
            and level.input_fwhm_mm == previous_level.input_fwhm_mm
            and level.reference_fwhm_mm == previous_level.reference_fwhm_mm
        )
        if same_grid_and_smoothing:
            assert previous_images is not None
            # Reuse smoothed images and unchanged coefficients (FSL fnirt.cpp:240-245).
            level_images = previous_images
        else:
            level_images = prepare_fnirt_level_images(
                prepared,
                voxel_sizes,
                level,
                moving_voxel_sizes_mm=moving_voxel_sizes,
            )
        if coefficients is None:
            coefficient_shape = fsl_coefficient_shape(
                level_images.reference.shape, displacement_spacing
            )
            coefficients = np.zeros(coefficient_shape + (3,), dtype=np.float64)
            mapping = initialize_fnirt_intensity_mapping(full_shape, voxel_sizes, level)
        elif not same_grid_and_smoothing:
            assert previous_images is not None
            assert mapping is not None
            assert previous_spacing is not None
            zoomed = np.empty(
                fsl_coefficient_shape(
                    level_images.reference.shape, displacement_spacing
                )
                + (3,),
                dtype=np.float64,
            )
            for component in range(3):
                zoomed[..., component] = zoom_fnirt_spline_coefficients(
                    coefficients[..., component],
                    previous_images.reference.shape,
                    previous_images.reference_voxel_sizes_mm,
                    displacement_spacing,
                    level_images.reference.shape,
                    level_images.reference_voxel_sizes_mm,
                    displacement_spacing,
                )
            coefficients = zoomed
            new_bias_spacing = fsl_fnirt_bias_knot_spacing(
                voxel_sizes, level.subsampling
            )
            bias_coefficients = zoom_fnirt_spline_coefficients(
                mapping.bias_coefficients,
                previous_images.reference.shape,
                previous_images.reference_voxel_sizes_mm,
                previous_spacing,
                level_images.reference.shape,
                level_images.reference_voxel_sizes_mm,
                new_bias_spacing,
            )
            mapping = FnirtIntensityMapping(
                global_coefficients=mapping.global_coefficients.copy(),
                bias_coefficients=bias_coefficients,
                bias_field=expand_spline_coefficients(
                    bias_coefficients,
                    level_images.reference.shape,
                    new_bias_spacing,
                ),
                bias_knot_spacing=new_bias_spacing,
            )
        if progress is not None:
            progress(level_index, "optimize", 0, level.maximum_iterations, None)
        result = optimize_fnirt_level(
            level_images,
            fsl_fnirt_level_affine(reference_transform, level.subsampling),
            moving_transform,
            affine,
            mapping,
            level,
            initial_displacement_coefficients=coefficients,
            displacement_knot_spacing=displacement_spacing,
            workers=workers,
            _hessian_builder=_hessian_builder,
            progress=(
                None
                if progress is None
                else lambda phase, done, total, value: progress(
                    level_index, phase, done, total, value
                )
            ),
        )
        if progress is not None:
            progress(level_index, "complete", 1, 1, result.cost)
        coefficients = result.displacement_coefficients
        mapping = result.intensity_mapping
        current_range = _fnirt_full_jacobian_range(
            coefficients,
            level_images.reference.shape,
            level_images.reference_voxel_sizes_mm,
            affine,
            displacement_spacing,
        )
        if current_range[0] < 0.01 or current_range[1] > 100.0:
            coefficients, current_range = _constrain_fnirt_warpfield(
                coefficients,
                level_images.reference.shape,
                level_images.reference_voxel_sizes_mm,
                affine,
                displacement_spacing,
                max_tries=5 if level_index == 1 else 10,
                progress=(
                    None
                    if progress is None
                    else lambda done, total, value: progress(
                        level_index, "topology", done, total, value
                    )
                ),
            )
            parameter_count = int(np.prod(coefficients.shape[:3]))
            constrained_parameters = result.parameters.copy()
            for component in range(3):
                start = component * parameter_count
                constrained_parameters[start : start + parameter_count] = coefficients[
                    ..., component
                ].reshape(-1, order="F")
            result = FnirtLevelOptimization(
                displacement_coefficients=coefficients,
                intensity_mapping=result.intensity_mapping,
                parameters=constrained_parameters,
                cost=result.cost,
                status=result.status,
                successful_iterations=result.successful_iterations,
                trace=result.trace,
            )
        jacobian_ranges.append(current_range)
        level_results.append(result)
        previous_images = level_images
        previous_spacing = mapping.bias_knot_spacing
        previous_level = level
    assert coefficients is not None
    assert mapping is not None
    assert previous_images is not None
    assert previous_spacing is not None
    full_coefficients = np.empty(
        fsl_coefficient_shape(full_shape, displacement_spacing) + (3,),
        dtype=np.float64,
    )
    for component in range(3):
        full_coefficients[..., component] = zoom_fnirt_spline_coefficients(
            coefficients[..., component],
            previous_images.reference.shape,
            previous_images.reference_voxel_sizes_mm,
            displacement_spacing,
            full_shape,
            voxel_sizes,
            displacement_spacing,
        )
    full_bias_spacing = fsl_fnirt_bias_knot_spacing(voxel_sizes, 1)
    full_bias_coefficients = zoom_fnirt_spline_coefficients(
        mapping.bias_coefficients,
        previous_images.reference.shape,
        previous_images.reference_voxel_sizes_mm,
        previous_spacing,
        full_shape,
        voxel_sizes,
        full_bias_spacing,
    )
    full_mapping = FnirtIntensityMapping(
        global_coefficients=mapping.global_coefficients.copy(),
        bias_coefficients=full_bias_coefficients,
        bias_field=(
            expand_spline_coefficients(
                full_bias_coefficients, full_shape, full_bias_spacing
            )
            if expand_bias_field
            else np.empty((0, 0, 0), dtype=np.float64)
        ),
        bias_knot_spacing=full_bias_spacing,
    )
    expansion = expand_fnirt_coefficients(
        full_coefficients,
        full_shape,
        reference_transform,
        affine,
        knot_spacing=displacement_spacing,
        return_jacobian_matrices=return_jacobian_matrices,
    )
    return FnirtRunResult(
        coefficients=full_coefficients,
        intensity_mapping=full_mapping,
        expansion=expansion,
        levels=tuple(level_results),
        jacobian_ranges=tuple(jacobian_ranges),
    )


def fsl_spm_like_mean(values: np.ndarray) -> float:
    """Return the global mean used by FNIRT before optimization."""

    source = np.asarray(values, dtype=np.float32)
    if source.ndim != 3 or not np.all(np.isfinite(source)):
        raise ValueError("FNIRT input must be a finite three-dimensional array")
    mean = float(_spm_like_mean_fsl_order(source))
    if not np.isfinite(mean) or mean == 0.0:
        raise ValueError("FNIRT cannot normalize an input with an empty foreground")
    return mean


def _fnirt_mask(values: np.ndarray, explicit_mask: np.ndarray | None) -> np.ndarray:
    mask = np.ones(values.shape, dtype=bool)
    if explicit_mask is not None:
        explicit = np.asarray(explicit_mask)
        if explicit.shape != values.shape or not np.all(np.isin(explicit, (0, 1))):
            raise ValueError("FNIRT masks must be binary and match their input image")
        mask &= explicit.astype(bool)
    mask &= np.abs(values.astype(np.float64)) >= 1e-16
    return mask


def prepare_fnirt_images(
    reference: np.ndarray,
    moving: np.ndarray,
    *,
    reference_mask: np.ndarray | None = None,
    moving_mask: np.ndarray | None = None,
) -> FnirtPreparedImages:
    """Create masks before scaling both FNIRT inputs to a foreground mean of 100."""

    fixed = np.asarray(reference, dtype=np.float32)
    source = np.asarray(moving, dtype=np.float32)
    if fixed.ndim != 3 or source.ndim != 3:
        raise ValueError("FNIRT inputs must be three-dimensional")
    if not np.all(np.isfinite(fixed)) or not np.all(np.isfinite(source)):
        raise ValueError("FNIRT inputs must be finite")
    fixed_mask = _fnirt_mask(fixed, reference_mask)
    source_mask = _fnirt_mask(source, moving_mask)
    fixed_mean = fsl_spm_like_mean(fixed)
    source_mean = fsl_spm_like_mean(source)
    return FnirtPreparedImages(
        reference=np.multiply(fixed, 100.0 / fixed_mean, dtype=np.float32, casting="unsafe"),
        moving=np.multiply(source, 100.0 / source_mean, dtype=np.float32, casting="unsafe"),
        reference_mask=fixed_mask,
        moving_mask=source_mask,
        reference_mean=fixed_mean,
        moving_mean=source_mean,
    )


def fsl_fnirt_subsampled_shape(
    shape: tuple[int, int, int], subsampling: int
) -> tuple[int, int, int]:
    """Apply ``splinefield::next_size_down`` recursively."""

    if len(shape) != 3 or any(value < 1 for value in shape):
        raise ValueError("shape must contain three positive dimensions")
    if not isinstance(subsampling, (int, np.integer)) or subsampling < 1:
        raise ValueError("subsampling must be a positive power of two")
    factor = int(subsampling)
    if factor & (factor - 1):
        raise ValueError("subsampling must be a positive power of two")
    output = [int(value) for value in shape]
    while factor > 1:
        output = [
            ((value + 1) // 2 if value % 2 else value // 2 + 1) for value in output
        ]
        factor //= 2
    return tuple(output)


def fsl_fnirt_level_affine(
    reference_affine: np.ndarray, subsampling: int
) -> np.ndarray:
    """Scale voxel axes while retaining the world coordinate of voxel zero."""

    affine = _validate_affine(reference_affine, "reference_affine")
    fsl_fnirt_subsampled_shape((1, 1, 1), subsampling)
    scale = np.diag((float(subsampling), float(subsampling), float(subsampling), 1.0))
    return affine @ scale


def _sample_reference_grid(values: np.ndarray, subsampling: int) -> np.ndarray:
    shape = fsl_fnirt_subsampled_shape(values.shape, subsampling)
    output = np.zeros(shape, dtype=values.dtype)
    valid_shape = tuple(
        min(shape[axis], (values.shape[axis] - 1) // subsampling + 1)
        for axis in range(3)
    )
    destination = tuple(slice(0, value) for value in valid_shape)
    source = tuple(slice(0, value * subsampling, subsampling) for value in valid_shape)
    output[destination] = values[source]
    return output


def prepare_fnirt_level_images(
    prepared: FnirtPreparedImages,
    voxel_sizes_mm: tuple[float, float, float],
    level: FnirtLevel,
    *,
    moving_voxel_sizes_mm: tuple[float, float, float] | None = None,
) -> FnirtLevelImages:
    """Build one pyramid level using the physical voxel sizes of reference and moving separately."""

    voxel_sizes = np.asarray(voxel_sizes_mm, dtype=np.float64)
    if voxel_sizes.shape != (3,) or not np.all(np.isfinite(voxel_sizes)):
        raise ValueError("voxel_sizes_mm must contain three finite values")
    if np.any(voxel_sizes <= 0.0):
        raise ValueError("voxel_sizes_mm must be positive")
    moving_voxel_sizes = (
        voxel_sizes
        if moving_voxel_sizes_mm is None
        else np.asarray(moving_voxel_sizes_mm, dtype=np.float64)
    )
    if moving_voxel_sizes.shape != (3,) or not np.all(np.isfinite(moving_voxel_sizes)):
        raise ValueError("moving_voxel_sizes_mm must contain three finite values")
    if np.any(moving_voxel_sizes <= 0.0):
        raise ValueError("moving_voxel_sizes_mm must be positive")
    fixed = prepared.reference
    if level.reference_fwhm_mm > 0.0:
        fixed = fsl_fnirt_smooth(
            fixed,
            level.reference_fwhm_mm / np.sqrt(8.0 * np.log(2.0)),
            tuple(voxel_sizes),
        )
    source = prepared.moving
    if level.input_fwhm_mm > 0.0:
        sigma = level.input_fwhm_mm / np.sqrt(8.0 * np.log(2.0))
        weighted = fsl_fnirt_smooth(
            source * prepared.moving_mask,
            sigma,
            tuple(moving_voxel_sizes),
        )
        weights = fsl_fnirt_smooth(
            prepared.moving_mask.astype(np.float32),
            sigma,
            tuple(moving_voxel_sizes),
        )
        source = np.zeros_like(source)
        np.divide(weighted, weights, out=source, where=weights != 0.0)
        source[~prepared.moving_mask] = 0.0
    fixed_level = _sample_reference_grid(fixed, level.subsampling)
    fixed_mask = _sample_reference_grid(
        prepared.reference_mask.astype(np.float32), level.subsampling
    ) > np.float32(0.99)
    return FnirtLevelImages(
        reference=fixed_level,
        moving=source,
        reference_mask=fixed_mask,
        moving_mask=prepared.moving_mask,
        reference_voxel_sizes_mm=tuple(voxel_sizes * level.subsampling),
    )


def warp_fnirt_moving(
    level_images: FnirtLevelImages,
    reference_affine: np.ndarray,
    moving_affine: np.ndarray,
    affine_matrix: np.ndarray,
    nonlinear_displacement: np.ndarray | None = None,
    *,
    calculate_derivatives: bool = True,
) -> FnirtWarpedMoving:
    """Apply FNIRT's affine plus relative-mm nonlinear pull transform."""

    target_shape = level_images.reference.shape
    reference = _validate_affine(reference_affine, "reference_affine")
    moving = _validate_affine(moving_affine, "moving_affine")
    affine = _validate_affine(affine_matrix, "affine_matrix")
    displacement = (
        np.zeros(target_shape + (3,), dtype=np.float64)
        if nonlinear_displacement is None
        else np.asarray(nonlinear_displacement, dtype=np.float64)
    )
    if displacement.shape != target_shape + (3,) or not np.all(
        np.isfinite(displacement)
    ):
        raise ValueError("nonlinear_displacement must match the level reference grid")
    if level_images.reference_mask.shape != target_shape:
        raise ValueError("reference_mask must match the level reference grid")
    if level_images.moving_mask.shape != level_images.moving.shape:
        raise ValueError("moving_mask must match the moving image")

    reference_sampling = fsl_voxel_to_scaled_mm(target_shape, reference)
    moving_sampling = fsl_voxel_to_scaled_mm(level_images.moving.shape, moving)
    inverse_affine_sampling = np.asarray(
        np.linalg.inv(affine) @ reference_sampling, dtype=np.float32
    )
    moving_mm_to_voxel = np.asarray(np.linalg.inv(moving_sampling), dtype=np.float32)
    warped, coordinates, derivatives, data_mask, warped_mask, total_mask = (
        _warp_fnirt_fsl_order(
            np.asarray(level_images.moving, dtype=np.float32),
            level_images.moving_mask.astype(np.float32),
            level_images.reference_mask,
            inverse_affine_sampling,
            moving_mm_to_voxel,
            displacement.astype(np.float32),
            calculate_derivatives,
        )
    )
    return FnirtWarpedMoving(
        values=warped,
        coordinates=coordinates,
        derivatives_per_mm=derivatives,
        data_mask=data_mask,
        warped_moving_mask=warped_mask,
        mask=total_mask,
    )


def fsl_fnirt_full_resolution_knot_spacing(
    voxel_sizes_mm: tuple[float, float, float],
    *,
    warp_resolution_mm: float = 10.0,
    final_subsampling: int = 2,
) -> tuple[int, int, int]:
    """Return FNIRT's output coefficient spacing on the full reference grid.

    FNIRT first rounds ``warpres / voxel_size`` on the original grid and then
    performs integer division by the final subsampling factor when it writes
    the full-resolution coefficient field.  This reproduces
    ``basisfield::FullResKsp`` rather than rounding at the final pyramid level.
    """

    if not isinstance(final_subsampling, (int, np.integer)) or final_subsampling < 1:
        raise ValueError("final_subsampling must be a positive integer")
    coarse_spacing = fsl_knot_spacing(warp_resolution_mm, voxel_sizes_mm)
    spacing = tuple(value // int(final_subsampling) for value in coarse_spacing)
    if any(value == 0 for value in spacing):
        raise ValueError(
            "FNIRT subsampling, warp resolution and voxel size are incompatible"
        )
    return spacing


def _validate_affine(matrix: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    if values.shape != (4, 4) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be a finite 4x4 matrix")
    if not np.allclose(values[3], (0.0, 0.0, 0.0, 1.0), rtol=0.0, atol=1e-12):
        raise ValueError(f"{name} must be homogeneous")
    if abs(float(np.linalg.det(values[:3, :3]))) <= np.finfo(np.float64).eps:
        raise ValueError(f"{name} must be invertible")
    return values


def _fnirt_affine_displacement(
    reference_shape: tuple[int, int, int],
    reference_affine: np.ndarray,
    affine_matrix: np.ndarray,
) -> np.ndarray:
    """Expand the affine part using ``FnirtFileReader::add_affine_part``."""

    sampling = fsl_voxel_to_scaled_mm(reference_shape, reference_affine)
    mapping = np.zeros((4, 4), dtype=np.float64)
    if np.max(np.abs(affine_matrix - np.eye(4, dtype=np.float64))) > 1.0e-6:
        mapping = (
            np.linalg.inv(affine_matrix) - np.eye(4, dtype=np.float64)
        ) @ sampling
    return _fnirt_affine_displacement_values(reference_shape, mapping)


@njit(cache=True, parallel=True, fastmath=False)
def _fnirt_affine_displacement_values(shape, mapping):
    """Fuse per-voxel affine displacement expansion without broadcast temporaries."""

    nx, ny, nz = shape
    output = np.empty(shape + (3,), dtype=np.float64)
    for x in prange(nx):
        for y in range(ny):
            for z in range(nz):
                for component in range(3):
                    output[x, y, z, component] = (
                        mapping[component, 0] * x
                        + mapping[component, 1] * y
                        + mapping[component, 2] * z
                        + mapping[component, 3]
                    )
    return output


def _fnirt_expansion_inputs(
    coefficients, reference_shape, reference_affine, affine_matrix,
    knot_spacing, warp_resolution_mm, final_subsampling,
):
    """Validate shapes, geometry, and coefficients shared by both expansion paths."""

    target_shape = tuple(int(value) for value in reference_shape)
    if len(target_shape) != 3 or any(value < 2 for value in target_shape):
        raise ValueError("reference_shape must contain three dimensions of size >= 2")
    reference = _validate_affine(reference_affine, "reference_affine")
    affine = _validate_affine(affine_matrix, "affine_matrix")
    voxel_sizes = tuple(
        float(value) for value in np.linalg.norm(reference[:3, :3], axis=0)
    )
    spacing = (
        fsl_fnirt_full_resolution_knot_spacing(
            voxel_sizes,
            warp_resolution_mm=warp_resolution_mm,
            final_subsampling=final_subsampling,
        )
        if knot_spacing is None
        else tuple(int(value) for value in knot_spacing)
    )
    if len(spacing) != 3 or any(value < 1 for value in spacing):
        raise ValueError("knot_spacing must contain three positive integers")
    values = np.asarray(coefficients, dtype=np.float64)
    expected = fsl_coefficient_shape(target_shape, spacing) + (3,)
    if values.shape != expected or not np.all(np.isfinite(values)):
        raise ValueError(f"coefficients must be finite with shape {expected}")

    return values, target_shape, reference, affine, voxel_sizes, spacing


def _expand_fnirt_displacement(
    coefficients, reference_shape, reference_affine, affine_matrix, *,
    knot_spacing=None, warp_resolution_mm=10.0, final_subsampling=2,
):
    """Expand only the dense displacement field via separable 1D passes."""

    values, shape, reference, affine, _, spacing = _fnirt_expansion_inputs(
        coefficients, reference_shape, reference_affine, affine_matrix,
        knot_spacing, warp_resolution_mm, final_subsampling,
    )
    basis = tuple(spline_design_matrix(shape[axis], spacing[axis]) for axis in range(3))
    nonlinear = separable_expand_displacement(values, *basis)
    if np.linalg.det(reference[:3, :3]) > 0:
        nonlinear = np.flip(nonlinear, axis=0).copy()
    return nonlinear + _fnirt_affine_displacement(shape, reference, affine)


def expand_fnirt_coefficients(
    coefficients: np.ndarray,
    reference_shape: tuple[int, int, int],
    reference_affine: np.ndarray,
    affine_matrix: np.ndarray,
    *,
    knot_spacing: tuple[int, int, int] | None = None,
    warp_resolution_mm: float = 10.0,
    final_subsampling: int = 2,
    return_jacobian_matrices: bool = True,
) -> FnirtWarpExpansion:
    """Expand an FSL cubic coefficient warp via separable 1D B-spline passes.

    When ``return_jacobian_matrices=False``, the full 5D nonlinear Jacobian
    tensor is not allocated; ``nonlinear_jacobian`` is set to ``None`` while
    ``nonlinear_jacobian_determinant`` is computed slab-by-slab.
    """

    values, target_shape, reference, affine, voxel_sizes, spacing = _fnirt_expansion_inputs(
        coefficients, reference_shape, reference_affine, affine_matrix,
        knot_spacing, warp_resolution_mm, final_subsampling,
    )
    basis = tuple(
        spline_design_matrix(target_shape[axis], spacing[axis]) for axis in range(3)
    )
    derivatives = tuple(
        spline_design_matrix(target_shape[axis], spacing[axis], derivative=1)
        for axis in range(3)
    )
    flip_x = bool(np.linalg.det(reference[:3, :3]) > 0)
    nonlinear, nonlinear_jacobian, determinant = separable_expand_displacement_and_jacobian(
        values,
        *basis,
        *derivatives,
        voxel_sizes_mm=voxel_sizes,
        flip_x=flip_x,
        return_jacobian_matrices=return_jacobian_matrices,
    )
    affine_displacement = _fnirt_affine_displacement(target_shape, reference, affine)
    return FnirtWarpExpansion(
        nonlinear_displacement=nonlinear,
        affine_displacement=affine_displacement,
        displacement=nonlinear + affine_displacement,
        nonlinear_jacobian=nonlinear_jacobian,
        nonlinear_jacobian_determinant=determinant,
        knot_spacing=spacing,
    )
