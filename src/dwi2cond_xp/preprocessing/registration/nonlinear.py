"""FSL-compatible dense nonlinear tensor resampling and PPD reorientation."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import time

import nibabel as nib
import numpy as np
from numba import njit, prange

from dwi2cond_xp.core.io import NiftiWriter
from dwi2cond_xp.core.runtime import numba_threads
from dwi2cond_xp.core.tensor import _eigh3_jacobi_f64, decompose_tensor6
from dwi2cond_xp.core.transforms import fsl_voxel_to_scaled_mm


@dataclass(frozen=True)
class NonlinearTensorResult:
    """Dense-warp tensor result and explicit numerical validity masks."""

    tensor: np.ndarray
    valid_mask: np.ndarray
    backward_jacobian: np.ndarray | None
    forward_jacobian: np.ndarray | None
    backward_jacobian_determinant: np.ndarray
    fold_mask: np.ndarray
    near_singular_mask: np.ndarray
    low_fa_mask: np.ndarray
    repeated_eigenvalue_mask: np.ndarray
    invalid_tensor_mask: np.ndarray


def _tensor6_to_matrix(tensor: np.ndarray) -> np.ndarray:
    matrix = np.empty(tensor.shape[:-1] + (3, 3), dtype=tensor.dtype)
    matrix[..., 0, 0] = tensor[..., 0]
    matrix[..., 0, 1] = matrix[..., 1, 0] = tensor[..., 1]
    matrix[..., 0, 2] = matrix[..., 2, 0] = tensor[..., 2]
    matrix[..., 1, 1] = tensor[..., 3]
    matrix[..., 1, 2] = matrix[..., 2, 1] = tensor[..., 4]
    matrix[..., 2, 2] = tensor[..., 5]
    return matrix


def _matrix_to_tensor6(matrix: np.ndarray) -> np.ndarray:
    return np.stack(
        (
            matrix[..., 0, 0],
            matrix[..., 0, 1],
            matrix[..., 0, 2],
            matrix[..., 1, 1],
            matrix[..., 1, 2],
            matrix[..., 2, 2],
        ),
        axis=-1,
    )


def fsl_displacement_gradient(displacement: np.ndarray) -> np.ndarray:
    """Differentiate a relative-mm FNIRT field using float64 finite differences.

    Indexed as ``[..., displacement_component, voxel_axis]`` per target voxel.
    """

    values = np.asarray(displacement, dtype=np.float64)
    if values.ndim != 4 or values.shape[-1] != 3:
        raise ValueError("displacement must have shape (x, y, z, 3)")
    if any(size < 2 for size in values.shape[:3]) or not np.all(np.isfinite(values)):
        raise ValueError(
            "displacement must be finite with at least two voxels per axis"
        )
    gradient = np.empty(values.shape[:3] + (3, 3), dtype=np.float64)
    for component in range(3):
        field = values[..., component]
        for axis in range(3):
            destination = gradient[..., component, axis]
            lower = [slice(None)] * 3
            upper = [slice(None)] * 3
            edge0 = [slice(None)] * 3
            edge1 = [slice(None)] * 3
            edge_last = [slice(None)] * 3
            edge_before_last = [slice(None)] * 3
            lower[axis] = slice(0, -2)
            upper[axis] = slice(2, None)
            interior = [slice(None)] * 3
            interior[axis] = slice(1, -1)
            destination[tuple(interior)] = (
                field[tuple(upper)] - field[tuple(lower)]
            ) * 0.5
            edge0[axis] = 0
            edge1[axis] = 1
            destination[tuple(edge0)] = field[tuple(edge1)] - field[tuple(edge0)]
            edge_last[axis] = -1
            edge_before_last[axis] = -2
            destination[tuple(edge_last)] = (
                field[tuple(edge_last)] - field[tuple(edge_before_last)]
            )
    return gradient


def fsl_warp_jacobians(
    displacement: np.ndarray,
    *,
    singular_tolerance: float = 1e-8,
    voxel_axis_directions: np.ndarray | None = None,
    voxel_sizes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return backward/forward Jacobians and fold/singularity masks."""

    if not np.isfinite(singular_tolerance) or singular_tolerance <= 0:
        raise ValueError("singular_tolerance must be positive and finite")
    directions = (
        np.ones(3, dtype=np.float64)
        if voxel_axis_directions is None
        else np.asarray(voxel_axis_directions, dtype=np.float64)
    )
    if directions.shape != (3,) or not np.all(np.isin(directions, (-1.0, 1.0))):
        raise ValueError("voxel_axis_directions must contain three signs")
    dimensions = (
        np.ones(3, dtype=np.float64)
        if voxel_sizes is None
        else np.asarray(voxel_sizes, dtype=np.float64)
    )
    if (
        dimensions.shape != (3,)
        or not np.all(np.isfinite(dimensions))
        or np.any(dimensions <= 0.0)
    ):
        raise ValueError("voxel_sizes must contain three positive finite values")
    gradient = fsl_displacement_gradient(displacement).astype(np.float64)
    return _warp_jacobians_from_gradient(
        gradient, directions, dimensions, singular_tolerance
    )


def _warp_jacobians_from_gradient(
    gradient: np.ndarray,
    directions: np.ndarray,
    dimensions: np.ndarray,
    singular_tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute the Jacobian matrix and validity flags from precomputed float64 gradients."""

    gradient *= (directions / dimensions).reshape((1, 1, 1, 1, 3))
    backward = gradient
    backward[..., 0, 0] += 1.0
    backward[..., 1, 1] += 1.0
    backward[..., 2, 2] += 1.0
    determinant = np.linalg.det(backward)
    fold = determinant <= 0.0
    near_singular = np.abs(determinant) <= singular_tolerance
    forward = np.full(backward.shape, np.nan, dtype=np.float64)
    invertible = ~near_singular & np.isfinite(determinant)
    forward[invertible] = np.linalg.inv(backward[invertible])
    return backward, forward, determinant, fold, near_singular


def _axial_fa(eigenvalues: np.ndarray) -> np.ndarray:
    mean = np.mean(eigenvalues, axis=-1)
    numerator = np.sum((eigenvalues - mean[..., None]) ** 2, axis=-1)
    denominator = np.sum(eigenvalues**2, axis=-1)
    result = np.zeros(mean.shape, dtype=np.float64)
    positive = denominator > 0.0
    result[positive] = np.sqrt(1.5 * numerator[positive] / denominator[positive])
    return result


def _ppd_rotation(
    forward: np.ndarray,
    eigenvectors: np.ndarray,
    *,
    singular_tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Map the two leading eigenvectors using the FSL PPD construction."""

    first = eigenvectors[..., :, 2]
    second = eigenvectors[..., :, 1]
    mapped_first = np.einsum("...ij,...j->...i", forward, first)
    mapped_second = np.einsum("...ij,...j->...i", forward, second)
    first_norm = np.linalg.norm(mapped_first, axis=-1)
    second_norm = np.linalg.norm(mapped_second, axis=-1)
    stable = (
        np.isfinite(first_norm)
        & np.isfinite(second_norm)
        & (first_norm > singular_tolerance)
        & (second_norm > singular_tolerance)
    )
    target_first = np.zeros_like(mapped_first)
    target_second = np.zeros_like(mapped_second)
    target_first[stable] = mapped_first[stable] / first_norm[stable, None]
    target_second[stable] = mapped_second[stable] / second_norm[stable, None]
    projection = (
        target_second
        - np.sum(target_first * target_second, axis=-1)[..., None] * target_first
    )
    projection_norm = np.linalg.norm(projection, axis=-1)
    stable &= np.isfinite(projection_norm) & (projection_norm > singular_tolerance)
    projection[stable] /= projection_norm[stable, None]
    source_third = np.cross(first, second)
    target_third = np.cross(target_first, projection)
    source_frame = np.stack((first, second, source_third), axis=-1)
    target_frame = np.stack((target_first, projection, target_third), axis=-1)
    rotation = np.einsum(
        "...ij,...kj->...ik", target_frame, source_frame, optimize=True
    )
    rotation[~stable] = np.nan
    return rotation, stable


def _fsl_pull_coordinates(
    reference_shape: tuple[int, int, int],
    reference_affine: np.ndarray,
    source_shape: tuple[int, int, int],
    source_affine: np.ndarray,
    displacement: np.ndarray,
    source_voxel_sizes: tuple[float, float, float] | None = None,
    reference_voxel_sizes: tuple[float, float, float] | None = None,
) -> np.ndarray:
    target_sampling = fsl_voxel_to_scaled_mm(
        reference_shape, reference_affine, reference_voxel_sizes
    )
    source_sampling = fsl_voxel_to_scaled_mm(
        source_shape, source_affine, source_voxel_sizes
    )
    grid = np.indices(reference_shape, dtype=np.float64).reshape(3, -1)
    target_mm = target_sampling[:3, :3] @ grid + target_sampling[:3, 3, None]
    source_mm = target_mm + displacement.reshape(-1, 3).T
    return np.linalg.inv(source_sampling[:3, :3]) @ (
        source_mm - source_sampling[:3, 3, None]
    )


_PPD_BATCH_VOXELS = 262144


@njit(cache=True, inline="always", fastmath=False)
def _det3(
    m00: float, m01: float, m02: float,
    m10: float, m11: float, m12: float,
    m20: float, m21: float, m22: float,
) -> float:
    return (
        m00 * (m11 * m22 - m12 * m21)
        - m01 * (m10 * m22 - m12 * m20)
        + m02 * (m10 * m21 - m11 * m20)
    )


@njit(cache=True, inline="always", fastmath=False)
def _inv3_scalars(
    m00: float, m01: float, m02: float,
    m10: float, m11: float, m12: float,
    m20: float, m21: float, m22: float,
    det: float,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    inv_d = 1.0 / det
    return (
        (m11 * m22 - m12 * m21) * inv_d,
        (m02 * m21 - m01 * m22) * inv_d,
        (m01 * m12 - m02 * m11) * inv_d,
        (m12 * m20 - m10 * m22) * inv_d,
        (m00 * m22 - m02 * m20) * inv_d,
        (m02 * m10 - m00 * m12) * inv_d,
        (m10 * m21 - m11 * m20) * inv_d,
        (m01 * m20 - m00 * m21) * inv_d,
        (m00 * m11 - m01 * m10) * inv_d,
    )


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _fused_ppd_slab_kernel(
    start: int,
    stop: int,
    values: np.ndarray,
    source_valid: np.ndarray,
    target_valid: np.ndarray,
    warp: np.ndarray,
    target_sampling: np.ndarray,
    source_sampling: np.ndarray,
    source_inverse: np.ndarray,
    directions: np.ndarray,
    dimensions: np.ndarray,
    singular_tolerance: float,
    repeated_eigenvalue_tolerance: float,
    low_fa_threshold: float,
    literal_mode: bool,
    store_matrices: bool,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int,
]:
    """Single-pass trilinear sampling, FD Jacobian, Jacobi eigh, and PPD rotation."""

    slab_nx = stop - start
    ny = warp.shape[1]
    nz = warp.shape[2]
    nx_full = warp.shape[0]
    snx, sny, snz = values.shape[0], values.shape[1], values.shape[2]

    tensor_out = np.zeros((slab_nx, ny, nz, 6), dtype=np.float32)
    valid_out = np.zeros((slab_nx, ny, nz), dtype=np.bool_)
    determinant = np.empty((slab_nx, ny, nz), dtype=np.float64)
    fold = np.zeros((slab_nx, ny, nz), dtype=np.bool_)
    near_singular = np.zeros((slab_nx, ny, nz), dtype=np.bool_)
    low_fa = np.zeros((slab_nx, ny, nz), dtype=np.bool_)
    repeated = np.zeros((slab_nx, ny, nz), dtype=np.bool_)
    invalid_tensor = np.zeros((slab_nx, ny, nz), dtype=np.bool_)
    mat_shape = (slab_nx, ny, nz, 3, 3) if store_matrices else (1, 1, 1, 3, 3)
    backward_out = np.empty(mat_shape, dtype=np.float64)
    forward_out = np.full(mat_shape, np.nan, dtype=np.float64)

    ts00, ts01, ts02, ts03 = target_sampling[0, 0], target_sampling[0, 1], target_sampling[0, 2], target_sampling[0, 3]
    ts10, ts11, ts12, ts13 = target_sampling[1, 0], target_sampling[1, 1], target_sampling[1, 2], target_sampling[1, 3]
    ts20, ts21, ts22, ts23 = target_sampling[2, 0], target_sampling[2, 1], target_sampling[2, 2], target_sampling[2, 3]
    so0, so1, so2 = source_sampling[0, 3], source_sampling[1, 3], source_sampling[2, 3]
    si00, si01, si02 = source_inverse[0, 0], source_inverse[0, 1], source_inverse[0, 2]
    si10, si11, si12 = source_inverse[1, 0], source_inverse[1, 1], source_inverse[1, 2]
    si20, si21, si22 = source_inverse[2, 0], source_inverse[2, 1], source_inverse[2, 2]
    sc0 = directions[0] / dimensions[0]
    sc1 = directions[1] / dimensions[1]
    sc2 = directions[2] / dimensions[2]
    dir0, dir1, dir2 = directions[0], directions[1], directions[2]

    unsafe_count = 0
    for lx in prange(slab_nx):
        gx = start + lx
        xm = gx - 1 if gx > 0 else 0
        xp = gx + 1 if gx + 1 < nx_full else nx_full - 1
        inv_dx = 0.5 if (0 < gx < nx_full - 1) else 1.0
        for gy in range(ny):
            ym = gy - 1 if gy > 0 else 0
            yp = gy + 1 if gy + 1 < ny else ny - 1
            inv_dy = 0.5 if (0 < gy < ny - 1) else 1.0
            for gz in range(nz):
                zm = gz - 1 if gz > 0 else 0
                zp = gz + 1 if gz + 1 < nz else nz - 1
                inv_dz = 0.5 if (0 < gz < nz - 1) else 1.0

                w0 = float(warp[gx, gy, gz, 0])
                w1 = float(warp[gx, gy, gz, 1])
                w2 = float(warp[gx, gy, gz, 2])
                mx = ts00 * gx + ts01 * gy + ts02 * gz + ts03 + w0 - so0
                my = ts10 * gx + ts11 * gy + ts12 * gz + ts13 + w1 - so1
                mz = ts20 * gx + ts21 * gy + ts22 * gz + ts23 + w2 - so2
                cx = si00 * mx + si01 * my + si02 * mz
                cy = si10 * mx + si11 * my + si12 * mz
                cz = si20 * mx + si21 * my + si22 * mz

                rx = int(np.floor(cx + 0.5)) if cx >= 0.0 else int(np.ceil(cx - 0.5))
                ry = int(np.floor(cy + 0.5)) if cy >= 0.0 else int(np.ceil(cy - 0.5))
                rz = int(np.floor(cz + 0.5)) if cz >= 0.0 else int(np.ceil(cz - 0.5))
                is_active = False
                if (
                    target_valid[gx, gy, gz]
                    and 0 <= rx < snx
                    and 0 <= ry < sny
                    and 0 <= rz < snz
                ):
                    is_active = source_valid[rx, ry, rz]

                # Trilinear interpolation matching SciPy grid-constant (0*NaN/Inf -> NaN).
                s0 = 0.0
                s1 = 0.0
                s2 = 0.0
                s3 = 0.0
                s4 = 0.0
                s5 = 0.0
                if -1.0 < cx < snx and -1.0 < cy < sny and -1.0 < cz < snz:
                    ix0 = int(np.floor(cx))
                    iy0 = int(np.floor(cy))
                    iz0 = int(np.floor(cz))
                    fx = cx - float(ix0)
                    fy = cy - float(iy0)
                    fz = cz - float(iz0)
                    wx0 = 1.0 - fx
                    wy0 = 1.0 - fy
                    wz0 = 1.0 - fz
                    ix1 = ix0 + 1
                    iy1 = iy0 + 1
                    iz1 = iz0 + 1
                    x0_in = 0 <= ix0 < snx
                    x1_in = 0 <= ix1 < snx
                    y0_in = 0 <= iy0 < sny
                    y1_in = 0 <= iy1 < sny
                    z0_in = 0 <= iz0 < snz
                    z1_in = 0 <= iz1 < snz
                    c000_in = x0_in and y0_in and z0_in
                    c001_in = x0_in and y0_in and z1_in
                    c010_in = x0_in and y1_in and z0_in
                    c011_in = x0_in and y1_in and z1_in
                    c100_in = x1_in and y0_in and z0_in
                    c101_in = x1_in and y0_in and z1_in
                    c110_in = x1_in and y1_in and z0_in
                    c111_in = x1_in and y1_in and z1_in
                    w000 = wx0 * wy0 * wz0
                    w001 = wx0 * wy0 * fz
                    w010 = wx0 * fy * wz0
                    w011 = wx0 * fy * fz
                    w100 = fx * wy0 * wz0
                    w101 = fx * wy0 * fz
                    w110 = fx * fy * wz0
                    w111 = fx * fy * fz
                    if c000_in:
                        s0 += float(values[ix0, iy0, iz0, 0]) * w000
                        s1 += float(values[ix0, iy0, iz0, 1]) * w000
                        s2 += float(values[ix0, iy0, iz0, 2]) * w000
                        s3 += float(values[ix0, iy0, iz0, 3]) * w000
                        s4 += float(values[ix0, iy0, iz0, 4]) * w000
                        s5 += float(values[ix0, iy0, iz0, 5]) * w000
                    if c001_in:
                        s0 += float(values[ix0, iy0, iz1, 0]) * w001
                        s1 += float(values[ix0, iy0, iz1, 1]) * w001
                        s2 += float(values[ix0, iy0, iz1, 2]) * w001
                        s3 += float(values[ix0, iy0, iz1, 3]) * w001
                        s4 += float(values[ix0, iy0, iz1, 4]) * w001
                        s5 += float(values[ix0, iy0, iz1, 5]) * w001
                    if c010_in:
                        s0 += float(values[ix0, iy1, iz0, 0]) * w010
                        s1 += float(values[ix0, iy1, iz0, 1]) * w010
                        s2 += float(values[ix0, iy1, iz0, 2]) * w010
                        s3 += float(values[ix0, iy1, iz0, 3]) * w010
                        s4 += float(values[ix0, iy1, iz0, 4]) * w010
                        s5 += float(values[ix0, iy1, iz0, 5]) * w010
                    if c011_in:
                        s0 += float(values[ix0, iy1, iz1, 0]) * w011
                        s1 += float(values[ix0, iy1, iz1, 1]) * w011
                        s2 += float(values[ix0, iy1, iz1, 2]) * w011
                        s3 += float(values[ix0, iy1, iz1, 3]) * w011
                        s4 += float(values[ix0, iy1, iz1, 4]) * w011
                        s5 += float(values[ix0, iy1, iz1, 5]) * w011
                    if c100_in:
                        s0 += float(values[ix1, iy0, iz0, 0]) * w100
                        s1 += float(values[ix1, iy0, iz0, 1]) * w100
                        s2 += float(values[ix1, iy0, iz0, 2]) * w100
                        s3 += float(values[ix1, iy0, iz0, 3]) * w100
                        s4 += float(values[ix1, iy0, iz0, 4]) * w100
                        s5 += float(values[ix1, iy0, iz0, 5]) * w100
                    if c101_in:
                        s0 += float(values[ix1, iy0, iz1, 0]) * w101
                        s1 += float(values[ix1, iy0, iz1, 1]) * w101
                        s2 += float(values[ix1, iy0, iz1, 2]) * w101
                        s3 += float(values[ix1, iy0, iz1, 3]) * w101
                        s4 += float(values[ix1, iy0, iz1, 4]) * w101
                        s5 += float(values[ix1, iy0, iz1, 5]) * w101
                    if c110_in:
                        s0 += float(values[ix1, iy1, iz0, 0]) * w110
                        s1 += float(values[ix1, iy1, iz0, 1]) * w110
                        s2 += float(values[ix1, iy1, iz0, 2]) * w110
                        s3 += float(values[ix1, iy1, iz0, 3]) * w110
                        s4 += float(values[ix1, iy1, iz0, 4]) * w110
                        s5 += float(values[ix1, iy1, iz0, 5]) * w110
                    if c111_in:
                        s0 += float(values[ix1, iy1, iz1, 0]) * w111
                        s1 += float(values[ix1, iy1, iz1, 1]) * w111
                        s2 += float(values[ix1, iy1, iz1, 2]) * w111
                        s3 += float(values[ix1, iy1, iz1, 3]) * w111
                        s4 += float(values[ix1, iy1, iz1, 4]) * w111
                        s5 += float(values[ix1, iy1, iz1, 5]) * w111

                # Finite-difference displacement gradient in float64.
                g00 = (np.float64(warp[xp, gy, gz, 0]) - np.float64(warp[xm, gy, gz, 0])) * inv_dx
                g01 = (np.float64(warp[gx, yp, gz, 0]) - np.float64(warp[gx, ym, gz, 0])) * inv_dy
                g02 = (np.float64(warp[gx, gy, zp, 0]) - np.float64(warp[gx, gy, zm, 0])) * inv_dz
                g10 = (np.float64(warp[xp, gy, gz, 1]) - np.float64(warp[xm, gy, gz, 1])) * inv_dx
                g11 = (np.float64(warp[gx, yp, gz, 1]) - np.float64(warp[gx, ym, gz, 1])) * inv_dy
                g12 = (np.float64(warp[gx, gy, zp, 1]) - np.float64(warp[gx, gy, zm, 1])) * inv_dz
                g20 = (np.float64(warp[xp, gy, gz, 2]) - np.float64(warp[xm, gy, gz, 2])) * inv_dx
                g21 = (np.float64(warp[gx, yp, gz, 2]) - np.float64(warp[gx, ym, gz, 2])) * inv_dy
                g22 = (np.float64(warp[gx, gy, zp, 2]) - np.float64(warp[gx, gy, zm, 2])) * inv_dz

                b00 = 1.0 + g00 * sc0
                b01 = g01 * sc1
                b02 = g02 * sc2
                b10 = g10 * sc0
                b11 = 1.0 + g11 * sc1
                b12 = g12 * sc2
                b20 = g20 * sc0
                b21 = g21 * sc1
                b22 = 1.0 + g22 * sc2
                det = _det3(b00, b01, b02, b10, b11, b12, b20, b21, b22)
                determinant[lx, gy, gz] = det
                is_fold = det <= 0.0
                is_near = abs(det) <= singular_tolerance
                fold[lx, gy, gz] = is_fold
                near_singular[lx, gy, gz] = is_near

                if literal_mode:
                    p00 = 1.0 + g00 * dir0
                    p01 = g01 * dir1
                    p02 = g02 * dir2
                    p10 = g10 * dir0
                    p11 = 1.0 + g11 * dir1
                    p12 = g12 * dir2
                    p20 = g20 * dir0
                    p21 = g21 * dir1
                    p22 = 1.0 + g22 * dir2
                    pdet = _det3(p00, p01, p02, p10, p11, p12, p20, p21, p22)
                    is_pfold = pdet <= 0.0
                    is_pnear = abs(pdet) <= singular_tolerance
                else:
                    p00, p01, p02 = b00, b01, b02
                    p10, p11, p12 = b10, b11, b12
                    p20, p21, p22 = b20, b21, b22
                    pdet = det
                    is_pfold = is_fold
                    is_pnear = is_near

                if store_matrices:
                    backward_out[lx, gy, gz, 0, 0] = p00
                    backward_out[lx, gy, gz, 0, 1] = p01
                    backward_out[lx, gy, gz, 0, 2] = p02
                    backward_out[lx, gy, gz, 1, 0] = p10
                    backward_out[lx, gy, gz, 1, 1] = p11
                    backward_out[lx, gy, gz, 1, 2] = p12
                    backward_out[lx, gy, gz, 2, 0] = p20
                    backward_out[lx, gy, gz, 2, 1] = p21
                    backward_out[lx, gy, gz, 2, 2] = p22
                    if not is_pnear and np.isfinite(pdet):
                        f00, f01, f02, f10, f11, f12, f20, f21, f22 = _inv3_scalars(
                            p00, p01, p02, p10, p11, p12, p20, p21, p22, pdet
                        )
                        forward_out[lx, gy, gz, 0, 0] = f00
                        forward_out[lx, gy, gz, 0, 1] = f01
                        forward_out[lx, gy, gz, 0, 2] = f02
                        forward_out[lx, gy, gz, 1, 0] = f10
                        forward_out[lx, gy, gz, 1, 1] = f11
                        forward_out[lx, gy, gz, 1, 2] = f12
                        forward_out[lx, gy, gz, 2, 0] = f20
                        forward_out[lx, gy, gz, 2, 1] = f21
                        forward_out[lx, gy, gz, 2, 2] = f22

                is_finite = (
                    np.isfinite(s0)
                    and np.isfinite(s1)
                    and np.isfinite(s2)
                    and np.isfinite(s3)
                    and np.isfinite(s4)
                    and np.isfinite(s5)
                )
                if not is_finite:
                    invalid_tensor[lx, gy, gz] = True
                    if is_active:
                        unsafe_count += 1
                    continue

                is_zero = (
                    s0 == 0.0
                    and s1 == 0.0
                    and s2 == 0.0
                    and s3 == 0.0
                    and s4 == 0.0
                    and s5 == 0.0
                )
                bad_jac = (
                    is_fold
                    or is_near
                    or is_pfold
                    or is_pnear
                    or not math.isfinite(det)
                    or not math.isfinite(pdet)
                )
                if is_zero:
                    repeated[lx, gy, gz] = True
                    low_fa[lx, gy, gz] = 0.0 < low_fa_threshold
                    if is_active:
                        if bad_jac:
                            unsafe_count += 1
                        else:
                            valid_out[lx, gy, gz] = True
                    continue

                l0, l1, l2, v00, v10, v20, v01, v11, v21, v02, v12, v22 = (
                    _eigh3_jacobi_f64(s0, s1, s2, s3, s4, s5)
                )
                eig_scale = abs(l0)
                if abs(l1) > eig_scale:
                    eig_scale = abs(l1)
                if abs(l2) > eig_scale:
                    eig_scale = abs(l2)
                if eig_scale < 1.0:
                    eig_scale = 1.0
                gap1 = abs(l2 - l1)
                gap0 = abs(l1 - l0)
                min_gap = gap1 if gap1 < gap0 else gap0
                repeated[lx, gy, gz] = (
                    min_gap <= repeated_eigenvalue_tolerance * eig_scale
                )
                mean_l = (l0 + l1 + l2) / 3.0
                dl0 = l0 - mean_l
                dl1 = l1 - mean_l
                dl2 = l2 - mean_l
                fa_num = dl0 * dl0 + dl1 * dl1 + dl2 * dl2
                fa_den = l0 * l0 + l1 * l1 + l2 * l2
                fa = math.sqrt(1.5 * fa_num / fa_den) if fa_den > 0.0 else 0.0
                low_fa[lx, gy, gz] = fa < low_fa_threshold

                if not is_active:
                    continue
                if bad_jac:
                    unsafe_count += 1
                    continue

                if not store_matrices:
                    if is_pnear or not np.isfinite(pdet):
                        unsafe_count += 1
                        continue
                    f00, f01, f02, f10, f11, f12, f20, f21, f22 = _inv3_scalars(
                        p00, p01, p02, p10, p11, p12, p20, p21, p22, pdet
                    )
                else:
                    f00 = forward_out[lx, gy, gz, 0, 0]
                    f01 = forward_out[lx, gy, gz, 0, 1]
                    f02 = forward_out[lx, gy, gz, 0, 2]
                    f10 = forward_out[lx, gy, gz, 1, 0]
                    f11 = forward_out[lx, gy, gz, 1, 1]
                    f12 = forward_out[lx, gy, gz, 1, 2]
                    f20 = forward_out[lx, gy, gz, 2, 0]
                    f21 = forward_out[lx, gy, gz, 2, 1]
                    f22 = forward_out[lx, gy, gz, 2, 2]

                # Leading eigenvector first = v2, second = v1.
                e10, e11, e12 = v02, v12, v22
                e20, e21, e22 = v01, v11, v21
                m10 = f00 * e10 + f01 * e11 + f02 * e12
                m11 = f10 * e10 + f11 * e11 + f12 * e12
                m12 = f20 * e10 + f21 * e11 + f22 * e12
                m20 = f00 * e20 + f01 * e21 + f02 * e22
                m21 = f10 * e20 + f11 * e21 + f12 * e22
                m22 = f20 * e20 + f21 * e21 + f22 * e22
                n1 = math.sqrt(m10 * m10 + m11 * m11 + m12 * m12)
                n2 = math.sqrt(m20 * m20 + m21 * m21 + m22 * m22)
                if (
                    not np.isfinite(n1)
                    or not np.isfinite(n2)
                    or n1 <= singular_tolerance
                    or n2 <= singular_tolerance
                ):
                    unsafe_count += 1
                    continue
                t10, t11, t12 = m10 / n1, m11 / n1, m12 / n1
                t20, t21, t22 = m20 / n2, m21 / n2, m22 / n2
                dot12 = t10 * t20 + t11 * t21 + t12 * t22
                p20_v = t20 - dot12 * t10
                p21_v = t21 - dot12 * t11
                p22_v = t22 - dot12 * t12
                np_norm = math.sqrt(p20_v * p20_v + p21_v * p21_v + p22_v * p22_v)
                if not np.isfinite(np_norm) or np_norm <= singular_tolerance:
                    unsafe_count += 1
                    continue
                t20, t21, t22 = p20_v / np_norm, p21_v / np_norm, p22_v / np_norm
                # Cross products form right-handed source and target frames.
                e30 = e11 * e22 - e12 * e21
                e31 = e12 * e20 - e10 * e22
                e32 = e10 * e21 - e11 * e20
                t30 = t11 * t22 - t12 * t21
                t31 = t12 * t20 - t10 * t22
                t32 = t10 * t21 - t11 * t20

                r00 = t10 * e10 + t20 * e20 + t30 * e30
                r01 = t10 * e11 + t20 * e21 + t30 * e31
                r02 = t10 * e12 + t20 * e22 + t30 * e32
                r10 = t11 * e10 + t21 * e20 + t31 * e30
                r11 = t11 * e11 + t21 * e21 + t31 * e31
                r12 = t11 * e12 + t21 * e22 + t31 * e32
                r20 = t12 * e10 + t22 * e20 + t32 * e30
                r21 = t12 * e11 + t22 * e21 + t32 * e31
                r22 = t12 * e12 + t22 * e22 + t32 * e32

                # Symmetric product M = R D, then upper triangle of M R^T.
                u00 = r00 * s0 + r01 * s1 + r02 * s2
                u01 = r00 * s1 + r01 * s3 + r02 * s4
                u02 = r00 * s2 + r01 * s4 + r02 * s5
                u10 = r10 * s0 + r11 * s1 + r12 * s2
                u11 = r10 * s1 + r11 * s3 + r12 * s4
                u12 = r10 * s2 + r11 * s4 + r12 * s5
                u20 = r20 * s0 + r21 * s1 + r22 * s2
                u21 = r20 * s1 + r21 * s3 + r22 * s4
                u22 = r20 * s2 + r21 * s4 + r22 * s5

                tensor_out[lx, gy, gz, 0] = np.float32(u00 * r00 + u01 * r01 + u02 * r02)
                tensor_out[lx, gy, gz, 1] = np.float32(u00 * r10 + u01 * r11 + u02 * r12)
                tensor_out[lx, gy, gz, 2] = np.float32(u00 * r20 + u01 * r21 + u02 * r22)
                tensor_out[lx, gy, gz, 3] = np.float32(u10 * r10 + u11 * r11 + u12 * r12)
                tensor_out[lx, gy, gz, 4] = np.float32(u10 * r20 + u11 * r21 + u12 * r22)
                tensor_out[lx, gy, gz, 5] = np.float32(u20 * r20 + u21 * r21 + u22 * r22)
                valid_out[lx, gy, gz] = True

    return (
        tensor_out,
        valid_out,
        backward_out,
        forward_out,
        determinant,
        fold,
        near_singular,
        low_fa,
        repeated,
        invalid_tensor,
        unsafe_count,
    )


def _resample_tensor_ppd_slab(
    start: int,
    stop: int,
    values: np.ndarray,
    source_valid: np.ndarray,
    target_valid: np.ndarray,
    warp: np.ndarray,
    target_sampling: np.ndarray,
    source_sampling: np.ndarray,
    source_sampling_inverse: np.ndarray,
    voxel_axis_directions: np.ndarray,
    voxel_sizes: np.ndarray,
    singular_tolerance: float,
    repeated_eigenvalue_tolerance: float,
    low_fa_threshold: float,
    compatibility_mode: str,
    jacobian_mode: str,
    *,
    return_jacobian_matrices: bool = True,
) -> NonlinearTensorResult:
    """Compute one x-slab via fused sampling, Jacobian, Jacobi eigh, and PPD."""

    (
        tensor_out,
        valid,
        backward_full,
        forward_full,
        determinant,
        fold,
        near_singular,
        low_fa,
        repeated,
        invalid_tensor,
        unsafe_count,
    ) = _fused_ppd_slab_kernel(
        start,
        stop,
        values,
        source_valid,
        target_valid,
        warp,
        target_sampling,
        source_sampling,
        source_sampling_inverse,
        voxel_axis_directions,
        voxel_sizes,
        singular_tolerance,
        repeated_eigenvalue_tolerance,
        low_fa_threshold,
        jacobian_mode == "simnibs46-literal",
        return_jacobian_matrices,
    )
    if compatibility_mode == "strict-fsl" and unsafe_count > 0:
        raise ValueError(
            "strict-fsl nonlinear PPD encountered an invalid tensor or Jacobian; "
            "use robust mode only when explicit zero-filling is intended"
        )
    return NonlinearTensorResult(
        tensor=tensor_out,
        valid_mask=valid,
        backward_jacobian=backward_full if return_jacobian_matrices else None,
        forward_jacobian=forward_full if return_jacobian_matrices else None,
        backward_jacobian_determinant=determinant,
        fold_mask=fold,
        near_singular_mask=near_singular,
        low_fa_mask=low_fa,
        repeated_eigenvalue_mask=repeated,
        invalid_tensor_mask=invalid_tensor,
    )


def resample_tensor_ppd_fsl(
    tensor: np.ndarray,
    source_affine: np.ndarray,
    reference_shape: tuple[int, int, int],
    reference_affine: np.ndarray,
    displacement: np.ndarray,
    *,
    source_mask: np.ndarray | None = None,
    reference_mask: np.ndarray | None = None,
    singular_tolerance: float = 1e-8,
    repeated_eigenvalue_tolerance: float = 1e-8,
    low_fa_threshold: float = 0.05,
    compatibility_mode: str = "strict-fsl",
    jacobian_mode: str = "physical",
    source_voxel_sizes: tuple[float, float, float] | None = None,
    reference_voxel_sizes: tuple[float, float, float] | None = None,
    workers: int = 1,
    ppd_device: str = "cpu",
    return_jacobian_matrices: bool = True,
) -> NonlinearTensorResult:
    """Resample a 6-component tensor and apply PPD reorientation.

    When ``return_jacobian_matrices=False``, the full 5D backward and forward
    Jacobian arrays are omitted (set to ``None``) to save multi-GiB RAM and
    GPU D2H bandwidth.
    """

    values = np.asarray(tensor, dtype=np.float32)
    target_shape = tuple(int(value) for value in reference_shape)
    warp = np.asarray(displacement)
    if warp.dtype not in (np.float32, np.float64):
        warp = warp.astype(np.float64)
    if values.ndim != 4 or values.shape[-1] != 6:
        raise ValueError("tensor must have shape (x, y, z, 6)")
    if len(target_shape) != 3 or any(size <= 0 for size in target_shape):
        raise ValueError("reference_shape must contain three positive dimensions")
    if warp.shape != target_shape + (3,) or not np.all(np.isfinite(warp)):
        raise ValueError("displacement must be finite and match the reference grid")
    if not np.all(np.isfinite(source_affine)) or np.shape(source_affine) != (4, 4):
        raise ValueError("source_affine must be a finite 4x4 matrix")
    if not np.all(np.isfinite(reference_affine)) or np.shape(reference_affine) != (
        4,
        4,
    ):
        raise ValueError("reference_affine must be a finite 4x4 matrix")
    if repeated_eigenvalue_tolerance <= 0 or low_fa_threshold < 0:
        raise ValueError(
            "eigenvalue tolerance must be positive and FA threshold nonnegative"
        )
    if compatibility_mode not in ("strict-fsl", "robust"):
        raise ValueError("compatibility_mode must be strict-fsl or robust")
    if jacobian_mode not in ("physical", "simnibs46-literal"):
        raise ValueError("jacobian_mode must be 'physical' or 'simnibs46-literal'")
    if not np.isfinite(singular_tolerance) or singular_tolerance <= 0:
        raise ValueError("singular_tolerance must be positive and finite")
    if ppd_device not in ("cpu", "cuda"):
        raise ValueError("ppd_device must be cpu or cuda")
    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")

    if source_mask is None:
        source_valid = np.any(values[..., :3] != 0.0, axis=-1)
    else:
        source_valid = np.asarray(source_mask) != 0
        if source_valid.shape != values.shape[:3]:
            raise ValueError("source_mask must match the tensor grid")
    target_valid = np.ones(target_shape, dtype=bool)
    if reference_mask is not None:
        target_valid = np.asarray(reference_mask) != 0
        if target_valid.shape != target_shape:
            raise ValueError("reference_mask must match the reference grid")

    if any(size < 2 for size in target_shape):
        raise ValueError(
            "displacement must be finite with at least two voxels per axis"
        )
    reference_sampling = fsl_voxel_to_scaled_mm(
        target_shape, reference_affine, reference_voxel_sizes
    )
    source_sampling = fsl_voxel_to_scaled_mm(
        values.shape[:3], source_affine, source_voxel_sizes
    )
    source_sampling_inverse = np.linalg.inv(source_sampling[:3, :3])
    voxel_axis_directions = np.sign(np.diag(reference_sampling)[:3])
    voxel_sizes = np.abs(np.diag(reference_sampling)[:3])
    result = NonlinearTensorResult(
        tensor=np.empty(target_shape + (6,), dtype=np.float32),
        valid_mask=np.empty(target_shape, dtype=bool),
        backward_jacobian=(
            np.empty(target_shape + (3, 3), dtype=np.float64)
            if return_jacobian_matrices
            else None
        ),
        forward_jacobian=(
            np.empty(target_shape + (3, 3), dtype=np.float64)
            if return_jacobian_matrices
            else None
        ),
        backward_jacobian_determinant=np.empty(target_shape, dtype=np.float64),
        fold_mask=np.empty(target_shape, dtype=bool),
        near_singular_mask=np.empty(target_shape, dtype=bool),
        low_fa_mask=np.empty(target_shape, dtype=bool),
        repeated_eigenvalue_mask=np.empty(target_shape, dtype=bool),
        invalid_tensor_mask=np.empty(target_shape, dtype=bool),
    )
    slab_width = max(1, _PPD_BATCH_VOXELS // (target_shape[1] * target_shape[2]))
    slabs = iter(
        (start, min(start + slab_width, target_shape[0]))
        for start in range(0, target_shape[0], slab_width)
    )

    def compute_slab(start: int, stop: int) -> NonlinearTensorResult:
        return _resample_tensor_ppd_slab(
            start,
            stop,
            values,
            source_valid,
            target_valid,
            warp,
            reference_sampling,
            source_sampling,
            source_sampling_inverse,
            voxel_axis_directions,
            voxel_sizes,
            singular_tolerance,
            repeated_eigenvalue_tolerance,
            low_fa_threshold,
            compatibility_mode,
            jacobian_mode,
            return_jacobian_matrices=return_jacobian_matrices,
        )

    def store_slab(start: int, stop: int, slab: NonlinearTensorResult) -> None:
        for name in NonlinearTensorResult.__dataclass_fields__:
            destination = getattr(result, name)
            if destination is not None:
                destination[start:stop] = getattr(slab, name)

    if ppd_device == "cuda":
        try:
            from .backends.cuda.ppd import CudaPpdWorkspace
        except ImportError as error:
            raise RuntimeError("CUDA PPD requires CuPy; no CPU fallback") from error
        workspace = CudaPpdWorkspace(
            values, source_affine, target_shape, reference_affine,
            source_mask=source_valid,
            source_voxel_sizes=source_voxel_sizes,
            reference_voxel_sizes=reference_voxel_sizes,
        )
        for start, stop in slabs:
            slab, _ = workspace.slab(
                warp, start, stop, reference_mask=target_valid,
                compatibility_mode=compatibility_mode, jacobian_mode=jacobian_mode,
                singular_tolerance=singular_tolerance,
                repeated_eigenvalue_tolerance=repeated_eigenvalue_tolerance,
                low_fa_threshold=low_fa_threshold,
                return_jacobian_matrices=return_jacobian_matrices,
            )
            store_slab(start, stop, slab)
        return result

    with numba_threads(workers):
        for start, stop in slabs:
            store_slab(start, stop, compute_slab(start, stop))
    return result


def register_tensor_nonlinear_nifti(
    tensor_file: str | Path,
    reference_file: str | Path,
    displacement_file: str | Path,
    output_file: str | Path,
    *,
    source_mask_file: str | Path | None = None,
    reference_mask_file: str | Path | None = None,
    output_mask_file: str | Path | None = None,
    warp_kind: str = "displacement",
    affine_matrix_file: str | Path | None = None,
    knot_spacing: tuple[int, int, int] | None = None,
    warp_resolution_mm: float = 10.0,
    final_subsampling: int = 2,
    workers: int = 8,
    derivative_base: str | None = None,
    compatibility_mode: str = "strict-fsl",
    jacobian_mode: str = "physical",
    ppd_device: str = "cpu",
    _preexpanded_displacement: np.ndarray | None = None,
    _preexpanded_jacobian: np.ndarray | None = None,
) -> dict[str, object]:
    """Apply dense or coefficient FNIRT displacement and write PPD tensor outputs."""

    if ppd_device not in ("cpu", "cuda"):
        raise ValueError("ppd_device must be cpu or cuda")
    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if jacobian_mode not in ("physical", "simnibs46-literal"):
        raise ValueError("jacobian_mode must be 'physical' or 'simnibs46-literal'")
    started = time.perf_counter()
    tensor_image = nib.load(str(tensor_file))
    reference_image = nib.load(str(reference_file))
    if tensor_image.shape[-1:] != (6,):
        raise ValueError("The input tensor must be a 4D six-component NIfTI")
    if len(reference_image.shape) != 3:
        raise ValueError("The reference image must be three-dimensional")
    tensor = np.asarray(tensor_image.dataobj, dtype=np.float32)
    if _preexpanded_displacement is not None:
        displacement = np.asarray(_preexpanded_displacement, dtype=np.float32)
        analytic_jacobian = _preexpanded_jacobian
        jacobian_contract = (
            "finite-difference complete displacement"
            if analytic_jacobian is None or jacobian_mode == "physical"
            else "FNIRT analytic nonlinear spline Jacobian"
        )
    elif warp_kind == "displacement":
        warp_image = nib.load(str(displacement_file))
        if affine_matrix_file is not None:
            raise ValueError(
                "affine_matrix_file is only valid for an FNIRT coefficient warp"
            )
        if warp_image.shape != reference_image.shape + (3,) or not np.allclose(
            warp_image.affine, reference_image.affine, rtol=0.0, atol=1e-5
        ):
            raise ValueError("The displacement field must match the reference grid")
        displacement = np.asarray(warp_image.dataobj, dtype=np.float32)
        analytic_jacobian = None
        jacobian_contract = "finite-difference complete displacement"
    elif warp_kind == "coefficients":
        warp_image = nib.load(str(displacement_file))
        if affine_matrix_file is None:
            raise ValueError(
                "affine_matrix_file is required for an FNIRT coefficient warp"
            )
        from .fnirt import expand_fnirt_coefficients, _expand_fnirt_displacement
        from dwi2cond_xp.core.runtime import numba_threads

        _require_fnirt_header_geometry(reference_image)
        coefficients = np.asarray(warp_image.dataobj, dtype=np.float32)
        header_intent = int(warp_image.header["intent_code"])
        effective_knot_spacing = knot_spacing
        if effective_knot_spacing is None and header_intent == 2007:
            raw_ksp = np.asarray(warp_image.header["pixdim"][1:4], dtype=np.float64)
            if np.all(np.isfinite(raw_ksp)) and np.all(raw_ksp >= 1.0):
                rounded_ksp = tuple(int(round(value)) for value in raw_ksp)
                if np.allclose(raw_ksp, rounded_ksp, rtol=0.0, atol=1e-4):
                    effective_knot_spacing = rounded_ksp
        if header_intent == 2007:
            header_vxs = np.asarray(
                [
                    float(warp_image.header["intent_p1"]),
                    float(warp_image.header["intent_p2"]),
                    float(warp_image.header["intent_p3"]),
                ],
                dtype=np.float64,
            )
            reference_vxs = np.linalg.norm(reference_image.affine[:3, :3], axis=0)
            if np.all(header_vxs > 0.0) and not np.allclose(
                header_vxs, reference_vxs, rtol=1e-3, atol=1e-4
            ):
                raise ValueError(
                    "FNIRT coefficient header voxel sizes do not match the reference image"
                )
        try:
            affine_matrix = np.loadtxt(affine_matrix_file, dtype=np.float64)
        except (OSError, ValueError) as error:
            raise ValueError("The FNIRT affine matrix could not be read") from error
        with numba_threads(workers):
            if jacobian_mode == "physical":
                expansion = _expand_fnirt_displacement(
                    coefficients,
                    reference_image.shape,
                    reference_image.affine,
                    affine_matrix,
                    knot_spacing=effective_knot_spacing,
                    warp_resolution_mm=warp_resolution_mm,
                    final_subsampling=final_subsampling,
                )
                displacement = expansion.astype(np.float32)
                analytic_jacobian = None
            else:
                expansion = expand_fnirt_coefficients(
                    coefficients,
                    reference_image.shape,
                    reference_image.affine,
                    affine_matrix,
                    knot_spacing=effective_knot_spacing,
                    warp_resolution_mm=warp_resolution_mm,
                    final_subsampling=final_subsampling,
                    return_jacobian_matrices=False,
                )
                displacement = expansion.displacement.astype(np.float32)
                analytic_jacobian = expansion.nonlinear_jacobian_determinant
        del expansion
        jacobian_contract = "FNIRT analytic nonlinear spline Jacobian"
    else:
        raise ValueError("warp_kind must be 'displacement' or 'coefficients'")
    source_mask = None
    if source_mask_file is not None:
        source_mask_image = nib.load(str(source_mask_file))
        if source_mask_image.shape != tensor_image.shape[:3] or not np.allclose(
            source_mask_image.affine, tensor_image.affine, rtol=0.0, atol=1e-5
        ):
            raise ValueError("The source mask must match the tensor grid")
        source_mask = np.asarray(source_mask_image.dataobj) != 0
    reference_mask = None
    if reference_mask_file is not None:
        reference_mask_image = nib.load(str(reference_mask_file))
        if reference_mask_image.shape != reference_image.shape or not np.allclose(
            reference_mask_image.affine,
            reference_image.affine,
            rtol=0.0,
            atol=1e-5,
        ):
            raise ValueError("The reference mask must match the reference grid")
        reference_mask = np.asarray(reference_mask_image.dataobj) != 0
    output_mask = None
    if output_mask_file is not None:
        output_mask_image = nib.load(str(output_mask_file))
        if output_mask_image.shape != reference_image.shape or not np.allclose(
            output_mask_image.affine,
            reference_image.affine,
            rtol=0.0,
            atol=1e-5,
        ):
            raise ValueError("The output mask must match the reference grid")
        output_mask = np.asarray(output_mask_image.dataobj) > 0
    loaded_at = time.perf_counter()
    result = resample_tensor_ppd_fsl(
        tensor,
        tensor_image.affine,
        reference_image.shape,
        reference_image.affine,
        displacement,
        source_mask=source_mask,
        reference_mask=reference_mask,
        compatibility_mode=compatibility_mode,
        jacobian_mode=jacobian_mode,
        source_voxel_sizes=tensor_image.header.get_zooms()[:3],
        reference_voxel_sizes=reference_image.header.get_zooms()[:3],
        workers=workers,
        ppd_device=ppd_device,
        return_jacobian_matrices=False,
    )
    # PPD sampling and finite differences finished; source tensor and full displacement are unneeded.
    del tensor, displacement
    output_jacobian = (
        result.backward_jacobian_determinant
        if analytic_jacobian is None or jacobian_mode == "physical"
        else analytic_jacobian
    )
    if jacobian_mode == "physical":
        jacobian_contract = "finite-difference complete displacement"
    warped_at = time.perf_counter()
    output_tensor = result.tensor
    output_valid_mask = result.valid_mask
    if output_mask is not None:
        # Mask the fresh PPD result in place to avoid allocating another full tensor copy.
        output_tensor[~output_mask] = 0.0
        output_valid_mask = result.valid_mask & output_mask
    derived = decompose_tensor6(
        output_tensor,
        output_valid_mask,
        requested=("FA", "V1"),
        workers=workers,
    )
    decomposed_at = time.perf_counter()

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    name = output_path.name
    base = (
        derivative_base
        if derivative_base is not None
        else (name[:-7] if name.endswith(".nii.gz") else output_path.stem)
    )
    if not base or Path(base).name != base:
        raise ValueError("derivative_base must be a non-empty file-name stem")
    paths = {
        "tensor": output_path,
        "valid_mask": output_path.with_name(f"{base}_valid_mask.nii.gz"),
        "jacobian": output_path.with_name(f"{base}_jacobian.nii.gz"),
        "fa": output_path.with_name(f"{base}_FA.nii.gz"),
        "v1": output_path.with_name(f"{base}_V1.nii.gz"),
    }

    def save_like(values: np.ndarray, path: Path, dtype: np.dtype) -> None:
        header = reference_image.header.copy()
        header.set_data_dtype(dtype)
        image = nib.Nifti1Image(
            np.asarray(values, dtype=dtype), reference_image.affine, header
        )
        image.set_qform(
            reference_image.get_qform(), int(reference_image.header["qform_code"])
        )
        image.set_sform(
            reference_image.get_sform(), int(reference_image.header["sform_code"])
        )
        writer.save(image, path)

    output_values = (
        (output_tensor, paths["tensor"], np.dtype(np.float32)),
        (output_valid_mask, paths["valid_mask"], np.dtype(np.uint8)),
        (
            output_jacobian,
            paths["jacobian"],
            np.dtype(np.float32),
        ),
        (derived["FA"], paths["fa"], np.dtype(np.float32)),
        (derived["V1"], paths["v1"], np.dtype(np.float32)),
    )
    with NiftiWriter(workers) as writer, ThreadPoolExecutor(
        max_workers=min(workers, len(output_values))
    ) as executor:
        futures = [
            executor.submit(save_like, values, path, dtype)
            for values, path, dtype in output_values
        ]
        for future in futures:
            future.result()
    saved_at = time.perf_counter()
    finite_determinant = output_jacobian[np.isfinite(output_jacobian)]
    qa: dict[str, object] = {
        "status": "completed",
        "mode": "nonlinear",
        "warp_kind": warp_kind,
        "warp_contract": "reference-to-source relative-mm FSL displacement",
        "jacobian_contract": jacobian_contract,
        "tensor_component_order": ["Dxx", "Dxy", "Dxz", "Dyy", "Dyz", "Dzz"],
        "reorientation": "FSL vecreg preservation-of-principal-direction",
        "compatibility_mode": compatibility_mode,
        "jacobian_mode": jacobian_mode,
        "ppd_device": ppd_device,
        "output_mask_contract": (
            "none"
            if output_mask is None
            else "SimNIBS dwi2cond post-vecreg T1 brain mask"
        ),
        "workers": int(workers),
        "input_shape": list(tensor_image.shape),
        "output_shape": list(output_tensor.shape),
        "valid_voxels": int(np.count_nonzero(output_valid_mask)),
        "fold_voxels": int(np.count_nonzero(result.fold_mask)),
        "near_singular_voxels": int(np.count_nonzero(result.near_singular_mask)),
        "low_fa_voxels": int(np.count_nonzero(result.low_fa_mask & output_valid_mask)),
        "repeated_eigenvalue_voxels": int(
            np.count_nonzero(result.repeated_eigenvalue_mask & output_valid_mask)
        ),
        "invalid_tensor_voxels": int(np.count_nonzero(result.invalid_tensor_mask)),
        "jacobian_determinant_min": (
            None if finite_determinant.size == 0 else float(finite_determinant.min())
        ),
        "jacobian_determinant_max": (
            None if finite_determinant.size == 0 else float(finite_determinant.max())
        ),
        "outputs": {key: str(path) for key, path in paths.items()},
        "stage_seconds": {
            "load": loaded_at - started,
            "warp_resample_ppd": warped_at - loaded_at,
            "tensor_decomposition": decomposed_at - warped_at,
            "parallel_output_write": saved_at - decomposed_at,
        },
        "wall_seconds": saved_at - started,
        "fallback": "none",
    }
    qa_path = output_path.with_name(f"{base}_nonlinear_qa.json")
    temporary = qa_path.with_suffix(qa_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(qa, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(qa_path)
    return qa


def _require_fnirt_header_geometry(image: nib.Nifti1Image) -> None:
    """Reject mismatched pixdim/sform spacing in the array-only FNIRT entry point."""

    if not np.allclose(
        image.header.get_zooms()[:3],
        nib.affines.voxel_sizes(image.affine),
        rtol=1e-5,
        atol=1e-6,
    ):
        raise ValueError(
            "FNIRT coefficient/estimation paths require header pixdim to match "
            "the active affine voxel sizes; use an explicitly resampled grid"
        )


def register_tensor_fnirt_nifti(
    fa_file: str | Path,
    tensor_file: str | Path,
    reference_file: str | Path,
    affine_matrix_file: str | Path,
    output_directory: str | Path,
    *,
    brain_mask_file: str | Path | None = None,
    workers: int = 8,
    compatibility_mode: str = "strict-fsl",
    jacobian_mode: str = "physical",
    progress: Callable[[int, str, int, int, float | None], None] | None = None,
    hessian_device: str = "cpu",
    ppd_device: str = "cpu",
) -> dict[str, object]:
    """Estimate FNIRT displacement and transform the tensor using the requested Jacobian mode."""

    if ppd_device not in ("cpu", "cuda"):
        raise ValueError("ppd_device must be cpu or cuda")
    if not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if jacobian_mode not in ("physical", "simnibs46-literal"):
        raise ValueError("jacobian_mode must be 'physical' or 'simnibs46-literal'")
    if hessian_device not in ("cpu", "cuda"):
        raise ValueError("hessian_device must be cpu or cuda")
    from .fnirt import (
        SIMNIBS46_FNIRT_LEVELS,
        FnirtLevelImages,
        run_simnibs46_fnirt,
        warp_fnirt_moving,
    )

    started = time.perf_counter()
    fa_image = nib.load(str(fa_file))
    tensor_image = nib.load(str(tensor_file))
    reference_image = nib.load(str(reference_file))
    for image in (fa_image, tensor_image, reference_image):
        _require_fnirt_header_geometry(image)
    if len(fa_image.shape) != 3 or len(reference_image.shape) != 3:
        raise ValueError("FA and reference images must be three-dimensional")
    if tensor_image.shape != fa_image.shape + (6,) or not np.allclose(
        tensor_image.affine, fa_image.affine, rtol=0.0, atol=1e-5
    ):
        raise ValueError("The tensor and FA images must share one source grid")
    try:
        affine_matrix = np.loadtxt(affine_matrix_file, dtype=np.float64)
    except (OSError, ValueError) as error:
        raise ValueError("The FNIRT affine matrix could not be read") from error
    if affine_matrix.shape != (4, 4) or not np.all(np.isfinite(affine_matrix)):
        raise ValueError("The FNIRT affine matrix must be finite and 4x4")
    if brain_mask_file is None:
        raise ValueError(
            "brain_mask_file is required by the SimNIBS 4.6 FNIRT tensor branch"
        )
    brain_mask_image = nib.load(str(brain_mask_file))
    if len(brain_mask_image.shape) != 3:
        raise ValueError("The FNIRT brain mask must be three-dimensional")
    if brain_mask_image.shape != reference_image.shape or not np.allclose(
        brain_mask_image.affine,
        reference_image.affine,
        rtol=0.0,
        atol=1.0e-6,
    ):
        raise ValueError("The FNIRT brain mask must share the reference grid")
    brain_mask_values = np.asarray(brain_mask_image.dataobj)
    if not np.all(np.isfinite(brain_mask_values)) or not np.any(
        brain_mask_values != 0
    ):
        raise ValueError("The FNIRT brain mask must contain finite nonzero support")
    reference = np.asarray(reference_image.dataobj, dtype=np.float32)
    fa = np.asarray(fa_image.dataobj, dtype=np.float32)
    reference_voxel_sizes = tuple(
        float(value) for value in np.linalg.norm(reference_image.affine[:3, :3], axis=0)
    )
    result = run_simnibs46_fnirt(
        reference,
        fa,
        reference_image.affine,
        fa_image.affine,
        affine_matrix,
        workers=workers,
        progress=progress,
        hessian_device=hessian_device,
        return_jacobian_matrices=False,
        expand_bias_field=False,
    )
    estimated_at = time.perf_counter()
    if progress is not None:
        progress(4, "finalize_write", 0, 3, None)

    final_output = Path(output_directory)
    final_output.mkdir(parents=True, exist_ok=True)
    output = final_output / f".fnirt-attempt-{os.getpid()}"
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    coefficient_path = output / "FA2T1_warp.nii.gz"
    field_path = output / "FA2T1_field.nii.gz"
    jacobian_path = output / "FA2T1_jacobian.nii.gz"
    registered_fa_path = output / "DTI_FA_nonlin.nii.gz"
    tensor_path = output / "DTI_coregT1_tensor.nii.gz"

    coefficient_header = nib.Nifti1Header()
    coefficient_header.set_data_dtype(np.float32)
    coefficient_header.set_data_shape(result.coefficients.shape)
    coefficient_header.set_intent(2007, allow_unknown=True)
    coefficient_header["intent_p1"] = reference_voxel_sizes[0]
    coefficient_header["intent_p2"] = reference_voxel_sizes[1]
    coefficient_header["intent_p3"] = reference_voxel_sizes[2]
    coefficient_header["pixdim"][1:4] = result.expansion.knot_spacing
    coefficient_header["qform_code"] = 1
    coefficient_header["quatern_b"] = 0.0
    coefficient_header["quatern_c"] = 0.0
    coefficient_header["quatern_d"] = 0.0
    coefficient_header["qoffset_x"] = reference.shape[0]
    coefficient_header["qoffset_y"] = reference.shape[1]
    coefficient_header["qoffset_z"] = reference.shape[2]
    coefficient_header["sform_code"] = 1
    coefficient_header["srow_x"] = affine_matrix[0]
    coefficient_header["srow_y"] = affine_matrix[1]
    coefficient_header["srow_z"] = affine_matrix[2]
    coefficient_image = nib.Nifti1Image(
        result.coefficients.astype(np.float32),
        None,
        coefficient_header,
    )
    nib.save(coefficient_image, str(coefficient_path))

    def save_reference(values: np.ndarray, path: Path) -> None:
        header = reference_image.header.copy()
        header.set_data_dtype(np.float32)
        image = nib.Nifti1Image(
            np.asarray(values, dtype=np.float32),
            reference_image.affine,
            header,
        )
        image.set_qform(
            reference_image.get_qform(), int(reference_image.header["qform_code"])
        )
        image.set_sform(
            reference_image.get_sform(), int(reference_image.header["sform_code"])
        )
        writer.save(image, path)

    full_level = FnirtLevelImages(
        reference=reference,
        moving=fa,
        reference_mask=reference != 0.0,
        moving_mask=fa != 0.0,
        reference_voxel_sizes_mm=reference_voxel_sizes,
    )
    registered_fa = (
        fa.copy()
        if not result.levels
        else warp_fnirt_moving(
            full_level,
            reference_image.affine,
            fa_image.affine,
            affine_matrix,
            result.expansion.nonlinear_displacement,
            calculate_derivatives=False,
        ).values
    )
    with NiftiWriter(workers) as writer, ThreadPoolExecutor(
        max_workers=min(workers, 3)
    ) as executor:
        futures = (
            executor.submit(save_reference, result.expansion.displacement, field_path),
            executor.submit(
                save_reference,
                result.expansion.nonlinear_jacobian_determinant,
                jacobian_path,
            ),
            executor.submit(save_reference, registered_fa, registered_fa_path),
        )
        for future in futures:
            future.result()
    written_at = time.perf_counter()
    # Reuse in-memory displacement instead of reloading gzip coefficients and re-expanding.
    levels = result.levels
    jacobian_ranges = result.jacobian_ranges
    displacement_knot_spacing = result.expansion.knot_spacing
    preexpanded_displacement = result.expansion.displacement.astype(np.float32)
    preexpanded_jacobian = (
        result.expansion.nonlinear_jacobian_determinant
        if jacobian_mode == "simnibs46-literal"
        else None
    )
    del result, full_level, registered_fa, futures, coefficient_image
    if progress is not None:
        progress(4, "finalize_tensor", 1, 3, None)

    tensor_qa = register_tensor_nonlinear_nifti(
        tensor_file,
        reference_file,
        coefficient_path,
        tensor_path,
        warp_kind="coefficients",
        affine_matrix_file=affine_matrix_file,
        knot_spacing=displacement_knot_spacing,
        output_mask_file=brain_mask_file,
        workers=workers,
        compatibility_mode=compatibility_mode,
        jacobian_mode=jacobian_mode,
        derivative_base="DTI_coregT1",
        ppd_device=ppd_device,
        _preexpanded_displacement=preexpanded_displacement,
        _preexpanded_jacobian=preexpanded_jacobian,
    )
    completed_at = time.perf_counter()
    if progress is not None:
        progress(4, "finalize_qa", 2, 3, None)
    level_records = (
        []
        if not levels
        else [
            {
                "level": index,
                "subsampling": specification.subsampling,
                "iterations": level_result.successful_iterations,
                "attempts": len(level_result.trace),
                "cost": level_result.cost,
                "status": level_result.status,
                "jacobian_min": jacobian_ranges[index - 1][0],
                "jacobian_max": jacobian_ranges[index - 1][1],
            }
            for index, (specification, level_result) in enumerate(
                zip(SIMNIBS46_FNIRT_LEVELS, levels, strict=True),
                start=1,
            )
        ]
    )
    qa: dict[str, object] = {
        "status": "completed",
        "mode": "nonlinear",
        "algorithm": "SimNIBS 4.6 fixed FNIRT plus FSL vecreg PPD",
        "fallback": "none",
        "compatibility_mode": compatibility_mode,
        "jacobian_mode": jacobian_mode,
        "ppd_device": ppd_device,
        "workers": int(workers),
        "hessian_device": hessian_device,
        "identity_fast_path": not levels,
        "displacement_knot_spacing": list(displacement_knot_spacing),
        "levels": level_records,
        "outputs": {
            "coefficients": str(coefficient_path),
            "displacement": str(field_path),
            "fnirt_jacobian": str(jacobian_path),
            "registered_fa": str(registered_fa_path),
            "tensor": tensor_qa["outputs"]["tensor"],
            "tensor_valid_mask": tensor_qa["outputs"]["valid_mask"],
            "tensor_jacobian": tensor_qa["outputs"]["jacobian"],
            "tensor_fa": tensor_qa["outputs"]["fa"],
            "tensor_v1": tensor_qa["outputs"]["v1"],
        },
        "tensor_qa": tensor_qa,
        "stage_seconds": {
            "fnirt_estimation": estimated_at - started,
            "fnirt_output_write": written_at - estimated_at,
            "tensor_resample_ppd": completed_at - written_at,
        },
        "wall_seconds": completed_at - started,
    }
    def final_path(value: object) -> object:
        if isinstance(value, dict):
            return {key: final_path(item) for key, item in value.items()}
        if isinstance(value, list):
            return [final_path(item) for item in value]
        if isinstance(value, str):
            prefix = str(output.resolve())
            if value == prefix or value.startswith(prefix + os.sep):
                return str(final_output.resolve()) + value[len(prefix) :]
        return value

    qa = final_path(qa)
    assert isinstance(qa, dict)
    for staged in sorted(output.iterdir()):
        staged.replace(final_output / staged.name)
    qa_path = final_output / "nonlinear_registration_qa.json"
    temporary = qa_path.with_suffix(qa_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(qa, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(qa_path)
    output.rmdir()
    if progress is not None:
        progress(4, "finalize_complete", 3, 3, None)
    return qa
