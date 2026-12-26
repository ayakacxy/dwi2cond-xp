"""FSL MCFLIRT-compatible six-degree-of-freedom b0 registration."""

from __future__ import annotations

import gzip
import json
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from numba import njit, prange
from scipy.ndimage import affine_transform, map_coordinates

from dwi2cond_xp.core.runtime import numba_threads
from dwi2cond_xp.core.image_ops import select_b0_indices
from dwi2cond_xp.core.orientation import validate_fsl_raw_sampling
from dwi2cond_xp.core.resampling import resample_image
from dwi2cond_xp.core.transforms import affine_matrix, decompose_affine


ProgressCallback = Callable[[int, int], None]


def _load_selected_volumes(
    image: nib.spatialimages.SpatialImage,
    data_file: str | Path,
    indices: np.ndarray,
) -> list[np.ndarray]:
    path = Path(data_file)
    if path.name.lower().endswith(".nii.gz"):
        proxy = image.dataobj
        volume_shape = tuple(int(value) for value in image.shape[:3])
        voxel_count = int(np.prod(volume_shape))
        storage_dtype = np.dtype(proxy.dtype)
        volume_bytes = voxel_count * storage_dtype.itemsize
        volumes = []
        next_volume = 0
        with gzip.open(path, "rb") as stream:
            stream.seek(int(proxy.offset))
            for index_value in indices:
                index = int(index_value)
                stream.seek((index - next_volume) * volume_bytes, 1)
                raw = stream.read(volume_bytes)
                unscaled = np.frombuffer(
                    raw, dtype=storage_dtype, count=voxel_count
                ).reshape(volume_shape, order=proxy.order)
                scaled = nib.volumeutils.apply_read_scaling(
                    unscaled, proxy.slope, proxy.inter
                )
                volumes.append(np.asarray(scaled, dtype=np.float32))
                next_volume = index + 1
        return volumes
    return [
        np.asarray(image.dataobj[..., int(index)], dtype=np.float32)
        for index in indices
    ]


@dataclass(frozen=True)
class RigidRegistrationResult:
    """One moving-to-reference rigid registration result."""

    parameters: np.ndarray
    scaled_mm_transform: np.ndarray
    world_transform: np.ndarray
    cost: float
    evaluations: int
    success: bool
    message: str


def rigid_world_matrix(parameters: np.ndarray, center_world: np.ndarray) -> np.ndarray:
    """Compose the FSL Euler rigid transform around a physical center.

    Parameters contain ``rx, ry, rz`` in radians and ``tx, ty, tz`` in
    millimetres. FSL composes the rotations as ``Rx @ Ry @ Rz``.
    """

    values = np.asarray(parameters, dtype=np.float64)
    center = np.asarray(center_world, dtype=np.float64)
    if values.shape != (6,) or not np.all(np.isfinite(values)):
        raise ValueError("Rigid parameters must be a finite six-element vector")
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("The rotation center must be a finite three-element vector")
    rx, ry, rz, tx, ty, tz = values
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rotation_x = np.array([[1, 0, 0], [0, cx, sx], [0, -sx, cx]])
    rotation_y = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
    rotation_z = np.array([[cz, sz, 0], [-sz, cz, 0], [0, 0, 1]])
    rotation = rotation_x @ rotation_y @ rotation_z
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = center - rotation @ center + np.array([tx, ty, tz])
    return transform


def _rigid_parameters(transform: np.ndarray, center: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    cy = np.sqrt(rotation[0, 0] ** 2 + rotation[0, 1] ** 2)
    if abs(cy) < 1e-8:
        rx = np.arctan2(-rotation[2, 1], rotation[1, 1])
        ry = np.arctan2(-rotation[0, 2], 0.0)
        rz = 0.0
    else:
        rx = np.arctan2(rotation[1, 2] / cy, rotation[2, 2] / cy)
        ry = np.arctan2(-rotation[0, 2], cy)
        rz = np.arctan2(rotation[0, 1] / cy, rotation[0, 0] / cy)
    translation = rotation @ center + transform[:3, 3] - center
    return np.array([rx, ry, rz, *translation], dtype=np.float64)


def resample_rigid(
    moving: np.ndarray,
    moving_affine: np.ndarray,
    reference_shape: Sequence[int],
    reference_affine: np.ndarray,
    world_transform: np.ndarray,
    *,
    order: int = 1,
    mode: str = "constant",
) -> np.ndarray:
    """Resample a 3D moving image onto a reference NIfTI grid."""

    values = np.asarray(moving, dtype=np.float32)
    target_shape = tuple(int(value) for value in reference_shape)
    source_affine = np.asarray(moving_affine, dtype=np.float64)
    target_affine = np.asarray(reference_affine, dtype=np.float64)
    transform = np.asarray(world_transform, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("The moving image must be three-dimensional")
    if len(target_shape) != 3 or any(value <= 0 for value in target_shape):
        raise ValueError("The reference shape must contain three positive dimensions")
    if (
        source_affine.shape != (4, 4)
        or target_affine.shape != (4, 4)
        or transform.shape != (4, 4)
        or not np.all(np.isfinite(source_affine))
        or not np.all(np.isfinite(target_affine))
        or not np.all(np.isfinite(transform))
    ):
        raise ValueError("All spatial transforms must be finite 4x4 matrices")
    if order not in (0, 1, 3):
        raise ValueError("Interpolation order must be 0, 1, or 3")
    if mode not in ("constant", "nearest"):
        raise ValueError("Interpolation mode must be constant or nearest")
    output_to_input = (
        np.linalg.inv(source_affine) @ np.linalg.inv(transform) @ target_affine
    )
    return affine_transform(
        values,
        output_to_input[:3, :3],
        offset=output_to_input[:3, 3],
        output_shape=target_shape,
        order=order,
        mode=mode,
        cval=0.0,
        prefilter=order > 1,
    ).astype(np.float32, copy=False)


def normalized_correlation_cost(reference: np.ndarray, moving: np.ndarray) -> float:
    """Return ``1 - abs(r)`` for finite samples on an identical grid."""

    fixed = np.asarray(reference, dtype=np.float64)
    warped = np.asarray(moving, dtype=np.float64)
    if fixed.shape != warped.shape:
        raise ValueError("Reference and moving arrays must have identical shapes")
    valid = np.isfinite(fixed) & np.isfinite(warped)
    if np.count_nonzero(valid) < 3:
        return 1.0
    fixed_values = fixed[valid]
    moving_values = warped[valid]
    fixed_values -= np.mean(fixed_values)
    moving_values -= np.mean(moving_values)
    denominator = np.linalg.norm(fixed_values) * np.linalg.norm(moving_values)
    if denominator == 0:
        return 1.0
    correlation = float(np.dot(fixed_values, moving_values) / denominator)
    return 1.0 - abs(correlation)


def _isotropic_resample(
    values: np.ndarray, voxel_sizes: np.ndarray, spacing_mm: float
) -> np.ndarray:
    steps = spacing_mm / voxel_sizes
    output_shape = np.maximum(1, (np.asarray(values.shape) / steps).astype(int))
    coordinates = np.meshgrid(
        *(
            np.arange(size, dtype=np.float64) * step
            for size, step in zip(output_shape, steps)
        ),
        indexing="ij",
    )
    return map_coordinates(
        values.astype(np.float32, copy=False),
        coordinates,
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    ).astype(np.float32, copy=False)


def _spacing_vector(spacing_mm: float | Sequence[float]) -> np.ndarray:
    """Normalize scalar or per-axis voxel spacing to a finite 3-vector."""

    spacing = np.asarray(spacing_mm, dtype=np.float64)
    if spacing.ndim == 0:
        spacing = np.repeat(spacing, 3)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("spacing_mm must contain three positive finite values")
    return spacing


def _intensity_center_scaled_mm(
    values: np.ndarray, spacing_mm: float | Sequence[float]
) -> np.ndarray:
    weights = values.astype(np.float64) - float(np.min(values))
    total = float(np.sum(weights))
    if abs(total) < 1e-5:
        return np.zeros(3, dtype=np.float64)
    spacing = _spacing_vector(spacing_mm)
    # Broadcast 1D axes and reuse product buffers to preserve C-order coordinate reductions.
    products = np.empty(values.shape, dtype=np.float64, order="C")
    center = np.empty(3, dtype=np.float64)
    for axis in range(3):
        coordinates = np.arange(values.shape[axis], dtype=np.float64).reshape(
            tuple(values.shape[axis] if index == axis else 1 for index in range(3))
        )
        np.multiply(coordinates, weights, out=products)
        center[axis] = float(np.sum(products) / total) * spacing[axis]
    return center


@njit(cache=True, nogil=True, fastmath=False)
def _resample_b0_affine_kernel(source, mapping):
    """Fuse raw b0 coordinate generation and trilinear sampling; fall back near extrapolation edges."""
    out = np.empty(source.shape, np.float32)
    border = False
    nx, ny, nz = source.shape
    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                a = mapping[0, 0]*x + mapping[0, 1]*y + mapping[0, 2]*z + mapping[0, 3]
                b = mapping[1, 0]*x + mapping[1, 1]*y + mapping[1, 2]*z + mapping[1, 3]
                c = mapping[2, 0]*x + mapping[2, 1]*y + mapping[2, 2]*z + mapping[2, 3]
                if min(abs(a+1), abs(a-nx), abs(b+1), abs(b-ny), abs(c+1), abs(c-nz)) < 1e-7:
                    border = True
                if a < -1 or a >= nx or b < -1 or b >= ny or c < -1 or c >= nz:
                    out[x, y, z] = 0
                    continue
                a = min(max(a, 0.), nx-1.)
                b = min(max(b, 0.), ny-1.)
                c = min(max(c, 0.), nz-1.)
                i, j, k = int(a), int(b), int(c)
                u, v, w = a-i, b-j, c-k
                val = 0.
                for dx in range(2):
                    for dy in range(2):
                        for dz in range(2):
                            weight = (u if dx else 1-u)*(v if dy else 1-v)*(w if dz else 1-w)
                            val += float(source[
                                min(i+dx, nx-1), min(j+dy, ny-1), min(k+dz, nz-1),
                            ]) * weight
                out[x, y, z] = val
    return out, border


def _intensity_center_projected(values, spacing_mm):
    """Compute intensity center of gravity via axis projections in float64 without full-volume copies."""
    weights = values.astype(np.float64) - float(np.min(values))
    total = float(np.sum(weights))
    if abs(total) < 1e-5:
        return np.zeros(3, dtype=np.float64)
    spacing = _spacing_vector(spacing_mm)
    return np.array([
        np.dot(
            np.arange(values.shape[axis], dtype=np.float64),
            weights.sum(axis=tuple(other for other in range(3) if other != axis)),
        ) / total * spacing[axis]
        for axis in range(3)
    ])


def _resample_b0_affine(moving, affine, shape, reference_affine, world_transform, **kwargs):
    """Used only by final same-grid raw b0 resampling with strict extraslice boundary rules."""
    inverse_source = np.linalg.inv(affine)
    inverse_world = np.linalg.inv(world_transform)
    mapping = inverse_source @ inverse_world @ reference_affine
    # Propagate absolute-value rounding error bounds across large translations and anisotropic grids.
    magnitude = np.abs(inverse_source) @ np.abs(inverse_world) @ np.abs(reference_affine)
    bound = 64 * np.finfo(np.float64).eps * np.max(magnitude[:3] @ np.r_[np.asarray(shape)-1, 1])
    if bound < 1e-7:
        sampled, near_border = _resample_b0_affine_kernel(moving, mapping)
        if not near_border:
            return sampled
    # Fall back to the original matrix evaluation order when the error bound straddles -1/size.
    return resample_image(moving, affine, shape, reference_affine, world_transform, **kwargs)
@njit(cache=True, nogil=True)
def _sample_smoothed_linear_kernel(
    moving: np.ndarray,
    inverse_scaled: np.ndarray,
    reference_spacing_mm: np.ndarray,
    moving_spacing_mm: np.ndarray,
    smooth_voxels: np.ndarray,
    upper: np.ndarray,
    full_weights: np.ndarray,
    full_moving: np.ndarray,
) -> int:
    """Fuse coordinate transforms, boundary weights, and trilinear sampling, releasing the GIL."""

    nx, ny, nz = full_weights.shape
    valid_count = 0
    for x in range(nx):
        x_mm = x * reference_spacing_mm[0]
        for y in range(ny):
            y_mm = y * reference_spacing_mm[1]
            for z in range(nz):
                z_mm = z * reference_spacing_mm[2]
                coordinate_x = (
                    inverse_scaled[0, 0] * x_mm
                    + inverse_scaled[0, 1] * y_mm
                    + inverse_scaled[0, 2] * z_mm
                    + inverse_scaled[0, 3]
                ) / moving_spacing_mm[0]
                coordinate_y = (
                    inverse_scaled[1, 0] * x_mm
                    + inverse_scaled[1, 1] * y_mm
                    + inverse_scaled[1, 2] * z_mm
                    + inverse_scaled[1, 3]
                ) / moving_spacing_mm[1]
                coordinate_z = (
                    inverse_scaled[2, 0] * x_mm
                    + inverse_scaled[2, 1] * y_mm
                    + inverse_scaled[2, 2] * z_mm
                    + inverse_scaled[2, 3]
                ) / moving_spacing_mm[2]
                if (
                    coordinate_x < 0.0
                    or coordinate_y < 0.0
                    or coordinate_z < 0.0
                    or coordinate_x > upper[0]
                    or coordinate_y > upper[1]
                    or coordinate_z > upper[2]
                ):
                    full_weights[x, y, z] = np.float32(0.0)
                    full_moving[x, y, z] = np.float32(0.0)
                    continue

                x0 = int(np.floor(coordinate_x))
                y0 = int(np.floor(coordinate_y))
                z0 = int(np.floor(coordinate_z))
                dx = coordinate_x - x0
                dy = coordinate_y - y0
                dz = coordinate_z - z0
                x1 = min(x0 + 1, moving.shape[0] - 1)
                y1 = min(y0 + 1, moving.shape[1] - 1)
                z1 = min(z0 + 1, moving.shape[2] - 1)
                c00 = moving[x0, y0, z0] * (1.0 - dx) + moving[x1, y0, z0] * dx
                c01 = moving[x0, y0, z1] * (1.0 - dx) + moving[x1, y0, z1] * dx
                c10 = moving[x0, y1, z0] * (1.0 - dx) + moving[x1, y1, z0] * dx
                c11 = moving[x0, y1, z1] * (1.0 - dx) + moving[x1, y1, z1] * dx
                c0 = c00 * (1.0 - dy) + c10 * dy
                c1 = c01 * (1.0 - dy) + c11 * dy
                full_moving[x, y, z] = np.float32(c0 * (1.0 - dz) + c1 * dz)

                weight = 1.0
                coordinates = (coordinate_x, coordinate_y, coordinate_z)
                for axis in range(3):
                    coordinate = coordinates[axis]
                    distance_to_high = upper[axis] - coordinate
                    if coordinate < smooth_voxels[axis]:
                        weight *= coordinate / smooth_voxels[axis]
                    elif distance_to_high < smooth_voxels[axis]:
                        weight *= distance_to_high / smooth_voxels[axis]
                full_weights[x, y, z] = np.float32(max(weight, 0.0))
                valid_count += 1
    return valid_count


def _sample_smoothed_linear(
    moving: np.ndarray,
    inverse_scaled: np.ndarray,
    spacing_mm: float | Sequence[float],
    smooth_voxels: float | Sequence[float],
    upper: np.ndarray,
    full_weights: np.ndarray,
    full_moving: np.ndarray,
    moving_spacing_mm: float | Sequence[float] | None = None,
) -> int:
    """Sample one volume on a scalar or anisotropic physical grid."""

    spacing = _spacing_vector(spacing_mm)
    moving_spacing = (
        spacing
        if moving_spacing_mm is None
        else _spacing_vector(moving_spacing_mm)
    )
    smoothing = np.asarray(smooth_voxels, dtype=np.float64)
    if smoothing.ndim == 0:
        smoothing = np.repeat(smoothing, 3)
    if smoothing.shape != (3,) or not np.all(np.isfinite(smoothing)) or np.any(
        smoothing <= 0
    ):
        raise ValueError("smooth_voxels must contain three positive finite values")
    return _sample_smoothed_linear_kernel(
        moving,
        inverse_scaled,
        spacing,
        moving_spacing,
        smoothing,
        upper,
        full_weights,
        full_moving,
    )


@njit(cache=True, nogil=True, parallel=True, fastmath=False)
def _fused_smoothed_normcorr_kernel(
    reference: np.ndarray,
    moving: np.ndarray,
    inverse_scaled: np.ndarray,
    reference_spacing_mm: np.ndarray,
    moving_spacing_mm: np.ndarray,
    smooth_voxels: np.ndarray,
    upper: np.ndarray,
) -> tuple[int, float, float, float, float, float, float]:
    """Single-pass register-fused smoothed normalized correlation in float64."""

    nx, ny, nz = reference.shape
    mnx, mny, mnz = moving.shape
    rx_mm, ry_mm, rz_mm = reference_spacing_mm[0], reference_spacing_mm[1], reference_spacing_mm[2]
    inv_mx, inv_my, inv_mz = 1.0 / moving_spacing_mm[0], 1.0 / moving_spacing_mm[1], 1.0 / moving_spacing_mm[2]
    a00, a01, a02, a03 = inverse_scaled[0, 0] * inv_mx, inverse_scaled[0, 1] * inv_mx, inverse_scaled[0, 2] * inv_mx, inverse_scaled[0, 3] * inv_mx
    a10, a11, a12, a13 = inverse_scaled[1, 0] * inv_my, inverse_scaled[1, 1] * inv_my, inverse_scaled[1, 2] * inv_my, inverse_scaled[1, 3] * inv_my
    a20, a21, a22, a23 = inverse_scaled[2, 0] * inv_mz, inverse_scaled[2, 1] * inv_mz, inverse_scaled[2, 2] * inv_mz, inverse_scaled[2, 3] * inv_mz
    sx, sy, sz = smooth_voxels[0], smooth_voxels[1], smooth_voxels[2]
    ux, uy, uz = upper[0], upper[1], upper[2]

    s_valid = np.zeros(nx, dtype=np.int64)
    s_w = np.zeros(nx, dtype=np.float64)
    s_r = np.zeros(nx, dtype=np.float64)
    s_m = np.zeros(nx, dtype=np.float64)
    s_rr = np.zeros(nx, dtype=np.float64)
    s_mm = np.zeros(nx, dtype=np.float64)
    s_rm = np.zeros(nx, dtype=np.float64)

    for x in prange(nx):
        xm = x * rx_mm
        vc = 0
        acc_w = 0.0
        acc_r = 0.0
        acc_m = 0.0
        acc_rr = 0.0
        acc_mm = 0.0
        acc_rm = 0.0
        for y in range(ny):
            ym = y * ry_mm
            bx = a00 * xm + a01 * ym + a03
            by = a10 * xm + a11 * ym + a13
            bz = a20 * xm + a21 * ym + a23
            for z in range(nz):
                zm = z * rz_mm
                cx = bx + a02 * zm
                cy = by + a12 * zm
                cz = bz + a22 * zm
                if cx < 0.0 or cy < 0.0 or cz < 0.0 or cx > ux or cy > uy or cz > uz:
                    continue
                x0 = int(np.floor(cx))
                y0 = int(np.floor(cy))
                z0 = int(np.floor(cz))
                dx = cx - x0
                dy = cy - y0
                dz = cz - z0
                x1 = x0 + 1 if x0 + 1 < mnx else mnx - 1
                y1 = y0 + 1 if y0 + 1 < mny else mny - 1
                z1 = z0 + 1 if z0 + 1 < mnz else mnz - 1
                omx = 1.0 - dx
                c00 = float(moving[x0, y0, z0]) * omx + float(moving[x1, y0, z0]) * dx
                c01 = float(moving[x0, y0, z1]) * omx + float(moving[x1, y0, z1]) * dx
                c10 = float(moving[x0, y1, z0]) * omx + float(moving[x1, y1, z0]) * dx
                c11 = float(moving[x0, y1, z1]) * omx + float(moving[x1, y1, z1]) * dx
                c0 = c00 * (1.0 - dy) + c10 * dy
                c1 = c01 * (1.0 - dy) + c11 * dy
                mov = c0 * (1.0 - dz) + c1 * dz

                w = 1.0
                if cx < sx:
                    w *= cx / sx
                elif ux - cx < sx:
                    w *= (ux - cx) / sx
                if cy < sy:
                    w *= cy / sy
                elif uy - cy < sy:
                    w *= (uy - cy) / sy
                if cz < sz:
                    w *= cz / sz
                elif uz - cz < sz:
                    w *= (uz - cz) / sz
                if w < 0.0:
                    w = 0.0
                ref = float(reference[x, y, z])
                wr = w * ref
                wm = w * mov
                acc_w += w
                acc_r += wr
                acc_m += wm
                acc_rr += wr * ref
                acc_mm += wm * mov
                acc_rm += wr * mov
                vc += 1
        s_valid[x] = vc
        s_w[x] = acc_w
        s_r[x] = acc_r
        s_m[x] = acc_m
        s_rr[x] = acc_rr
        s_mm[x] = acc_mm
        s_rm[x] = acc_rm

    valid_count = 0
    total_w = 0.0
    total_r = 0.0
    total_m = 0.0
    total_rr = 0.0
    total_mm = 0.0
    total_rm = 0.0
    for x in range(nx):
        valid_count += s_valid[x]
        total_w += s_w[x]
        total_r += s_r[x]
        total_m += s_m[x]
        total_rr += s_rr[x]
        total_mm += s_mm[x]
        total_rm += s_rm[x]
    return valid_count, total_w, total_r, total_m, total_rr, total_mm, total_rm


@njit(cache=True, nogil=True, fastmath=False)
def _fused_smoothed_normcorr_serial(
    reference: np.ndarray,
    moving: np.ndarray,
    inverse_scaled: np.ndarray,
    reference_spacing_mm: np.ndarray,
    moving_spacing_mm: np.ndarray,
    smooth_voxels: np.ndarray,
    upper: np.ndarray,
) -> tuple[int, float, float, float, float, float, float]:
    """Serial single-pass fused normalized correlation cost for outer volume pools."""

    nx, ny, nz = reference.shape
    mnx, mny, mnz = moving.shape
    rx_mm, ry_mm, rz_mm = reference_spacing_mm[0], reference_spacing_mm[1], reference_spacing_mm[2]
    inv_mx, inv_my, inv_mz = 1.0 / moving_spacing_mm[0], 1.0 / moving_spacing_mm[1], 1.0 / moving_spacing_mm[2]
    a00, a01, a02, a03 = inverse_scaled[0, 0] * inv_mx, inverse_scaled[0, 1] * inv_mx, inverse_scaled[0, 2] * inv_mx, inverse_scaled[0, 3] * inv_mx
    a10, a11, a12, a13 = inverse_scaled[1, 0] * inv_my, inverse_scaled[1, 1] * inv_my, inverse_scaled[1, 2] * inv_my, inverse_scaled[1, 3] * inv_my
    a20, a21, a22, a23 = inverse_scaled[2, 0] * inv_mz, inverse_scaled[2, 1] * inv_mz, inverse_scaled[2, 2] * inv_mz, inverse_scaled[2, 3] * inv_mz
    sx, sy, sz = smooth_voxels[0], smooth_voxels[1], smooth_voxels[2]
    ux, uy, uz = upper[0], upper[1], upper[2]

    valid_count = 0
    total_w = 0.0
    total_r = 0.0
    total_m = 0.0
    total_rr = 0.0
    total_mm = 0.0
    total_rm = 0.0
    for x in range(nx):
        xm = x * rx_mm
        for y in range(ny):
            ym = y * ry_mm
            bx = a00 * xm + a01 * ym + a03
            by = a10 * xm + a11 * ym + a13
            bz = a20 * xm + a21 * ym + a23
            for z in range(nz):
                zm = z * rz_mm
                cx = bx + a02 * zm
                cy = by + a12 * zm
                cz = bz + a22 * zm
                if cx < 0.0 or cy < 0.0 or cz < 0.0 or cx > ux or cy > uy or cz > uz:
                    continue
                x0 = int(np.floor(cx))
                y0 = int(np.floor(cy))
                z0 = int(np.floor(cz))
                dx = cx - x0
                dy = cy - y0
                dz = cz - z0
                x1 = x0 + 1 if x0 + 1 < mnx else mnx - 1
                y1 = y0 + 1 if y0 + 1 < mny else mny - 1
                z1 = z0 + 1 if z0 + 1 < mnz else mnz - 1
                omx = 1.0 - dx
                c00 = float(moving[x0, y0, z0]) * omx + float(moving[x1, y0, z0]) * dx
                c01 = float(moving[x0, y0, z1]) * omx + float(moving[x1, y0, z1]) * dx
                c10 = float(moving[x0, y1, z0]) * omx + float(moving[x1, y1, z0]) * dx
                c11 = float(moving[x0, y1, z1]) * omx + float(moving[x1, y1, z1]) * dx
                c0 = c00 * (1.0 - dy) + c10 * dy
                c1 = c01 * (1.0 - dy) + c11 * dy
                mov = c0 * (1.0 - dz) + c1 * dz

                w = 1.0
                if cx < sx:
                    w *= cx / sx
                elif ux - cx < sx:
                    w *= (ux - cx) / sx
                if cy < sy:
                    w *= cy / sy
                elif uy - cy < sy:
                    w *= (uy - cy) / sy
                if cz < sz:
                    w *= cz / sz
                elif uz - cz < sz:
                    w *= (uz - cz) / sz
                if w < 0.0:
                    w = 0.0
                ref = float(reference[x, y, z])
                wr = w * ref
                wm = w * mov
                total_w += w
                total_r += wr
                total_m += wm
                total_rr += wr * ref
                total_mm += wm * mov
                total_rm += wr * mov
                valid_count += 1
    return valid_count, total_w, total_r, total_m, total_rr, total_mm, total_rm


class _SmoothedNormCorr:
    """Single-pass fused normalized correlation cost without 3D product buffers."""

    def __init__(
        self,
        reference: np.ndarray,
        moving: np.ndarray,
        spacing_mm: float | Sequence[float],
        center: np.ndarray,
        degrees_of_freedom: int = 6,
        smooth_mm: float = 1.0,
        moving_spacing_mm: float | Sequence[float] | None = None,
        *,
        parallel: bool = False,
    ) -> None:
        self.reference = np.ascontiguousarray(reference, dtype=np.float32)
        self.moving = np.ascontiguousarray(moving, dtype=np.float32)
        self.spacing_mm = _spacing_vector(spacing_mm)
        self.moving_spacing_mm = (
            self.spacing_mm
            if moving_spacing_mm is None
            else _spacing_vector(moving_spacing_mm)
        )
        self.center = np.asarray(center, dtype=np.float64)
        self.degrees_of_freedom = degrees_of_freedom
        self.smooth_voxels = np.ascontiguousarray(
            smooth_mm / self.moving_spacing_mm, dtype=np.float64
        )
        self.upper = np.asarray(self.moving.shape, dtype=np.float64) - 1.0001
        self.parallel = bool(parallel)
        self.evaluations = 0

    def __call__(self, parameters: np.ndarray) -> float:
        self.evaluations += 1
        transform = (
            rigid_world_matrix(parameters, self.center)
            if self.degrees_of_freedom == 6
            else affine_matrix(parameters, self.center)
        )
        inverse_scaled = np.linalg.inv(transform)
        kernel = (
            _fused_smoothed_normcorr_kernel
            if self.parallel
            else _fused_smoothed_normcorr_serial
        )
        (
            valid_count,
            count,
            sum_fixed,
            sum_moving,
            fixed_square,
            moving_square,
            cross,
        ) = kernel(
            self.reference,
            self.moving,
            inverse_scaled,
            self.spacing_mm,
            self.moving_spacing_mm,
            self.smooth_voxels,
            self.upper,
        )
        if valid_count < 3 or count <= 2.0:
            return 1.0
        variance_fixed = fixed_square / (count - 1.0) - (sum_fixed * sum_fixed) / (
            count * count
        )
        variance_moving = moving_square / (count - 1.0) - (sum_moving * sum_moving) / (
            count * count
        )
        covariance = cross / (count - 1.0) - (sum_fixed * sum_moving) / (count * count)
        if variance_fixed <= 0.0 or variance_moving <= 0.0:
            return 1.0
        correlation = covariance / np.sqrt(variance_fixed * variance_moving)
        return 1.0 - abs(float(correlation))


def _quadratic_minimum(
    x1: float, xm: float, x2: float, y1: float, ym: float, y2: float
) -> float | None:
    a = (xm - x2) * (ym - y1) - (xm - x1) * (ym - y2)
    b = -(xm * xm - x2 * x2) * (ym - y1) + (xm * xm - x1 * x1) * (ym - y2)
    determinant = (xm - x2) * (x2 - x1) * (x1 - xm)
    if (abs(determinant) > 1e-15 and a / determinant < 0) or abs(a) <= 1e-15:
        return None
    return -b / (2.0 * a)


def _inside_candidate(
    x1: float, xm: float, x2: float, y1: float, ym: float, y2: float
) -> float:
    candidate = _quadratic_minimum(x1, xm, x2, y1, ym, y2)
    if candidate is not None and min(x1, x2) <= candidate <= max(x1, x2):
        return candidate
    return _extrapolated_point(x1, xm, x2)


def _extrapolated_point(x1: float, xm: float, x2: float) -> float:
    ratio = 0.3819660
    endpoint = x2 if abs(x2 - xm) > abs(x1 - xm) else x1
    return ratio * endpoint + (1.0 - ratio) * xm


def _line_search(
    point: np.ndarray,
    axis: int,
    tolerances: np.ndarray,
    objective: Callable[[np.ndarray], float],
    initial_cost: float,
) -> tuple[np.ndarray, float]:
    unit_tolerance = float(tolerances[axis])

    def evaluate(distance: float) -> float:
        candidate = point.copy()
        candidate[axis] += distance
        return objective(candidate)

    xm = 0.0
    x1 = 10.0 * unit_tolerance
    ym = objective(point) if initial_cost == 0.0 else initial_cost
    y1 = evaluate(x1)
    if y1 < ym:
        x1, xm = xm, x1
        y1, ym = ym, y1
    direction = -1.0 if xm < x1 else 1.0
    x2 = xm + 1.6 * (xm - x1)
    y2 = evaluate(x2)
    bracket_iterations = 0
    while ym > y2:
        bracket_iterations += 1
        if bracket_iterations > 100:
            raise RuntimeError(
                "MCFLIRT-compatible line search failed to bracket a minimum"
            )
        maximum = xm + 3.2 * (x2 - xm)
        candidate = _quadratic_minimum(x1, xm, x2, y1, ym, y2)
        if (
            candidate is None
            or (candidate - x1) * direction < 0
            or (candidate - maximum) * direction > 0
        ):
            # Match FSL optimise.cc:159 extrapolation fallback.
            candidate = xm + 1.6 * (x2 - x1)
        value = evaluate(candidate)
        if (candidate - xm) * (candidate - x1) < 0:
            if value < ym:
                x2, y2 = xm, ym
                xm, ym = candidate, value
                break
            x1, y1 = candidate, value
        elif value > ym:
            x2, y2 = candidate, value
            break
        elif (candidate - x2) * direction < 0:
            x1, y1 = xm, ym
            xm, ym = candidate, value
        else:
            x1, y1 = xm, ym
            xm, ym = x2, y2
            x2, y2 = candidate, value

    minimum_distance = 0.1 * unit_tolerance
    iteration = 0
    while iteration < 100 and abs((x2 - x1) / unit_tolerance) > 1.0:
        iteration += 1
        candidate = _inside_candidate(x1, xm, x2, y1, ym, y2)
        interval_direction = 1.0 if x2 >= x1 else -1.0
        if abs(candidate - x1) < minimum_distance:
            candidate = x1 + interval_direction * minimum_distance
        if abs(candidate - x2) < minimum_distance:
            candidate = x2 - interval_direction * minimum_distance
        if abs(candidate - xm) < minimum_distance:
            candidate = _extrapolated_point(x1, xm, x2)
        if abs(xm - x1) < 0.4 * unit_tolerance:
            candidate = xm + interval_direction * 0.5 * unit_tolerance
        if abs(xm - x2) < 0.4 * unit_tolerance:
            candidate = xm - interval_direction * 0.5 * unit_tolerance
        value = evaluate(candidate)
        if (candidate - xm) * (x2 - xm) > 0:
            x1, x2 = x2, x1
            y1, y2 = y2, y1
        if value < ym:
            x2, y2 = xm, ym
            xm, ym = candidate, value
        else:
            x1, y1 = candidate, value
    updated = point.copy()
    updated[axis] += xm
    return updated, ym


def _optimize_one_stage(
    reference: np.ndarray,
    moving: np.ndarray,
    spacing_mm: float | Sequence[float],
    initial_transform: np.ndarray,
    tolerance_multiplier: float,
    center: np.ndarray | None = None,
    degrees_of_freedom: int = 6,
    parameter_axes: Sequence[int] | None = None,
    smooth_mm: float = 1.0,
    moving_spacing_mm: float | Sequence[float] | None = None,
    parallel: bool = False,
) -> tuple[np.ndarray, float, int]:
    moving_spacing = spacing_mm if moving_spacing_mm is None else moving_spacing_mm
    center = (
        _intensity_center_scaled_mm(moving, moving_spacing)
        if center is None
        else center
    )
    parameters = (
        _rigid_parameters(initial_transform, center)
        if degrees_of_freedom == 6
        else decompose_affine(initial_transform, center)[:degrees_of_freedom]
    )
    objective = _SmoothedNormCorr(
        reference,
        moving,
        spacing_mm,
        center,
        degrees_of_freedom,
        smooth_mm=smooth_mm,
        moving_spacing_mm=moving_spacing,
        parallel=parallel,
    )
    tolerances = np.array(
        [0.005] * 3 + [0.2] * 3 + [0.002] * 3 + [0.001] * 3,
        dtype=np.float64,
    )[:degrees_of_freedom] * tolerance_multiplier
    cost = 0.0
    axes = (
        tuple(range(degrees_of_freedom))
        if parameter_axes is None
        else tuple(int(axis) for axis in parameter_axes)
    )
    if not axes or any(axis < 0 or axis >= degrees_of_freedom for axis in axes):
        raise ValueError("parameter_axes must select valid transform parameters")
    for axis in axes:
        parameters, cost = _line_search(parameters, axis, tolerances, objective, cost)
    transform = (
        rigid_world_matrix(parameters, center)
        if degrees_of_freedom == 6
        else affine_matrix(parameters, center)
    )
    return transform, cost, objective.evaluations


def _scaled_to_world(transform: np.ndarray, affine: np.ndarray) -> np.ndarray:
    sampling = np.diag([*nib.affines.voxel_sizes(affine), 1.0])
    return (
        affine @ np.linalg.inv(sampling) @ transform @ sampling @ np.linalg.inv(affine)
    )


def estimate_rigid_transform(
    reference: np.ndarray,
    moving: np.ndarray,
    affine: np.ndarray,
    *,
    initial_parameters: np.ndarray | None = None,
    stages_mm: Sequence[float] = (8.0, 4.0, 4.0),
    max_evaluations: int = 240,
) -> RigidRegistrationResult:
    """Estimate the MCFLIRT three-stage 6-DOF transform for one volume."""

    fixed = np.asarray(reference, dtype=np.float32)
    source = np.asarray(moving, dtype=np.float32)
    spatial_affine = np.asarray(affine, dtype=np.float64)
    if fixed.ndim != 3 or fixed.shape != source.shape:
        raise ValueError(
            "Rigid registration requires matching three-dimensional images"
        )
    if not np.all(np.isfinite(fixed)) or not np.all(np.isfinite(source)):
        raise ValueError("Rigid registration images must contain only finite values")
    if spatial_affine.shape != (4, 4) or not np.all(np.isfinite(spatial_affine)):
        raise ValueError("The image affine must be a finite 4x4 matrix")
    if not stages_mm or any(value <= 0 for value in stages_mm):
        raise ValueError("Registration stages must contain positive spacings")
    if max_evaluations <= 0:
        raise ValueError("max_evaluations must be positive")
    initial = (
        np.zeros(6, dtype=np.float64)
        if initial_parameters is None
        else np.asarray(initial_parameters, dtype=np.float64)
    )
    if initial.shape != (6,) or not np.all(np.isfinite(initial)):
        raise ValueError("initial_parameters must be a finite six-element vector")

    voxel_sizes = nib.affines.voxel_sizes(spatial_affine)
    transform = rigid_world_matrix(initial, np.zeros(3))
    total_evaluations = 0
    cost = 1.0
    multipliers = (0.8, 0.8, 0.1)
    for stage_index, spacing in enumerate(stages_mm):
        fixed_coarse = _isotropic_resample(fixed, voxel_sizes, spacing)
        transform, cost, evaluations = _optimize_one_stage(
            fixed_coarse,
            source,
            spacing,
            transform,
            multipliers[min(stage_index, 2)],
            moving_spacing_mm=voxel_sizes,
        )
        total_evaluations += evaluations
        if total_evaluations > max_evaluations:
            return RigidRegistrationResult(
                parameters=np.zeros(6),
                scaled_mm_transform=transform,
                world_transform=_scaled_to_world(transform, spatial_affine),
                cost=cost,
                evaluations=total_evaluations,
                success=False,
                message="Maximum number of function evaluations was exceeded",
            )
    original_center = _intensity_center_scaled_mm(source, voxel_sizes)
    return RigidRegistrationResult(
        parameters=_rigid_parameters(transform, original_center),
        scaled_mm_transform=transform,
        world_transform=_scaled_to_world(transform, spatial_affine),
        cost=cost,
        evaluations=total_evaluations,
        success=True,
        message="MCFLIRT-compatible stages completed",
    )


def write_aligned_b0_mean(
    data_file: str | Path,
    bvals_file: str | Path,
    output_file: str | Path,
    *,
    b0_threshold: float = 50.0,
    stages_mm: Sequence[float] = (8.0, 4.0, 4.0),
    max_evaluations: int = 240,
    workers: int = 1,
    progress: ProgressCallback | None = None,
    qa_file: str | Path | None = None,
    fast_preparation: bool = False,
) -> Path:
    """Register b0 volumes to the middle b0 and write their float32 mean."""

    image = nib.load(str(data_file), mmap=True)
    if len(image.shape) != 4:
        raise ValueError("DWI data must be a four-dimensional NIfTI")
    validate_fsl_raw_sampling(image)
    bvals = np.asarray(np.loadtxt(bvals_file), dtype=np.float64).reshape(-1)
    if bvals.size != image.shape[3]:
        raise ValueError("The DWI fourth axis does not match bvals")
    if workers <= 0:
        raise ValueError("The worker count must be a positive integer")
    b0_indices = select_b0_indices(bvals, threshold=b0_threshold)
    reference_position = b0_indices.size // 2
    reference_index = int(b0_indices[reference_position])
    volumes = _load_selected_volumes(image, data_file, b0_indices)
    if any(not np.all(np.isfinite(volume)) for volume in volumes):
        raise ValueError("The b0 volumes contain NaN or Inf")

    reference = volumes[reference_position]
    matrices = [np.eye(4, dtype=np.float64) for _ in volumes]
    evaluations = [0 for _ in volumes]
    costs = [0.0 for _ in volumes]
    voxel_sizes = nib.affines.voxel_sizes(image.affine)
    multipliers = (0.8, 0.8, 0.1)
    progress_done = 0
    progress_total = len(stages_mm) * (len(volumes) - 1) + len(volumes)
    reference_cache: dict[float, np.ndarray] = {}
    moving_cache: list[np.ndarray] | None = None
    moving_spacing = np.asarray(voxel_sizes, dtype=np.float64)
    center_function = _intensity_center_projected if fast_preparation else _intensity_center_scaled_mm
    original_centers = [
        center_function(volume, voxel_sizes)
        for volume in volumes
    ]
    stage_centers = None
    fix_2d = False
    for stage_index, spacing in enumerate(stages_mm):
        spacing_key = float(spacing)
        if spacing_key not in reference_cache:
            fixed_stage = _isotropic_resample(reference, voxel_sizes, spacing)
            if stage_index == 0 and (
                fixed_stage.shape[2] < 3
                or fixed_stage.shape[2] * float(spacing) < 20.0
            ):
                fix_2d = True
                # Match FSL mcflirt, which pads the stage-0 reference twice under fix2D.
                fixed_stage = np.pad(
                    fixed_stage, ((0, 0), (0, 0), (1, 1)), mode="edge"
                )
                moving_cache = [
                    np.pad(volume, ((0, 0), (0, 0), (1, 1)), mode="edge")
                    for volume in volumes
                ]
                moving_spacing = np.asarray(
                    (voxel_sizes[0], voxel_sizes[1], 8.0), dtype=np.float64
                )
            reference_cache[spacing_key] = fixed_stage
        fixed_stage = reference_cache[spacing_key]
        if fix_2d:
            fixed_stage = np.pad(
                fixed_stage, ((0, 0), (0, 0), (1, 1)), mode="edge"
            )
        moving_stages = volumes if moving_cache is None else moving_cache
        stage_spacing = np.asarray(
            (spacing, spacing, 8.0 if fix_2d else spacing), dtype=np.float64
        )
        parameter_axes = (2, 3, 4) if fix_2d else None
        smooth_mm = 0.1 if fix_2d else 1.0
        if stage_centers is None:
            # Moving image and voxel spacing stay constant across all three stages; compute COG once.
            stage_centers = (
                original_centers
                if not fix_2d and np.all(moving_spacing == voxel_sizes[0])
                else [
                    center_function(volume, moving_spacing)
                    for volume in moving_stages
                ]
            )
        stage_output = [matrix.copy() for matrix in matrices]
        order = list(range(reference_position + 1, len(volumes))) + list(
            range(reference_position - 1, -1, -1)
        )

        use_kernel_parallel = stage_index == 0 and workers > 1

        def optimize(position: int) -> tuple[int, np.ndarray, float, int]:
            arguments = (
                fixed_stage,
                moving_stages[position],
                stage_spacing,
                matrices[position],
                multipliers[min(stage_index, 2)],
                stage_centers[position],
                6,
            )
            if fix_2d:
                transform, cost, count = _optimize_one_stage(
                    *arguments,
                    parameter_axes=parameter_axes,
                    smooth_mm=smooth_mm,
                    moving_spacing_mm=moving_spacing,
                    parallel=use_kernel_parallel,
                )
            else:
                transform, cost, count = _optimize_one_stage(
                    *arguments,
                    moving_spacing_mm=moving_spacing,
                    parallel=use_kernel_parallel,
                )
            return position, transform, cost, count

        executor = None
        if stage_index == 0 or workers == 1:
            thread_ctx = numba_threads(workers) if use_kernel_parallel else numba_threads(1)
            results = map(optimize, order)
        else:
            thread_ctx = nullcontext()
            executor = ThreadPoolExecutor(max_workers=workers)
            results = executor.map(optimize, order)
        try:
            with thread_ctx:
                for position, transform, cost, count in results:
                    stage_output[position] = transform
                    costs[position] = cost
                    evaluations[position] += count
                    progress_done += 1
                    if progress is not None:
                        progress(progress_done, progress_total)
                    if evaluations[position] > max_evaluations:
                        raise RuntimeError(
                            f"Rigid registration exceeded the evaluation limit for DWI volume "
                            f"{int(b0_indices[position])}"
                        )
                    if stage_index == 0:
                        neighbour = position + (1 if position > reference_position else -1)
                        if 0 <= neighbour < len(volumes) - 1:
                            matrices[neighbour] = transform.copy()
        finally:
            if executor is not None:
                executor.shutdown()
        matrices = stage_output

    aligned_sum = np.zeros(image.shape[:3], dtype=np.float64)
    records: list[dict[str, object]] = []
    final_positions = list(range(len(volumes)))

    def align_final(
        position: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        moving = volumes[position]
        transform = matrices[position]
        world_transform = _scaled_to_world(transform, image.affine)
        aligned = (
            reference
            if position == reference_position
            else (_resample_b0_affine if fast_preparation else resample_image)(
                moving,
                image.affine,
                reference.shape,
                image.affine,
                world_transform,
                interpolation="linear",
                linear_extrapolation="extraslice",
            )
        )
        center = original_centers[position]
        return aligned, world_transform, center

    if workers == 1:
        final_results = map(align_final, final_positions)
    else:
        final_executor = ThreadPoolExecutor(max_workers=workers)
        final_results = final_executor.map(align_final, final_positions)
    try:
        ordered_results = zip(final_positions, final_results)
        for position, (aligned, world_transform, center) in ordered_results:
            volume_index = int(b0_indices[position])
            transform = matrices[position]
            aligned_sum += aligned
            records.append(
                {
                    "volume_index": volume_index,
                    "parameters_rad_mm": _rigid_parameters(transform, center).tolist(),
                    "scaled_mm_transform": transform.tolist(),
                    "world_transform": world_transform.tolist(),
                    "cost": costs[position],
                    "evaluations": evaluations[position],
                    "success": True,
                    "message": (
                        "reference volume"
                        if position == reference_position
                        else "MCFLIRT-compatible stages completed"
                    ),
                }
            )
            if progress is not None:
                progress_done += 1
                progress(progress_done, progress_total)
    finally:
        if workers > 1:
            final_executor.shutdown()

    mean = (aligned_sum / b0_indices.size).astype(np.float32)
    output = Path(output_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    header = image.header.copy()
    header.set_data_dtype(np.float32)
    output_image = nib.Nifti1Image(mean, image.affine, header)
    output_image.set_qform(image.get_qform(), int(image.header["qform_code"]))
    output_image.set_sform(image.get_sform(), int(image.header["sform_code"]))
    nib.save(output_image, str(output))

    qa_path = (
        output.with_name(f"{output.name.removesuffix('.nii.gz')}_qa.json")
        if qa_file is None
        else Path(qa_file)
    )
    qa_path.parent.mkdir(parents=True, exist_ok=True)
    qa_path.write_text(
        json.dumps(
            {
                "status": "completed",
                "operation": "aligned_b0_mean",
                "registration": "mcflirt_6dof_compat46",
                "cost": "fsl_smoothed_normalized_correlation",
                "reference_policy": "middle_b0",
                "reference_volume_index": reference_index,
                "b0_threshold": b0_threshold,
                "b0_indices": b0_indices.tolist(),
                "stages_mm": list(stages_mm),
                "workers": workers,
                "interpolation": "trilinear",
                "input_shape": list(image.shape),
                "output_shape": list(mean.shape),
                "output_dtype": "float32",
                "volumes": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return output
